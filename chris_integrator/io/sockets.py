"""JSON lines over Unix stream sockets (the stack's convention): reconnecting readers for the sources'
sockets (they hand their lines to io.ingest), and a line server for consumers in other processes."""
import asyncio
import json
import logging
import os
import socket

from ..fastjson import loads_road_trimmed
from ..native import loads

log = logging.getLogger("chris_integrator.io")
LINE_LIMIT = 16 * 1024 * 1024
SOURCE_LINE_MAX = 1 << 20            # a source's line longer than this is skipped (its largest, `road`, has 15 kB)
RECV = 1 << 18                       # bytes asked of a source's socket at a time
DRAIN_MAX = 8 << 20                  # ... and at most this much in one go
BACKLOG = 1 << 20


def parse_line(raw):
    """One received line (bytes) -> (message, line as text); (None, None) when it is empty or not a JSON object.
    Raises ValueError on bad JSON. What every source socket's line goes through (tools/cost_bench.py times it)."""
    line = raw.decode("utf-8", "replace").strip()
    if not line:
        return None, None
    msg = loads(line)                      # json.loads (the native reader; json.loads what it leaves to json)
    return (msg, line) if isinstance(msg, dict) else (None, None)


def parse_line_trimmed(raw):
    """`parse_line` for a stack that runs only the default boxes: a `road` message is parsed without the members
    none of them reads (fastjson.trim_road); the line handed on is the whole one."""
    if not raw.startswith(_ROAD):
        return parse_line(raw)
    line = raw.decode("utf-8", "replace").strip()
    try:
        msg = loads_road_trimmed(raw)
    except ValueError:                     # (bytes that are not UTF-8 land here too)
        msg = loads(line)
    return (msg, line) if isinstance(msg, dict) else (None, None)


_ROAD = b'{"type":"road"'


class Reader:
    """One source socket: connects, reconnects, frames the lines and hands each one, unparsed, to the ingest
    (io.ingest: the bounded queue in front of the mixer).

    The socket is emptied whenever the loop sees it readable and again before the ingest takes its next message
    (`drain`): a producer's writes do not wait for this process, and the ingest decides what is stale with
    everything in hand that has been written. A line is what stands between two newlines, whatever it is: one
    that is not JSON is counted and skipped by the ingest and the stream goes on with the next line; one longer
    than `line_max` is skipped up to its newline without being kept (`oversized`); a connection that ends inside
    a line (a producer that cut this reader off, or stopped) counts as `partial` and the reader reconnects."""

    def __init__(self, path, ingest, name=None, backoff_max=3.0, parse=None, instance=None, line_max=SOURCE_LINE_MAX):
        """ingest: io.ingest.Ingest. parse: bytes -> (message, line), `parse_line` by default."""
        self.path, self.ingest, self.name, self.backoff_max = path, ingest, name or os.path.basename(path), backoff_max
        self.src = ingest.source(self.name, instance, parse or parse_line)
        self.line_max = line_max
        self.connected = False
        self.last = None                   # loop time of the last line
        self._buf = b""                    # the line that is not complete yet
        self._skip = False                 # inside an oversized line: everything up to the next newline goes
        self._loop = self._sock = self._gone = None
        ingest.drains.append(self.drain)

    @property
    def n(self):
        return self.src.delivered

    def _readable(self):
        self.ingest.seen()
        self.drain()

    def drain(self):
        """Take everything the socket has now (never waits)."""
        sock = self._sock
        if sock is None:
            return
        n = 0
        try:
            while n < DRAIN_MAX:
                data = sock.recv(RECV)
                if not data:
                    self._end(None)
                    return
                n += len(data)
                self.data(data)
        except (BlockingIOError, InterruptedError):
            pass
        except OSError as e:
            self._end(e)

    def data(self, data):
        if self._skip:
            i = data.find(b"\n")
            if i < 0:
                return
            data, self._skip = data[i + 1:], False
        if self._buf:
            data = self._buf + data
        lines = data.split(b"\n")
        tail = lines.pop()
        if len(tail) > self.line_max:
            self._oversized(len(tail))
            tail, self._skip = b"", True
        self._buf = tail
        put, src, line_max = self.ingest.put_line, self.src, self.line_max
        for raw in lines:
            if len(raw) > line_max:
                self._oversized(len(raw))
            elif raw and not raw.isspace():
                put(src, raw)
        if lines:
            self.last = self._loop.time()

    def _oversized(self, n):
        self.src.oversized += 1
        self.ingest.last_event = {"what": "oversized_line", "source": self.name, "bytes": n, "t": self.ingest.clock()}
        log.warning("%s: a line of more than %d bytes (%d so far) is skipped up to its newline", self.name, self.line_max, n)

    def _end(self, exc):
        if self._buf or self._skip:
            self.src.partial += 1
            self.ingest.last_event = {"what": "partial_line", "source": self.name, "bytes": len(self._buf),
                                      "t": self.ingest.clock()}
            log.warning("%s: the connection ended inside a line (%d bytes of it): the producer cut this reader off "
                        "or stopped; reconnecting", self.name, len(self._buf))
        elif exc is not None:
            log.warning("%s: %s", self.path, exc)
        self._buf, self._skip = b"", False
        self._close()
        if self._gone is not None and not self._gone.done():
            self._gone.set_result(None)

    def _close(self):
        sock, self._sock = self._sock, None
        self.connected = False
        if sock is not None:
            self._loop.remove_reader(sock.fileno())
            sock.close()

    async def run(self):
        backoff = 0.2
        loop = self._loop = asyncio.get_running_loop()
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.setblocking(False)
            try:
                await loop.sock_connect(sock, self.path)
            except OSError:
                sock.close()
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self.backoff_max)
                continue
            except BaseException:
                sock.close()
                raise
            backoff = 0.2
            self._sock, self._gone = sock, loop.create_future()
            self.connected = True
            self.src.connects += 1
            log.info("reading %s", self.path)
            loop.add_reader(sock.fileno(), self._readable)
            try:
                await self._gone
            finally:
                self._close()
            await asyncio.sleep(backoff)

    def status(self, now):
        return dict({"connected": self.connected, "last_msg_age_s": round(now - self.last, 3) if self.last else None},
                    **self.src.counters())


class LineServer:
    """An output channel for other processes: every message of the chosen streams as a JSON line. A client
    gets the last message of each stream when it connects; a first line `{"subscribe": ["lead", ...]}` from the
    client narrows what it gets. A slow client is cut at 1 MiB of backlog."""

    def __init__(self, path, streams=None, greet=None):
        self.path, self.streams, self.greet = path, None if streams is None else tuple(streams), greet
        self.clients = {}                  # writer -> set of streams or None
        self.last = {}                     # stream -> its last line (bytes), or the envelope it is made from
        self.out_bytes = 0
        self.server = None

    def on_envelope(self, env):
        if self.streams is not None and env.stream not in self.streams:
            return
        data = env.line.encode() + b"\n"
        self.last[env.stream] = data
        for w, want in list(self.clients.items()):
            if want is not None and env.stream not in want:
                continue
            if w.transport.get_write_buffer_size() > BACKLOG:
                del self.clients[w]
                w.close()
                continue
            w.write(data)
            self.out_bytes += len(data)

    async def _client(self, reader, writer):
        self.clients[writer] = None
        for data in list(self.last.values()):          # bytes, or an envelope whose line is made now
            writer.write(data if isinstance(data, bytes) else data.line.encode() + b"\n")
        try:
            while True:
                raw = await reader.readline()
                if not raw:
                    break
                try:
                    sub = json.loads(raw).get("subscribe")
                except (ValueError, AttributeError):
                    continue
                if isinstance(sub, list):
                    self.clients[writer] = set(sub)
        except OSError:
            pass
        finally:
            self.clients.pop(writer, None)
            writer.close()

    async def start(self):
        try:
            os.unlink(self.path)
        except OSError:
            pass
        self.server = await asyncio.start_unix_server(self._client, path=self.path, limit=LINE_LIMIT)
        os.chmod(self.path, 0o666)

    def close(self):
        if self.server is not None:
            self.server.close()
