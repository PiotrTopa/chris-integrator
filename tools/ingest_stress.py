#!/usr/bin/env python3
"""The daemon's input side under stress, off the car: recorded input at its own pace over real Unix sockets into a
real daemon whose mixer is made slow, with faults put into the stream; what comes out, and what the readers say.

    tools/ingest_stress.py INPUT [--tree DIR] [--from S] [--seconds N] [--scale K] [--slow TYPE=MS ...]
                                 [--fault KIND@S[:SOCKET] ...] [--pad TYPE=BYTES ...] [--backlog BYTES]
                                 [--speed X] [--json OUT]

INPUT: a capture of tools/cost_capture.py (`*.cap.gz`: the raw lines with the socket each came from and when) or
a recorder session directory / a `messages.jsonl.gz` cut of one (its input topics; a line is sent at its stamp
plus the usual latency of its producer, and `--pad road=15000` gives the reduced `road` lines the size they have
on the wire).

The publisher (a thread of its own, so a held-up daemon does not hold it up) writes each socket as chris-roadsense's
daemons do (its camerad/jsonsock.h, modeld/json_server.h): non-blocking, in order, and a client with more than
`--backlog` (1 MiB) queued is dropped, wherever in a line the socket stands. Stamps (`ts_mono_ns`, `ts_real_ns`) are
moved onto this host's clocks, so "age" below is real.

The daemon is the tree's `chris_integrator.daemon.Daemon` with its readers on those sockets, the recorder writing
into a scratch directory and one subscriber of the topics the car backend asks for (`--bare`: neither); no HTTP face. Its mixer is slowed to a car computer's pace: `--scale K` makes every message cost K times what it
cost here (the rest is waited busily, as work would), `--slow road=80` adds 80 ms to each `road` message.

Faults, at S seconds into the run, on a socket (default modeld):
    garbage     a line that is not JSON (bytes that are not UTF-8)
    truncated   half a line, then the newline (a writer that lost the rest)
    cut         the connection is closed in the middle of a line (what a producer's backlog limit does)
    oversized   one line of 20 MiB
    nan         a `road` line with a NaN where a number stands
    stall:SEC   the daemon's event loop is held for SEC seconds (a blocking call)

Report (and `--json`): per output stream the messages, the longest gap between their stamps (an outage), the
oldest a message was when it came out (stale said as fresh), and how often and how far a stamp ran backwards; the
publisher's cut clients; the readers' and the input queue's counters; warnings logged.

`--tree DIR` runs another checkout of chris-integrator with this harness (before / after of a change)."""
import argparse
import asyncio
import collections
import gzip
import json
import logging
import os
import re
import socket
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUTS = ("road", "calib", "camera", "env", "lights", "signs", "ego", "vehicle", "objects", "gnss", "display_lanes",
          "governor", "road_users")
SOCKET_OF = {"road": "modeld", "calib": "modeld", "camera": "camerad", "env": "envd", "lights": "lightd",
             "road_users": "lightd", "signs": "signd", "governor": "api", "display_lanes": "laned"}
LATENCY_S = {"road": 0.10, "lights": 0.18, "road_users": 0.18, "signs": 0.13, "env": 1.2}     # stamp -> on the socket
BACKEND_WS = "road,lights,speed_limit,env,rules,fused,map,lead,lanes,view"
WATCHED = ("road", "ego_state", "tracks", "lead", "radar", "decide", "view", "lights", "signs")
_TS = re.compile(rb'"(ts_mono_ns|ts_real_ns|arrival_mono_ns)":(\d+)')
_TYPE = re.compile(rb'"type":"(\w+)"')


def read_input(path, t_from, seconds):
    """[(seconds from the start, socket name, type, line bytes)] in sending order."""
    out = []
    if os.path.isdir(path):
        path = os.path.join(path, "messages.jsonl.gz")
    cap = path.endswith(".cap.gz")
    t0 = None
    try:
        with gzip.open(path, "rb") as f:
            for ln in f:
                ln = ln.rstrip(b"\n")
                if cap:
                    p = ln.split(b"\t", 2)
                    if len(p) != 3:
                        continue
                    t, name, ln = int(p[0]) / 1e9, p[1].decode(), p[2]
                    m = _TYPE.search(ln, 0, 200)
                    ty = m.group(1).decode() if m else ""
                else:
                    m = _TYPE.search(ln, 0, 200)
                    ty = m.group(1).decode() if m else ""
                    if ty not in INPUTS:
                        continue
                    s = re.search(rb'"ts_mono_ns":(\d+)', ln)
                    if s is None:
                        continue
                    t, name = int(s.group(1)) / 1e9 + LATENCY_S.get(ty, 0.0), SOCKET_OF.get(ty, "feed")
                if t0 is None:
                    t0 = t
                if t - t0 < t_from:
                    continue
                if seconds and t - t0 > t_from + seconds + 2.0:
                    break
                out.append((t - t0 - t_from, name, ty, ln))
    except EOFError:
        pass
    out.sort(key=lambda e: e[0])
    # (and the source clock's value, ns, at second 0 of the run)
    return [e for e in out if not seconds or e[0] <= seconds], int((t0 + t_from) * 1e9)


class Pub:
    """One publishing socket with chris-roadsense's JsonLineServer behaviour."""

    def __init__(self, path, backlog):
        self.path, self.backlog = path, backlog
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.setblocking(False)
        self.srv.bind(path)
        self.srv.listen(16)
        self.clients = []               # [socket, bytearray queued]
        self.cut = []                   # (seconds into the run, bytes queued) of every client dropped at the limit
        self.accepted = 0
        self.sent = 0

    def service(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except BlockingIOError:
                break
            c.setblocking(False)
            self.clients.append([c, bytearray()])
            self.accepted += 1
        for cl in list(self.clients):
            self._flush(cl)

    def _flush(self, cl):
        c, q = cl
        while q:
            try:
                n = c.send(q)
            except BlockingIOError:
                return True
            except OSError:
                self._drop(cl)
                return False
            del q[:n]
        return True

    def _drop(self, cl):
        try:
            cl[0].close()
        except OSError:
            pass
        if cl in self.clients:
            self.clients.remove(cl)

    def publish(self, line, now):
        self.service()
        for cl in list(self.clients):
            cl[1] += line
            cl[1] += b"\n"
            self.sent += 1
            if self._flush(cl) and len(cl[1]) > self.backlog:
                self.cut.append((round(now, 2), len(cl[1])))
                self._drop(cl)

    def raw(self, data, close=False, whole=False):
        """Bytes as they are (a fault); close=True: then the connection is closed under the client; whole=True:
        written to the end whatever the backlog (the limit is not what is tested)."""
        self.service()
        for cl in list(self.clients):
            cl[1] += data
            self._flush(cl)
            if whole:
                cl[0].setblocking(True)
                try:
                    cl[0].sendall(bytes(cl[1]))
                    cl[1].clear()
                except OSError:
                    pass
                cl[0].setblocking(False)
            if close:
                cl[0].setblocking(True)
                try:
                    cl[0].sendall(bytes(cl[1]))
                except OSError:
                    pass
                self._drop(cl)


def rebase(line, d_mono, d_real):
    def f(m):
        return b'"%s":%d' % (m.group(1), int(m.group(2)) + (d_real if m.group(1) == b"ts_real_ns" else d_mono))
    return _TS.sub(f, line, count=3)


def pad(line, size):
    n = size - len(line) - 10
    return line if n <= 0 or not line.endswith(b"}") else line[:-1] + b',"_pad":"' + b"x" * n + b'"}'


def publisher(events, base_ns, pubs, faults, speed, pads, stop, state):
    t_start = time.monotonic()
    state["t_start"] = t_start
    first = next((e[3] for e in events if b'"ts_real_ns"' in e[3] and b'"ts_mono_ns"' in e[3]), None)
    m = re.search(rb'"ts_mono_ns":(\d+)', first)
    r = re.search(rb'"ts_real_ns":(\d+)', first)
    d_mono = time.monotonic_ns() - base_ns          # a stamp keeps its distance to the moment its line is sent
    d_real = time.time_ns() - (int(r.group(1)) - int(m.group(1)) + base_ns)
    faults = sorted(faults)
    last_road = None
    for t, name, ty, line in events:
        due = t_start + t / speed
        while True:
            now = time.monotonic()
            if now >= due or stop.is_set():
                break
            for p in pubs.values():
                p.service()
            time.sleep(min(0.003, due - now))
        if stop.is_set():
            return
        while faults and faults[0][0] <= t:
            _, kind, sock = faults.pop(0)
            p = pubs.get(sock)
            if p is None:
                continue
            base = last_road or line
            if kind == "garbage":
                p.raw(b'{"type":"road","seq":\xff\xfe\x00garbage\n')
            elif kind == "truncated":
                p.raw(base[:len(base) // 2] + b"\n")
            elif kind == "cut":
                p.raw(base[:len(base) // 3], close=True)
            elif kind == "oversized":
                p.raw(b'{"type":"road","blob":"' + b"y" * (20 << 20) + b'"}\n', whole=True)
            elif kind == "nan":
                p.raw(re.sub(rb'"v_ego":[-0-9.eE+]+', b'"v_ego":NaN', base, count=1) + b"\n")
            state["faults"].append((round(t, 2), kind, sock))
        line = rebase(line, d_mono, d_real)
        if ty in pads:
            line = pad(line, pads[ty])
        if ty == "road":
            last_road = line
        p = pubs.get(name)
        if p is not None:
            p.publish(line, t)
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end and not stop.is_set():
        for p in pubs.values():
            p.service()
        time.sleep(0.005)
    state["done"] = True


class Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage()[:200])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--tree")
    ap.add_argument("--from", dest="t_from", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--slow", action="append", default=[])
    ap.add_argument("--fault", action="append", default=[])
    ap.add_argument("--pad", action="append", default=[])
    ap.add_argument("--backlog", type=int, default=1 << 20)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--cfg", action="append", default=[], help="NAME=JSON: a plug-in's configuration file")
    ap.add_argument("--bare", action="store_true", help="no recorder, no WebSocket subscriber")
    ap.add_argument("--json")
    a = ap.parse_args()
    tree = os.path.abspath(a.tree) if a.tree else HERE
    sys.path.insert(0, tree)
    from chris_integrator.daemon import Daemon

    events, base_ns = read_input(a.input, a.t_from, a.seconds)
    if not events:
        sys.exit("no input lines")
    slow = {k: float(v) / 1e3 for k, v in (s.split("=") for s in a.slow)}
    pads = {k: int(v) for k, v in (s.split("=") for s in a.pad)}
    faults, stalls = [], []
    for f in a.fault:
        kind, _, rest = f.partition("@")
        at, _, sock = rest.partition(":")
        if kind.startswith("stall"):
            stalls.append((float(at), float(sock or 1.0)))
        else:
            faults.append((float(at), kind, sock or "modeld"))
    tmp = tempfile.mkdtemp(prefix="ingest-stress-")
    rs, run, cfgdir = (os.path.join(tmp, d) for d in ("rs", "chris", "etc"))
    for d in (rs, cfgdir):
        os.makedirs(d)
    for item in a.cfg:
        name, _, text = item.partition("=")
        with open(os.path.join(cfgdir, name + ".json"), "w") as f:
            json.dump(json.loads(text), f)
    names = sorted({e[1] for e in events})
    pubs = {n: Pub(os.path.join(rs, n + ".sock"), a.backlog) for n in names}
    warn = Warnings()
    logging.getLogger("chris_integrator").addHandler(warn)
    logging.getLogger("chris_integrator").setLevel(logging.INFO)
    rec = None if a.bare else {"dir": os.path.join(tmp, "rec"), "max_mb": 4000, "frame_every_s": 0}
    d = Daemon(run, [(rs, names)], None, tmp, cfgdir, None, None, mapper=None, record=rec)
    if not a.bare:                              # one WebSocket subscriber that asks for what the car backend asks for
        from chris_integrator.io.api import Api
        Api(d.stack, {}, tmp, d.feed_messages, d.recorder).subscribe(lambda mtype, line: None, set(BACKEND_WS.split(",")))

    # the slow mixer: every message costs `scale` times what it cost here, plus the per-type extra
    deliver = d.stack.deliver
    pc = time.perf_counter

    work = {"here": 0.0, "slowed": 0.0, "by_s": collections.Counter()}

    def slow_deliver(msg, line=None, instance=None):
        t0 = pc()
        r = deliver(msg, line, instance)
        dt = pc() - t0
        end = t0 + dt * a.scale + slow.get(msg.get("type"), 0.0)
        while pc() < end:
            pass
        work["here"] += dt
        work["slowed"] += end - t0
        work["by_s"][int(time.monotonic() - state.get("t_start", time.monotonic()))] += end - t0
        return r
    state = {"faults": [], "done": False}
    d.stack.deliver = slow_deliver

    seen = {s: {"n": 0, "last_ts": None, "gap": 0.0, "age": 0.0, "back": 0, "back_s": 0.0, "ages": []} for s in WATCHED}
    mono_ns = time.monotonic_ns

    def tap(env):
        s = seen.get(env.stream)
        if s is None or env.ts is None:
            return
        age = (mono_ns() - env.ts) / 1e9
        s["n"] += 1
        s["ages"].append(age)
        if age > s["age"]:
            s["age"] = age
        if s["last_ts"] is not None:
            dt = (env.ts - s["last_ts"]) / 1e9
            if dt < 0:
                s["back"] += 1
                s["back_s"] = max(s["back_s"], -dt)
            elif dt > s["gap"]:
                s["gap"] = dt
        if s["last_ts"] is None or env.ts > s["last_ts"]:
            s["last_ts"] = env.ts
    d.mixer.add_output("stress", tap, streams=set(WATCHED))

    stop = threading.Event()
    th = threading.Thread(target=publisher, args=(events, base_ns, pubs, faults, a.speed, pads, stop, state), daemon=True)

    async def go():
        task = asyncio.create_task(d.run())
        await asyncio.sleep(0.3)
        th.start()
        t0 = time.monotonic()
        pending = sorted(stalls)
        while not state["done"]:
            await asyncio.sleep(0.05)
            if pending and time.monotonic() - t0 >= pending[0][0]:
                _, sec = pending.pop(0)
                time.sleep(sec)                        # a blocking call on the event loop
                state["faults"].append((round(time.monotonic() - t0, 2), "stall %.1f s" % sec, "loop"))
        await asyncio.sleep(1.5)
        health = d.ingest.health() if hasattr(d, "ingest") else None
        readers = {n: r.status(asyncio.get_running_loop().time()) for n, r in d.readers.items()}
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        return health, readers

    try:
        health, readers = asyncio.run(go())
    finally:
        stop.set()
    res = {"tree": tree, "input": a.input, "seconds": a.seconds, "scale": a.scale, "slow_ms": {k: v * 1e3 for k, v in slow.items()},
           "sent": {n: p.sent for n, p in pubs.items()},
           # seconds the mixer worked per second of the run: as measured here, and slowed (what the daemon lived)
           "mixer_work": {"here_s": round(work["here"], 2), "slowed_s": round(work["slowed"], 2),
                          "slowed_by_second": [round(work["by_s"].get(k, 0.0), 2) for k in range(int(a.seconds) + 1)]},
           "publisher_cut": {n: p.cut for n, p in pubs.items() if p.cut},
           "connections": {n: p.accepted for n, p in pubs.items()},
           "faults": state["faults"], "streams": {}, "readers": readers, "ingest": health,
           "warnings": collections.Counter(re.sub(r"\d+(\.\d+)?", "N", w)[:110] for w in warn.lines).most_common(12)}
    for k, s in seen.items():
        if s["n"]:
            ages = sorted(s["ages"])
            res["streams"][k] = {"n": s["n"], "max_gap_s": round(s["gap"], 2), "age_p50_s": round(ages[len(ages) // 2], 3),
                                 "max_age_s": round(s["age"], 2), "stamps_back": s["back"], "worst_back_s": round(s["back_s"], 2)}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print("sent %s; publisher cut its client: %s; connections %s" % (res["sent"], res["publisher_cut"] or "never", res["connections"]))
    print("mixer work: %.1f s here, %.1f s slowed, over %.0f s; per second: %s" % (
        work["here"], work["slowed"], a.seconds, " ".join("%.1f" % x for x in res["mixer_work"]["slowed_by_second"])))
    print("%-10s %6s %10s %10s %10s %12s" % ("stream", "n", "max gap s", "age p50 s", "max age s", "stamps back"))
    for k, s in res["streams"].items():
        print("%-10s %6d %10.2f %10.3f %10.2f %5d (%.2f s)" % (k, s["n"], s["max_gap_s"], s["age_p50_s"], s["max_age_s"],
                                                              s["stamps_back"], s["worst_back_s"]))
    for n, r in readers.items():
        print("reader %-8s %s" % (n, json.dumps(r)))
    if health is not None:
        print("ingest", json.dumps({k: v for k, v in health.items() if k != "sources"}))
    for w, n in res["warnings"]:
        print("warning x%d: %s" % (n, w))
    sys.stdout.flush()
    os._exit(0)                                 # (the publisher's thread and the daemon's tasks are not waited for)


if __name__ == "__main__":
    main()
