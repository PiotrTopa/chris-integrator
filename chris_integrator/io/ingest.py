"""The daemon's way in: every message of every source waits here for the mixer, in a queue with a bound.

Why. The mixer is one thread of Python: a dense scene costs it several times what an empty road does, and on a
car's computer it can then need more than a second for a second of input. Until 3 December 2026 nothing between
the sockets and the mixer had a bound: each socket's lines were handled first come, first served, each source for
itself. On 2 December that lost the road model three times in two minutes: the daemon fell behind (0.3 s, 1 s,
... 6 s), the road model's lines piled up in the kernel and then in modeld, modeld cut the reader at 1 MiB of
backlog (in the middle of a line), 5 s of frames went with its queue; everything the daemon did say in those
seconds was 1-6 s old and said as if fresh, and the sources were behind by different amounts (the road model 6 s,
the car's own speed 0.5 s), so the outputs' stamps ran backwards by up to 4.7 s.

What this does:

    sockets (io.sockets.Reader), the vehicle feed (daemon.feed_message)
        -> one queue per source and message type, lines unparsed
        -> the pump: the waiting message that is due first, parsed, into the mixer; then the next

* **Read at once.** Every socket is emptied when the loop sees it readable and again before each message the
  mixer takes: what a producer writes never waits in its buffers for longer than the one message the mixer is
  busy with, so no producer has a reason to cut this reader.
* **A bound in time, the oldest goes.** The messages that are samples of a state (`road`, `lights`, `signs`,
  `camera`, `env`, `governor`, the car's `ego` / `vehicle` / `gnss` / `objects`: LATEST_WINS) wait in a queue that
  holds at most `max_lag_s` (0.3 s) between its oldest and its newest: when a newer one arrives beyond that, the
  oldest are dropped unparsed and counted. So while a source goes on writing the mixer is never more than
  `max_lag_s` plus the message in hand behind it, and what it has no time for costs it nothing. (What a source
  wrote last before it stopped is worked off with nothing newer to take its place.) Events (`calib`, `reset`,
  any type not named) are never dropped.
* **After a hold-up, nothing stale.** When the loop itself stood for longer than `max_lag_s` (a message that took
  that long, a blocking call), the producers hold seconds of lines in their buffers and hand them over piece by
  piece. For CATCHUP_S after such a hold-up a latest-wins message that took more than `max_lag_s` longer to get
  here than its source's messages usually do is not handed on: it waits, and the next one of its queue drops
  it; what is still waiting when the catch-up ends is the newest its source has and goes on. Without a
  hold-up a late message is the producer's own lateness and goes straight on.
* **In the order they should have come.** Among the waiting messages of all sources the pump takes the one
  that should have been here first: its stamp (`ts_mono_ns`) plus its source's usual transit time (the least
  seen lately; a camera frame's lights are 0.2 s behind the frame, the car's speed 0.01 s). Without a backlog
  that is the order of arrival, as before. After a hold-up the sources are worked off in the order a mixer that
  had kept up would have seen them, not source by source; and a mixer that is behind is equally far behind
  every source, so the bound of a queue means the same wait for a fast source as for a slow one.
* **Yielding.** The pump returns to the event loop between messages (at the latest every `YIELD_S` of work):
  the sockets are read, the HTTP face answers, the stop signal is seen.
* **Said.** Counters per source (`lines`, `dropped` by type, `bad`, `partial`, `oversized`, `reconnects`), the
  time a message waited (`wait_ms`), the mixer's `load` (share of the time spent in it: 1.0 is a mixer that
  cannot keep up) and the loop's hold-ups (`loop_ms`, `holdups`): `health()` (in `/v2/health` as `ingest`), the
  `ingest` topic once a second, and a log line when shedding starts and when it ends.

Without a running pump (a test, a tool that calls the daemon's methods directly) a message goes straight to the
mixer, as before."""
import asyncio
import collections
import logging
import time

log = logging.getLogger("chris_integrator.io")

MAX_LAG_S = 0.3                 # a latest-wins queue holds at most this between its oldest and newest stamp
MAX_WAITING = 256               # ... and at most this many messages (stamps that do not move)
KEEP_MAX = 4096                 # an event queue's bound (never reached by a healthy source)
YIELD_S = 0.005                 # the pump returns to the event loop after this much work at the latest
CATCHUP_S = 0.5                 # after a hold-up of the loop: how long lines that come late are held back (see above)
TRANSIT_WINDOW_S = 30.0         # a source's usual transit time: the least of the last one to two such windows
WINDOW_S = 10.0                 # what "lately" means in health()
SLOW_MESSAGE_S = 0.5            # one message that held the mixer for longer is logged
# message types that are samples of a state: a newer one replaces what an older one said
LATEST_WINS = frozenset(("road", "lights", "road_users", "signs", "camera", "env", "display_lanes", "governor",
                         "ego", "vehicle", "gnss", "objects"))
_DIGITS = frozenset(b"0123456789")
_GAP = frozenset(b": \t")


def _value(raw, key):
    """Where the value of `key` (bytes, with its quotes) starts in the head of a JSON line; -1 when it is not there."""
    i = raw.find(key, 0, 512)
    if i < 0:
        return -1
    i += len(key)
    n = min(len(raw), i + 8)
    while i < n and raw[i] in _GAP:
        i += 1
    return i


def line_type(raw):
    """The `type` of a JSON line without parsing it ("" when it does not say one near its head)."""
    i = 9 if raw.startswith(b'{"type":"') else _value(raw, b'"type"') + 1
    if i <= 0 or raw[i - 1:i] != b'"':
        return ""
    j = raw.find(b'"', i, i + 64)
    return raw[i:j].decode("ascii", "replace") if j > 0 else ""


def line_stamp(raw):
    """The `ts_mono_ns` of a JSON line without parsing it (None when there is none near its head)."""
    i = _value(raw, b'"ts_mono_ns"')
    if i < 0:
        return None
    j = i
    n = min(len(raw), i + 24)
    while j < n and raw[j] in _DIGITS:
        j += 1
    return int(raw[i:j]) if j > i else None


class Source:
    """One way messages come in (a socket's reader, the vehicle feed): its counters."""

    def __init__(self, name, instance=None, parse=None):
        self.name, self.instance, self.parse = name, instance, parse
        self.lines = 0                  # lines (messages) taken in
        self.delivered = 0              # ... handed to the mixer
        self.dropped = {}               # type -> messages dropped unhandled (the queue's bound)
        self.bad = 0                    # lines that are not JSON
        self.partial = 0                # connections that ended inside a line
        self.oversized = 0              # lines longer than the reader's limit, skipped
        self.connects = 0
        self.last_bad = None            # (bytes, head of the line): the last bad line

    def counters(self):
        return {"lines": self.lines, "delivered": self.delivered, "dropped": sum(self.dropped.values()),
                "dropped_by_type": dict(self.dropped), "bad": self.bad, "partial": self.partial,
                "oversized": self.oversized, "reconnects": max(0, self.connects - 1)}


class _Queue:
    __slots__ = ("items", "source", "type", "latest_wins", "t_min", "t_prev", "t_win")

    def __init__(self, source, mtype, latest_wins):
        self.items, self.source, self.type, self.latest_wins = collections.deque(), source, mtype, latest_wins
        self.t_min = self.t_prev = None     # least transit time (ns, stamp -> here) of this window, of the one before
        self.t_win = 0.0                    # clock at which this window began

    def transit(self, ns, now):
        """Note a message's transit time; returns the usual one (the least lately), None before the first."""
        if now - self.t_win > TRANSIT_WINDOW_S:
            self.t_prev, self.t_min, self.t_win = self.t_min, None, now
        usual = self.t_min if self.t_prev is None else self.t_prev if self.t_min is None else min(self.t_min, self.t_prev)
        if self.t_min is None or ns < self.t_min:
            self.t_min = ns
        return usual


class Ingest:
    def __init__(self, deliver, max_lag_s=MAX_LAG_S, mono_ns=time.monotonic_ns, clock=time.monotonic):
        """deliver(msg, line, instance): the mixer's entry (daemon.Daemon.on_message). mono_ns: the clock the
        messages are stamped with (a message without a stamp is due when it arrives)."""
        self.deliver, self.mono_ns, self.clock = deliver, mono_ns, clock
        self.max_lag_ns = int(max_lag_s * 1e9)
        self.sources = collections.OrderedDict()
        self.drains = []                # the readers' `drain`: called before a message is taken (see `run`)
        self._queues = {}               # (source name, type) -> _Queue
        self._active = {}               # ... those with something waiting
        self.waiting = 0
        self._t_seen = None             # clock at which the loop last came by (pump, watch, a readable socket)
        self.catchup_until = 0.0        # clock until which late lines are held back (after a hold-up of the loop)
        self.holdups = 0
        self._wake = None               # asyncio.Event of the running pump
        self._n = 0                     # arrival counter (ties between equal due times: first come)
        # lately: (clock, n) of the drops, seconds of work, the longest wait and message
        self._drops = collections.deque()
        self._work = collections.deque()            # (clock at the end, seconds) per message
        self._waits = collections.deque()           # (clock, seconds waited)
        self.loop_ms = collections.deque()          # (clock, ms the loop was held up) from the daemon's watch
        self.shedding_since = None                  # clock at which the current shedding episode began
        self._episode = None                        # its counts: {"n": {type: n}, "last": clock of the last drop}
        self.episodes = 0
        self.last_event = None                      # what happened last: {"what", "source", ..., "t": clock}

    # ---- wiring ------------------------------------------------------------------------------------------
    def source(self, name, instance=None, parse=None):
        key = name if instance is None else "%s@%s" % (name, instance)
        s = self.sources.get(key)
        if s is None:
            s = self.sources[key] = Source(key, instance, parse)
        elif parse is not None:
            s.parse = parse
        return s

    def _queue(self, src, mtype):
        q = self._queues.get((src.name, mtype))
        if q is None:
            q = self._queues[(src.name, mtype)] = _Queue(src, mtype, mtype in LATEST_WINS)
        return q

    # ---- in ----------------------------------------------------------------------------------------------
    def put_line(self, src, raw):
        """A line of a source's socket (bytes, no newline), unparsed."""
        src.lines += 1
        if self._wake is None:
            self._hand(src, None, raw, self.clock())
            return
        ts = line_stamp(raw)
        self._put(self._queue(src, line_type(raw)), ts, raw, None)

    def put_msg(self, src, msg):
        """A message that is already an object (the vehicle feed's)."""
        src.lines += 1
        if self._wake is None:
            self._hand(src, msg, None, self.clock())
            return
        ts = msg.get("ts_mono_ns")
        self._put(self._queue(src, msg.get("type") or ""), ts if isinstance(ts, int) else None, None, msg)

    def seen(self, now=None):
        """The loop came by. When it had not for longer than `max_lag_s` it was held up: what the producers
        buffered meanwhile arrives now, and for CATCHUP_S lines that come late are held back (module docstring)."""
        now = self.clock() if now is None else now
        last, self._t_seen = self._t_seen, now
        if last is not None and now - last > self.max_lag_ns / 1e9:
            self.catchup_until = now + CATCHUP_S
            self.holdups += 1
            self.loop_ms.append((now, round(1e3 * (now - last), 1)))
            self.last_event = {"what": "loop_held", "ms": round(1e3 * (now - last), 1), "t": now}
        return now

    def drain_all(self):
        """Everything the sockets have, into the queues."""
        self.seen()
        for drain in self.drains:
            drain()

    def _put(self, q, ts, raw, msg):
        self._n += 1
        items = q.items
        now = self.clock()
        hold = 0.0
        key = mono = self.mono_ns()
        if ts is not None:
            transit = mono - ts
            usual = q.transit(transit, now)
            if usual is not None and transit > usual:
                key = ts + usual                    # when it should have been here (never later than it was)
                if q.latest_wins and now < self.catchup_until and transit > usual + self.max_lag_ns:
                    hold = self.catchup_until       # came late after a hold-up: waits for a newer one until then
                    if items:                       # ... and is itself the newer one of those that wait
                        n = len(items)
                        items.clear()
                        self._dropped(q, n)
        if not items:
            self._active[(q.source.name, q.type)] = q
        # (order key, arrival counter, clock of arrival, line, message, clock until which it is held back)
        items.append((key, self._n, now, raw, msg, hold))
        self.waiting += 1
        if q.latest_wins:
            newest, lag, n = key, self.max_lag_ns, 0
            while len(items) > 1 and (newest - items[0][0] > lag or len(items) > MAX_WAITING):
                items.popleft()
                n += 1
            if n:
                self._dropped(q, n)
        elif len(items) > KEEP_MAX:
            items.popleft()
            self._dropped(q, 1)
        self._wake.set()

    def _dropped(self, q, n):
        src, now = q.source, self.clock()
        self.waiting -= n
        src.dropped[q.type] = src.dropped.get(q.type, 0) + n
        self._drops.append((now, n))
        self.last_event = {"what": "dropped", "source": src.name, "type": q.type, "n": n, "t": now}
        ep = self._episode
        if ep is None:
            ep = self._episode = {"n": {}, "last": now}
            self.shedding_since = now
            self.episodes += 1
            log.warning("ingest: %s: dropping the oldest waiting %s of %s (more than %.2f s behind its newest); "
                        "the count follows when the mixer has caught up",
                        "the loop was held up" if now < self.catchup_until else
                        "the mixer is behind its input (load %.2f)" % self.load(now, 2.0),
                        q.type or "messages", src.name, self.max_lag_ns / 1e9)
        ep["n"][q.type] = ep["n"].get(q.type, 0) + n
        ep["last"] = now

    # ---- out ---------------------------------------------------------------------------------------------
    def _take(self, now=None):
        """The waiting message that is due first (and its source); (None, clock) when all that waits is held
        back until that clock. now=None: what is held back counts too."""
        best, held = None, None                     # (best: the least (due time, arrival counter))
        for q in self._active.values():
            it = q.items[0]
            if now is not None and it[5] > now:
                held = it[5] if held is None or it[5] < held else held
                continue
            if best is None or it[0] < best[0] or (it[0] == best[0] and it[1] < best[1]):
                best, bq = it, q
        if best is None:
            return None, held
        bq.items.popleft()
        if not bq.items:
            del self._active[(bq.source.name, bq.type)]
        self.waiting -= 1
        return bq.source, best

    def _hand(self, src, msg, raw, t_arr):
        """One message into the mixer: parsed here when it is still a line."""
        t0 = self.clock()
        line = None
        if msg is None:
            try:
                msg, line = src.parse(raw)
            except ValueError:
                self.bad_line(src, raw)
                return
            if msg is None:
                return
        src.delivered += 1
        self.deliver(msg, line, src.instance)
        t1 = self.clock()
        self._work.append((t1, t1 - t0))
        self._waits.append((t0, t0 - t_arr))
        if t1 - t0 > SLOW_MESSAGE_S:
            self.last_event = {"what": "slow_message", "source": src.name, "type": msg.get("type"),
                               "ms": round(1e3 * (t1 - t0), 1), "t": t1}
            log.warning("ingest: one %s message of %s held the mixer for %.2f s", msg.get("type"), src.name, t1 - t0)
        self._trim(t1)

    def bad_line(self, src, raw):
        src.bad += 1
        head = raw[:96].decode("utf-8", "replace")
        src.last_bad = (len(raw), head)
        self.last_event = {"what": "bad_line", "source": src.name, "bytes": len(raw), "t": self.clock()}
        if src.bad <= 5 or src.bad % 100 == 0:     # the stream goes on with the next line
            log.warning("%s: bad JSON line (%d bytes, the %d. of this source; skipped): %s ... %s", src.name, len(raw),
                        src.bad, head, raw[-48:].decode("utf-8", "replace"))

    def step(self, now=None):
        """Hand the waiting message that is due first to the mixer. False when nothing waits; a clock when
        everything that waits is held back until then (now=None: nothing is held back)."""
        if not self.waiting:
            return False
        src, it = self._take(now)
        if src is None:
            return it
        self._hand(src, it[4], it[3], it[2])
        return True

    async def run(self):
        """The pump (a task of the daemon)."""
        self._wake = wake = asyncio.Event()
        clock = self.clock
        try:
            while True:
                if not self.waiting:
                    self._episode_end(clock())
                    wake.clear()
                    await wake.wait()
                    continue
                # everything the sockets have is taken in first: what is dropped as stale is decided with all that
                # has been written in hand, not with what the loop happened to have read
                self.drain_all()
                t0 = now = clock()
                while True:
                    r = self.step(now)
                    now = clock()
                    if r is not True or now - t0 >= YIELD_S:
                        break
                if r is True or r is False:
                    await asyncio.sleep(0)      # the other tasks run (the HTTP face, the feed, the stop)
                else:                           # all that waits is held back (a catch-up): until then, or a newer one
                    wake.clear()
                    try:
                        await asyncio.wait_for(wake.wait(), max(0.001, min(r - now, 0.05)))
                    except asyncio.TimeoutError:
                        pass
        finally:
            self._wake = None

    def flush(self):
        """Hand over everything that waits (the stop; a test)."""
        while self.step():
            pass

    # ---- said --------------------------------------------------------------------------------------------
    def _trim(self, now):
        t = now - WINDOW_S
        for q in (self._drops, self._work, self._waits, self.loop_ms):
            while q and q[0][0] < t:
                q.popleft()

    def _episode_end(self, now):
        ep = self._episode
        if ep is None or now - ep["last"] < 1.0:      # caught up for a second: the episode is over
            return
        self._episode = None
        log.warning("ingest: caught up: %s dropped unhandled in %.1f s (load now %.2f)",
                    ", ".join("%d %s" % (n, t or "untyped") for t, n in sorted(ep["n"].items())),
                    ep["last"] - self.shedding_since, self.load(now))
        self.shedding_since = None

    def load(self, now=None, window=WINDOW_S):
        """Share of the last `window` seconds the mixer worked on messages (1.0: it cannot keep up)."""
        now = self.clock() if now is None else now
        t = now - window
        return round(min(1.0, sum(dt for at, dt in self._work if at >= t) / window), 3)

    def wait_ms(self, now=None, window=WINDOW_S):
        """The longest a message waited here before the mixer took it, lately (ms)."""
        now = self.clock() if now is None else now
        t = now - window
        return round(1e3 * max((w for at, w in self._waits if at >= t), default=0.0), 1)

    def note_loop(self, held_s, now=None):
        """The daemon's watch saw the event loop held up for `held_s` (a short one: `seen` notes those beyond
        `max_lag_s` itself)."""
        now = self.clock() if now is None else now
        self.loop_ms.append((now, round(1e3 * held_s, 1)))

    def status(self, now=None, window=1.0):
        """The numbers of the `ingest` topic: state and load, what waits, what was lost."""
        now = self.clock() if now is None else now
        self._trim(now)
        self._episode_end(now)
        t = now - window
        dropped = {}
        for s in self.sources.values():
            for k, n in s.dropped.items():
                dropped[k] = dropped.get(k, 0) + n
        lately = sum(n for at, n in self._drops if at >= t)
        tot = lambda f: sum(getattr(s, f) for s in self.sources.values())      # noqa: E731
        return {"state": "shedding" if self._episode is not None or lately else "ok",
                "load": self.load(now, window), "waiting": self.waiting, "wait_ms": self.wait_ms(now, window),
                "loop_ms": max((ms for at, ms in self.loop_ms if at >= t), default=0.0),
                "dropped": dropped, "dropped_lately": lately, "bad": tot("bad"), "partial": tot("partial"),
                "oversized": tot("oversized"), "reconnects": sum(max(0, s.connects - 1) for s in self.sources.values()),
                "episodes": self.episodes, "holdups": self.holdups}

    def health(self, now=None):
        """`status` over the last WINDOW_S, with every source's counters and the last event."""
        now = self.clock() if now is None else now
        h = self.status(now, WINDOW_S)
        h["window_s"], h["max_lag_s"] = WINDOW_S, self.max_lag_ns / 1e9
        ev = self.last_event
        h["last_event"] = None if ev is None else dict({k: v for k, v in ev.items() if k != "t"},
                                                       age_s=round(now - ev["t"], 1))
        h["sources"] = {s.name: s.counters() for s in self.sources.values()}
        return h
