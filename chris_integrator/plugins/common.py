"""Helpers shared by the stack's plug-ins."""
import collections

from ..native import round                  # builtins.round (its results; the native core)

DEFAULT_INTRINSICS = (1500.0, 960.0, 540.0, 1920, 1080)


def intrinsics(calib):
    """(focal_px, cx, cy, width, height) of a camera from its `calib` message (roadsense publishes the camera's
    intrinsics there); nominal values before the first one."""
    c = calib or {}
    w = c.get("width") or DEFAULT_INTRINSICS[3]
    h = c.get("height") or DEFAULT_INTRINSICS[4]
    f = c.get("focal_px") or DEFAULT_INTRINSICS[0]
    return float(f), float(c.get("cx") or w / 2.0), float(c.get("cy") or h / 2.0), int(w), int(h)


class Rates:
    """The marker a measurement topic carries (`rate`): measured rate and latency, and whether the consumer is
    getting less than the configured floor, with the reasons: `shed` (a roadsense instance's load governor has
    capped the stage), `limited` (the platform limiter is cutting clocks), `slow`, `late`. The governor's state
    is an input (stream `governor`); the floors are this API's promise and are configured here.

    A provider that thins itself out on purpose says so: a `lights` message with `idle: {"hz": H, ...}` comes from a
    light detector that tracks nothing and runs a sparser pattern of H passes a second until something shows up.
    While that holds (and for one rate window after the last such message, while the window still holds the idle
    arrivals), the topic's floor is IDLE_TOLERANCE x H instead of the configured one, and the rate is measured
    over the idle arrivals without the bias of a short window (first to last arrival; an arrival overdue by more
    than two announced periods counts up to now). So a stream that keeps the pattern it announces is not `slow`,
    and one that falls behind that pattern is."""
    IDLE_SOURCE = {"lights": "lights_raw"}    # topic -> the provider's stream whose messages may announce idling
    IDLE_TOLERANCE = 0.8                      # share of the announced idle rate a stream must keep
    RATE_WINDOW_S = 2.0
    FLOORS = {"road": {"hz": 10.0, "latency_ms": 250.0}, "lead": {"hz": 10.0, "latency_ms": 250.0},
              "lanes": {"hz": 10.0, "latency_ms": 250.0}, "lights": {"hz": 3.0, "latency_ms": 400.0},
              "signs": {"hz": 3.0, "latency_ms": 400.0}}
    TOPIC_CAPS = {"road": ("road_hz",), "lead": ("road_hz",), "lanes": ("road_hz",), "lights": ("lights_hz",),
                  "signs": ("signs_hz",), "env": ("env_hz",), "view": ("view_hz",)}

    def __init__(self, mixer, floors=None):
        self.mixer = mixer
        self.floors = dict(self.FLOORS, **(floors or {}))
        self._idle = {}                       # topic -> (bus time of the last idle announcement, its hz)

    def governor(self):
        return self.mixer.bus.get("governor") or {}

    def caps(self):
        return self.governor().get("caps") or {}

    def status(self, topic, msg=None, latency_ms=None, hz=None):
        if latency_ms is None and msg is not None:
            ts = msg.get("ts_real_ns")
            latency_ms = (self.mixer.bus.clock.real_ns() - ts) / 1e6 if isinstance(ts, int) and ts > 0 else None
        idle_src = topic in self.IDLE_SOURCE
        idle_hz, floor_hz = self.idle(topic, msg) if idle_src else None, None      # (idle(): None for the others)
        if idle_hz is not None:
            floor_hz = self.IDLE_TOLERANCE * idle_hz
            if hz is None:
                hz = self.idle_rate(topic, idle_hz)
        if hz is None:
            hz = self.mixer.fps(topic) or None
        g = self.mixer.bus.get("governor") or {}
        caps = g.get("caps") or {}
        why = []
        if caps:
            for k in self.TOPIC_CAPS.get(topic, ()):
                if caps.get(k, -1) >= 0:
                    why.append("shed")
                    break
        if g.get("limited"):
            why.append("limited")
        fl = self.floors.get(topic) or {}
        fl_hz = fl.get("hz")
        if fl_hz and floor_hz is not None:
            floor_hz = min(fl["hz"], floor_hz)
        elif fl_hz:
            floor_hz = fl["hz"]
        if hz is not None and floor_hz and hz < floor_hz:
            why.append("slow")
        if latency_ms is not None and fl.get("latency_ms") and latency_ms > fl["latency_ms"]:
            why.append("late")
        out = {"hz": None if hz is None else round(hz, 1),
               "latency_ms": None if latency_ms is None else round(latency_ms, 1),
               # (only "limited" is not a degradation; it is the second entry when there are two or more)
               "degraded": bool(why) and (why[0] != "limited" or len(why) > 1), "why": why,
               "level": g.get("level", 0)}
        if idle_src:
            out["idle_hz"] = None if idle_hz is None else round(idle_hz, 2)
        return out

    def idle(self, topic, msg=None):
        """The idle rate a topic's provider announces (in this message, the provider's newest one, or one within
        the last rate window), else None."""
        src = self.IDLE_SOURCE.get(topic)
        if src is None:
            return None
        m = msg if msg is not None else self.mixer.bus.get(src)
        now = self.mixer.bus.clock.now()
        idle = (m or {}).get("idle")
        hz = idle.get("hz") if isinstance(idle, dict) else None
        if isinstance(hz, (int, float)) and not isinstance(hz, bool) and hz > 0:
            self._idle[topic] = (now, float(hz))
            return float(hz)
        seen = self._idle.get(topic)
        if seen is not None and now - seen[0] <= self.RATE_WINDOW_S:
            return seen[1]                    # the window still holds idle arrivals
        return None

    def idle_rate(self, topic, idle_hz):
        """Messages a second of the provider's stream over max(2 s, 4 announced periods): (n - 1) / (last - first),
        or up to now when the newest arrival is more than two announced periods old (a stall is not hidden)."""
        q = self.mixer.arrivals.get(self.IDLE_SOURCE.get(topic, topic)) or ()
        now = self.mixer.bus.clock.now()
        window = max(self.RATE_WINDOW_S, 4.0 / idle_hz)
        ts = [t for t in q if now - t <= window]
        if len(ts) < 2:
            return 0.0
        end = now if now - ts[-1] > 2.0 / idle_hz else ts[-1]
        span = end - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0


class Latest(collections.abc.Mapping):
    """A read-only dict view of declared streams for logic written against a `latest` dict."""

    def __init__(self, ctx, names, unwrap=None):
        self.ctx, self.names, self.unwrap = ctx, tuple(names), unwrap or {}

    def __getitem__(self, k):
        if k not in self.names:
            raise KeyError(k)
        m = self.ctx.get(k)
        if m is None:
            raise KeyError(k)
        return m.get(self.unwrap[k]) if k in self.unwrap else m

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


class Pace:
    """Which radar messages the expensive layers look at (`predict`, `decide`): a service of the mixer both ask
    (`ctx.service("pace")`), so the two skip the same messages. Configuration `pace.json`:

        mode        "full"      every radar message (20 a second with the road model)
                    "fixed"     `idle_hz` a second, whatever happens
                    "adaptive"  every message while something could matter, `idle_hz` a second otherwise
        idle_hz     10.0        the low rate
        hold_s      0.5         full rate is kept this long after the last sign that something could matter

    The low rate: a message is left out only when the one after it (expected one radar period later) still comes
    within `1 / idle_hz` of the last look. With the radar at 20 a second that is every second message; a radar
    that runs at 12 a second is not thinned at all. Adaptive: on top of that a message is looked at at once

    * while the decision layer says something could matter (`report`: an object at level `hot_level` or above
      (entry or exit level), with a collision probability from `hot_p`, a headway under `thw_s`; an alert at a
      stage or on its way to one), and `hold_s` on;
    * when the radar message itself shows a cue: an object the last looked-at message did not have (once), an
      object in the path or a threat by the radar's own corridor test (flags `in_path`, `threat`), a time to reach
      of at most `ttc_s`, a `p_threat` from `p_threat` (then `hold_s` on); a new ground frame.

    What that guarantees: a message is left out only when the look before it found nothing that could matter,
    the message shows no cue, and the next message is due within `1 / idle_hz` (+ 0.01 s) of that look. So whatever
    arises is first judged at most `1 / idle_hz` minus the radar's period later than at full rate (0.05 s at 20
    messages a second and 10 looks; a radar message that comes late or is lost adds its delay, as it does at full
    rate), and from that judgement on every message is judged: the alerts' holds run in time, so a stage is
    entered at most that much later. (The prediction's filters see fewer frames while nothing matters;
    their evidence is weighed in time. What it costs in warnings' times and false warnings: docs/TOPICS.md.)"""
    DEFAULT_CFG = dict(mode="adaptive", idle_hz=10.0, hold_s=0.5, hot_level=1, hot_p=0.01, thw_s=2.0, ttc_s=8.0,
                       p_threat=0.02,
                       # looks a second at most, whatever could matter (0: no cap, every message then). A message
                       # that comes sooner than 1 / max_hz - 0.01 s after the last look is left out also while
                       # something matters; what it would have shown (a new object, a cue) is seen by the next
                       # look, at most 1 / max_hz after the one before. On a car whose radar speaks at the road
                       # model's 13-15 a second plus the vehicle samples in between (the estimator's ticks while
                       # the camera is late: 21 a second in dense traffic on 2 December 2026) `max_hz: 10` is
                       # every second road frame. Off in the defaults: its price is in docs/DESIGN.md 14.8.
                       max_hz=0.0)

    def __init__(self, cfg=None, shed=None):
        self.cfg = dict(self.DEFAULT_CFG, **(cfg or {}))
        if self.cfg["mode"] not in ("full", "fixed", "adaptive"):
            self.cfg["mode"] = "full"
        self.shed = shed                 # the load's word (Shed): `pace.idle_hz`, `pace.max_hz` while it sheds
        self.reset()

    def reset(self):
        self._ts = None                  # the message last asked about, and the answer
        self._due = True
        self._last = None                # the message last looked at (ts_mono_ns)
        self._prev = None                # the message before this one, looked at or not
        self._hot_until = None           # ns
        self._ids = frozenset()
        self._ground = None
        self.stats = {"messages": 0, "looked": 0, "interval": 0, "hot": 0, "cue": 0, "new": 0, "capped": 0}

    def due(self, msg):
        """Is this radar message looked at? The same answer for everyone who asks about one message."""
        ts = msg.get("ts_mono_ns")
        if ts == self._ts:
            return self._due
        c, st = self.cfg, self.stats
        st["messages"] += 1
        self._ts = ts
        mode = c["mode"]
        why = None
        prev, self._prev = self._prev, ts
        idle_hz, max_hz = c["idle_hz"], c["max_hz"]
        sh = self.shed
        if sh is not None and sh.level:
            idle_hz, max_hz = sh.get("pace.idle_hz", idle_hz), sh.get("pace.max_hz", max_hz)
            if mode == "full" and (max_hz or idle_hz != c["idle_hz"]):
                mode = "adaptive"        # (a stack told to look at everything still sheds when it must)
        if max_hz > 0.0 and self._last is not None and isinstance(ts, int) \
                and 0 <= ts - self._last < (1.0 / max_hz - 0.01) * 1e9:
            st["capped"] += 1
            self._due = False
            return False
        if mode == "full" or self._last is None or not isinstance(ts, int) or not isinstance(prev, int):
            why = "interval"
        else:
            # left out only when the next message (expected one radar period on) still comes within the low rate's
            # period of the last look: two looks are never further apart than that period (or one radar period)
            gap = ts - self._last
            if not (0 <= gap and prev <= ts and gap + (ts - prev) <= (1.0 / idle_hz + 0.01) * 1e9):
                why = "interval"
            elif mode == "adaptive":
                if self._hot_until is not None and ts <= self._hot_until:
                    why = "hot"
                else:
                    why = self._cue(msg, ts)
        self._due = why is not None
        if why is not None:
            st["looked"] += 1
            st[why] += 1
            self._last = ts
            if mode == "adaptive":           # the objects of the message looked at: a later one's new ones are a cue
                self._ids = frozenset([o.get("id") for o in msg.get("objects") or ()])
                self._ground = (msg.get("ego") or {}).get("ground_frame")
        return self._due

    def _cue(self, msg, ts):
        c = self.cfg
        if (msg.get("ego") or {}).get("ground_frame") != self._ground:
            return "new"
        ids, ttc_max, p_min = self._ids, c["ttc_s"], c["p_threat"]
        new = False
        for o in msg.get("objects") or ():
            if o.get("state") == "tentative":
                continue
            fl = o.get("flags")
            ttc, pt = o.get("ttc_s"), o.get("p_threat")
            if (fl and ("in_path" in fl or "threat" in fl)) or (ttc is not None and ttc <= ttc_max) \
                    or (pt is not None and pt >= p_min):
                self._hot_until = ts + int(c["hold_s"] * 1e9)
                return "cue"
            if o.get("id") not in ids:
                new = True
        return "new" if new else None

    def report(self, ts, hot):
        """The decision layer's word on the message it has just judged: could something matter?"""
        if hot and isinstance(ts, int):
            until = ts + int(self.cfg["hold_s"] * 1e9)
            if self._hot_until is None or until > self._hot_until or ts < self._hot_until - 10 * 1e9:
                self._hot_until = until

    def health(self):
        st = self.stats
        return dict(st, mode=self.cfg["mode"], share=round(st["looked"] / st["messages"], 3) if st["messages"] else None)


class Shed:
    """What the stack leaves out when the mixer's thread has no time left, least important first: a service of
    the mixer (`ctx.service("shed")`) the boxes ask for a value (`get(key, default)`). Configuration `shed.json`:

        mode      "off"     nothing is shed here (the default: the input queue drops whole messages when the
                            mixer is behind, io/ingest.py)
                  "auto"    the level follows the mixer's load (below)
                  "fixed"   `level` is held (a test, a measurement of what a level costs in quality)
        up        (0.70, 0.80, 0.90, 0.97)   load from which level 1, 2, 3, 4 is entered
        down      0.15      a level is left when the load has been this far under its threshold for `hold_s`
        window_s  2.0       the load is the mixer's work over this much time
        hold_s    3.0
        levels    what each level sets (a later level keeps what an earlier one set unless it says otherwise)

    Load: the share of the bus clock's time the mixer spent on messages (`Stack.deliver`: every plug-in and every
    output channel, the recorder's and the subscribers' serialisation included), over `window_s`. 1.0 is a mixer
    that cannot keep up: from there the input queue drops road and vehicle frames whole. The levels are entered
    before that, in this order (docs/DESIGN.md 14.8 has what each gives and what it costs):

        1   the recorder writes its rate-capped topics half as often (`recorder.thin`); `view.around` is made
            anew for every second `view` at most and carried in between (`view.around_hz`)
        2   `predict` and `decide` look at 5 radar messages a second while nothing could matter and at 10 at
            most while something does (`pace.idle_hz`, `pace.max_hz`)
        3   `predict` and `decide` look 6 times a second at most (every third road frame of 13 a second);
            `view` is made 10 times a second at most (`view.hz`)

        4   the radar speaks 10 times a second at most (`radar.rate_hz`: every second road frame). The last step
            before whole frames are dropped, and the only one that changes what the tracker holds: its upkeep
            runs with its messages, and at half their rate it keeps and merges other objects (22 of 67 said
            episodes of five recorded drives came or went, one true warning among the lost)

    A level may also set `estimator.tick_silent_s`: from how long without a road frame the estimator publishes on
    vehicle samples (0.3 s by its own configuration; each such sample costs a pass of the radar, the prediction
    and the decision, and a mixer that is behind sees late frames as missing ones). Not in the defaults: with 1.0
    the outputs paused for 1.16 s where the road model really stopped for a second under load (0.45 s without).

    Nothing here touches a threshold, a hold or a suppression of the decision layer: the layers judge fewer
    messages, by the same rules."""
    DEFAULT_CFG = dict(mode="off", level=0, up=(0.70, 0.80, 0.90, 0.97), down=0.15, window_s=2.0, hold_s=3.0,
                       levels={"1": {"recorder.thin": 0.5, "view.around_hz": 10.0},
                               "2": {"pace.idle_hz": 5.0, "pace.max_hz": 10.0},
                               "3": {"pace.max_hz": 6.0, "view.hz": 10.0},
                               "4": {"radar.rate_hz": 10.0}})

    def __init__(self, cfg=None):
        cfg = dict(cfg or {})
        levels = {k: dict(v) for k, v in self.DEFAULT_CFG["levels"].items()}
        for k, v in (cfg.pop("levels", None) or {}).items():
            levels[str(k)] = dict(levels.get(str(k)) or {}, **(v or {}))
        self.cfg = c = dict(self.DEFAULT_CFG, **cfg)
        c["levels"] = levels
        if c["mode"] not in ("off", "auto", "fixed"):
            c["mode"] = "off"
        self.up = tuple(float(u) for u in c["up"])
        self.auto = c["mode"] == "auto"
        self._set = [{}]                 # per level: every value it sets, the earlier levels' included
        for k in range(1, len(self.up) + 1):
            self._set.append(dict(self._set[-1], **(levels.get(str(k)) or {})))
        self.reset()

    def reset(self):
        c = self.cfg
        self.level = max(0, min(int(c["level"]), len(self.up))) if c["mode"] == "fixed" else 0
        self._vals = self._set[self.level]
        self._work = collections.deque()          # (bus time, seconds of work) per input message
        self._sum = 0.0
        self.load = 0.0
        self._under = None                        # bus time since which the load has been under the leaving mark
        self.stats = {"changes": 0, "max_level": self.level, "s_at": [0.0] * (len(self.up) + 1), "t": None}

    def get(self, key, default=None):
        """The value the present level sets for `key`, else `default` (the box's own configuration)."""
        return self._vals.get(key, default)

    def work(self, dt, now):
        """One input message took the mixer `dt` seconds, at bus time `now` (auto only: Stack.deliver)."""
        w, win = self._work, self.cfg["window_s"]
        if w and now < w[-1][0]:                  # the clock went back (a new session in a replay): start anew
            w.clear()
            self._sum = 0.0
            self._under = None
        w.append((now, dt))
        self._sum += dt
        t = now - win
        while w[0][0] < t:
            self._sum -= w.popleft()[1]
        span = now - w[0][0]
        st = self.stats
        if st["t"] is not None and 0.0 <= now - st["t"] < 1.0:
            st["s_at"][self.level] += now - st["t"]
        st["t"] = now
        if span < 0.5 * win:                      # not enough seen yet to call it a load
            return
        # (a window that is not full yet: the work since its first message over the time since)
        self.load = load = self._sum / win if span >= 0.9 * win else (self._sum - w[0][1]) / span
        lv, up = self.level, self.up
        if lv < len(up) and load >= up[lv]:
            while lv < len(up) and load >= up[lv]:
                lv += 1
            self._under = None
        elif lv and load < up[lv - 1] - self.cfg["down"]:
            if self._under is None:
                self._under = now
            elif now - self._under >= self.cfg["hold_s"]:
                lv -= 1
                self._under = None
        else:
            self._under = None
        if lv != self.level:
            self.level = lv
            self._vals = self._set[lv]
            st["changes"] += 1
            if lv > st["max_level"]:
                st["max_level"] = lv

    def health(self):
        st = self.stats
        return {"mode": self.cfg["mode"], "level": self.level, "load": round(self.load, 3), "changes": st["changes"],
                "max_level": st["max_level"], "s_at_level": [round(v, 1) for v in st["s_at"]], "sets": dict(self._vals)}
