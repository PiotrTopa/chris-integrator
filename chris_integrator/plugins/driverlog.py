"""The driver log's plug-in face (docs/DRIVER_LOG.md): how the driver drives, one compact table per drive.

Off unless `<config dir>/driverlog.json` names a directory: `{"dir": "/var/lib/chris/driverlog"}`. It produces no
stream and feeds nothing: it reads what the stack already states and writes files (chris_integrator/driverlog).

A row is written for every motion sample of the car's feed (`ego`: the car's own clock, 10 a second on the
reference car; at most `rate_hz`), with the newest message of every other topic beside it and that message's age.
Where no car feeds motion, rows are timed by the estimator's per-frame `ego_state` instead (`row_src` 1), so a
stack on a camera alone still logs what it sees. With the selector in P and the car at rest: `parked_hz` rows a
second.

The driver's controls are read where they are freshest: the vehicle input store itself (the mixer's service
`vehicle_store`, set by the daemon: every signal as its feeder last sent it, with that frame's time), else the
`vehicle` topic (twice a second: a replay of a recording has nothing else; the drive's meta.json says which).

Configuration (`driverlog.json`; all optional but `dir`): `max_mb` (8000: the oldest drives go when the log is
larger), `rate_hz` (10), `parked_hz` (1), `flush_s` (10), `meta_s` (60), `position` (true: write `pos.csv.gz`),
`min_rows` (0), and the sampler's `lead_max_age_s`, `slow_max_age_s`, `env_max_age_s`, `ego_max_age_s`,
`hard_brake_mps2`, `lane_width_m`, `agree_extra_m`.
"""
import hashlib
import logging
import os
import sys
import time

from ..driverlog import schema as S
from ..driverlog.sampler import DEFAULT_CFG as SAMPLER_CFG
from ..driverlog.sampler import NAMES, POS_NAMES, Sampler, format_pos, format_row
from ..driverlog.writer import Writer
from ..mixer import In, Plugin

log = logging.getLogger("chris_integrator.driverlog")
NS = 1e9
READS = ("vehicle", "road", "lead", "radar", "decide", "lanes", "fused", "speed_limit", "rules", "lights", "map",
         "env", "governor", "calib")
# feed signal -> its group's hold time (io/vehicle_input.py HOLD_S)
SIGNALS = {"accelerator": 3.0, "brake": 3.0, "brake_pressure": 3.0, "turn_signal": 3.0, "cruise": 3.0,
           "cruise_set_speed_mps": 3.0, "parking_brake": 3.0, "speed_display_mps": 1.5,
           "ev_mode": 3.0, "engine_on": 3.0, "engine_rpm": 3.0, "soc": 3.0, "hv_power_kw": 3.0,
           "wipers": 15.0, "low_beam": 15.0, "high_beam": 15.0, "fog_front": 15.0, "fog_rear": 15.0,
           "outside_temp_c": 15.0}
_TOPIC_GROUP = (("controls", ("accelerator", "brake", "brake_pressure", "turn_signal", "cruise", "cruise_set_speed_mps",
                              "parking_brake")),
                ("motion", ("speed_display_mps",)),
                ("powertrain", ("ev_mode", "engine_on", "engine_rpm", "soc", "hv_power_kw")),
                ("body", ("wipers", "low_beam", "high_beam", "fog_front", "fog_rear", "outside_temp_c")))


def config_hashes(config_dir):
    """{file name: first 16 hex digits of its SHA-256} of the JSON files of the configuration directory."""
    out = {}
    try:
        names = sorted(n for n in os.listdir(config_dir) if n.endswith(".json"))
    except (OSError, TypeError):
        return out
    for n in names:
        try:
            with open(os.path.join(config_dir, n), "rb") as f:
                out[n] = hashlib.sha256(f.read()).hexdigest()[:16]
        except OSError:
            pass
    return out


class DriverLog(Plugin):
    name = "driverlog"
    DEFAULT_CFG = dict(SAMPLER_CFG, dir=None, max_mb=8000, rate_hz=10.0, parked_hz=1.0, flush_s=10.0, meta_s=60.0,
                       position=True, threaded=True, level=6, min_rows=0,
                       config_dir=None,       # set by the stack: its files' hashes go into meta.json
                       source=None)           # a converter's note on where the input comes from (meta.json)
    inputs = (In("ego", trigger=True, optional=True), In("ego_state", trigger=True, optional=True)) + \
        tuple(In(s, optional=True) for s in READS)
    outputs = ()

    def __init__(self, cfg=None, name=None):
        super().__init__(cfg, name)
        c = self.cfg
        self.sampler = Sampler({k: c[k] for k in SAMPLER_CFG})
        self.writer = None
        self._last = None                 # ts_mono_ns of the last row
        self._ego_ts = None               # ... of the last motion sample seen
        self._pending = []                # events that wait for the next row (a reset)
        self._wall0 = None
        self._controls = None             # where the controls came from: "store" | "topic"
        # the cap is for a feed faster than `rate_hz`; a feed AT the rate has samples 80 and 120 ms apart
        self._min_dt = 0.6 / max(1.0, float(c["rate_hz"])) * NS
        self._parked_dt = (1.0 / max(0.1, float(c["parked_hz"])) - 0.012) * NS
        self._wall = time.time            # the host's wall clock where the bus has none (a test sets its own)
        self._errors = 0

    # ---- rows ----------------------------------------------------------------------------------------------
    def on_input(self, stream, msg, ctx):
        if not self.cfg["dir"] or self._errors >= 5 or (self.writer is not None and self.writer.failed):
            return
        try:
            self._row(stream, msg, ctx)
        except Exception:                   # a log must never cost the stack anything: five faults and it stops
            self._errors += 1
            log.exception("driver log: a row failed (%d of 5 before it stops)", self._errors)

    def _row(self, stream, msg, ctx):
        ts = msg.get("ts_mono_ns")
        if not isinstance(ts, int):
            return
        last = self._last
        if stream == "ego":
            self._ego_ts = ts
            src = "ego"
        else:
            e = self._ego_ts
            if e is not None and -2.0 * NS < ts - e < 0.35 * NS:
                return                                  # the car feeds motion: its samples time the rows
            if last is not None and ts <= last:
                return                                  # (a frame is stamped at its capture: before rows written since)
            src = "frame"
        if last is not None:
            dt = ts - last
            if dt < -NS:                                # the clock went back (another boot's messages): a new drive
                self._close(ctx)
                last = None
            elif dt < self._min_dt:
                return
            elif dt < self._parked_dt and stream == "ego" and msg.get("gear") == "P" and msg.get("standstill"):
                return
        self._last = ts
        if self.writer is None:
            self._open(ts, ctx)
        vals, pos, events = self.sampler.row(ts, src, ctx.get, self._signals(ts, ctx))
        if self._pending:
            t = vals[0]
            events = [dict(e, t=round(t, 3)) for e in self._pending] + events
            self._pending = []
        w = self.writer
        now = ctx.now
        w.add(now, format_row(vals), None if pos is None else format_pos(pos), events)
        if w.due_meta(now):                             # once a minute: a drive cut by the power keeps its facts
            w.redate(now, self._real_s(ctx))
            w.meta(self._meta(ctx, closed=False))

    def _signals(self, t_ns, ctx):
        out = {}
        store = ctx.service("vehicle_store")
        sig = getattr(store, "sig", None)
        if sig:
            self._controls = "store"
            for name, hold in SIGNALS.items():
                s = sig.get(name)
                if s is not None and s[2] != "invalid":
                    age = (t_ns - s[1]) / NS
                    if age <= hold:
                        out[name] = (s[0], age, s[2])
            return out
        veh = ctx.get("vehicle")
        ts = veh.get("ts_mono_ns") if veh is not None else None
        if not isinstance(ts, int):
            return out
        base = (t_ns - ts) / NS
        if not -0.5 <= base <= 3.0:
            return out
        self._controls = "topic"
        info = veh.get("signals") or {}
        for group, names in _TOPIC_GROUP:
            g = veh.get(group)
            if not g:
                continue
            for name in names:
                v = g.get(name)
                if v is None:
                    continue
                i = info.get(name) or {}
                age = base + (i.get("age_s") or 0.0)
                out[name] = (v, age, i.get("quality"))
        return out

    # ---- the drive's files -----------------------------------------------------------------------------------
    def _real_s(self, ctx):
        r = ctx.real_ns
        return r / NS if r else self._wall()

    def _open(self, ts, ctx):
        c = self.cfg
        self.sampler.reset()
        self._wall0 = self._real_s(ctx)
        self._t0 = ts
        self._now0 = ctx.now
        self.writer = Writer({k: c[k] for k in ("dir", "max_mb", "flush_s", "meta_s", "position", "threaded", "level")},
                             {"samples": ",".join(NAMES), "pos": ",".join(POS_NAMES)})
        self._hashes = config_hashes(c["config_dir"])
        self.writer.open(ctx.now, self._wall0, self._meta(ctx, closed=False), S.describe())

    def _meta(self, ctx, closed):
        from .. import __version__, native
        c = self.cfg
        st = self.sampler.stats
        w = self.writer
        wall0 = self._wall0 if w is None or w._t0 is None else w._t0[1]
        dur = (self._last - self._t0) / NS if self._last is not None else 0.0
        get = ctx.get
        road, calib, veh, mp = get("road") or {}, get("calib") or {}, get("vehicle") or {}, get("map") or {}
        store = ctx.service("vehicle_store")
        try:
            nat = native.status()
        except Exception:
            nat = {}
        rate = st["rows"] / dur if dur > 1.0 else None
        return {
            "format": S.FORMAT, "version": S.VERSION, "closed": closed,
            "drive": {
                "start": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(wall0)),
                "t0_real_ns": int(wall0 * NS), "t0_mono_ns": self._t0, "duration_s": round(dur, 1),
                "rows": st["rows"], "rows_per_s": None if rate is None else round(rate, 2),
                "distance_m": round(st["dist_m"], 1), "moving_s": round(st["moving_s"], 1),
                "with_lead_s": round(st["lead_s"], 1), "day_s": round(st["day_s"], 1), "dusk_s": round(st["dusk_s"], 1),
                "night_s": round(st["night_s"], 1), "rain_s": round(st["rain_s"], 1),
                "cruise_s": round(st["cruise_s"], 1), "v_max_mps": round(st["v_max"], 2), "events": dict(st["events"]),
            },
            "source": {
                "mode": "replay of a recording through this stack" if ctx.replay else "live",
                "note": c["source"],
                "controls": {"store": "the vehicle input store (every signal as its feeder sent it)",
                             "topic": "the `vehicle` topic (2 a second: pedal, brake and cruise are that coarse)",
                             None: None}[self._controls],
                "rate_hz": c["rate_hz"], "parked_hz": c["parked_hz"], "position": bool(c["position"]),
            },
            "software": {"chris_integrator": __version__, "native": nat.get("version"), "python": sys.version.split()[0],
                         "road_model": road.get("road_model"), "policy_hz": road.get("policy_hz"),
                         "map_pack": (mp.get("pack") or {}).get("osm_timestamp")},
            "config": {"driverlog": {k: v for k, v in c.items() if k not in ("config_dir", "source")},
                       "files_sha256_16": self._hashes},
            "calibration": {k: calib.get(k) for k in ("pitch", "yaw", "roll", "height_m", "focal_px", "source")
                            if k in calib} or None,
            "vehicle": {"description": getattr(store, "desc", None) if getattr(store, "sig", None)
                        else {k: v for k, v in (veh.get("description") or {}).items() if k != "sensors"} or None,
                        "feeders": [f.get("name") for f in veh.get("feeders") or ()]},
            "schema": "schema.json",
        }

    def _close(self, ctx):
        w = self.writer
        if w is None:
            self._last = None
            return True
        meta = self._meta(ctx, closed=True) if ctx is not None else None
        self.writer = self._last = None
        ok = w.close(meta, timeout=2.0)
        if self.sampler.stats["rows"] < self.cfg["min_rows"] and w.dir:
            import shutil
            shutil.rmtree(w.dir, ignore_errors=True)
        return ok

    def start(self, ctx):
        self._ctx = ctx

    def reset(self, reason=None):
        if self.writer is not None:
            self._pending.append({"t": None, "kind": "reset", "reason": reason})
            self.sampler.stats["events"]["reset"] = self.sampler.stats["events"].get("reset", 0) + 1

    def close(self):
        self._close(getattr(self, "_ctx", None))

    def health(self):
        w = self.writer
        if not self.cfg["dir"]:
            return {"state": "idle", "reason": "no directory configured"}
        if w is None:
            return {"state": "fault", "reason": "rows failed"} if self._errors >= 5 else {"state": "idle", "reason": "no row yet"}
        return dict(w.status(), state="fault" if w.failed or self._errors >= 5 else "ok", controls=self._controls,
                    errors=self._errors,
                    distance_m=round(self.sampler.stats["dist_m"], 1))
