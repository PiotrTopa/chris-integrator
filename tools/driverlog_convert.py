#!/usr/bin/env python3
"""Recorder sessions -> driver-log drives (docs/DRIVER_LOG.md): the weeks recorded before the driver log existed.

    tools/driverlog_convert.py SESSION [SESSION ...] --out DIR [--pack PACK] [--config-dir DIR]
                               [--cfg NAME=JSON ...] [--min-km 0.05] [--jobs N] [--no-position]

A session (`<dir>/messages.jsonl.gz` of the drive recorder) holds the stack's INPUTS of the drive (`road` in the
recorder's reduced form, `ego`, `vehicle`, `gnss`, `lights`, `signs`, `env`, `calib`, `camera`, `governor`,
`objects`) beside thinned outputs. The converter pushes the inputs through this checkout's whole stack, as
tools/cost_bench.py does (the daemon object off line on the messages' clock: no sockets, no event loop), with the
driver log's plug-in switched on, so the table is written by the same code as on the car.

What that makes of a converted drive, and its meta.json says so (`source`):

* the lead, the objects, lanes, limits and lights are TODAY's code on the recorded inputs, at the camera's full
  frame rate; not what the car's stack said on the day (another version, other knobs: `--config-dir` gives the
  car's own configuration files where they are at hand, `--cfg NAME=JSON` single ones);
* the driver's controls come from the recorded `vehicle` topic: twice a second, and at once on a switch
  (brake, cruise). The accelerator is therefore a 2 Hz staircase (`acc_age` up to 0.5 s and more);
* the map context needs `--pack` (a chris-mapper pack) and a session with GNSS fixes.

A session in which the car covers less than `--min-km` is skipped (the stack was on, nobody drove). Standard
library + what the stack needs."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
# chris-mapper (the map box) where it is installed, else a checkout beside this one or named by $CHRIS_MAPPER
for _p in (os.environ.get("CHRIS_MAPPER"), os.path.join(os.path.dirname(HERE), "chris-mapper")):
    if _p and os.path.isdir(_p):
        sys.path.insert(0, _p)

INPUTS = ("road", "calib", "camera", "env", "lights", "signs", "ego", "vehicle", "objects", "gnss", "display_lanes",
          "governor", "road_users")
FEED = ("ego", "vehicle", "gnss", "objects")


def session_km(path):
    """Kilometres the car's motion feed covers in a session, and its first wall time (s)."""
    from chris_integrator.replay import read_lines
    dist, last, wall = 0.0, None, None
    for m in read_lines(path):
        if m.get("type") == "ego" and isinstance(m.get("ts_mono_ns"), int):
            ts = m["ts_mono_ns"]
            if last is not None and 0 < ts - last < 1e9:
                dist += abs(m.get("speed_mps") or 0.0) * (ts - last) / 1e9
            last = ts
        elif wall is None and isinstance(m.get("ts_real_ns"), int):
            wall = m["ts_real_ns"] / 1e9
    return dist / 1000.0, wall


def convert(session, out, pack=None, config_dir=None, cfgs=(), position=True, log_cfg=None):
    """One session -> one drive under `out`. Returns the drive's meta (None when nothing was written)."""
    from chris_integrator import daemon as daemon_mod
    from chris_integrator.io import sockets
    from chris_integrator.mixer import MessageClock
    from chris_integrator.replay import read_lines
    tmp = tempfile.mkdtemp(prefix="driverlog-convert-")
    try:
        cfgdir, datadir, rundir = (os.path.join(tmp, d) for d in ("etc", "var", "run"))
        if config_dir:
            shutil.copytree(config_dir, cfgdir)
            for n in ("recorder.json",):
                if os.path.exists(os.path.join(cfgdir, n)):
                    os.unlink(os.path.join(cfgdir, n))
        else:
            os.makedirs(cfgdir)
        for d in (datadir, rundir):
            os.makedirs(d)
        for item in cfgs:
            name, _, text = item.partition("=")
            with open(os.path.join(cfgdir, name + ".json"), "w") as f:
                json.dump(json.loads(text), f)
        name = os.path.basename(os.path.normpath(session))
        dl = dict(log_cfg or {}, dir=os.path.abspath(out), threaded=False, position=bool(position), max_mb=10 ** 9,
                  source="recorder session %s converted by tools/driverlog_convert.py" % name)
        with open(os.path.join(cfgdir, "driverlog.json"), "w") as f:
            json.dump(dl, f)
        mapper = None
        if pack:
            with open(os.path.join(cfgdir, "mapper.json"), "w") as f:
                json.dump({"pack": os.path.expanduser(pack), "horizon_m": 1500, "country": "pl"}, f)
            mapper = "auto"
        clock = MessageClock()
        build = daemon_mod.build
        daemon_mod.build = lambda **kw: build(clock=clock, **kw)
        try:
            d = daemon_mod.Daemon(rundir, [], None, datadir, cfgdir, None, None, mapper=mapper, record=None)
        finally:
            daemon_mod.build = build
        plug = d.mixer.plugin("driverlog")
        n = 0
        for m in read_lines(session):
            t = m.get("type")
            if t not in INPUTS:
                continue
            n += 1
            if t in FEED:
                d.on_message(m)
            else:
                d.on_message(m, None)
        w = plug.writer
        drive = w.dir if w is not None else None
        d.mixer.close()
        if drive is None:
            return None
        with open(os.path.join(drive, "meta.json")) as f:
            meta = json.load(f)
        meta["_dir"], meta["_inputs"] = drive, n
        return meta
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _one(args):
    session, a = args
    t0 = time.time()
    km, wall = session_km(session)
    name = os.path.basename(os.path.normpath(session))
    if km < a["min_km"]:
        return {"session": name, "skipped": "%.2f km" % km}
    meta = convert(session, a["out"], a["pack"], a["config_dir"], a["cfg"], a["position"])
    if meta is None:
        return {"session": name, "skipped": "no rows"}
    dr = meta["drive"]
    size = sum(os.path.getsize(os.path.join(meta["_dir"], f)) for f in os.listdir(meta["_dir"]))
    return {"session": name, "drive": os.path.basename(meta["_dir"]), "start": dr["start"], "s": dr["duration_s"],
            "rows": dr["rows"], "km": round(dr["distance_m"] / 1000.0, 2), "moving_s": dr["moving_s"],
            "lead_s": dr["with_lead_s"], "day_s": dr["day_s"], "dusk_s": dr["dusk_s"], "night_s": dr["night_s"],
            "bytes": size, "wall_s": round(time.time() - t0, 1), "events": dr["events"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pack", default=None)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--min-km", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--no-position", dest="position", action="store_false")
    ap.add_argument("--json", default=None, help="write the per-session summary here")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    opts = dict(out=a.out, pack=a.pack, config_dir=a.config_dir, cfg=a.cfg, min_km=a.min_km, position=a.position)
    jobs = [(s, opts) for s in a.sessions]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            res = pool.map(_one, jobs, chunksize=1)
    else:
        res = [_one(j) for j in jobs]
    for r in res:
        print(json.dumps(r))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
