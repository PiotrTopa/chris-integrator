#!/usr/bin/env python3
"""Freeze the driver log's version: tests/data/driverlog_schema_v<N>.json and a small synthetic drive written by the
plug-in, tests/data/driverlog_sample_v<N>/ (tests/test_driverlog.py reads both). Run it ONLY for a new version
(schema.VERSION bumped): the files of a published version are what readers in the field rely on.

    python3 tests/data/make_driverlog_sample.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

from chris_integrator.driverlog import schema as S                 # noqa: E402
from chris_integrator.mixer.testing import Bench                   # noqa: E402
from chris_integrator.plugins.driverlog import DriverLog           # noqa: E402
import test_driverlog as T                                         # noqa: E402


def main():
    v = S.VERSION
    with open(os.path.join(HERE, "driverlog_schema_v%d.json" % v), "w") as f:
        json.dump(S.describe(), f, indent=1)
        f.write("\n")
    out = os.path.join(HERE, "driverlog_sample_v%d" % v)
    shutil.rmtree(out, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = DriverLog({"dir": tmp, "threaded": False, "flush_s": 1.0})
        p._wall = lambda: 1_700_000_000.0
        b = Bench(p)
        for k in range(40):
            t = 0.1 * k
            braking = 15 <= k < 30
            v_ego = max(0.0, 10.0 - (0.2 * (k - 15) if braking else 0.0) - (3.0 if k >= 30 else 0.0))
            b.put("vehicle", {"type": "vehicle", "ts_mono_ns": T.T0 + int(t * 1e9), "motion": {}, "body": {},
                              "controls": {"accelerator": 0.0 if braking else 0.2, "brake": braking, "cruise": "off"},
                              "signals": {}, "description": {"name": "a synthetic car"}, "feeders": []})
            b.put("lead", T.lead(t - 0.05, dist_m=30.0 - 0.3 * k))
            b.put("lanes", T.lanes(t - 0.05))
            b.put("road", T.road(t - 0.05))
            b.feed("ego", T.ego(t, v_ego, accel_long_mps2=-2.0 if braking else 0.1))
            b.feed("ego_state", T.ego_state(t - 0.05, v_ego))
        drive = p.writer.dir
        p.close()
        shutil.copytree(drive, out)
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    meta["config"]["driverlog"]["dir"] = "(a temporary directory)"
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print("wrote", out, os.listdir(out))


if __name__ == "__main__":
    main()
