"""The driver log (chris_integrator/driverlog, plugins/driverlog.py, tools/driverlog_convert.py; docs/DRIVER_LOG.md).

    python3 -m pytest -q -p no:cacheprovider tests/test_driverlog.py
"""
import csv
import gzip
import io
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from chris_integrator.driverlog import schema as S                              # noqa: E402
from chris_integrator.driverlog.load import load, read_table, read_text         # noqa: E402
from chris_integrator.driverlog.sampler import NAMES, Sampler, format_row       # noqa: E402
from chris_integrator.driverlog.writer import Writer, repair, valid_length      # noqa: E402
from chris_integrator.io.vehicle_input import VehicleInput                      # noqa: E402
from chris_integrator.mixer.testing import Bench                                # noqa: E402
from chris_integrator.plugins.driverlog import DriverLog                        # noqa: E402
from chris_integrator.stack import build                                        # noqa: E402

FROZEN = os.path.join(ROOT, "tests", "data", "driverlog_schema_v1.json")
SAMPLE = os.path.join(ROOT, "tests", "data", "driverlog_sample_v1")
NS = 10 ** 9
T0 = 5000 * NS
X = [192.0 * (i / 32.0) ** 2 for i in range(33)]


def ego(t, v=10.0, **kw):
    m = {"type": "ego", "ts_mono_ns": T0 + int(t * NS), "speed_mps": v, "gear": "D", "standstill": v == 0.0,
         "yaw_rate_rps": 0.02, "yaw_source": "yaw_rate", "steering_wheel_deg": 12.0, "accel_long_mps2": 0.3,
         "accel_lat_mps2": 0.2, "source": "vehicle", "tag": "test"}
    m.update(kw)
    return m


def lead(t, present=True, **kw):
    m = {"type": "lead", "ts_mono_ns": T0 + int(t * NS), "valid": True, "present": present, "mode": "track",
         "track_id": 7, "age_s": 12.0, "dist_m": 20.0, "dist_std_m": 1.5, "lateral_m": 0.4, "v_rel_mps": -1.0,
         "v_rel_std_mps": 0.3, "v_lead_mps": 9.0, "a_lead_mps2": -0.2, "time_gap_s": 2.0, "ttc_s": 20.0,
         "standing": False, "departed": False, "prob": 0.97, "rate": {"hz": 13.2}}
    m.update(kw)
    return m


def lanes(t):
    line = lambda y, present=True: {"present": present, "y": [y] * 33 if present else None}     # noqa: E731
    return {"type": "lanes", "ts_mono_ns": T0 + int(t * NS), "valid": True, "lane_width_m": 3.2, "lane_to_left": True,
            "lane_to_right": False, "lines": [line(-4.6), line(-1.4), line(1.8), line(0, False)]}


def radar(t):
    def obj(i, x, off, flags, state="confirmed", vrel=-0.5):
        return {"id": i, "state": state, "x_m": x, "y_m": off, "path_offset_m": off, "v_rel_mps": vrel,
                "std": [1.1, 0.3, 0.4], "flags": flags, "ttc_s": None, "class": {"label": "car"}}
    return {"type": "radar", "ts_mono_ns": T0 + int(t * NS),
            "objects": [obj(1, 19.0, 0.2, ["in_path", "on_path"]), obj(2, 40.0, 0.1, ["in_path"]),
                        obj(3, 15.0, 3.3, ["with_traffic"], vrel=2.0), obj(4, 30.0, 3.1, ["with_traffic"]),
                        obj(5, -6.0, -3.2, [], state="memory"), obj(6, 25.0, -3.0, ["parked"]),
                        obj(7, 50.0, 3.4, ["oncoming"], vrel=-25.0),
                        dict(obj(8, 9.0, 3.0, []), **{"class": {"label": "pedestrian"}})]}


def road(t):
    return {"type": "road", "ts_mono_ns": T0 + int(t * NS), "valid": True, "road_model": "vision",
            "leads": [{"prob": 0.9, "x": [21.5] * 6, "v": [9.2] * 6}],
            "plan": {"x": X, "y": [-0.001 * x * x for x in X]}}          # bends LEFT (the plan's y is to the right)


def ego_state(t, v=10.0):
    q = lambda val, std=0.1: {"value": val, "std": std, "valid": True}                         # noqa: E731
    return {"type": "ego_state", "ts_mono_ns": T0 + int(t * NS), "speed": q(v), "accel": q(0.25), "yaw_rate": q(0.02),
            "grade": q(0.01), "odometer_m": 123.4,
            "position": {"valid": True, "lat": 50.5, "lon": 18.25, "hacc_m": 3.0,
                         "local": {"frame": 0, "e_m": 10.0, "n_m": -4.0}},
            "heading": {"value": 1.0, "valid": True},
            "sources": {"vision": {"usable": True}, "vehicle": {"usable": True}},
            "calibration": {"vision": {"state": "ok", "dyaw": {"value": 0.001}, "dpitch": {"value": -0.002}}}}


def bus(**latest):
    return lambda name: latest.get(name)


def row(sampler, t, signals=None, **latest):
    vals, pos, events = sampler.row(T0 + int(t * NS), "ego", bus(**latest), signals)
    return dict(zip(NAMES, vals)), pos, events


class Schema(unittest.TestCase):
    def test_frozen(self):
        """Version 1 of the table is what tests/data/driverlog_schema_v1.json says: a column added, renamed or
        retyped is a new version (bump schema.VERSION, freeze a new file, say so in docs/DRIVER_LOG.md)."""
        with open(FROZEN) as f:
            frozen = json.load(f)
        self.assertEqual(S.VERSION, 1)
        self.assertEqual(json.loads(json.dumps(S.describe())), frozen)

    def test_columns_are_well_formed(self):
        names = [c[0] for c in S.COLUMNS]
        self.assertEqual(len(names), len(set(names)))
        for name, typ, unit, group, source, doc in S.COLUMNS + S.POS_COLUMNS:
            self.assertTrue(typ == "i" or typ == "b" or (typ[0] == "f" and typ[1:].isdigit())
                            or (typ.startswith("e:") and typ[2:] in S.ENUMS), (name, typ))
            self.assertTrue(doc, name)
        self.assertEqual(tuple(names), NAMES)

    def test_frozen_sample_reads_without_this_code(self):
        """The frozen sample drive (written by version 1) with the standard library alone: gzip + csv."""
        with gzip.open(os.path.join(SAMPLE, "samples.csv.gz"), "rt") as f:
            rows = list(csv.DictReader(f))
        with open(os.path.join(SAMPLE, "schema.json")) as f:
            sch = json.load(f)
        self.assertEqual(list(rows[0]), [c["name"] for c in sch["columns"]])
        self.assertEqual(list(rows[0]), list(NAMES))                 # ... and today's code still writes version 1
        self.assertGreater(len(rows), 20)
        self.assertAlmostEqual(float(rows[-1]["t"]) - float(rows[0]["t"]), 0.1 * (len(rows) - 1), places=2)
        self.assertEqual(sch["enums"]["gear"][int(rows[0]["gear"])], "D")
        d = load(SAMPLE, labels=True)
        self.assertEqual(d["columns"]["gear"][0], "D")
        self.assertEqual(d["meta"]["closed"], True)
        self.assertTrue(any(e["kind"] == "brake_on" for e in d["events"]))


class Rows(unittest.TestCase):
    def test_a_row(self):
        s = Sampler()
        sig = {"accelerator": (0.25, 0.04, "unverified"), "brake": (False, 0.04, "good"),
               "brake_pressure": (0.0, 0.01, "uncalibrated"), "turn_signal": ("left", 0.3, "good"),
               "cruise": ("active", 0.04, "good"), "cruise_set_speed_mps": (13.9, 0.9, "uncalibrated"),
               "speed_display_mps": (11.1, 0.5, "good"), "engine_on": (True, 0.02, "good"),
               "engine_rpm": (1400.0, 0.02, "good"), "soc": (0.61, 0.08, "good"), "wipers": ("low", 2.0, "good"),
               "low_beam": (True, 2.0, "good"), "fog_rear": (True, 2.0, "good")}
        fused = {"type": "fused", "ts_mono_ns": T0 + NS, "speed_limit": {"limit_kmh": 50, "source": "sign",
                 "confidence": 0.8}, "built_up": {"value": True}, "place": {"label": "city_street"},
                 "lanes": {"count": 2, "ego_from_right": 0}}
        lights = {"type": "lights", "ts_mono_ns": T0 + NS, "ego": {"state": "red", "dist_m": 42.0}}
        env = {"type": "env", "ts_mono_ns": T0, "light": {"label": "night"}, "weather": {"label": "rain",
               "scores": {"rain": 0.7}}, "stats": {"luma": 61.2}}
        r, pos, ev = row(s, 1.0, sig, ego=ego(1.0), ego_state=ego_state(0.95), lead=lead(0.9), lanes=lanes(0.9),
                         radar=radar(0.95), road=road(0.9), fused=fused, lights=lights, env=env,
                         governor={"ts_mono_ns": T0 + NS, "level": 2})
        self.assertEqual(ev, [])
        self.assertEqual((r["t"], r["row_src"], r["v"], r["gear"], r["ego_age"]), (0.0, "ego", 10.0, "D", 0.0))
        self.assertEqual((r["acc"], r["acc_age"], r["acc_q"], r["brk"], r["brk_p"]), (0.25, 0.04, "unverified", False, 0.0))
        self.assertEqual((r["turn"], r["cruise"], r["cruise_set"], r["v_disp"]), ("left", "active", 13.9, 11.1))
        self.assertEqual((r["eng_on"], r["eng_rpm"], r["soc"], r["pt_age"]), (True, 1400.0, 0.61, 0.02))
        self.assertEqual((r["wipers"], r["low_beam"], r["fog"]), ("low", True, True))
        # the estimator
        self.assertEqual((r["v_est"], r["a_est"], r["grade"], r["odo"]), (10.0, 0.25, 0.01, 123.4))
        self.assertAlmostEqual(r["est_age"], 0.05)
        self.assertAlmostEqual(r["curv"], 0.002)
        self.assertEqual((r["vis_ok"], r["veh_ok"], r["cal"], r["cal_dyaw"]), (True, True, "ok", 0.001))
        # the lead: as the tracker says, lateral turned to left-positive, age of the camera frame
        self.assertEqual((r["lead"], r["lead_id"], r["lead_d"], r["lead_d_std"], r["lead_vrel"], r["lead_v"]),
                         (True, 7, 20.0, 1.5, -1.0, 9.0))
        self.assertEqual((r["lead_y"], r["lead_thw"], r["lead_ttc"], r["lead_dur"], r["lead_mode"]), (-0.4, 2.0, 20.0, 12.0, "track"))
        self.assertAlmostEqual(r["lead_age"], 0.1)
        self.assertEqual((r["m_d"], r["m_v"], r["m_prob"], r["model_ok"], r["road_hz"]), (21.5, 9.2, 0.9, True, 13.2))
        # the object tracker's nearest in-path object; both agree
        self.assertEqual((r["r_lead"], r["r_id"], r["r_d"], r["r_d_std"], r["r_v_std"], r["lead_src"]), (True, 1, 19.0, 1.1, 0.4, 7))
        # neighbours: lane by the offset from the path (lane width 3.2), parked cars and pedestrians left out
        self.assertEqual((r["nl_d"], r["nl_vrel"], r["nl_n"]), (15.0, 2.0, 2))
        self.assertEqual((r["nr_d"], r["nr_n"], r["nr_b_d"]), (None, 0, -6.0))
        self.assertEqual((r["onc_d"], r["onc_vrel"], r["n_obj"]), (50.0, -25.0, 7))
        # the lane: 1.4 m to the left line, 1.8 m to the right one: 0.2 m left of the centre
        self.assertEqual((r["lane_w"], r["line_l"], r["line_r"], r["lane_l"], r["lane_r"]), (3.2, 1.4, 1.8, True, False))
        self.assertAlmostEqual(r["lane_off"], 0.2)
        self.assertAlmostEqual(r["curv_p1"], 0.002, places=4)  # y = -0.001 x^2 to the right: 0.002 / m to the left
        self.assertAlmostEqual(r["curv_p2"], 0.002, places=4)
        self.assertEqual((r["limit"], r["limit_src"], r["built"], r["place"], r["lanes_n"], r["lane_idx"]),
                         (50, "sign", True, "city_street", 2, 0))
        self.assertEqual((r["tl"], r["tl_d"], r["light"], r["wx"], r["rain_p"], r["gov"]), ("red", 42.0, "night", "rain", 0.7, 2))
        self.assertEqual(pos, [0.0, 50.5, 18.25, 3.0, 1.0, 10.0, -4.0, 0])
        # the line: every cell a number or empty, enums as codes, in column order
        cells = format_row([r[n] for n in NAMES]).split(",")
        self.assertEqual(len(cells), len(NAMES))
        c = dict(zip(NAMES, cells))
        self.assertEqual((c["t"], c["gear"], c["turn"], c["cruise"], c["acc"], c["brk"], c["tl"], c["lead_id"], c["brk_p_age"]),
                         ("0.000", "3", "1", "2", "0.250", "0", "1", "7", "0.01"))
        for v in cells:
            if v:
                float(v)

    def test_unknown_is_empty_and_stale_is_unknown(self):
        s = Sampler()
        r, pos, _ = row(s, 5.0, None, ego=ego(5.0), lead=lead(3.5), lanes=lanes(3.5), radar=radar(3.0))
        for k in ("lead", "lead_d", "lane_w", "r_lead", "nl_n", "acc", "brk", "turn", "limit", "tl", "v_est", "light", "lead_src"):
            self.assertIsNone(r[k], k)                         # older than its hold time, or never there
        self.assertIsNone(pos)
        self.assertEqual(format_row([r[n] for n in NAMES]).count(","), len(NAMES) - 1)
        # an invalid frame is "unknown", not "no lead"; a valid frame without a lead is "no lead"
        r, _, _ = row(s, 6.0, None, ego=ego(6.0), lead=lead(5.9, valid=False))
        self.assertEqual((r["ok"], r["lead"], r["lead_d"]), (False, None, None))
        r, _, _ = row(s, 7.0, None, ego=ego(7.0), lead=lead(6.9, present=False))
        self.assertEqual((r["ok"], r["lead"], r["lead_d"], r["lead_src"]), (True, False, None, 0))
        # a motion sample that is too old is not the car's motion
        r, _, _ = row(s, 9.0, None, ego=ego(7.0))
        self.assertEqual((r["v"], r["ego_age"]), (None, None))

    def test_differences_of_samples(self):
        s = Sampler()
        out = []
        for k in range(8):
            t = 0.1 * k
            r, _, _ = row(s, t, None, ego=ego(t, steering_wheel_deg=10.0 + 30.0 * t, accel_long_mps2=0.5 * t))
            out.append(r)
        self.assertIsNone(out[0]["steer_rate"])
        self.assertAlmostEqual(out[3]["steer_rate"], 30.0, places=3)
        self.assertIsNone(out[2]["jerk"])                      # under 0.28 s of samples
        self.assertAlmostEqual(out[7]["jerk"], 0.5, places=3)

    def test_events(self):
        s = Sampler()
        kinds = []

        def step(t, v, signals, **kw):
            r, _, ev = row(s, t, signals, ego=ego(t, v), **kw)
            kinds.extend((e["kind"], e) for e in ev)
            return r
        sig = lambda brk, cruise="off", turn="off": {"brake": (brk, 0.0, "good"), "cruise": (cruise, 0.0, "good"),      # noqa: E731
                                                     "turn_signal": (turn, 0.0, "good")}
        step(0.0, 8.0, sig(False), lead=lead(0.0))
        step(0.1, 7.0, sig(True), lead=lead(0.1), ego_state=dict(ego_state(0.1), accel={"value": -3.4, "valid": True}))
        step(0.2, 0.0, sig(True), lead=lead(0.2, v_lead_mps=0.0, standing=True))
        step(1.2, 0.0, sig(True), lead=lead(1.2, v_lead_mps=2.0, departed=True))
        step(2.0, 0.5, sig(False), lead=lead(2.0, v_lead_mps=4.0))
        step(2.1, 3.0, sig(False, "active"), lead=lead(2.1, track_id=9, dist_m=12.0))
        step(2.2, 3.0, sig(False, "off", "left"), lead=lead(2.2, present=False))
        step(2.3, 3.0, sig(False), lanes=lanes(2.3))
        left = lanes(2.4)
        left["lines"][1]["y"], left["lines"][2]["y"] = [-3.2] * 33, [0.0] * 33      # the car crossed the left line
        step(2.4, 3.0, sig(False), lanes=left)
        step(6.0, 3.0, sig(False))
        s.row(T0 + 7 * NS, "ego", bus(ego=ego(7.0, 3.0, gear="N")), sig(False))
        names = [k for k, _ in kinds]
        self.assertEqual(names, ["brake_on", "hard_brake", "stop", "start", "brake_off", "cruise_on", "lead_change",
                                 "cruise_off", "lead_lost", "turn_on", "turn_off", "lane_change", "gap"])
        ev = dict(kinds)
        self.assertEqual(ev["stop"]["v_before"], 8.0)
        self.assertAlmostEqual(ev["start"]["stood_s"], 1.8)
        self.assertAlmostEqual(ev["start"]["lead_dep_s"], 0.8)          # the lead had been moving for 0.8 s
        self.assertEqual((ev["lead_change"]["how"], ev["lead_change"]["prev"], ev["lead_change"]["id"]), ("cut_in", 7, 9))
        self.assertEqual(ev["lane_change"]["dir"], "left")
        self.assertEqual(ev["brake_off"]["a_min"], -3.4)
        self.assertEqual(s.stats["events"]["stop"], 1)
        self.assertAlmostEqual(s.stats["dist_m"], 0.7 + 0.4 + 0.3 * 4 + 3.0, places=3)   # a gap over 1 s is not driven


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = os.path.join(self.tmp.name, "log")

    def writer(self, **cfg):
        return Writer(dict({"dir": self.base, "threaded": False, "flush_s": 1.0}, **cfg), {"samples": "t,a", "pos": "t,lat"})

    def test_members_power_loss_and_repair(self):
        w = self.writer()
        w.open(100.0, 1.7e9, {"closed": False, "drive": {}}, {"columns": []})
        for k in range(35):
            w.add(100.0 + 0.1 * k, "%.1f,%d" % (0.1 * k, k), "%.1f,50.0" % (0.1 * k) if k % 5 == 0 else None,
                  [{"t": 0.3, "kind": "x"}] if k == 3 else ())
        p = os.path.join(w.dir, "samples.csv.gz")
        self.assertEqual(w.written["flushes"], 3)               # 3 complete members on the disk, 4 rows not yet
        with gzip.open(p, "rt") as f:                           # ... which any gzip reader reads as one file
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["t", "a"])
        self.assertEqual(len(rows), 1 + 31)
        with open(os.path.join(w.dir, "events.jsonl")) as f:
            self.assertEqual(json.loads(f.readline()), {"t": 0.3, "kind": "x"})
        # the power goes in the middle of a write: a torn member at the end
        size = os.path.getsize(p)
        with open(p, "ab") as f:
            f.write(gzip.compress(b"3.1,31\n3.2,32\n")[:-9])
        self.assertEqual(valid_length(p), size)
        self.assertEqual(len(read_text(p).splitlines()), 32)    # the tolerant reader: what is complete
        with self.assertRaises(EOFError):
            with gzip.open(p, "rt") as f:
                f.read()
        self.assertEqual(repair(self.base), [os.path.basename(w.dir)])
        self.assertEqual(os.path.getsize(p), size)
        with gzip.open(p, "rt") as f:
            self.assertEqual(len(f.read().splitlines()), 32)
        with open(os.path.join(w.dir, "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual((meta["closed"], meta["drive"]["rows"]), ("repaired", 31))
        self.assertEqual(repair(self.base), [])                 # once
        self.assertEqual(read_table(os.path.join(w.dir, "pos.csv.gz"))["lat"], [50.0] * 7)

    def test_close_and_the_next_start_repairs(self):
        w = self.writer()
        w.open(0.0, 1.7e9, {"closed": False}, {})
        w.add(0.0, "0.0,1")
        first = w.dir
        w2 = self.writer()
        w2.open(0.0, 1.7e9 + 3600, {"closed": False}, {})       # the first was never closed: repaired, kept
        with open(os.path.join(first, "meta.json")) as f:
            self.assertEqual(json.load(f)["closed"], "repaired")
        w2.add(0.0, "0.0,1")
        self.assertTrue(w2.close({"closed": True}))
        with open(os.path.join(w2.dir, "meta.json")) as f:
            self.assertEqual(json.load(f)["closed"], True)
        self.assertEqual(read_table(os.path.join(w2.dir, "samples.csv.gz")), {"t": [0.0], "a": [1.0]})

    def test_retention_and_names(self):
        os.makedirs(self.base)
        for name in ("20260101-000000", "20260102-000000", "20260103-000000"):
            os.makedirs(os.path.join(self.base, name))
            with open(os.path.join(self.base, name, "samples.csv.gz"), "wb") as f:
                f.write(b"x" * 400_000)
        w = self.writer(max_mb=1)
        w.open(0.0, 1.7e9, {"closed": False}, {})               # 1.2 MB of old drives against 1 MB: the oldest goes
        left = sorted(os.listdir(self.base))
        self.assertEqual(left, sorted(["20260102-000000", "20260103-000000", os.path.basename(w.dir)]))
        w3 = self.writer()
        w3.open(0.0, 1.7e9, {"closed": False}, {})              # the same second: another name
        self.assertEqual(os.path.basename(w3.dir), os.path.basename(w.dir) + "-1")
        # a drive opened on a stale clock is named after its true start once the clock is stepped
        w.add(1.0, "0.0,1")
        start = w.redate(50.0, 1.8e9)
        self.assertAlmostEqual(start, 1.8e9 - 50.0)
        self.assertTrue(os.path.isdir(w.dir) and w.dir != w3.dir[:-2])
        w.close({"closed": True})
        self.assertTrue(os.path.exists(os.path.join(w.dir, "samples.csv.gz")))

    def test_a_threaded_writer_writes_the_same(self):
        w = Writer({"dir": self.base, "flush_s": 0.5}, {"samples": "t,a", "pos": "t,lat"})
        w.open(0.0, 1.7e9, {"closed": False}, {})
        for k in range(20):
            w.add(0.1 * k, "%.1f,%d" % (0.1 * k, k))
        self.assertTrue(w.close({"closed": True}, timeout=5.0))
        self.assertEqual(read_table(os.path.join(w.dir, "samples.csv.gz"))["a"], [float(k) for k in range(20)])


class PlugIn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = os.path.join(self.tmp.name, "log")

    def bench(self, **cfg):
        p = DriverLog(dict({"dir": self.base, "threaded": False}, **cfg))
        return p, Bench(p)

    def test_off_by_default(self):
        self.assertIsNone(build(mapper=None).mixer.plugin("driverlog"))
        st = build(cfg={"driverlog": {"dir": self.base}}, mapper=None)
        self.assertIsNotNone(st.mixer.plugin("driverlog"))
        self.assertTrue(st.trim_road)                           # it reads nothing the trimmed `road` lacks
        self.assertFalse(os.path.exists(self.base))             # nothing on the disk before the first row
        p = DriverLog()
        b = Bench(p)
        b.feed("ego", ego(0.0))
        self.assertEqual(p.health()["state"], "idle")

    def test_rows_on_the_cars_samples(self):
        p, b = self.bench()
        vehicle = {"type": "vehicle", "ts_mono_ns": T0, "controls": {"accelerator": 0.3, "brake": False, "cruise": "off"},
                   "body": {"low_beam": True}, "motion": {}, "signals": {"accelerator": {"age_s": 0.4, "quality": "unverified"}},
                   "description": {"name": "a car"}, "feeders": [{"name": "its backend"}]}
        b.put("vehicle", vehicle)
        b.put("calib", {"type": "calib", "ts_mono_ns": T0, "pitch": -0.02, "yaw": 0.01, "height_m": 1.22, "source": "auto"})
        for k in range(50):
            t = 0.1 * k + (0.02 if k % 2 else 0.0)              # a feed at the rate: samples 80 and 120 ms apart
            b.put("lead", lead(t - 0.08))
            b.feed("ego", ego(t, 10.0))
            b.feed("ego_state", ego_state(t - 0.08))            # a camera frame: no row while the car feeds motion
        b.feed("ego", ego(4.93, 10.0))                          # a sample too soon after the last: skipped
        self.assertEqual(p.health()["rows"], 50)
        drive = p.writer.dir
        p.close()
        d = load(drive, labels=True)
        c, meta = d["columns"], d["meta"]
        self.assertEqual(len(c["t"]), 50)
        self.assertEqual(set(c["row_src"]), {"ego"})
        self.assertEqual((c["acc"][3], c["acc_q"][3], c["low_beam"][3], c["lead_d"][3]), (0.3, "unverified", 1.0, 20.0))
        self.assertAlmostEqual(c["acc_age"][10], 1.0 + 0.4, places=2)       # the topic's age and the signal's in it
        self.assertEqual(c["acc"][-1], None)                    # the topic is 4.9 s old by now: unknown
        self.assertAlmostEqual(c["lead_age"][5], 0.08, places=3)
        self.assertEqual((meta["closed"], meta["format"], meta["version"], meta["drive"]["rows"]), (True, "chris-driverlog", 1, 50))
        self.assertAlmostEqual(meta["drive"]["distance_m"], 49.2, places=1)
        self.assertEqual(meta["source"]["mode"], "replay of a recording through this stack")     # (the bench's clock)
        self.assertIn("2 a second", meta["source"]["controls"])
        self.assertEqual((meta["calibration"]["pitch"], meta["vehicle"]["feeders"]), (-0.02, ["its backend"]))
        self.assertEqual(d["schema"], json.loads(json.dumps(S.describe())))
        self.assertEqual(len(d["pos"]["lat"]), 49)              # (no estimate yet at the first row)

    def test_the_store_is_read_where_there_is_one(self):
        """On the car the controls are the vehicle input store's: every signal as fed, with its frame's time."""
        p, b = self.bench(position=False)
        vin = VehicleInput({"max_input_age_s": None, "max_input_future_s": None})
        b.mixer.services["vehicle_store"] = vin.store
        for k in range(10):
            ts = T0 + k * NS // 10
            outs, err = vin.on_message({"type": "controls", "ts_mono_ns": ts - 20_000_000, "accelerator": 0.1 * k,
                                        "brake": False, "brake_pressure": 0.0, "quality": {"brake_pressure": "uncalibrated"}}, ts)
            self.assertIsNone(err)
            vin.on_message({"type": "powertrain", "ts_mono_ns": ts - 30_000_000, "engine_on": True, "engine_rpm": 1200,
                            "soc": 0.6, "hv_power_kw": -4.5, "ev_mode": False}, ts)
            outs, err = vin.on_message({"type": "motion", "ts_mono_ns": ts, "speed_mps": 5.0, "gear": "D",
                                        "speed_display_mps": 5.6}, ts)
            self.assertIsNone(err)
            for m in outs:
                if m["type"] == "ego":
                    b.feed("ego", m)
        drive = p.writer.dir
        p.close()
        d = load(drive)
        c = d["columns"]
        self.assertEqual([round(v, 1) for v in c["acc"]], [round(0.1 * k, 1) for k in range(10)])     # every sample
        self.assertEqual(set(c["acc_age"]), {0.02})
        self.assertEqual((c["brk_p"][0], c["v_disp"][0], c["eng_rpm"][0], c["hv_kw"][0], c["ev_mode"][0], c["pt_age"][0]),
                         (0.0, 5.6, 1200.0, -4.5, 0.0, 0.03))
        self.assertIn("store", d["meta"]["source"]["controls"])
        self.assertIsNone(d["pos"])
        self.assertFalse(os.path.exists(os.path.join(drive, "pos.csv.gz")))

    def test_a_camera_alone_and_a_parked_car(self):
        p, b = self.bench()
        for k in range(40):                                     # no car feed: the frames time the rows, at the rate
            b.feed("ego_state", ego_state(0.05 * k))
        self.assertEqual(p.health()["rows"], 20)
        for k in range(100):                                    # parked: one row a second
            b.feed("ego", ego(3.0 + 0.1 * k, 0.0, gear="P"))
        self.assertEqual(p.health()["rows"], 20 + 10)
        p.reset("camera restart")
        b.feed("ego", ego(14.0, 2.0))
        drive = p.writer.dir
        p.close()
        d = load(drive, labels=True)
        self.assertEqual(d["columns"]["row_src"][:20], ["frame"] * 20)
        self.assertEqual([e["kind"] for e in d["events"]], ["reset", "start", "gear"])
        # another boot's clock: a new drive
        p2, b2 = self.bench()
        b2.feed("ego", ego(100.0))
        first = p2.writer.dir
        b2.feed("ego", ego(5.0))
        self.assertNotEqual(p2.writer.dir, first)
        with open(os.path.join(first, "meta.json")) as f:
            self.assertEqual(json.load(f)["closed"], True)
        p2.close()


class VehicleInput12(unittest.TestCase):
    def test_new_signals_are_absent_until_fed(self):
        vin = VehicleInput({"max_input_age_s": None, "max_input_future_s": None})
        vin.on_message({"type": "controls", "ts_mono_ns": T0, "brake": True}, T0)
        v = vin.vehicle_message(T0)
        self.assertNotIn("powertrain", v)                       # the topic of a 1.1 feeder is as it was
        self.assertNotIn("speed_display_mps", v["motion"])
        outs, err = vin.on_message({"type": "powertrain", "ts_mono_ns": T0, "engine_rpm": 99999}, T0)
        self.assertEqual(err, "engine_rpm out of range")
        outs, err = vin.on_message({"type": "powertrain", "ts_mono_ns": T0, "engine_on": True, "soc": 0.5,
                                    "quality": {"soc": "unverified"}}, T0)
        self.assertIsNone(err)
        vin.on_message({"type": "motion", "ts_mono_ns": T0, "speed_mps": 3.0, "speed_display_mps": 3.4}, T0)
        v = vin.vehicle_message(T0)
        self.assertEqual(v["powertrain"], {"engine_on": True, "soc": 0.5})
        self.assertEqual((v["motion"]["speed_display_mps"], v["signals"]["soc"]["quality"]), (3.4, "unverified"))
        self.assertNotIn("speed_display_mps", vin.ego)          # not an input of the estimator


class Convert(unittest.TestCase):
    def test_a_recorder_session(self):
        import driverlog_convert as conv
        with tempfile.TemporaryDirectory() as tmp:
            sess = os.path.join(tmp, "20261201-120000")
            os.makedirs(sess)
            with open(os.path.join(ROOT, "tests", "data", "road_raw_vision.jsonl")) as f:
                base_road = json.loads(f.readline())
            real0 = 1_796_000_000 * NS
            with gzip.open(os.path.join(sess, "messages.jsonl.gz"), "wt") as f:
                def put(m, t):
                    m = dict(m, ts_mono_ns=T0 + int(t * NS), ts_real_ns=real0 + int(t * NS))
                    f.write(json.dumps(m) + "\n")
                seq = 0
                for k in range(120):                            # 6 s: frames at 20 Hz, the car at 10
                    t = 0.05 * k
                    seq += 1
                    put(dict(base_road, seq=seq), t)
                    if k % 2 == 0:
                        put({"type": "ego", "seq": k, "api": 1, "speed_mps": 8.0, "gear": "D", "reverse": False,
                             "standstill": False, "wheel_speeds_mps": [8.0] * 4, "yaw_rate_rps": 0.0,
                             "yaw_source": "yaw_rate", "turn_signal": None, "source": "vehicle", "tag": "test",
                             "steering_wheel_deg": 1.5, "accel_long_mps2": 0.1, "accel_lat_mps2": 0.0}, t + 0.01)
                    if k % 10 == 0:
                        put({"type": "vehicle", "api": 1, "present": True, "motion": {},
                             "controls": {"accelerator": 0.2, "brake": False, "cruise": "off"}, "body": {},
                             "signals": {"accelerator": {"age_s": 0.1, "quality": "unverified"}},
                             "description": {"name": "a car"}, "feeders": []}, t + 0.02)
                    put({"type": "radar", "objects": []}, t)       # an output of the day: not replayed
            km, wall = conv.session_km(sess)
            self.assertAlmostEqual(km, 8.0 * 5.9 / 1000.0, places=3)
            out = os.path.join(tmp, "out")
            meta = conv.convert(sess, out)
            self.assertEqual(meta["_inputs"], 120 + 60 + 12)
            d = load(meta["_dir"], labels=True)
            c = d["columns"]
            self.assertEqual(len(c["t"]), 60)
            self.assertEqual((c["v"][5], c["gear"][5], c["acc"][5], c["row_src"][5]), (8.0, "D", 0.2, "ego"))
            self.assertIsNotNone(c["v_est"][-1])                # the stack ran: the estimator, the lead tracker
            self.assertIsNotNone(c["ok"][-1])
            self.assertIsNotNone(c["m_d"][-1])
            m = d["meta"]
            self.assertTrue(m["closed"])
            self.assertIn("20261201-120000", m["source"]["note"])
            self.assertIn("2 a second", m["source"]["controls"])
            self.assertAlmostEqual(m["drive"]["distance_m"], 8.0 * 5.9, places=0)
            self.assertEqual(os.path.basename(meta["_dir"]),
                             __import__("time").strftime("%Y%m%d-%H%M%S", __import__("time").localtime(real0 / NS + 0.01)))
            # a session nobody drove in is skipped
            r = conv._one((sess, dict(out=out, pack=None, config_dir=None, cfg=[], min_km=5.0, position=True)))
            self.assertIn("skipped", r)


if __name__ == "__main__":
    unittest.main()
