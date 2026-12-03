"""What the stack leaves out under load (plugins/common.py `Shed`, `Pace.max_hz`) and the knobs that lower a rate
(`view.radar.around_hz`, `radar.scans_per_frame`, `integrator.tables_hz`, `recorder.level`): all off in the defaults.

What is frozen here: the defaults (nothing is shed, no service is wired, every rate as before), the levels' order
and hysteresis on a made-up load, what each level sets, and that each box follows the value it is given."""
import gzip
import json
import os
import tempfile
import unittest

from chris_integrator.io import recorder as recorder_mod
from chris_integrator.mixer import MessageClock
from chris_integrator.plugins.common import Pace, Shed
from chris_integrator.radar.box import CFG as RADAR_CFG
from chris_integrator.stack import build
from chris_integrator.trackers.roadusers_view import RADAR_CFG as VIEW_RADAR_CFG

NS = 1_000_000_000


def radar(t, objects=()):
    return {"type": "radar", "ts_mono_ns": int(round(t * NS)), "objects": list(objects), "ego": {"ground_frame": 0}}


def hot(i=1):
    return {"id": i, "state": "confirmed", "flags": ["in_path"], "ttc_s": 2.0, "p_threat": 0.5}


class Defaults(unittest.TestCase):
    def test_nothing_is_shed_and_no_rate_is_lowered_by_default(self):
        self.assertEqual(Shed.DEFAULT_CFG["mode"], "off")
        self.assertEqual(Pace.DEFAULT_CFG["max_hz"], 0.0)
        self.assertEqual(RADAR_CFG["scans_per_frame"], 0)
        self.assertEqual(VIEW_RADAR_CFG["around_hz"], 0.0)
        self.assertEqual(recorder_mod.DEFAULTS["level"], 3)
        st = build(mapper=None, clock=MessageClock())
        self.assertNotIn("shed", st.mixer.services)
        self.assertIsNone(st.shed)
        self.assertIsNone(st.mixer.services["pace"].shed)
        self.assertEqual(st.mixer.plugin("estimator").integ.cfg["tables_hz"], 5.0)

    def test_fixed_and_auto_are_wired(self):
        st = build(cfg={"shed": {"mode": "fixed", "level": 2}}, mapper=None, clock=MessageClock())
        sh = st.mixer.services["shed"]
        self.assertEqual(sh.level, 2)
        self.assertIsNone(st.shed)                           # a fixed level needs no measurement
        self.assertIs(st.mixer.services["pace"].shed, sh)
        st = build(cfg={"shed": {"mode": "auto"}}, mapper=None, clock=MessageClock())
        self.assertIs(st.shed, st.mixer.services["shed"])
        self.assertEqual(st.shed.level, 0)


class Levels(unittest.TestCase):
    def test_what_each_level_sets_in_order(self):
        s = Shed({"mode": "fixed", "level": 1})
        self.assertEqual((s.get("recorder.thin"), s.get("view.around_hz")), (0.5, 10.0))
        self.assertIsNone(s.get("pace.max_hz"))
        self.assertEqual(s.get("radar.rate_hz", 20.0), 20.0)
        s = Shed({"mode": "fixed", "level": 2})
        self.assertEqual((s.get("recorder.thin"), s.get("pace.idle_hz"), s.get("pace.max_hz")), (0.5, 5.0, 10.0))
        self.assertIsNone(s.get("estimator.tick_silent_s"))     # (a key a level may set; not in the defaults)
        self.assertIsNone(s.get("radar.rate_hz"))
        s = Shed({"mode": "fixed", "level": 3})
        self.assertEqual((s.get("pace.max_hz"), s.get("pace.idle_hz"), s.get("view.hz")), (6.0, 5.0, 10.0))
        self.assertIsNone(s.get("radar.rate_hz"))               # (the radar's own rate: the last level only)
        s = Shed({"mode": "fixed", "level": 4})
        self.assertEqual((s.get("pace.max_hz"), s.get("view.hz"), s.get("radar.rate_hz")), (6.0, 10.0, 10.0))
        self.assertEqual(Shed({"mode": "fixed", "level": 9}).level, 4)
        s = Shed({"mode": "fixed", "level": 2, "levels": {"2": {"pace.max_hz": 7.5}}})       # a level's value replaced
        self.assertEqual((s.get("pace.max_hz"), s.get("pace.idle_hz")), (7.5, 5.0))

    @staticmethod
    def feed(s, t0, seconds, load, hz=40):
        """`seconds` of messages from bus time t0, each costing load / hz; the levels seen."""
        seen = []
        for k in range(int(seconds * hz)):
            s.work(load / hz, t0 + (k + 1) / hz)
            seen.append(s.level)
        return seen

    def test_auto_follows_the_load_up_at_once_and_down_after_a_hold(self):
        s = Shed({"mode": "auto"})
        self.assertEqual(set(self.feed(s, 0.0, 10.0, 0.5)), {0})
        up = self.feed(s, 10.0, 4.0, 0.85)                  # over the second mark: level 2 as soon as the window says so
        self.assertEqual(up[-1], 2)
        self.assertNotIn(3, up)
        self.assertLess(up.index(2) / 40.0, 2.5)
        self.assertEqual(self.feed(s, 14.0, 4.0, 0.95)[-1], 3)
        self.assertEqual(self.feed(s, 18.0, 4.0, 1.0)[-1], 4)
        self.feed(s, 22.0, 6.0, 0.80)                       # under the last mark by more than `down`: back to 3
        # between a level's mark and `down` under it: held
        self.assertEqual(set(self.feed(s, 28.0, 10.0, 0.80)[120:]), {3})
        # well under: one level at a time, each after hold_s
        down = self.feed(s, 38.0, 20.0, 0.3)
        self.assertEqual(down[-1], 0)
        self.assertEqual([lv for k, lv in enumerate(down) if k == 0 or lv != down[k - 1]], [3, 2, 1, 0])
        for a in (3, 2):
            self.assertGreaterEqual((down.index(a - 1) - down.index(a)) / 40.0, 2.9)
        h = s.health()
        self.assertEqual((h["max_level"], h["level"], h["mode"]), (4, 0, "auto"))
        self.assertGreater(h["s_at_level"][3], 10.0)

    def test_a_clock_that_goes_back_starts_the_load_anew(self):
        s = Shed({"mode": "auto"})
        self.feed(s, 100.0, 5.0, 0.95)
        self.assertEqual(s.level, 3)
        s.work(0.001, 5.0)                                   # a replay's next session
        self.assertEqual(len(s._work), 1)


class PaceUnderLoad(unittest.TestCase):
    def test_max_hz_caps_the_looks_also_while_something_matters(self):
        msgs = [radar(0.05 * k, [hot()]) for k in range(41)]
        p = Pace()
        self.assertEqual(len([m for m in msgs if p.due(m)]), 41)             # hot: every message
        p = Pace({"max_hz": 10.0})
        got = [m["ts_mono_ns"] for m in msgs if p.due(m)]
        self.assertEqual(got, [int(round(0.05 * k * NS)) for k in range(0, 41, 2)])
        self.assertEqual(p.stats["capped"], 20)
        # the road model's 13 a second with a vehicle sample between the frames: every second frame
        ts = sorted([0.077 * k for k in range(27)] + [0.077 * k + 0.04 for k in range(27)])
        p = Pace({"max_hz": 10.0})
        got = [m["ts_mono_ns"] for m in (radar(t, [hot()]) for t in ts) if p.due(m)]
        gaps = [(b - a) / NS for a, b in zip(got, got[1:])]
        self.assertTrue(all(0.089 < g <= 0.155 for g in gaps), gaps)

    def test_a_new_object_under_the_cap_is_seen_by_the_next_look(self):
        p = Pace({"max_hz": 10.0})
        self.assertTrue(p.due(radar(0.0)))
        self.assertFalse(p.due(radar(0.05, [hot(7)])))       # capped
        self.assertTrue(p.due(radar(0.10, [hot(7)])))
        self.assertFalse(p.due(radar(0.15, [hot(7)])))

    def test_the_shed_level_sets_the_pace(self):
        quiet = [radar(0.077 * k) for k in range(40)]        # 13 a second, nothing that could matter
        p = Pace(shed=Shed({"mode": "fixed", "level": 1}))
        self.assertEqual(len([m for m in quiet if p.due(m)]), 40)            # level 1 leaves the pace alone
        p = Pace(shed=Shed({"mode": "fixed", "level": 2}))
        self.assertEqual(len([m for m in quiet if p.due(m)]), 20)            # 5 a second idle: every second of 13
        p = Pace({"mode": "full"}, shed=Shed({"mode": "fixed", "level": 2}))
        self.assertEqual(len([m for m in quiet if p.due(m)]), 20)            # also a stack told to look at everything
        sh = Shed({"mode": "auto"})
        p = Pace(shed=sh)
        self.assertEqual(len([m for m in quiet if p.due(m)]), 40)            # auto at level 0: as without


class Boxes(unittest.TestCase):
    def test_recorder_level_and_thinning(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = [0.0]
            r = recorder_mod.Recorder({"dir": tmp, "level": 1, "radar_hz": 5.0}, clock=lambda: t[0], wall=lambda: 1.7e9)
            n = 0
            for k in range(100):
                t[0] = 0.05 * k
                if k == 50:
                    r.thin = 0.5                             # the shedding's word from here
                r.on_message("radar", json.dumps({"type": "radar", "seq": k}))
            r.close()
            path = os.path.join(tmp, os.listdir(tmp)[0], "messages.jsonl.gz")
            with gzip.open(path, "rt") as f:
                seqs = [json.loads(ln)["seq"] for ln in f]
            first, second = [s for s in seqs if s < 50], [s for s in seqs if s >= 50]
            self.assertEqual(len(first), 13)                 # 5 a second over 2.5 s
            self.assertIn(len(second), (6, 7))               # half of it
            self.assertEqual(recorder_mod.Recorder({"dir": tmp}).cfg["level"], 3)

    def test_the_estimator_ticks_later_under_load(self):
        from chris_integrator.core.integrator import Integrator
        I = Integrator({})
        I.now, I.last_frame_t = 10.5, 10.0
        self.assertTrue(I.camera_silent())                   # 0.5 s without a frame: silent by the default 0.3
        self.assertFalse(I.camera_silent(1.0))               # not by the shedding's 1 s
        I.now = 11.2
        self.assertTrue(I.camera_silent(1.0))

    def test_scans_per_frame_takes_the_newest_of_each_source(self):
        from chris_integrator.radar import Radar
        seen = []
        for cap, want in ((0, [1.0, 1.1, 1.2, 1.05]), (1, [1.2, 1.05]), (2, [1.1, 1.2, 1.05])):
            b = Radar({"scans_per_frame": cap})
            del seen[:]
            b.tracker.process = lambda src, t, sensor, dets: seen.append((t, src))
            b.queue = [(1.0, "a", None, []), (1.1, "a", None, []), (1.2, "a", None, []), (1.05, "b", None, []), (2.0, "a", None, [])]
            b._drain(1.5)
            self.assertEqual(sorted(t for t, _ in seen), sorted(want), cap)
            self.assertEqual([t for t, _ in seen], sorted(t for t, _ in seen))          # in time order
            self.assertEqual(b.dropped, 4 - len(want))
            self.assertEqual([q[0] for q in b.queue], [2.0])


if __name__ == "__main__":
    unittest.main()
