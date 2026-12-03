"""Warnings that came later (docs/RADAR.md, section 18).

`hold_boxed`: in a pass that has the lead's box, an object the lead holds is not excused for having none (the story
"the box is a new object's" was 1 / (1 - p_d) too likely with `lead_hold`). `seen_primary`: the record of an object's
sightings is its primary's. `lead_v_wait`: a frame of the lead's speed that jumps is not read until the frames after
it say whether it is a glitch or the network's own step. Fixtures at the radar box."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from chris_integrator.radar import Radar  # noqa: E402
from chris_integrator.radar import tracker as TK  # noqa: E402
from tests import test_radar_leadspeed as LS  # noqa: E402
from tests.test_radar_stale import CAL, NS  # noqa: E402

LEAD = {"in_lead": True}
HELD = dict(LEAD, lead_hold=True, pd_yield=True)
V = 9.0


def road(t, x, v_lead, v_ego, sx, sv, y=0.0):
    return {"type": "road", "ts_mono_ns": int(t * NS), "valid": True, "pose": {"vx": v_ego},
            "leads": [{"prob": 0.99, "x": [x], "y": [y], "v": [v_lead], "x_std": [sx], "y_std": [0.2], "v_std": [sv]}]}


def lost_and_back(cfg, T=8.0, dec=2.5, tap=None):
    """The car follows a lead 20 m ahead at 9 m/s. Boxes every 0.2 s for 4 s, then none for 3 s; the lead brakes from
    5.5 s on at `dec`, and the road model has not seen it (its lead as it was at 4 s, stated to 4 m and 2 m/s). At 7 s
    the lead's box is back, where the lead now is. tap(tracker, t): called after the scan of that box. Returns
    [(s, the true distance, the message's objects in the lane)] and the box."""
    rd = Radar({"tracker": cfg})
    rd.on_calib(CAL)
    if tap is not None:
        orig = rd.tracker.process

        def process(src, t, sensor, dets):
            orig(src, t, sensor, dets)
            if sensor.kind == "camera_boxes" and abs(t - 37.0) < 1e-6:
                tap(rd.tracker, t)
        rd.tracker.process = process
    x, vl, xs, out = 20.0, V, None, []
    for i in range(int(T * 20)):
        s, t = i * 0.05, 30.0 + i * 0.05
        if s >= 5.5:
            vl = max(0.0, vl - dec * 0.05)
        gap = 4.0 <= s < 7.0
        rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": V, "yaw_rate_rps": 0.0, "standstill": False})
        if gap:
            xs = x if xs is None else xs
            rd.on_road(road(t, xs, V, V, 4.0, 2.0))
        else:
            rd.on_road(road(t, x, vl, V, 0.09 * x, 0.3))
        if i % 4 == 0 and not gap:
            rd.on_road_users(LS.box(t, x))
        out.append((s, x, [o for o in rd.frame(int(t * NS))["objects"] if abs(o["y_m"]) < 1.5]))
        x += (vl - V) * 0.05
    return out, rd


def its_own(cfg):
    """P(the box of 7 s was the lead's object's) over that object's stories, right after its scan."""
    res = {}

    def tap(tr, t):
        o = min(tr.objects, key=lambda q: q.id)
        A = tr.store.a
        res["p"] = sum(w for r, w in tr.hyp.leaves(o.h) if abs(A[r, TK._MO + TK.M_THIT] - t) < 1e-6)
    lost_and_back(cfg, T=7.1, tap=tap)
    return res["p"]


class Knobs(unittest.TestCase):
    def test_the_knobs_are_off(self):
        self.assertIs(TK.CFG["hold_boxed"], False)
        self.assertIs(TK.CFG["seen_primary"], False)
        self.assertEqual(TK.CFG["lead_v_wait"], 0)


class HoldBoxed(unittest.TestCase):
    def test_the_leads_box_in_the_pass(self):
        rd = Radar({"tracker": dict(HELD, hold_boxed=True)})
        rd.on_calib(CAL)
        b = rd
        while not hasattr(b, "_lead_box"):
            b = b.box
        t = 30.0
        rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": V, "yaw_rate_rps": 0.0, "standstill": False})
        self.assertIsNone(b._lead_box(t, None, LS.box(t, 20.0)["objects"]))          # no lead has said anything
        rd.on_road(road(t, 20.0, V, V, 1.8, 0.3))
        self.assertIs(b._lead_box(t, None, LS.box(t, 20.0)["objects"]), True)
        self.assertIs(b._lead_box(t, None, []), False)
        self.assertIs(b._lead_box(t, None, LS.box(t, 20.0, w=0.5)["objects"]), False)   # not a vehicle's width there
        rd.on_road(road(t, 20.0, V, V, 1.8, 0.3, y=4.0))                              # the lead is beside the box
        self.assertIs(b._lead_box(t, None, LS.box(t, 20.0)["objects"]), False)
        self.assertIsNone(b._lead_box(t + 0.5, None, LS.box(t, 20.0)["objects"]))    # the lead is old

    def test_a_held_object_is_not_excused_in_a_pass_that_boxed_the_lead(self):
        base, held, boxed = its_own(LEAD), its_own(HELD), its_own(dict(HELD, hold_boxed=True))
        self.assertLess(held, base - 1e-4)               # the hold made "it is a new object's" likelier ...
        self.assertAlmostEqual(boxed, base, places=9)    # ... and in this pass there is nothing to excuse

    def test_the_hold_holds_as_before_where_the_lead_has_no_box(self):
        # (tests/test_radar_weak.py LeadHold's fixture: the boxes end, the lead stays)
        from tests.test_radar_weak import ahead, stand
        a, _ = stand(dict(LEAD, lead_hold=True), 20.0, first=lambda s: s < 12.0, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        b, _ = stand(dict(LEAD, lead_hold=True, hold_boxed=True), 20.0, first=lambda s: s < 12.0, lead=lambda s: 0.99, x=4.0,
                     x0=20.0, cut=True)
        o = ahead(b[-1][1], 4.0)
        self.assertIsNotNone(o)
        self.assertEqual(o["state"], "coast")
        self.assertEqual([(s, [(q["id"], q["state"], q["x_m"], q["exist"]) for q in objs]) for s, objs in a[250:]],
                         [(s, [(q["id"], q["state"], q["x_m"], q["exist"]) for q in objs]) for s, objs in b[250:]])


class SeenPrimary(unittest.TestCase):
    def settled(self, cfg, T=3.5):
        out, rd = lost_and_back(cfg, T=T)
        tr = rd.tracker
        return tr, min(tr.objects, key=lambda q: q.id), 30.0 + T - 0.05

    def test_the_boxes_record_follows_the_primary(self):
        tr, o, t = self.settled(dict(LEAD, seen_primary=True))
        th = float(tr.store.a[o.slot, TK._MO + TK.M_THIT])
        self.assertAlmostEqual(o.last_seen["cam"], th)
        o.last_seen["cam"] = th - 3.0                    # the record of a story in which the last boxes were not its own
        o.low_run = 2
        tr._seen_primary([o], t)
        self.assertAlmostEqual(o.last_seen["cam"], th)
        self.assertEqual(o.low_run, 0)
        o.last_seen["cam"] = th + 0.2                    # ... and of one in which a box was that the primary has not
        tr._seen_primary([o], t)
        self.assertAlmostEqual(o.last_seen["cam"], th)

    def test_the_leads_record_follows_a_return_the_primary_has(self):
        tr, o, t = self.settled(dict(LEAD, seen_primary=True), T=4.5)       # (the boxes ended at 4 s)
        m = tr.store.a[o.slot]
        self.assertEqual(float(m[TK._MO + TK.M_SRC]), float(tr.src_code["lead"]))    # (its last was the lead's return)
        was = o.last_seen["lead"]
        del o.last_seen["lead"]
        o.sources.discard("lead")
        o.velocity_seen = False
        tr._seen_primary([o], t)
        self.assertAlmostEqual(o.last_seen["lead"], was)
        self.assertIn("lead", o.sources)
        self.assertTrue(o.velocity_seen)

    def test_where_the_record_is_the_primarys_nothing_changes(self):
        a, _ = lost_and_back(LEAD, T=6.0)
        b, _ = lost_and_back(dict(LEAD, seen_primary=True), T=6.0)
        self.assertEqual([objs for _, _, objs in a], [objs for _, _, objs in b])


def lead_v(s):                   # the lead brakes at 4 m/s^2 for a second, from 9 s
    return LS.V if s < 9.0 else max(LS.V - 4.0, LS.V - 4.0 * (s - 9.0))


def says_late(s, v):             # ... and the road model says so from 10 s on: a step of 4 m/s in one frame, that stays
    return LS.V if s < 10.0 else v


def glitch(s, v):                # two frames at 0.3 m/s, then as before
    return 0.3 if 9.999 < s < 10.07 else v


def no_boxes(s):
    return 4 if s < 8.0 else 10 ** 6


class LeadWait(unittest.TestCase):
    def follow(self, cfg, says, lv=None):
        return LS.follow(cfg, T=12.0, lead_v=lv, lead_says=says, cut=True, box_every=no_boxes)

    def test_a_glitch_is_not_read(self):
        out = self.follow(dict(LS.JUMP, lead_v_wait=3), glitch)
        seen = [o for s, _, o in out if 9.9 <= s <= 11.5]
        self.assertTrue(all(o is not None for o in seen))
        self.assertGreater(min(o["vx_mps"] for o in seen), LS.V - 0.3)
        self.assertLess(max(o["seen"]["lead"] for o in seen), 0.4)           # (and the tracker is not kept without)

    def test_a_step_that_stays_is_read_when_three_frames_have_said_it(self):
        def at(cfg):
            out = self.follow(cfg, says_late, lead_v)
            return next(s for s, vl, o in out if s >= 10.0 and o is not None and abs(o["vx_mps"] - vl) < 1.0)
        jump, wait = at(LS.JUMP), at(dict(LS.JUMP, lead_v_wait=3))
        self.assertLessEqual(wait, 10.0 + 0.3 + 1e-6)    # three frames (0.1 s), the next message, the frame after
        self.assertLessEqual(wait, jump)

    def test_frames_that_do_not_settle_are_read_after_the_wait(self):
        def hop(s, v):                                   # from 10 s on every frame 3 m/s off the one before
            return v if s < 10.0 else v - 3.0 * (int(round(s * 20)) % 2)
        out = self.follow(dict(LS.JUMP, lead_v_wait=3), hop)
        ages = [o["seen"]["lead"] for s, _, o in out if 10.0 <= s <= 11.5 and o is not None]
        self.assertTrue(ages)
        self.assertLess(max(ages), 0.3 + 0.2 + 0.11)     # lead_v_wait_s, a return every 0.2 s, a frame

    def test_off_it_is_lead_v_jump(self):
        a = self.follow(LS.JUMP, says_late, lead_v)
        b = self.follow(dict(LS.JUMP, lead_v_wait=0), says_late, lead_v)
        self.assertEqual([o for _, _, o in a], [o for _, _, o in b])


if __name__ == "__main__":
    unittest.main()
