"""The speed of the tracked vehicle ahead must not dip for a sample (docs/RADAR.md, section 16). Fixtures at the radar
box of the two causes found on the recorded drives of 1 December 2026: a frame of the road model's lead whose speed
is off by metres a second (18:11:57), and a lamp pair found on other blobs than the pair before it, its change read
as a scale rate (17:56:18). With the knobs off both dips are there (the fixtures hold the cause); with them on the
speed holds, and a lead that really brakes is followed as fast as before."""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from chris_integrator.radar import Radar  # noqa: E402
from chris_integrator.radar import tracker as TK  # noqa: E402
from tests.test_radar_stale import CAL, CX, CY, F_PX, HC, NS, VIEW_BOTTOM  # noqa: E402

LEAD = {"in_lead": True}
JUMP = {"in_lead": True, "lead_v_jump": 10.0}
LAMP = {"in_lead": True, "in_lamp_size": True}
RATE = {"in_lead": True, "in_lamp_size": True, "lamp_rate_floor": 0.04}
V = 8.0                          # the car and the lead


def road(t, x, v_lead, v_ego, sv=0.3):
    return {"type": "road", "ts_mono_ns": int(t * NS), "valid": True, "pose": {"vx": v_ego},
            "leads": [{"prob": 0.99, "x": [x], "y": [0.0], "v": [v_lead], "x_std": [0.09 * x], "y_std": [0.2], "v_std": [sv]}]}


def box(t, x, sep=None, w=1.8, h=1.5, cut=False):
    """The lead's box x m ahead (its near face); cut: the view ends at VIEW_BOTTOM (a box that reaches below it is cut
    there and has no range of its own), else it reaches the road at the wheels; sep: a lamp pair that far apart (m on
    the vehicle)."""
    u, hw = CX, 0.5 * F_PX * w / x
    top, bot = CY + F_PX * (HC - h) / x, CY + F_PX * HC / x
    o = {"class": "car", "class_conf": 0.8, "bearing_deg": 0.0, "bearing_std_deg": 0.3}
    if cut and bot > VIEW_BOTTOM:
        o.update(box=[u - hw, top, u + hw, VIEW_BOTTOM], clip="b", range_m=None)
        bot = VIEW_BOTTOM
    else:
        o.update(box=[u - hw, top, u + hw, bot], range_m=x, range_std_m=0.05 * x)
    if sep is not None:
        px = F_PX * sep / x
        yl = top + 0.4 * (bot - top)
        o["lamps"] = {"c": "red", "l": [u - 0.5 * px, yl], "r": [u + 0.5 * px, yl], "sep": px, "sep_std": math.hypot(0.35, 0.02 * px)}
    cov = {"bearing_min_deg": -33, "bearing_max_deg": 33, "ground_min_m": round(F_PX * HC / (VIEW_BOTTOM + (0.0 if cut else 200.0) - CY), 2)}
    return {"type": "road_users", "sensor": "cam", "ts_mono_ns": int(t * NS), "objects": [o], "coverage": cov}


def follow(cfg, T=14.0, x0=18.0, lead_v=None, lead_says=None, sep=None, feed=True, box_every=4, cut=False):
    """The radar box over T s at 20 Hz behind a lead x0 m ahead, both at V (lead_v(s): the lead's speed). The lead's
    box every 0.2 s (sep(s): its lamp pair's separation in m, or None); the road model's lead every frame (lead_says(s,
    the true speed): the speed it reports). Returns [(s, the lead's true speed, the object nearest the lead or None)]."""
    rd = Radar({"tracker": cfg})
    rd.on_calib(CAL)
    out, x = [], x0
    for i in range(int(T * 20)):
        s, t = i * 0.05, 30.0 + i * 0.05
        vl = lead_v(s) if lead_v else V
        rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": V, "yaw_rate_rps": 0.0, "standstill": False})
        if feed:
            rd.on_road(road(t, x, lead_says(s, vl) if lead_says else vl, V))
        if i % (box_every(s) if callable(box_every) else box_every) == 0:
            rd.on_road_users(box(t, x, sep(s) if sep else None, cut=cut))
        objs = [o for o in rd.frame(int(t * NS))["objects"] if abs(o["y_m"]) < 1.5 and abs(o["x_m"] - x) < 5.0]
        out.append((s, vl, min(objs, key=lambda o: abs(o["x_m"] - x)) if objs else None))
        x += (vl - V) * 0.05
    return out


def speeds(out, s0, s1):
    return [o["vx_mps"] for s, _, o in out if s0 <= s <= s1 and o is not None]


def one_frame_off(s, v):         # the frame the tracker reads at 10.0 s, and the one after it
    return 0.3 if 9.999 < s < 10.07 else v


def other_blobs(s):              # the pair of 10.0 s is found on other blobs: 1.19 times as far apart
    return 1.2 * (1.19 if 9.999 < s < 10.01 else 1.0)


class Off(unittest.TestCase):
    def test_the_knobs_are_off(self):
        self.assertEqual(TK.CFG["lead_v_jump"], 0.0)
        self.assertEqual(TK.CFG["lamp_rate_floor"], 0.0)

    def test_the_floor_without_the_lamp_ruler_is_nothing(self):
        a = follow({"lamp_rate_floor": 0.04}, 11.0, sep=other_blobs, feed=False)
        b = follow({}, 11.0, sep=other_blobs, feed=False)
        self.assertEqual(a, b)


class LeadFrame(unittest.TestCase):
    """A frame of the road model's lead says 0.3 m/s of a lead that drives at 8, with the sigma of any frame."""

    def test_the_dip_is_there_without_the_knob(self):
        out = follow(LEAD, lead_says=one_frame_off)
        self.assertGreater(min(speeds(out, 8.0, 9.9)), 7.3)
        self.assertLess(min(speeds(out, 10.0, 10.6)), 4.0)

    def test_the_speed_holds(self):
        out = follow(JUMP, lead_says=one_frame_off)
        v = speeds(out, 10.0, 11.0)
        self.assertGreater(len(v), 15)
        self.assertGreater(min(v), 7.3)
        self.assertTrue(all(o["p_stationary"] < 0.2 for s, _, o in out if 10.0 <= s <= 11.0 and o is not None))

    def test_a_steady_lead_is_read_as_before(self):
        a, b = follow(LEAD), follow(JUMP)
        self.assertEqual(a, b)

    def test_a_lead_that_brakes_is_followed_as_fast(self):
        def brakes(s):
            return max(0.0, V - 4.0 * max(0.0, s - 10.0))

        def delay(out, drop):
            return next(s for s, _, o in out if s > 10.0 and o is not None and o["vx_mps"] < V - drop) - 10.0
        a, b = follow(LEAD, 13.0, x0=30.0, lead_v=brakes), follow(JUMP, 13.0, x0=30.0, lead_v=brakes)
        for drop in (1.0, 2.0, 4.0):
            self.assertLessEqual(delay(b, drop), delay(a, drop) + 1e-9)
            self.assertLess(delay(b, drop), drop / 4.0 + 0.45)

    def test_a_lead_that_brakes_hard(self):
        def brakes(s):
            return max(0.0, V - 8.0 * max(0.0, s - 10.0))
        a, b = follow(LEAD, 12.0, x0=30.0, lead_v=brakes), follow(JUMP, 12.0, x0=30.0, lead_v=brakes)
        da = next(s for s, _, o in a if s > 10.0 and o is not None and o["vx_mps"] < V - 2.0)
        db = next(s for s, _, o in b if s > 10.0 and o is not None and o["vx_mps"] < V - 2.0)
        self.assertLessEqual(db, da + 0.051)


class LampPair(unittest.TestCase):
    """A lamp pair found on other blobs than the pair before it: 19 % further apart in a box that is as wide as it
    was (17:56:18: ln(separation) -2.015 -> -1.761 in 1.03 s, 0.17 more than the range's change accounts for, the box
    width 0.227 -> 0.241 rad). As there: the lead
    8 m ahead, its boxes cut at the bottom of the view and a second apart, its range the road model's (the car closes
    from 18 m, where the boxes are whole, in the first four seconds)."""
    KW = dict(x0=18.0, lead_v=lambda s: V - 2.5 if s < 4.0 else V, box_every=lambda s: 4 if s < 5.0 else 20, cut=True)

    @staticmethod
    def jump(out):
        """The largest step of the lead's speed off its level before the odd pair, until a second after the next."""
        before = speeds(out, 8.0, 9.9)
        level = sum(before) / len(before)
        v = speeds(out, 10.0, 11.5)
        return max(abs(q - level) for q in v), max(before) - min(before), len(v)

    def test_the_jump_is_there_without_the_knob(self):
        # (which of the two changes is taken, into the odd pair or out of it, is the hypotheses' affair)
        j, spread, _ = self.jump(follow(LAMP, sep=other_blobs, **self.KW))
        self.assertLess(spread, 0.3)
        self.assertGreater(j, 0.6)

    def test_the_speed_holds(self):
        j, spread, n = self.jump(follow(RATE, sep=other_blobs, **self.KW))
        self.assertGreater(n, 25)
        self.assertLess(j, 0.25)

    def test_a_steady_pair_still_says_how_the_range_changes(self):
        # a lead that brakes at 3 m/s^2 with the same two lamps in every box: the speed is followed no later
        def brakes(s):
            return V - 2.5 if s < 4.0 else max(0.0, V - 3.0 * max(0.0, s - 10.0))
        a = follow(LAMP, 12.0, lead_v=brakes, sep=lambda s: 1.2, box_every=4, cut=True)
        b = follow(RATE, 12.0, lead_v=brakes, sep=lambda s: 1.2, box_every=4, cut=True)
        da = next(s for s, _, o in a if s > 10.0 and o is not None and o["vx_mps"] < V - 1.0)
        db = next(s for s, _, o in b if s > 10.0 and o is not None and o["vx_mps"] < V - 1.0)
        self.assertLessEqual(db, da + 1e-9)


class Doubt(unittest.TestCase):
    """The object is put out as its primary, the leaf of the best story. A frame of the lead that says 1.2 m/s of a lead
    at 8: the story in which the object took it ("it stands") and the one in which it was another vehicle's are about
    as probable as each other (18:11:57: 0.44 against 0.39), and the message has the first one's speed, to 0.05 m/s."""

    @staticmethod
    def says(s, v):
        return 1.2 if 9.999 < s < 10.07 else v

    def test_the_knob_is_off(self):
        self.assertIs(TK.CFG["out_doubt"], False)

    def test_one_story_of_two_is_put_out_as_sure(self):
        out = follow(LEAD, lead_says=self.says)
        o = next(o for s, _, o in out if 10.0 <= s < 10.04)
        self.assertGreater(o["hyp"], 1)
        self.assertLess(o["vx_mps"], 1.0)
        self.assertLess(o["std"][2], 0.5)
        self.assertGreater(o["p_stationary"], 0.95)

    def test_the_other_stories_are_in_the_sigma(self):
        a, b = follow(LEAD, lead_says=self.says), follow(dict(LEAD, out_doubt=True), lead_says=self.says)
        o = next(o for s, _, o in b if 10.0 <= s < 10.04)
        self.assertGreater(o["std"][2], 1.5)                           # (beyond what the predictor's v_track takes as it is)
        self.assertTrue(0.3 < o["p_stationary"] < 0.7, o["p_stationary"])
        # nothing else of the message changes, and the sigma is never smaller
        for (_, _, p), (_, _, q) in zip(a, b):
            self.assertEqual(p is None, q is None)
            if p is not None:
                self.assertEqual({k: v for k, v in p.items() if k not in ("std", "p_stationary")},
                                 {k: v for k, v in q.items() if k not in ("std", "p_stationary")})
                self.assertEqual(p["std"][:2], q["std"][:2])
                self.assertGreaterEqual(q["std"][2], p["std"][2])
                self.assertGreaterEqual(q["std"][3], p["std"][3])

    def test_where_the_stories_agree_the_sigma_is_what_it_was(self):
        a, b = follow(LEAD), follow(dict(LEAD, out_doubt=True))
        d = [q["std"][2] - p["std"][2] for (s, _, p), (_, _, q) in zip(a, b) if s > 6.0 and p is not None]
        self.assertGreater(len(d), 100)
        self.assertLess(max(d), 0.05)


class Simulator(unittest.TestCase):
    def test_off_the_streams_are_what_they_were(self):
        from chris_integrator.sim import roaduser_sim as rs
        self.assertEqual(rs.LEAD_REAL["v_jump_every_s"], 0.0)
        self.assertIsNone(rs.DET_DAY["lamp_unsteady"])
        self.assertNotIn("lamp_unsteady", rs.det_params_arg("detin_pose_scale+lead"))
        self.assertIs(rs.det_params_arg("detin_pose_scale+lead")["world"]["lead_real"], True)

    def test_the_leads_speed_jumps(self):
        from chris_integrator.sim import roaduser_sim as rs
        from chris_integrator.sim.sensors import VisionSim
        self.assertEqual(rs.det_params_arg("detin_pose_scale+lead+jump")["world"]["lead_real"], {"v_jump_every_s": 80.0})
        w0 = rs.scenario("slow_lead", seed=1, world={"lead_real": True})
        w1 = rs.scenario("slow_lead", seed=1, world={"lead_real": {"v_jump_every_s": 5.0}})
        a = [m["leads"][0] for _, m in VisionSim(seed=118, leads=True).generate(w0)]
        b = [m["leads"][0] for _, m in VisionSim(seed=118, leads=True).generate(w1)]
        self.assertEqual(len(a), len(b))
        d = [abs(p["v"][0] - q["v"][0]) for p, q in zip(a, b)]
        off = [x for x in d if x > 1e-9]
        self.assertGreater(len(off), 2)                                # (a jump every 5 s here)
        self.assertLess(len(off), 0.05 * len(d))                       # ... of a frame or two; the rest as it was
        self.assertGreaterEqual(min(off), 1.5 - 1e-6)
        self.assertEqual([p["x"] for p in a], [q["x"] for q in b])
        self.assertEqual([p["v_std"] for p in a], [q["v_std"] for q in b])

    def test_the_lamp_pair_from_box_to_box(self):
        from chris_integrator.sim import roaduser_sim as rs
        self.assertIs(rs.det_params_arg("detin_pose_scale+pairs")["lamp_unsteady"], True)
        w = rs.scenario("slow_lead", seed=1, night=True)

        def changes(params):
            det = rs.DetectorSim(seed=1001, night=True, params=params)
            last, out = {}, []
            for _, m in det.generate(w):
                for o, en in zip(m["road_users"], det.log_x[-1]["first"]):
                    lm = o.get("lamps")
                    if lm is None or en.get("sep_true") is None:
                        continue
                    k, r = en["id"], math.log(lm["sep"] / en["sep_true"])
                    if k in last:
                        out.append(abs(r - last[k]))
                    last[k] = r
            return out
        a, b = changes(dict(rs.DETIN)), changes(dict(rs.DETIN, lamp_unsteady=True))
        self.assertGreater(len(a), 50)
        self.assertGreater(len(b), 50)
        self.assertLess(sum(x > 0.1 for x in a) / len(a), 0.3)
        self.assertTrue(0.45 < sum(x > 0.1 for x in b) / len(b) < 0.75, sum(x > 0.1 for x in b) / len(b))


if __name__ == "__main__":
    unittest.main()
