"""What a young object knows (docs/RADAR.md, section 15): the scale rate of a box under a nearer box (`scale_occ`),
the car's own body as a statement about an unseen object's place (`swept_cut`), and the simulator's half: the scale
rate of the part in view (`scale_cover`), the scenarios of lane YOUNG. Fixtures at the radar box (test_radar_stale's
level camera)."""
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from chris_integrator.radar import Radar  # noqa: E402
from chris_integrator.radar import models as M  # noqa: E402
from chris_integrator.radar import tracker as TK  # noqa: E402
from tests.test_radar_stale import CAL, CX, F_PX, HC, NS, boxes  # noqa: E402

BODY = (2.1, 2.35, 0.88, 0.4)     # tracker.CFG swept_front_m, swept_rear_m, swept_half_m, swept_margin_m


class Defaults(unittest.TestCase):
    def test_the_knobs_are_off(self):
        self.assertEqual(TK.CFG["scale_occ"], 0.0)
        self.assertEqual(TK.CFG["swept_cut"], 0.0)
        from chris_integrator.sim import roaduser_sim as rs
        self.assertIsNone(rs.DET_DAY["scale_cover"])
        self.assertNotIn("scale_cover", rs.DETIN_POSE)


def one_box(cfg, occ, rate=0.6, std=0.05):
    """The detection the radar box makes of a whole box 30 m ahead with a scale rate, covered by `occ`."""
    rd = Radar({"tracker": cfg})
    rd.on_calib(CAL)
    msg = boxes(30.0, {"a": (30.0, -3.0, 1.8, 1.5, "car")})
    o = msg["objects"][0]
    o.update(scale_rate=rate, scale_rate_std=std, scale_dt_s=0.4)
    if occ is not None:
        o.update(occ=occ, occ_edges="r", occ_by=1)
    dets = []
    rd._pose = None
    rd._box_det(dets, o, rd.camera_cfg, rd.tracker.cfg["_in_any"], (0, 0), False)
    return dets[0]


class ScaleOcc(unittest.TestCase):
    def test_off_the_stated_sigma_whatever_covers_the_box(self):
        for occ in (None, 0.1, 0.4, 0.9):
            d = one_box({}, occ)
            self.assertEqual(d["kind"], "rbhs")
            self.assertAlmostEqual(float(d["R"][-1]), 0.05 ** 2, places=12)

    def test_a_covered_box_states_its_rate_to_a_share_of_the_rate(self):
        for occ, wide in ((None, False), (0.1, False), (0.15, True), (0.4, True), (0.9, True)):
            d = one_box({"scale_occ": 0.5}, occ)
            want = 0.05 ** 2 + ((0.5 * 0.6) ** 2 if wide else 0.0)
            self.assertAlmostEqual(float(d["R"][-1]), want, places=12, msg=str(occ))
            self.assertEqual(float(d["z"][-1]), 0.6)

    def test_the_other_rows_are_as_they_were(self):
        a, b = one_box({}, 0.4), one_box({"scale_occ": 0.5}, 0.4)
        self.assertEqual(a["z"].tolist(), b["z"].tolist())
        self.assertEqual(a["R"][:-1].tolist(), b["R"][:-1].tolist())

    def test_a_row_of_parked_cars_uncovered_one_by_one_does_not_come_at_the_car(self):
        """Cars parked 3 m beside the lane, 6 m apart; from afar each is half behind the one before it, and its box's
        scale rate reads 1.6 times a standing thing's until it is in the open (nearer than 22 m). As it was: the
        hypothesis "it comes the other way" explains that rate, and a parked car is put out as moving at the car.
        With the rate stated to half of itself: no confirmed object closes at more than a few m/s."""
        v = 12.0

        def run(cfg):
            rd = Radar({"tracker": dict({"in_scale": True, "scale_iter": True, "scale_exact": True}, **cfg)})
            rd.on_calib(CAL)
            worst, X = 0.0, 0.0
            for i in range(int(9.0 * 20)):
                t = 30.0 + i * 0.05
                rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": v, "yaw_rate_rps": 0.0, "standstill": False})
                if i % 4 == 0:
                    th, cov = {}, {}
                    for k in range(12):
                        x = 30.0 + 6.0 * k - X
                        if 9.0 < x < 60.0:
                            th["c%d" % k] = (x, -3.0, 1.8, 1.5, "car")
                            cov["c%d" % k] = x > 22.0
                    msg = boxes(t, th)
                    for o, name in zip(msg["objects"], th):
                        x = th[name][0]
                        true = v / x
                        o.update(scale_rate=true * (1.6 if cov[name] else 1.0), scale_rate_std=0.08 * true + 0.01,
                                 scale_dt_s=0.2)
                        if cov[name]:
                            o.update(occ=0.4, occ_edges="r", occ_by=0)
                    rd.on_road_users(msg)
                for o in rd.frame(int(t * NS))["objects"]:
                    if o["state"] != "tentative" and o["x_m"] > 3.0:
                        worst = min(worst, o["vx_mps"])
                X += v * 0.05
            return worst
        self.assertLess(run({}), -5.0)
        self.assertGreater(run({"scale_occ": 0.5}), -3.0)


def row_of(cx, cy, sx, sy, vy=0.5, cyv=0.6, mu=(0.02, 0.7, 0.28)):
    """A state array with one row: three hypotheses at (cx, cy) in the car frame of a car at the origin, the place
    known to (sx, sy), a velocity across of vy correlated with the place across."""
    S = TK.State(4)
    r = S.a[0]
    xs = r[TK.OFF["xs"][0]:TK.OFF["xs"][1]].reshape(3, M.N)
    Ps = r[TK.OFF["Ps"][0]:TK.OFF["Ps"][1]].reshape(3, M.N, M.N)
    for j in range(3):
        xs[j][:4] = (cx, cy, 10.0 if j else 0.0, vy if j else 0.0)
        Ps[j][:] = np.eye(M.N) * 0.01
        Ps[j][0, 0], Ps[j][1, 1], Ps[j][3, 3] = sx * sx, sy * sy, 1.0
        Ps[j][1, 3] = Ps[j][3, 1] = cyv * sy
    r[TK.OFF["mu"][0]:TK.OFF["mu"][1]] = mu
    r[TK.OFF["xf"][0]:TK.OFF["xf"][1]][:4] = (cx, cy, 10.0, vy)
    r[TK.OFF["Pf"][0]:TK.OFF["Pf"][1]].reshape(M.N, M.N)[:] = Ps[1]
    r[TK.OFF["e"][0]:TK.OFF["e"][1]] = (4.5, 1.8, 0.0)
    M.NR.radar_combine_rows(S.a, [0])
    return S, xs, Ps


def cut_moments(cx, cy, sx, sy, n=400001):
    """Mean and variance of the place across the car of N((cx, cy), diag(sx, sy)^2) without the part where the centre
    is between the bumpers and nearer the axis than the car's half width + 0.9 - the margin: by summation."""
    yh = BODY[2] + 0.9 - BODY[3]
    px = 0.5 * (math.erf((BODY[0] - cx) / sx / math.sqrt(2.0)) - math.erf((-BODY[1] - cx) / sx / math.sqrt(2.0)))
    ys = np.linspace(cy - 9.0 * sy, cy + 9.0 * sy, n)
    w = np.exp(-0.5 * ((ys - cy) / sy) ** 2) * np.where(np.abs(ys) < yh, 1.0 - px, 1.0)
    m = float((w * ys).sum() / w.sum())
    return m, float((w * (ys - m) ** 2).sum() / w.sum())


class SweptCutArithmetic(unittest.TestCase):
    def test_the_place_across_is_the_cut_distributions(self):
        for cx, cy, sx, sy in ((0.5, -1.2, 1.5, 1.0), (1.0, -1.6, 1.9, 1.2), (-1.0, 1.0, 0.8, 0.7), (0.0, 0.0, 1.0, 1.0)):
            S, xs, Ps = row_of(cx, cy, sx, sy)
            cut = M.NR.radar_swept_cut(S.a, [0], (0.0, 0.0, 0.0), BODY + (0.02,))
            m, var = cut_moments(cx, cy, sx, sy)
            self.assertGreater(cut, 0.1)
            for j in range(3):
                self.assertAlmostEqual(float(xs[j][1]), m, places=3)
                self.assertAlmostEqual(float(Ps[j][1, 1]), var, places=3)
                self.assertAlmostEqual(float(xs[j][0]), cx, places=9)       # (not correlated here: where it was)

    def test_what_hangs_together_with_the_place_follows(self):
        S, xs, Ps = row_of(0.5, -1.2, 1.5, 1.0, vy=0.5, cyv=0.6)
        M.NR.radar_swept_cut(S.a, [0], (0.0, 0.0, 0.0), BODY + (0.02,))
        m, var = cut_moments(0.5, -1.2, 1.5, 1.0)
        # the velocity across: by the regression on the place (0.6 per metre), its variance by what the place lost
        self.assertAlmostEqual(float(xs[1][3]), 0.5 + 0.6 * (m + 1.2), places=3)
        self.assertAlmostEqual(float(Ps[1][3, 3]), 1.0 - 0.36 * (1.0 - var), places=3)
        self.assertEqual(xs[0][2:4].tolist(), [0.0, 0.0])                   # "it stands" has no velocity
        x = S.a[0][TK.OFF["x"][0]:TK.OFF["x"][1]]
        self.assertAlmostEqual(float(x[1]), m, places=3)

    def test_ahead_of_the_bumper_or_clear_of_the_side_nothing_is_touched(self):
        for cx, cy, sx, sy in ((6.0, -0.5, 1.0, 0.5), (4.5, 0.0, 0.7, 0.3), (0.5, -3.2, 1.0, 0.4), (-9.0, 0.3, 1.0, 0.5)):
            S, xs, Ps = row_of(cx, cy, sx, sy)
            before = S.a.copy()
            self.assertEqual(M.NR.radar_swept_cut(S.a, [0], (0.0, 0.0, 0.0), BODY + (0.05,)), 0.0)
            self.assertTrue(np.array_equal(before, S.a))

    def test_the_cars_frame(self):
        """The same object and car, turned and moved on the ground: the same cut, across the car."""
        S, xs, Ps = row_of(0.5, -1.2, 1.5, 1.0, cyv=0.0)
        a = M.NR.radar_swept_cut(S.a, [0], (0.0, 0.0, 0.0), BODY + (0.02,))
        psi, X0, Y0 = 0.7, 100.0, -40.0
        c, s = math.cos(psi), math.sin(psi)
        S2, xs2, Ps2 = row_of(0.0, 0.0, 1.0, 1.0, cyv=0.0)
        R = np.array([[c, -s], [s, c]])
        for j in range(3):
            xs2[j][:2] = (X0 + c * 0.5 - s * -1.2, Y0 + s * 0.5 + c * -1.2)
            Ps2[j][:2, :2] = R @ np.diag([1.5 ** 2, 1.0]) @ R.T
        S2.a[0][TK.OFF["e"][0] + 2] = psi
        b = M.NR.radar_swept_cut(S2.a, [0], (X0, Y0, psi), BODY + (0.02,))
        self.assertAlmostEqual(a, b, places=9)
        d = xs2[1][:2] - np.array([X0, Y0])
        self.assertAlmostEqual(float(-s * d[0] + c * d[1]), float(xs[1][1]), places=6)
        self.assertAlmostEqual(float(c * d[0] + s * d[1]), 0.5, places=6)


def overtake(cfg, T=9.0, v=14.0, vo=10.5, w=-0.07):
    """The car at 14 m/s passes a car in the next lane (3.2 m to the right, 10.5 m/s) on a bend to the right (200 m:
    both follow it). Its box leaves the picture at the right edge: from 7 m on the box is the part still in the
    frame, its middle nearer the car's line than the car's is; under 4.5 m there is no box, and what is carried on
    straight from there crosses the car's lane. Returns [(s, the object's x in truth, the message's objects)]."""
    rd = Radar({"tracker": cfg})
    rd.on_calib(CAL)
    out = []
    for i in range(int(T * 20)):
        s, t = i * 0.05, 30.0 + i * 0.05
        x = 30.0 - (v - vo) * s
        rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": v, "yaw_rate_rps": w, "standstill": False})
        if i % 4 == 0:
            msg = boxes(t, {"o": (x, -3.2, 1.8, 1.5, "car")} if x > 4.5 else {})
            for o in msg["objects"]:
                b = o["box"]
                if b[2] > 1280.0:                          # cut by the frame: the part in view, a wide bearing
                    b[2] = 1280.0
                    o.update(bearing_deg=math.degrees(math.atan2(CX - 0.5 * (b[0] + b[2]), F_PX)), bearing_std_deg=4.0,
                             clip="r", trunc="r")
            rd.on_road_users(msg)
        out.append((s, x, rd.frame(int(t * NS))["objects"]))
    return out, rd


def in_the_car(out):
    """The frames in which a put-out object's centre is within the car's own outline."""
    return [(s, o["x_m"], o["y_m"]) for s, x, objs in out for o in objs
            if -BODY[1] < o["x_m"] < BODY[0] and abs(o["y_m"]) < BODY[2]]


class SweptCut(unittest.TestCase):
    def test_as_it_was_the_car_passed_is_carried_on_into_the_car(self):
        out, rd = overtake({"swept": True})
        self.assertGreater(len(in_the_car(out)), 3)

    def test_it_is_beside_the_car(self):
        out, rd = overtake({"swept": True, "swept_cut": 0.05})
        self.assertGreater(rd.tracker.ev_stats.get("swept_cut", 0), 0)
        self.assertEqual(in_the_car(out), [])
        # ... and on the side it was passed on, while it is level with the car
        ys = [o["y_m"] for s, x, objs in out for o in objs if -BODY[1] < o["x_m"] < BODY[0]]
        self.assertTrue(ys and max(ys) < -1.0)

    def test_without_swept_the_knob_does_nothing(self):
        a, _ = overtake({})
        b, _ = overtake({"swept_cut": 0.05})
        self.assertEqual([objs for s, x, objs in a], [objs for s, x, objs in b])

    def test_while_it_is_boxed_nothing_changes(self):
        a, _ = overtake({"swept": True})
        b, _ = overtake({"swept": True, "swept_cut": 0.05})
        first = min(s for s, x, objs in a if x <= 4.5)
        self.assertEqual([objs for s, x, objs in a if s < first], [objs for s, x, objs in b if s < first])

    def test_a_standing_car_ahead_is_not_moved_aside(self):
        """The car stops 3.5 m behind a standing car a little to the left of its line (the view's bottom cuts the box:
        no box under 6 m): the object stays where it stood."""
        def run(cfg):
            rd = Radar({"tracker": cfg})
            rd.on_calib(CAL)
            X, last = 0.0, None
            for i in range(int(12.0 * 20)):
                s, t = i * 0.05, 30.0 + i * 0.05
                d = 40.0 - X
                vv = min(8.0, max(0.0, 1.2 * (d - 3.5)))
                rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": vv, "yaw_rate_rps": 0.0, "standstill": vv < 0.01})
                if i % 4 == 0:
                    rd.on_road_users(boxes(t, {"lead": (d, 0.9, 1.8, 1.5, "car")} if d > 6.0 else {}))
                objs = rd.frame(int(t * NS))["objects"]
                if objs:
                    last = (s, d, objs[0])
                X += vv * 0.05
            return last
        a, b = run({"swept": True}), run({"swept": True, "swept_cut": 0.05})
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(a[2]["y_m"], b[2]["y_m"], delta=0.15)
        self.assertAlmostEqual(a[2]["x_m"], b[2]["x_m"], delta=0.3)


class Simulator(unittest.TestCase):
    def test_the_scenarios_of_the_lane_are_not_in_the_lists_the_tools_walk(self):
        from chris_integrator.sim import roaduser_sim as rs
        for name in ("parked_pass", "overtake_alongside", "oncoming_queue"):
            self.assertIn(name, rs.YOUNG_SCENARIOS)
            for lst in (rs.SCENARIOS, rs.PREDICT_SCENARIOS, rs.DRIVER_SCENARIOS, rs.ALERT_SCENARIOS):
                self.assertNotIn(name, lst)

    def test_nobody_enters_the_cars_lane(self):
        from chris_integrator.sim import roaduser_sim as rs
        for name in rs.YOUNG_SCENARIOS:
            w = rs.scenario(name, seed=2)
            t = w.t0 + 1.0
            while t < w.t0 + w.T - 1.0:
                for a in w.actors_at(t):
                    if a["role"] != "lead" and -6.0 < a["x"] < 8.0:
                        self.assertGreater(abs(a["y"]) - 0.5 * a["W"], 0.88 + 0.3, msg="%s %s at %.1f s" % (name, a["id"], t))
                t += 0.25

    def test_the_part_in_view_grows_faster_than_the_thing(self):
        """`scale_cover`: boxes of standing cars covered by 0.15 or more carry a scale rate (also beyond scale_occ_max),
        and it reads fast: the part in view grows as the nearer car uncovers it. Off: the stream is what it was."""
        from chris_integrator.sim import roaduser_sim as rs

        def stream(extra):
            w = rs.scenario("parked_pass", seed=1)
            det = rs.DetectorSim(seed=1001, night=False, params=dict(rs.DETIN_POSE, scale_rate="auto", **extra))
            out = []
            for tt, msg in det.generate(w):
                lx = det.log_x[-1]
                A = {a["id"]: a for a in w.actors_at(lx["t"])}
                out.append((msg, [(u, A.get(tr["id"]), tr) for u, tr in zip(msg["road_users"], lx["first"])]))
            return out
        base, again, on = stream({}), stream({"scale_cover": None}), stream({"scale_cover": 0.15})
        self.assertEqual([m for m, _ in base], [m for m, _ in again])

        def rel(st, covered):
            r = []
            for msg, us in st:
                for u, a, tr in us:
                    if "scale_rate" in u and a is not None and not a["moving"] and a["x"] > 8.0 \
                            and ((tr.get("cover_box") or 0.0) >= 0.3) == covered:
                        dt = u["scale_dt_s"]
                        true = math.log((a["ref_x"] + 14.0 * dt) / a["ref_x"]) / dt
                        r.append((u["scale_rate"] - true) / true)
            return sorted(r)
        self.assertEqual(rel(base, True), [])               # (no value from a box covered beyond scale_occ_max)
        cov, free = rel(on, True), rel(base, False)
        self.assertGreater(len(cov), 20)
        self.assertGreater(cov[int(0.9 * len(cov))], 0.15)
        self.assertLess(abs(free[len(free) // 2]), 0.05)
        self.assertLess(free[int(0.9 * len(free))], 0.15)


if __name__ == "__main__":
    unittest.main()
