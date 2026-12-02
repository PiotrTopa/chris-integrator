"""A weak detector (docs/RADAR.md, section 15): night, rain, drops on the glass, and a camera that moves.

`low_hold` (a box of the low-score list continues an object the first list has settled, and nothing else), `lead_hold`
(the road model's lead holds a settled object through the detector's misses, and nothing else), `pd_yield` (what a miss
costs follows the detector's yield as the lead shows it), the camera's `mount` (the pitch in use follows the
estimator's residual and, while that is open, the boxes). Fixtures at the radar box; the simulator's rain preset and
its pitch step."""
import hashlib
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from chris_integrator.core.roadusers import from_lights  # noqa: E402
from chris_integrator.radar import Radar  # noqa: E402
from chris_integrator.radar import box as BX  # noqa: E402
from chris_integrator.radar import tracker as TK  # noqa: E402
from chris_integrator.radar.sensors import CAMERA_CFG  # noqa: E402
from tests.test_radar_lead import road  # noqa: E402
from tests.test_radar_stale import CAL, CX, CY, F_PX, HC, NS, VIEW_BOTTOM, boxes  # noqa: E402

LEAD = {"in_lead": True}
CALP = dict(CAL, pitch=0.0, yaw=0.0, roll=0.0, cx=CX, cy=CY)


def low_of(msg, keep=None):
    """The scan with its first-list boxes moved to the low-score list (those named in `keep` stay)."""
    m = dict(msg)
    m["objects"] = [o for o in msg["objects"] if keep and o.get("name") in keep]
    m["objects_low"] = [dict(o, class_conf=0.2) for o in msg["objects"] if not (keep and o.get("name") in keep)]
    return m


def stand(cfg, T, first=lambda s: True, low=lambda s: False, lead=lambda s: None, x=20.0, cut=False, cam=None, also=None,
          x0=None):
    """The radar box over T s at 20 Hz, the car at rest x m behind a standing car (x0: it drives up to there from x0 m
    behind it first). Per scan (every 0.2 s): first(s): the car's box is in the first list; else low(s): it is in the
    low-score list; else in neither. lead(s): the road model's probability of its lead there (None: no road message).
    also(s): further things of the first list. Returns [(s, the message's objects)] and the box."""
    rd = Radar({"tracker": cfg, "camera": cam or {}})
    rd.on_calib(CAL)
    out = []
    stop, x = x, (x if x0 is None else x0)
    for i in range(int(T * 20)):
        s, t = i * 0.05, 30.0 + i * 0.05
        ve = min(5.0, max(0.0, 1.2 * (x - stop))) if x - stop > 0.02 else 0.0
        rd.on_ego({"ts_mono_ns": int(t * NS), "speed_mps": ve, "yaw_rate_rps": 0.0, "standstill": ve < 0.01})
        p = lead(s)
        if p is not None:
            rd.on_road(road(t, x, -ve, ve, prob=p))
        if i % 4 == 0:
            th = dict(also(s)) if also else {}
            m = boxes(t, dict(th, car=(x, 0.0, 1.8, 1.5, "car")), cut=cut)
            car = m["objects"][-1]
            m["objects"] = m["objects"][:-1]
            if first(s):
                m["objects"].append(car)
            elif low(s):
                m["objects_low"] = [dict(car, class_conf=0.2)]
            rd.on_road_users(m)
        out.append((s, rd.frame(int(t * NS))["objects"]))
        x -= ve * 0.05
    return out, rd


def ahead(objs, x, tol=4.0):
    c = [o for o in objs if abs(o["y_m"]) < 1.5 and abs(o["x_m"] - x) < tol]
    return min(c, key=lambda o: abs(o["x_m"] - x)) if c else None


def last_listed(out, x):
    return max((s for s, objs in out if ahead(objs, x)), default=None)


class Knobs(unittest.TestCase):
    def test_the_knobs_are_off(self):
        for k in ("low_hold", "lead_hold", "pd_yield"):
            self.assertIs(TK.CFG[k], False, k)
        self.assertIs(CAMERA_CFG["mount"], False)

    def test_a_box_that_is_a_first_list_box_again(self):
        self.assertTrue(BX._dup([100, 100, 200, 200], [[90, 90, 210, 210]], 0.5))      # inside one
        self.assertTrue(BX._dup([0, 0, 400, 400], [[100, 100, 200, 200]], 0.5))        # holds one
        self.assertFalse(BX._dup([100, 100, 200, 200], [[180, 100, 300, 200]], 0.5))   # beside one


class LowHold(unittest.TestCase):
    """Three seconds of first-list boxes of a car standing 20 m ahead, then the low-score list only."""

    def test_the_low_list_continues_a_settled_object(self):
        base, _ = stand({}, 9.0, first=lambda s: s < 3.0, low=lambda s: True)
        held, _ = stand({"low_hold": True}, 9.0, first=lambda s: s < 3.0 or 6.0 <= s < 6.4, low=lambda s: True)
        self.assertLess(last_listed(base, 20.0), 8.5)                # (unseen for seen_max_s: gone)
        o = ahead(held[-1][1], 20.0)
        self.assertIsNotNone(o)
        self.assertLess(abs(o["x_m"] - 20.0), 1.0)
        self.assertEqual(o["state"], "coast")                        # its last sightings are low boxes: said so

    def test_it_adds_nothing_and_counts_as_no_sighting(self):
        out, _ = stand({"low_hold": True}, 6.0, first=lambda s: s < 3.0, low=lambda s: True)
        a, b = ahead(out[59][1], 20.0), ahead(out[-1][1], 20.0)
        self.assertEqual(a["hits"], b["hits"])
        self.assertLessEqual(b["exist"], a["exist"] + 1e-9)

    def test_no_longer_than_low_hold_s_after_the_last_first_list_box(self):
        out, _ = stand({"low_hold": True}, 16.0, first=lambda s: s < 3.0, low=lambda s: True)
        gone = last_listed(out, 20.0)
        self.assertGreater(gone, 3.0 + 4.5)                          # low_hold_s 5: taken until then
        self.assertLess(gone, 3.0 + 5.0 + 5.5)                       # ... then unseen for seen_max_s

    def test_a_low_box_starts_nothing_and_confirms_nothing(self):
        out, rd = stand({"low_hold": True}, 6.0, first=lambda s: False, low=lambda s: True)
        self.assertEqual(len(rd.tracker.objects), 0)
        out, rd = stand({"low_hold": True}, 6.0, first=lambda s: s < 0.3, low=lambda s: True)   # two boxes: tentative
        self.assertTrue(all(not objs for _, objs in out))

    def test_in_neither_list_it_goes_as_it_went(self):
        base, _ = stand({}, 10.0, first=lambda s: s < 3.0)
        held, _ = stand({"low_hold": True}, 10.0, first=lambda s: s < 3.0)
        self.assertEqual(last_listed(base, 20.0), last_listed(held, 20.0))


class LeadHold(unittest.TestCase):
    """The car drives up to 4 m behind a standing car (its box cut at the bottom of the view from 13.8 m on) and stands
    from about 9 s on; the boxes end after 12 s."""

    def test_the_lead_holds_a_settled_object(self):
        base, _ = stand(LEAD, 20.0, first=lambda s: s < 12.0, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        held, _ = stand(dict(LEAD, lead_hold=True), 20.0, first=lambda s: s < 12.0, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        self.assertLess(last_listed(base, 4.0), 18.5)
        o = ahead(held[-1][1], 4.0)
        self.assertIsNotNone(o)
        self.assertEqual(o["state"], "coast")
        self.assertLess(abs(o["x_m"] - 4.0), 1.2)

    def test_it_adds_nothing(self):
        held, _ = stand(dict(LEAD, lead_hold=True), 18.0, first=lambda s: s < 12.0, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        a, b = ahead(held[239][1], 4.0), ahead(held[-1][1], 4.0)
        self.assertEqual(a["hits"], b["hits"])
        self.assertLessEqual(b["exist"], a["exist"] + 1e-9)

    def test_for_lead_hold_max_s_after_the_last_box(self):
        held, _ = stand(dict(LEAD, lead_hold=True), 32.0, first=lambda s: s < 12.0, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        gone = last_listed(held, 4.0)
        self.assertGreater(gone, 12.0 + 9.5)                         # lead_hold_max_s 10
        self.assertLess(gone, 12.0 + 10.0 + 5.5)                     # ... then unseen for seen_max_s

    def test_a_lead_that_ends_lets_it_go(self):
        ld = lambda s: 0.99 if s < 13.0 else 0.3                     # noqa: E731
        base, _ = stand(LEAD, 22.0, first=lambda s: s < 12.0, lead=ld, x=4.0, x0=20.0, cut=True)
        held, _ = stand(dict(LEAD, lead_hold=True), 22.0, first=lambda s: s < 12.0, lead=ld, x=4.0, x0=20.0, cut=True)
        self.assertLess(last_listed(held, 4.0), last_listed(base, 4.0) + 1.6)

    def test_a_lead_without_an_object_starts_none(self):
        out, rd = stand(dict(LEAD, lead_hold=True), 14.0, first=lambda s: False, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        self.assertEqual(len(rd.tracker.objects), 0)

    def test_a_tentative_object_is_not_held(self):
        out, rd = stand(dict(LEAD, lead_hold=True), 14.0, first=lambda s: s < 0.3, lead=lambda s: 0.99, x=4.0, x0=20.0, cut=True)
        self.assertTrue(all(not objs for _, objs in out))
        self.assertEqual(len(rd.tracker.objects), 0)


class Yield(unittest.TestCase):
    def test_the_share_follows_the_lead(self):
        cfg = dict(LEAD, pd_yield=True)
        _, rd = stand(cfg, 8.0, first=lambda s: True, lead=lambda s: 0.99, x=20.0)
        self.assertEqual([round(v[0], 2) for v in rd._yld.values()], [1.0])          # a box at the lead in every scan
        _, rd = stand(cfg, 12.0, first=lambda s: s < 3.0, lead=lambda s: 0.99, x=20.0,
                      also=lambda s: {"side": (25.0, 9.0, 1.8, 1.5, "car")})
        y = list(rd._yld.values())[0][0]
        self.assertLess(y, 0.1)                                      # none for 9 s (a box beside it is not its)
        sen = rd.tracker.sensors["cam"][0]
        self.assertEqual(sen.miss_share, TK.CFG["pd_yield_min"])

    def test_without_a_lead_it_is_the_models(self):
        _, rd = stand(dict(LEAD, pd_yield=True), 6.0, first=lambda s: s < 3.0, x=20.0)
        self.assertEqual(rd._yld, {})
        self.assertEqual(rd.tracker.sensors["cam"][0].miss_share, 1.0)

    def test_a_miss_costs_its_share(self):
        """The lead's own object, boxed for 3 s and then not, the lead still there: with the detector seen to give
        nothing of the lead its existence falls slower."""
        def run(cfg):
            out, rd = stand(cfg, 7.5, first=lambda s: s < 3.0, lead=lambda s: 0.99, x=20.0)
            o = rd.tracker.objects[0]                    # (the log odds that it exists, in its primary's story)
            return float(rd.tracker.store.a[o.slot, TK.OFF["m"][0] + TK.M_L])
        a, b = run(dict(LEAD, pd_yield=True)), run(LEAD)
        self.assertGreater(a, b + 0.3)


def lights(t, things, pitch, low=False):
    """A `lights` message of a camera pitched down by `pitch` (rad) against a level calibration: things {name: (x of
    the near face, y left, width, height, class)} as whole boxes."""
    ru = []
    for x, y, w, h, cls in things.values():
        u, hw = CX - F_PX * y / x, 0.5 * F_PX * w / x
        top, bot = (CY + F_PX * math.tan(math.atan2(HC - h, x) - pitch), CY + F_PX * math.tan(math.atan2(HC, x) - pitch))
        ru.append({"cls": cls, "score": 0.8, "box": [u - hw, top, u + hw, bot], "clip": ""})
    return {"type": "lights", "ts_mono_ns": int(t * NS), "frame": [1280, 720], "roi": [0, 0, 1280, 446], "view": 0,
            "road_users": ru}


def ego_state(t, v, dpitch, std, handled=0, state="ok"):
    return {"type": "ego_state", "ts_mono_ns": int(t * NS), "speed": {"value": v, "std": 0.1, "valid": True},
            "yaw_rate": {"value": 0.0, "std": 0.003, "valid": True}, "accel": {"value": 0.0, "valid": True},
            "standstill": {"value": v < 0.01},
            "calibration": {"vision": {"dpitch": {"value": dpitch, "std": std}, "state": state, "handled": handled,
                                       "pitch_steps": 0, "in_use": {"pitch": 0.0, "yaw": 0.0}}}}


STEP = math.radians(4.8)
LEAD_X = 18.0                    # (its ground angle is 3.9 degrees: above the stated horizon after the step)


def tilt(mount, T=14.0, t_step=5.0, known=None, handled=True, v=0.0, step=STEP):
    """The car behind two cars (18 m ahead in its lane, 25 m ahead one lane to the left), the camera level until
    t_step, then pitched down by `step`. The estimator: `handled` (the camera may have moved, its pitch unknown) at the
    step; known(s) -> the residual it states from then on (None: unknown). Returns [(s, objects)] and the box."""
    rd = Radar({"tracker": {}, "camera": {"mount": mount}})
    rd.on_calib(CALP)
    out = []
    things = {"lead": (LEAD_X, 0.0, 1.8, 1.5, "car"), "left": (25.0, 3.5, 1.8, 1.5, "car")}
    for i in range(int(T * 20)):
        s, t = i * 0.05, 30.0 + i * 0.05
        after = s >= t_step
        k = known(s) if (known and after) else None
        if k is not None:
            es = ego_state(t, v, k, 0.001, handled=1 if handled else 0, state="offset")
        elif after and handled:
            es = ego_state(t, v, 0.0, 0.15, handled=1, state="converging")
        else:
            es = ego_state(t, v, 0.0, 0.0005)
        rd.on_ego_state(es)
        if i % 4 == 0:
            rd.on_road_users(from_lights(lights(t, things, step if after else 0.0), CALP))
        out.append((s, rd.frame(int(t * NS))))
    return out, rd


class Mount(unittest.TestCase):
    def test_without_it_a_tilted_camera_loses_the_car_ahead(self):
        out, _ = tilt(False)
        self.assertIsNotNone(ahead(out[95][1]["objects"], LEAD_X))
        self.assertIsNone(ahead(out[-1][1]["objects"], LEAD_X))        # its box is above the stated horizon: no range

    def test_the_boxes_say_the_pitch_while_the_estimator_does_not_know(self):
        out, rd = tilt(True)
        m = rd._mnt
        self.assertEqual(m["src"], "boxes")
        self.assertLess(abs(m["eff"] - STEP), math.radians(0.8))
        ids = {ahead(msg["objects"], LEAD_X, 3.0)["id"] for s, msg in out if s > 2.0 and ahead(msg["objects"], LEAD_X, 3.0)}
        self.assertEqual(len(ids), 1)                                # one object through the step
        self.assertLess(abs(ahead(out[-1][1]["objects"], LEAD_X)["x_m"] - LEAD_X), 1.5)
        self.assertEqual(out[-1][1]["sensors"]["cam"]["mount"]["by"], "boxes")
        when = next(s for s, msg in out if msg["sensors"].get("cam", {}).get("mount", {}).get("by") == "boxes")
        self.assertLess(when, 5.0 + 1.5)                             # within four boxes

    def test_the_estimators_residual_is_taken_when_it_knows(self):
        out, rd = tilt(True, known=lambda s: STEP if s >= 8.0 else None)
        self.assertEqual(rd._mnt["src"], "ego")
        self.assertAlmostEqual(rd._mnt["eff"], STEP, places=6)
        self.assertLess(abs(ahead(out[-1][1]["objects"], LEAD_X)["x_m"] - LEAD_X), 1.0)

    def test_a_small_residual_changes_nothing(self):
        a, _ = tilt(True, known=lambda s: math.radians(0.5), handled=False, step=math.radians(0.5))
        b, _ = tilt(False, known=lambda s: math.radians(0.5), handled=False, step=math.radians(0.5))
        for (_, x), (_, y) in zip(a, b):
            x["sensors"].get("cam", {}).pop("mount", None)
            self.assertEqual(json.dumps(x, sort_keys=True), json.dumps(y, sort_keys=True))

    def test_a_false_alarm_changes_nothing(self):
        """The estimator says the camera may have moved and it has not: the boxes agree with the calibration."""
        a, rd = tilt(True, step=0.0)
        b, _ = tilt(False, step=0.0)
        self.assertIsNone(rd._mnt["eff"])
        self.assertTrue(rd._mnt["doubt"])
        for (_, x), (_, y) in zip(a, b):
            x["sensors"].get("cam", {}).pop("mount", None)
            self.assertEqual(json.dumps(x, sort_keys=True), json.dumps(y, sort_keys=True))

    def test_the_calibration_catches_up(self):
        out, rd = tilt(True, known=lambda s: STEP if s >= 8.0 else None)
        n = rd._mnt["steps"]
        rd.on_calib(dict(CALP, pitch=STEP))
        self.assertIsNone(rd._mnt["eff"])
        self.assertAlmostEqual(rd._mount_pitch(), STEP)
        self.assertEqual(rd._mnt["steps"], n)                        # (no step: the pitch in use did not move)

    def test_what_the_tracker_had_learnt_is_taken_back(self):
        rd = Radar({"camera": {"mount": True}})
        rd.on_calib(CALP)
        rd.tracker.bias["cam"] = [math.radians(-3.4), math.radians(0.3) ** 2, 0.01, 0.0, 0.0]
        rd._mount_set(STEP, "ego", 0.001)
        b = rd.tracker.bias["cam"]
        self.assertEqual(b[0], 0.0)                                  # 3.4 degrees learnt, the horizon moved by 4.8
        self.assertGreater(math.degrees(math.sqrt(b[1])), 1.0)
        self.assertEqual(b[2], 0.0)


class Simulator(unittest.TestCase):
    def test_off_the_detector_is_what_it_was(self):
        from chris_integrator.sim import roaduser_sim as rs

        def digest(params):
            w = rs.scenario("queue", seed=1, night=True, world=params.get("world"))
            det = rs.DetectorSim(seed=1001, night=True, params=params)
            return hashlib.sha256(json.dumps([m for _, m in zip(range(150), det.generate(w))], sort_keys=True,
                                             default=str).encode()).hexdigest()
        a = digest(rs.det_params_arg("detin_pose_scale+lead"))
        self.assertEqual(a, digest(dict(rs.det_params_arg("detin_pose_scale+lead"), rain=False)))
        self.assertNotEqual(a, digest(rs.det_params_arg("detin_pose_scale+rain+lead")))

    def test_the_rain_preset(self):
        from chris_integrator.sim import roaduser_sim as rs
        d = rs.det_params_arg("detin_pose_scale+rain+lead")
        self.assertIs(d["rain"], True)
        self.assertTrue(d["world"]["lead_real"])
        det = rs.DetectorSim(seed=3, night=True, params=d)
        self.assertEqual(det.p["rain"], rs.RAIN)
        self.assertEqual(det.p["p_low_run"], rs.DET_RAIN["p_low_run"])
        det = rs.DetectorSim(seed=3, night=True, params=dict(d, p_low_run=0.9, rain={"cut": (1.0, 1.0)}))
        self.assertEqual(det.p["p_low_run"], 0.9)                    # what the caller gives stands
        self.assertEqual(det.p["rain"]["cut"], (1.0, 1.0))
        self.assertEqual(det.p["rain"]["near_m"], rs.RAIN["near_m"])

    def test_the_pitch_step(self):
        from chris_integrator.sim import roaduser_sim as rs
        from chris_integrator.sim.sensors import VisionSim
        w0 = rs.scenario("slow_lead", seed=1, night=False)
        w1 = rs.scenario("slow_lead", seed=1, night=False, world={"pitch_step": (10.0, 4.8)})
        det = rs.DetectorSim(seed=1001)
        self.assertTrue((det.camera(w0, w0.t0 + 12.0) != det.camera(w1, w1.t0 + 12.0)).any())
        self.assertTrue((det.camera(w0, w0.t0 + 8.0) == det.camera(w1, w1.t0 + 8.0)).all())
        r0 = [m for _, m in VisionSim(seed=5).generate(w0)]
        r1 = [m for _, m in VisionSim(seed=5).generate(w1)]
        at = lambda r, s: next(m for m in r if m["ts_mono_ns"] >= (w0.t0 + s) * NS)   # noqa: E731
        self.assertEqual(at(r0, 8.0)["pose"], at(r1, 8.0)["pose"])
        p0, p1 = at(r0, 14.0)["pose"], at(r1, 14.0)["pose"]
        self.assertAlmostEqual((p0["vz"] - p1["vz"]) / p0["vx"], math.radians(4.8), delta=0.004)


if __name__ == "__main__":
    unittest.main()
