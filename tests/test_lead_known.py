"""What a lead is known by (docs/RADAR.md section 19; lead.json `acquire_known`, `learn_or_coast`, `brake_stop`,
`coast_front_m`, `park_none`): the shown lead of the drives of 3 December 2026. Each fixture is one recorded case
reduced to the scene of tests/test_lead.py (the road model's frames as the vision model reports them, the vehicle's
motion), with the numbers of the recording:

* 13:53:16, 15:26:08, 17:23:46: the car stands first at a line, nothing ahead; the model says "a lead, perhaps"
  (p 0.4-0.6) at its no-lead answer (31 m), a vehicle crossing 9 m ahead is named for one frame at p 0.94;
* 13:46:58: the lead leaves the lane, the model names a standing vehicle further on while unsure of it (p 0.55-0.8,
  its distance right): the track ran on its own prediction into the car (0.4 m at 4.7 m/s);
* 15:25:39: a lead that brakes, lost by the model before it stands: the prediction carried the braking through zero
  (-5.2 m/s);
* 15:04-15:15: 10 minutes in P.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from chris_integrator.core.lead import LEAD_CFG  # noqa: E402
from chris_integrator.sources.camera_lead import DEFAULT_CFG, PROFILES  # noqa: E402
from tests.test_lead_blend import ON, scene, shown  # noqa: E402

NS = 1e9
KNOBS = {"acquire_known": True, "learn_or_coast": True, "brake_stop": True, "coast_front_m": 2.1}


def cfg(**kw):
    return dict(ON, **kw)


def lead0(sc, **kw):
    """The scene's road messages with their lead hypothesis overwritten: kw values, or functions of (scene, lead)."""
    base = sc.road

    def road_():
        m = base()
        ld = m["leads"][0]
        for k, v in kw.items():
            v = v(sc, ld) if callable(v) else v
            ld[k] = [v] + [0.0] * 5 if k in ("x", "x_std", "v", "v_std") else v
        return m
    sc.road = road_
    return sc


class Off(unittest.TestCase):
    def test_the_knobs_are_off_in_the_code(self):
        for k, off in (("acquire_known", False), ("learn_or_coast", False), ("brake_stop", False), ("coast_front_m", None)):
            self.assertEqual(DEFAULT_CFG[k], off)
            self.assertNotIn(k, PROFILES["vision"])
        self.assertIs(LEAD_CFG["park_none"], False)


class NoLeadAnswer(unittest.TestCase):
    """The car stands first at a line. The model: p about 0.5, its no-lead answer; one frame of a crossing vehicle."""

    def stand(self, c, crossing=True, T=12.0):
        sc = scene(c, gap=31.0, seed=7, blend=False)
        t0 = sc.t
        lead0(sc, prob=lambda s, ld: 0.5 + 0.12 * s.rnd.uniform(-1, 1), x_std=8.5, v=lambda s, ld: 0.2 + 0.05 * s.rnd.gauss(0, 1),
              v_std=2.6)
        sc.run(6.0)
        if crossing:                                    # one frame: "a vehicle 9.7 m ahead, p 0.94"
            base = sc.road

            def one():
                m = base()
                m["leads"][0].update(prob=0.938, x=[9.67] + [0.0] * 5, x_std=[2.8] * 6, v_std=[0.43] * 6)
                sc.road = base
                return m
            sc.road = one
        sc.run(T - 6.0)
        return [(t - t0, o) for t, _, _, o in sc.rows]

    def test_as_recorded_the_no_lead_answer_is_shown_and_one_frame_moves_it(self):
        rows = self.stand(cfg())
        d = [(t, o["dist_m"], o["dist_std_m"]) for t, o in rows if o["present"]]
        self.assertGreater(len(d), 0.5 * len(rows))                  # a lead most of the time
        far = [x for t, x, sd in d if t < 6.0]
        self.assertGreater(min(far), 25.0)                           # at the model's no-lead answer
        self.assertGreater(min(sd for t, x, sd in d if t < 6.0), 5.0)   # ... which the layer states it does not know
        near = [x for t, x, sd in d if t > 6.2]
        self.assertTrue(near and min(near) < 14.0)                   # the step of 13:53:16 (30.4 -> 9.3 m)

    def test_known_a_lead_is_not_acquired_from_frames_that_do_not_know_its_distance(self):
        for crossing in (False, True):
            rows = self.stand(cfg(acquire_known=True), crossing)
            self.assertFalse([t for t, o in rows if o["present"]], crossing)
            self.assertTrue(all(o["vision"] is not None for t, o in rows))     # (the model's own answer is still there)

    def test_known_a_sure_lead_is_acquired_as_before(self):
        first = {}
        for name, c in (("off", cfg()), ("on", cfg(**KNOBS))):
            for seed in (1, 2, 3):
                sc = scene(c, gap=12.0, seed=seed, blend=False)
                sc.run(5.0)
                rows = [(t, o) for t, _, _, o in sc.rows]
                first[name, seed] = next(t for t, o in rows if o["present"])
                self.assertTrue(all(abs(o["dist_m"] - 12.0) < 1.0 for t, o in rows[16:] if o["present"]))
                self.assertGreater(sum(1 for t, o in rows if o["present"]), len(rows) - 6)
        for seed in (1, 2, 3):
            self.assertEqual(first["off", seed], first["on", seed])

    def test_known_a_lead_seen_sure_and_then_unsure_at_rest_stays(self):
        """Both stand (the stand of 21:00 on 1 December): the model is sure of the lead, then unsure of it for
        seconds at a time. The lead once known stays where it was, with every knob on."""
        for seed in (1, 2, 3):
            sc = scene(cfg(**KNOBS), gap=10.0, seed=seed)
            sc.run(60.0)
            rows = shown(sc.rows, 112.0)
            d = [o["dist_m"] for _, _, o in rows]
            self.assertEqual(len({o["track_id"] for _, _, o in rows}), 1)
            self.assertLess(max(d) - min(d), 1.5, seed)
            self.assertGreater(len(rows), 0.97 * 16 * 48)


class LeadLeaves(unittest.TestCase):
    """13:46:58. The car follows a lead 20 m ahead at 6.5 m/s; the lead leaves the lane and the model names a vehicle
    that stands 45 m ahead, unsure of it (p 0.55-0.8) for 3.5 s, its distance right; then it is sure."""

    def run_(self, c, seed=2):
        sc = scene(c, gap=20.0, seed=seed, v_ego=6.5, v_lead=6.5, blend=False)
        sc.run(6.0)
        sure = sc.road
        sc.other = {"gap": 45.0, "v": 0.0}
        sc.pick_other = lambda t: True
        t_sw = sc.t
        lead0(sc, prob=lambda s, ld: 0.55 + 0.25 * s.rnd.random(), x_std=lambda s, ld: 0.25 * ld["x"][0], v_std=2.2)
        sc.run(3.5)
        sc.road = sure                                   # the model is sure of the standing vehicle
        sc.ae = -2.0
        sc.run(2.0)
        return [(t - t_sw, None, o) for t, _, _, o in sc.rows if t > t_sw], sc

    def test_as_recorded_the_track_runs_on_its_prediction_into_the_car(self):
        rows, sc = self.run_(cfg())
        d = [(t, o["dist_m"], o["vision"]["dist_m"], o["mode"]) for t, _, o in rows if o["present"] and t < 3.5]
        self.assertTrue(d)
        worst = min(d, key=lambda r: r[1])
        self.assertLess(worst[1], 2.0)                           # "a lead 0.4 m ahead" at 4.7 m/s
        self.assertGreater(worst[2], 15.0)                       # ... while the model's own frame says 15 m and more
        self.assertEqual(worst[3], "track")                      # ... and the message says "measured this frame"

    def test_learn_or_coast_the_track_says_it_is_predicted_and_is_let_go(self):
        for seed in (1, 2, 3):
            rows, sc = self.run_(cfg(learn_or_coast=True, acquire_known=True), seed)
            shown_ = [(t, o) for t, _, o in rows if t < 3.5 and o["present"]]
            # predicted, and said so, from the first frame it learns nothing from; let go within the weak coast time
            self.assertLess(max(t for t, o in shown_), PROFILES["vision"]["weak_coast_s"] + 0.3, seed)
            self.assertTrue(all(o["mode"] == "coast" and o["evidence"] != "strong" for t, o in shown_ if t > 0.2), seed)
            self.assertTrue(all(o["meas_age_s"] > t - 0.3 for t, o in shown_ if t > 0.2), seed)
            self.assertGreater(min(o["dist_m"] for t, o in shown_), 8.0, seed)      # not into the car
            # the standing vehicle is the lead as soon as the model knows it, at its distance
            after = [(t, o) for t, _, o in rows if t > 4.0]
            self.assertTrue(all(o["present"] for t, o in after), seed)
            self.assertTrue(all(abs(o["dist_m"] - o["vision"]["dist_m"]) < 2.5 for t, o in after), seed)
            self.assertTrue(all(abs(o["v_lead_mps"]) < 1.0 for t, o in after[8:]), seed)

    def test_coast_front_an_unmeasured_lead_inside_the_car_is_let_go(self):
        rows, sc = self.run_(cfg(coast_front_m=2.1))
        d = [o["dist_m"] for t, _, o in rows if o["present"] and t < 3.5]
        self.assertGreater(min(d), 2.0)
        gone = [t for t, _, o in rows if not o["present"] and t < 3.5]
        self.assertTrue(gone)                                     # it was let go as it reached the car's front

    def test_a_followed_lead_the_model_is_sure_of_is_not_let_go_at_speed(self):
        """17:28:50: at 13 m/s a track that states its distance to 0.5 m learns nothing from frames of p 0.92-0.98
        (their blend's unknown is larger): those frames are sure ones and the lead stays."""
        for seed in (1, 2):
            sc = scene(cfg(**KNOBS), gap=24.0, seed=seed, v_ego=13.0, v_lead=13.0, blend=False)
            lead0(sc, prob=lambda s, ld: 0.92 + 0.06 * s.rnd.random())
            sc.run(30.0)
            rows = [(t, o) for t, _, _, o in sc.rows if t > 103.0]
            self.assertGreater(sum(1 for t, o in rows if o["present"]), len(rows) - 2, seed)
            self.assertEqual(len({o["track_id"] for t, o in rows if o["present"]}), 1, seed)
            self.assertTrue(all(abs(o["dist_m"] - 24.0) < 2.5 for t, o in rows if o["present"]), seed)


class Braking(unittest.TestCase):
    """15:25:39. A lead brakes hard; from 4 m/s on the model is no longer sure of it (p 0.4: the track is predicted,
    the frames that agree with it keep it for the weak coast time) while it comes to stand."""

    def run_(self, c, seed=1):
        sc = scene(c, gap=45.0, seed=seed, v_ego=7.0, v_lead=12.0, blend=False)
        sc.run(4.0)
        sc.al = -6.0
        while sc.vl > 4.0:
            sc.run(1.0 / 16)
        t0 = sc.t
        lead0(sc, prob=0.4, x_std=lambda s, ld: 0.3 * ld["x"][0], v=lambda s, ld: s.vl + 0.15 * s.rnd.gauss(0, 1), v_std=2.5)
        sc.ae = -3.5
        sc.run(1.4)
        return [(t - t0, o) for t, _, _, o in sc.rows if t > t0 and o["present"]]

    def test_as_recorded_the_prediction_has_the_lead_reversing(self):
        for seed in (1, 3, 5, 8):
            v = [o["v_lead_mps"] for t, o in self.run_(cfg(), seed)]
            self.assertLess(min(v), -0.7, seed)                  # (on the road, with the car braking: -5.2 m/s)

    def test_brake_stop_the_lead_stands(self):
        for seed in (1, 3, 5, 8):
            rows = self.run_(cfg(brake_stop=True), seed)
            self.assertGreater(len(rows), 16)
            self.assertGreater(min(o["v_lead_mps"] for t, o in rows), -0.3, seed)
            self.assertLess(abs(rows[-1][1]["v_lead_mps"]), 0.3, seed)

    def test_brake_stop_a_measured_reversing_lead_is_followed(self):
        """A lead that does reverse (the model sure of it) is followed: the rule is of the prediction only."""
        sc = scene(cfg(brake_stop=True), gap=15.0, seed=4, blend=False)
        sc.run(6.0)
        base = sc.road

        def rev():
            m = base()
            m["leads"][0]["v"] = [-1.0 + 0.02 * sc.rnd.gauss(0, 1)] * 6
            m["leads"][0]["v_std"] = [0.3] * 6
            return m
        sc.road = rev
        sc.run(3.0)
        o = sc.rows[-1][3]
        self.assertTrue(o["present"])
        self.assertLess(o["v_lead_mps"], -0.7)


class Parked(unittest.TestCase):
    """`park_none`: with the selector in P no lead is presented; the track goes on inside."""

    def run_(self, c, gears):
        sc = scene(c, gap=5.0, seed=3, blend=False)
        out = []
        for gear, T in gears:
            n = int(T * 16)
            for i in range(n):
                if i % 8 == 0:
                    sc.tr.on_vehicle({"type": "vehicle", "ts_mono_ns": int((sc.t + 0.01) * NS), "ts_real_ns": int((sc.t + 0.01) * NS),
                                      "present": True, "motion": {"speed_mps": 0.0, "gear": gear, "standstill": True},
                                      "controls": {"brake": True}})
                out += [(gear, o) for _, _, _, o in sc.run(1.0 / 16)]
        return out, sc

    def test_off_a_lead_is_presented_in_p_and_the_state_carries_no_gear(self):
        rows, sc = self.run_(cfg(), (("D", 4.0), ("P", 4.0)))
        self.assertTrue(all(o["present"] for g, o in rows[16:]))
        self.assertNotIn("parked", rows[-1][1])
        self.assertNotIn("gear", sc.tr.ego_state["signals"])

    def test_no_lead_in_p_and_at_once_again_out_of_it(self):
        rows, sc = self.run_(cfg(park_none=True), (("D", 4.0), ("P", 6.0), ("D", 2.0)))
        d = [o for g, o in rows if g == "D"]
        p = [o for g, o in rows if g == "P"]
        self.assertTrue(all(o["present"] and o["parked"] is False for o in d[16:64]))
        self.assertTrue(all(not o["present"] and o["parked"] and o["dist_m"] is None for o in p[8:]))
        self.assertTrue(all(o["vision"]["prob"] > 0.9 for o in p))               # (the model's own answer stays)
        back = [o for g, o in rows[int(10.0 * 16):]]
        self.assertTrue(all(o["present"] and abs(o["dist_m"] - 5.0) < 0.6 for o in back[8:]))
        self.assertEqual(back[-1]["track_id"], d[40]["track_id"])                 # the same lead: it was never let go
        self.assertEqual(sc.tr.ego_state["signals"]["gear"]["value"], "D")


if __name__ == "__main__":
    unittest.main()
