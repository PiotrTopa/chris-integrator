"""The road model's lead distance read as a blend (docs/DESIGN.md section 6a; lead.json `blend_far_m`, the tracker's
`lead_blend_m`): the owner's case of 1 December 2026 (standing at a red light, the lead read 20, 10, 20 m with nothing
moving). The network's distance is its hypothesis' only while it is sure; as its probability falls the number moves
towards what it says with no lead. Fixtures: the lead tracker over the synthetic scene of tests/test_lead.py with the
simulator's `LeadBlend` on top; the simulator's road model; the radar box's lead return."""
import hashlib
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from chris_integrator.radar import Radar  # noqa: E402
from chris_integrator.radar import tracker as TK  # noqa: E402
from chris_integrator.sim.sensors import LEAD_BLEND, LeadBlend, VisionSim  # noqa: E402
from chris_integrator.sources.camera_lead import DEFAULT_CFG, PROFILES  # noqa: E402
from chris_integrator.trackers.lead import LeadTracker  # noqa: E402
from tests.test_lead import Scene  # noqa: E402
from tests.test_radar_lead import road  # noqa: E402
from tests.test_radar_stale import CAL, NS  # noqa: E402

ON = {"blend_far_m": 30.0}


def scene(cfg, gap=10.0, seed=3, v_ego=0.0, v_lead=0.0, blend=True, t0=8.0, opts=None):
    """The scene of tests/test_lead.py as the vision road model reports it, the lead's probability and distance
    blended from t0 s on (sim.LeadBlend)."""
    sc = Scene(gap, v_ego=v_ego, v_lead=v_lead, seed=seed, hz=16).attach(LeadTracker(cfg))
    bl = LeadBlend(seed, dict(opts or {}, t0=t0)) if blend else None
    base = sc.road

    def road_():
        m = base()
        m["road_model"] = "vision"
        if bl is not None:
            m["leads"][0] = bl.apply(m["leads"][0], sc.t)
        return m
    sc.road = road_
    return sc


def shown(rows, t_from):
    return [(t, g, o) for t, g, _, o in rows if o["present"] and t >= t_from]


def steps(rows, w=16, tol=1.5):
    """1 s windows (w frames) in which the shown distance changed by more than tol m more than its own relative
    speed says."""
    n = 0
    for a, b in zip(rows, rows[w:]):
        dt = b[0] - a[0]
        if a[2]["track_id"] == b[2]["track_id"] and abs(b[2]["dist_m"] - a[2]["dist_m"] - 0.5 * (a[2]["v_rel_mps"] + b[2]["v_rel_mps"]) * dt) > tol:
            n += 1
    return n


class Off(unittest.TestCase):
    def test_the_knobs_are_off_in_the_code(self):
        self.assertIsNone(DEFAULT_CFG["blend_far_m"])
        self.assertNotIn("blend_far_m", PROFILES["vision"])
        self.assertEqual(TK.CFG["lead_blend_m"], 0.0)

    def test_the_simulators_road_model_is_what_it_was(self):
        from chris_integrator.sim import roaduser_sim as rs
        a = [m["leads"] for _, m in zip(range(150), (m for _, m in VisionSim(seed=118, leads=True).generate(rs.scenario("queue_creep", seed=1))))]
        b = [m["leads"] for _, m in zip(range(150), (m for _, m in VisionSim(seed=118, leads=True, lead_blend=None).generate(rs.scenario("queue_creep", seed=1))))]
        self.assertEqual(hashlib.sha256(repr(a).encode()).hexdigest(), hashlib.sha256(repr(b).encode()).hexdigest())


class Simulator(unittest.TestCase):
    def test_a_standing_lead_reads_near_and_far_with_nothing_moving(self):
        from chris_integrator.sim import roaduser_sim as rs
        xs, ps = [], []
        plain = {m["ts_mono_ns"]: m["leads"][0] for _, m in VisionSim(seed=118, leads=True).generate(rs.scenario("queue_creep", seed=1))}
        for _, m in VisionSim(seed=118, leads=True, lead_blend=True).generate(rs.scenario("queue_creep", seed=1)):
            ld, q = m["leads"][0], plain[m["ts_mono_ns"]]
            if q["prob"] >= 0.5 and q["x"][0] < 20.0:
                xs.append(ld["x"][0] - q["x"][0])
                ps.append(ld["prob"])
                self.assertGreaterEqual(ld["x_std"][0], q["x_std"][0] - 1e-9)
        self.assertGreater(len(xs), 200)
        self.assertGreater(max(xs), 5.0)                               # metres further than the vehicle is ...
        self.assertGreater(min(xs), -0.01)                             # ... never nearer
        far = [x for x, p in zip(xs, ps) if p < 0.7]
        near = [x for x, p in zip(xs, ps) if p > 0.95]
        self.assertGreater(len(far), 20)
        self.assertGreater(sum(far) / len(far), 4.0 * sum(near) / len(near) + 1.0)
        self.assertEqual(LEAD_BLEND["t0"], 0.0)


class Standing(unittest.TestCase):
    """Both stand, the lead 10 m ahead; the road model is sure of it for a part of a second to seconds at a time."""

    def run_(self, cfg, seed, gap=10.0, T=60.0):
        sc = scene(cfg, gap=gap, seed=seed)
        sc.run(T)
        return shown(sc.rows, 112.0)

    def test_as_recorded_the_shown_distance_follows_the_blend(self):
        for seed in (1, 2, 3):
            rows = self.run_({}, seed)
            d = [o["dist_m"] for _, _, o in rows]
            self.assertGreater(max(d) - min(d), 8.0)
            self.assertGreater(steps(rows), 50)

    def test_read_as_a_blend_it_holds(self):
        for seed in (1, 2, 3, 4, 5):
            rows = self.run_(ON, seed)
            d = [o["dist_m"] for _, _, o in rows]
            self.assertEqual(len({o["track_id"] for _, _, o in rows}), 1)
            self.assertLess(max(d) - min(d), 1.5, seed)
            self.assertLess(max(abs(x - 10.0) for x in d), 1.2, seed)
            self.assertEqual(steps(rows, tol=0.75), 0, seed)
            self.assertGreater(len(rows), 0.97 * 16 * 48)              # ... and it is shown all the time

    def test_the_stated_sigma_says_when_the_witness_is_unsure(self):
        rows = self.run_(ON, 2)
        sure = [o["dist_std_m"] for _, _, o in rows if o["vision"]["prob"] >= 0.95]
        unsure = [o["dist_std_m"] for _, _, o in rows if o["vision"]["prob"] < 0.7]
        self.assertGreater(len(sure), 50)
        self.assertGreater(len(unsure), 50)
        self.assertGreater(sorted(unsure)[len(unsure) // 2], 1.5 * sorted(sure)[len(sure) // 2])
        self.assertGreater(sorted(unsure)[len(unsure) // 2], 2.5)      # metres: "about 10, but I am not sure"

    def test_a_sure_lead_is_read_as_before(self):
        a = scene({}, seed=4, blend=False)
        b = scene(ON, seed=4, blend=False)
        a.run(30.0), b.run(30.0)
        da = [o["dist_m"] for _, _, o in shown(a.rows, 105.0)]
        db = [o["dist_m"] for _, _, o in shown(b.rows, 105.0)]
        self.assertEqual(len(da), len(db))
        self.assertLess(max(abs(x - y) for x, y in zip(da, db)), 0.6)   # (p 0.98: 0.4 m of the 20 m to D0)

    def test_a_lead_that_drives_off_is_followed(self):
        sc = scene(ON, seed=2)
        sc.run(25.0)
        sc.al = 1.5
        sc.run(6.0)
        t, g, o = shown(sc.rows, 0.0)[-1]
        self.assertLess(abs(o["dist_m"] - g), 0.2 * g)
        self.assertGreater(o["v_lead_mps"], 5.0)

    def test_another_vehicle_while_both_stand_is_another_object_after_evidence(self):
        """A vehicle that has come to stand between the two (the model names it from 20 s on): not within the 0.15 s
        a cut-in gets on the road and not as the old object moved; after `stand_change_confirm_s`, with a new id."""
        sc = scene(ON, gap=18.0, seed=5, blend=False)
        sc.run(20.0)
        first = shown(sc.rows, 0.0)[-1][2]
        sc.other = {"gap": 7.0, "v": 0.0}
        t_sw = sc.t
        sc.pick_other = lambda t: True
        sc.run(6.0)
        after = shown(sc.rows, t_sw)
        held = [o for t, _, o in after if o["track_id"] == first["track_id"]]
        new = [(t, o) for t, _, o in after if o["track_id"] != first["track_id"]]
        self.assertTrue(new)
        self.assertGreaterEqual(new[0][0] - t_sw, DEFAULT_CFG["stand_change_confirm_s"] - 0.1)
        self.assertLess(new[0][0] - t_sw, DEFAULT_CFG["stand_change_confirm_s"] + 1.0)
        self.assertTrue(all(abs(o["dist_m"] - 18.0) < 1.5 for o in held))          # never in between
        self.assertTrue(all(abs(o["dist_m"] - 7.0) < 1.5 for _, o in new[3:]))
        self.assertNotEqual(new[-1][1]["event"]["kind"], "relocated")


class Gone(unittest.TestCase):
    def test_a_lead_the_model_no_longer_believes_in_is_let_go(self):
        """Both stand; the lead drives off to the side and the model says "probably none" (p 0.35, its far answer).
        Unread, the track follows the far answer as a lead that pulls away; read as a blend the frames teach nothing
        and are no evidence of a lead: the track coasts and is lost within the standing coast time."""
        out = {}
        for name, cfg in (("off", {}), ("on", ON)):
            sc = scene(cfg, seed=2, blend=False)
            sc.run(15.0)
            base = sc.road

            def road_():
                m = base()
                m["leads"][0].update(prob=0.35, x=[27.0 + sc.rnd.gauss(0, 0.8)] + [0.0] * 5, x_std=[8.0] * 6)
                return m
            sc.road = road_
            t0 = sc.t
            sc.run(8.0)
            out[name] = [(t - t0, o) for t, _, _, o in sc.rows if t > t0]
        on = [t for t, o in out["on"] if o["present"]]
        self.assertTrue(on)
        self.assertLess(max(on), DEFAULT_CFG["stand_coast_s"] + 0.5)
        self.assertTrue(all(abs(o["dist_m"] - 10.0) < 1.5 for t, o in out["on"] if o["present"]))
        self.assertTrue(any(o["present"] and o["dist_m"] > 20.0 for t, o in out["off"]))   # (as recorded: it "drives off")


class LastingError(unittest.TestCase):
    """`x_tau_s` (measured, not proposed: docs/DESIGN.md section 6a)."""

    def test_off_in_the_code_and_steadier_with_it(self):
        self.assertIsNone(DEFAULT_CFG["x_tau_s"])
        j = {}
        for name, cfg in (("off", {}), ("on", {"x_tau_s": 1.0})):
            sc = scene(cfg, gap=25.0, v_ego=12.0, v_lead=12.0, seed=6, blend=False)
            sc.run(40.0)
            d = [o["dist_m"] for _, _, o in shown(sc.rows, 110.0)]
            j[name] = sum(abs(b - a) for a, b in zip(d, d[1:])) / len(d)
            self.assertLess(abs(sum(d) / len(d) - 25.0), 0.5)
        self.assertLess(j["on"], 0.75 * j["off"])


class Moving(unittest.TestCase):
    def test_closing_on_a_standing_lead_the_distance_is_not_read_long(self):
        """The car closes at 6 m/s on a vehicle that stands; the model is unsure of it in spells. Unread, the shown
        distance is metres long in those spells; read as a blend it is not."""
        err = {}
        for name, cfg in (("off", {}), ("on", ON)):
            e = []
            for seed in (1, 2, 3, 4):
                sc = scene(cfg, gap=70.0, v_ego=6.0, seed=seed, t0=1.0, opts={"sure_s": (0.2, 1.5), "unsure_s": (0.3, 1.5)})
                sc.run(9.5)
                e += [o["dist_m"] - g for t, g, o in shown(sc.rows, 103.0) if g < 40.0]
            err[name] = sorted(e)
        p90 = lambda v: v[9 * len(v) // 10]
        self.assertGreater(p90(err["off"]), 3.0)
        self.assertLess(p90(err["on"]), 0.6 * p90(err["off"]))
        self.assertGreater(err["on"][len(err["on"]) // 10], -3.0)      # ... and not read short instead


class Queue(unittest.TestCase):
    """The simulator's queue (`queue_creep`: the car creeps and stands behind a lead that does) with the road model
    unsure of the lead in spells, through the whole estimator, against the simulated truth. The road model is the
    only witness here (no detector, as in rain at night)."""

    def run_(self, cfg, seed):
        from chris_integrator import Integrator
        from chris_integrator.sim import roaduser_sim as rs
        from chris_integrator.sim.sensors import VehicleSim
        from tests.simrun import Run
        r = Run(world=rs.scenario("queue_creep", seed=seed),
                sensors=[VehicleSim(seed=11 + seed), VisionSim(seed=21 + seed, leads=True, lead_blend={"t0": 3.0})],
                integ=Integrator({"lead": cfg}))
        rows = [(t, ld, tr) for t, ld, tr in r.leads if ld.get("present") and tr is not None]
        err = sorted(abs(ld["dist_m"] - tr["x"]) for _, ld, tr in rows)
        st = sum(1 for a, b in zip(rows, rows[13:]) if a[1]["track_id"] == b[1]["track_id"]
                 and abs((b[1]["dist_m"] - a[1]["dist_m"]) - (b[2]["x"] - a[2]["x"])) > 1.5)
        return len(rows) / len(r.leads), err[len(err) // 2], err[9 * len(err) // 10], st

    def test_nearer_the_truth_and_without_the_steps(self):
        for seed in (1, 2):
            off, on = self.run_({}, seed), self.run_(ON, seed)
            self.assertGreater(off[3], 50)                 # 1 s windows in which the shown distance moved 1.5 m
            self.assertLess(on[3], 0.25 * off[3])          # more than the lead did
            self.assertLess(on[1], 0.7 * off[1])           # the median error
            self.assertLess(on[2], 0.7 * off[2])           # ... and its ninth decile
            self.assertGreater(on[0], 0.95)                # it is shown as much


class RadarBox(unittest.TestCase):
    """The tracker's lead return (`in_lead`) with `lead_blend_m`."""

    def ret(self, cfg, prob, x=10.0, v_ego=0.0):
        rd = Radar({"tracker": dict({"in_lead": True}, **cfg)})
        rd.on_calib(CAL)
        rd.on_ego({"ts_mono_ns": 30 * NS, "speed_mps": v_ego, "yaw_rate_rps": 0.0, "standstill": v_ego < 0.01})
        rd.on_road(road(30.0, x, -v_ego, v_ego, prob=prob))
        q = [s for s in rd.queue if s[1] == "lead"]
        return (float(q[0][3][0]["z"][0]), float(q[0][3][0]["R"][0]) ** 0.5) if q else None

    def test_off_the_return_is_the_distance_as_reported(self):
        r, s = self.ret({}, 0.92)
        self.assertAlmostEqual(r, 10.0, places=6)
        self.assertAlmostEqual(s, 1.4 * 0.9, places=6)

    def test_on_a_less_sure_return_is_nearer_and_states_more(self):
        r, s = self.ret({"lead_blend_m": 30.0}, 0.92)
        k = 0.08 / 0.92
        self.assertAlmostEqual(r, 10.0 - k * 20.0, places=6)
        self.assertAlmostEqual(s, (1.26 ** 2 + (k * 10.0) ** 2) ** 0.5, places=6)
        r1, s1 = self.ret({"lead_blend_m": 30.0}, 0.999)
        self.assertLess(abs(r1 - 10.0), 0.03)
        self.assertLess(s1, 1.27)
        r2, _ = self.ret({"lead_blend_m": 30.0}, 0.92, x=14.0, v_ego=14.0)      # at speed "no lead" is far away:
        self.assertAlmostEqual(r2, 14.0 - k * 2.0 * 14.0, places=6)             # 93 m, taken as 2 x the distance at most
        r3, _ = self.ret({"lead_blend_m": 30.0}, 0.92, x=25.0, v_ego=0.0)
        self.assertAlmostEqual(r3, 25.0 - k * 5.0, places=6)


if __name__ == "__main__":
    unittest.main()
