"""Lane TURNS (docs/DESIGN.md 17.4): what the driver is doing counts in the time margin of warning and imminent
(`brake_held`), and a pedestrian's first step is a movement over the ground, not of the road's line under it
(`ped_ground`)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import predict_cases as K  # noqa: E402
import test_curves as C  # noqa: E402
import test_spread as SP  # noqa: E402
from chris_integrator import native  # noqa: E402
from chris_integrator.decide import threat as TH  # noqa: E402
from chris_integrator.predict import Predictor  # noqa: E402

T_GRID = [round(0.25 * k, 2) for k in range(1, 25)]


def test_the_knobs_are_off():
    assert TH.DEFAULT_CFG["brake_held"] is False
    assert native.predict.predict_cfg()["ped_ground"] == 0.0


# ---- the car's own braking in the time margin ------------------------------------------------------------------------
def _dying(v0, a0, tau=2.0, h=0.01):
    """The car's future as the predictor makes it: straight on, its acceleration dying away within `tau` (x, v at
    the grid's times)."""
    xs, vs, x, v, a, t, k = [], [], 0.0, v0, a0, 0.0, 0
    while k < len(T_GRID):
        v1 = max(0.0, v + a * h)
        x += 0.5 * (v + v1) * h
        v, a, t = v1, a * math.exp(-h / tau), t + h
        if t >= T_GRID[k] - 1e-9:
            xs.append(x)
            vs.append(v)
            k += 1
    return xs, vs


def _closing(v0, a0, x_obj, v_obj=0.0):
    """A vehicle in the car's way (standing, or driving on at v_obj) and the car closing on it at v0, braking at a0."""
    ex, ev = _dying(v0, a0)
    ox = [x_obj + v_obj * t for t in T_GRID]
    o = {"id": 1, "state": "confirmed", "exist": 1.0, "x_m": x_obj, "y_m": 0.0, "vx_mps": v_obj, "vy_mps": 0.0,
         "std": [0.3, 0.1, 0.2, 0.2], "p_stationary": 0.98 if v_obj == 0.0 else 0.02,
         "motion": "stationary" if v_obj == 0.0 else "moving", "class": {"label": "car"}, "flags": ["in_path"],
         "len": 4.5, "wid": 1.8, "hdg": 0.0, "ctr": [x_obj + 2.25, 0.0],
         "fut": [{"p": 1.0, "p0": 1.0, "m": "stopped" if v_obj == 0.0 else "keep", "x": ox, "y": [0.0] * 24,
                  "sx": [0.3] * 24, "sy": [0.1] * 24, "rxy": [0.0] * 24}],
         "lane": {"ego": 0.95, "park": 0.05}}
    return {"type": "radar", "ts_mono_ns": 1, "frame": "car", "objects": [o], "fut": {"t": T_GRID},
            "ego": {"speed_mps": v0, "yaw_rate_rps": 0.0, "accel_mps2": a0},
            "ego_fut": {"modes": [{"p": 1.0, "m": "path", "x": ex, "y": [0.0] * 24, "v": ev}]}}


def _both(msg):
    return (TH.ThreatModel({}).explain(msg).records[0], TH.ThreatModel({"brake_held": True}).explain(msg).records[0])


def test_a_driver_who_brakes_enough_is_not_told_to_act_now():
    """15:26:44 on 3 December 2026: 4.1 m/s, braking at 1.9 m/s^2 for a car standing 7.8 m ahead (here 7.4 m) (the car stopped
    1.8 m short of it); the future in which that braking dies away drives into it, its time margin is gone, and the
    alert said imminent. With the braking carried on the car stands short: no margin runs out."""
    a, b = _both(_closing(4.14, -1.9, 7.4))
    assert a["level"] == 4 and a["tm_s"] < 0.0, (a["level"], a["tm_s"])
    assert b["level"] == 2 and b["tm_held_s"] is None, (b["level"], b.get("tm_held_s"))
    # what is below warning is as it was: the same margin, the same collision probability, the caution's mass
    for k in ("tm_s", "ttc_s", "p_coll", "tn", "btn", "a_req"):
        assert a[k] == b[k], k
    assert a["mass"][:2] == b["mass"][:2] and b["mass"][2:] == [0.0, 0.0]
    assert "tm_held_s" not in a


def test_a_driver_who_does_not_brake_enough_is():
    """The same place at 7 m/s, braking at 1 m/s^2: carried on it still hits at 5.7 m/s, half a second later than
    the future has it; the margin so measured is a little longer and still gone."""
    a, b = _both(_closing(7.0, -1.0, 9.0))
    assert a["level"] == 4 and b["level"] == 4
    assert b["tm_held_s"] is not None and a["tm_s"] <= b["tm_held_s"] <= a["tm_s"] + 0.4, (a["tm_s"], b["tm_held_s"])


def test_nothing_changes_while_the_car_does_not_decelerate():
    for a0 in (0.0, 0.8):
        for x in (8.0, 14.0, 22.0):
            a, b = _both(_closing(6.0, a0, x))
            assert a == b, (a0, x)
    # ... nor where the margin is longer than a warning's (the measure is taken only where it could matter)
    a, b = _both(_closing(6.0, -0.5, 30.0, v_obj=3.0))
    assert a == b


def test_the_margin_of_the_braking_carried_on_is_never_shorter():
    for v0, a0, x in ((5.0, -2.0, 10.0), (8.0, -1.5, 18.0), (10.0, -3.0, 20.0), (4.0, -0.5, 6.0), (12.0, -2.5, 30.0)):
        a, b = _both(_closing(v0, a0, x))
        assert b["level"] <= a["level"] and min(b["level"], 2) == min(a["level"], 2), (v0, a0, x)
        if b.get("tm_held_s") is not None and a["tm_s"] is not None:
            assert b["tm_held_s"] >= a["tm_s"]


# ---- a pedestrian who stands while the road's line moves ----------------------------------------------------------
def _bearing_right(native_cfg, T=3.0, dt=0.05, step=None):
    """The car at 6.5 m/s bears right by 0.07 rad/s from t = 1 s (into a junction); its centre line is its own way
    (straight on in its own frame). A pedestrian stands at the corner, 4 m right of the car's line and 40 m ahead at
    the start (ground-fixed: its place in the car frame turns with the car); step: it walks towards the road at
    that speed over the ground from t = 2 s."""
    P = Predictor(dict(C.NOCHECK, native=dict(C.NEW, **dict(SP.PED_OFF, ped_onset=1.0, **native_cfg)), row_odds_max=0.0))
    v, x, y, th, px, py = 6.5, 0.0, 0.0, 0.0, 40.0, -4.0
    pred = None
    for f in range(int(round(T / dt)) + 1):
        t = f * dt
        w = -0.07 if t >= 1.0 else 0.0
        gx, gy = px, py + (step * max(0.0, t - 2.0) if step else 0.0)
        cx = (gx - x) * math.cos(th) + (gy - y) * math.sin(th)
        cy = -(gx - x) * math.sin(th) + (gy - y) * math.cos(th)
        pred = P.update(K.msg(t, [SP.ped(cx, cy)], v=v, w=w), SP.STRAIGHT)
        x, y, th = x + v * dt * math.cos(th + 0.5 * w * dt), y + v * dt * math.sin(th + 0.5 * w * dt), th + w * dt
    return pred


def test_a_pedestrian_who_stands_does_not_step_out_when_the_car_turns_towards_it():
    """13:47:01 on 3 December 2026: the offset of a pedestrian waiting at a corner from the car's line fell from 4.0
    to 1.5 m while the car bore right into the junction; `start_cross` went to 1.0 and the alert to imminent."""
    cross = ("start_cross", "crossing")
    a = SP.weight(_bearing_right({}), 5, cross)
    b = SP.weight(_bearing_right({"ped_ground": 1.0}), 5, cross)
    assert a > 0.5 and b < 0.15, (a, b)


def test_a_step_over_the_ground_is_still_a_step():
    cross = ("start_cross", "crossing")
    # ... in the same turn
    b = SP.weight(_bearing_right({"ped_ground": 1.0}, step=1.4), 5, cross)
    assert b > 0.6, b

    # ... and on a straight road the knob changes nothing at all (the line does not move under anyone)
    def scene(t):
        return [SP.ped(60.0 - 13.0 * t, -2.9 + 1.4 * max(0.0, t - 1.0))]
    for T in (1.3, 1.6, 1.8):
        p0, p1 = SP.ped_run(scene, {"ped_onset": 1.0}, T=T), SP.ped_run(scene, {"ped_onset": 1.0, "ped_ground": 1.0}, T=T)
        assert abs(SP.weight(p0, 5, cross) - SP.weight(p1, 5, cross)) < 0.02, T
        assert np.allclose(p0.traj, p1.traj, atol=0.02, equal_nan=True)


# ---- the simulator's turns and car park -----------------------------------------------------------------------------
def test_the_simulators_turns_and_car_park():
    from chris_integrator.sim import roaduser_sim as rs
    from test_driver_futures import _dist, _rect
    assert set(rs.TURN_SCENARIOS) == {"turn_far_queue", "aisle", "aisle_pull_out", "aisle_ped"}
    assert not set(rs.TURN_SCENARIOS) & (set(rs.ALERT_SCENARIOS) | set(rs.SCENARIOS) | set(rs.DRIVER_SCENARIOS))
    ego = _rect(-0.125, 0.0, 0.0, 4.45, 1.76)                # 2.1 m to the front, 2.35 m to the rear

    def nearest(w, t0, t1, ids=None):
        return min(_dist(ego, _rect(u["x"], u["y"], u.get("yaw", 0.0), u["L"], u["W"]))
                   for T in np.arange(t0, t1, 0.1) for u in w.actors_at(w.t0 + T)
                   if abs(u["x"]) < 12.0 and abs(u["y"]) < 8.0 and (ids is None or u["id"] in ids))
    for seed in (1, 2, 3):
        # the controls: half a metre and more from every body, and close enough to matter
        for name, hi in (("turn_far_queue", 2.0), ("aisle", 1.4)):
            w = rs.scenario(name, seed)
            assert w.spec.get("collision_t") is None
            d = nearest(w, 0.0, w.T)
            assert 0.5 <= d <= hi, (name, seed, d)
        # the conflicts: the run ends 0.3 s before the contact, the obstacle then a metre or so ahead of the car's
        # front and moving, having stood until 1.8-2.6 s before; everything else is passed clear
        for name, oid, role in (("aisle_pull_out", 700, "pulling_out"), ("aisle_ped", 610, "crossing_ped")):
            w = rs.scenario(name, seed)
            ct = w.spec["collision_t"]
            assert abs(w.T - (ct - 0.3)) < 1e-6 and 3.8 < float(w.v[-1]) < 4.2
            u = next(u for u in w.actors_at(w.t0 + w.T - 0.01) if u["id"] == oid)
            assert u["role"] == role and u["speed"] > 0.5
            d = _dist(ego, _rect(u["x"], u["y"], u.get("yaw", 0.0), u["L"], u["W"]))
            assert d < 1.6, (name, seed, d)
            still = next(u for u in w.actors_at(w.t0 + ct - 3.0) if u["id"] == oid)
            assert still["speed"] < 0.05
            others = [q["id"] for q in w.actors_at(w.t0 + 1.0) if q["id"] != oid]
            assert nearest(w, 0.0, w.T, set(others)) >= 0.45
