"""A simulator of the camera's class detector (roadsense-signs `signd --lights-road-users`) and of the traffic it
sees, with ground truth: the judge's side of the "visual radar" evaluation (docs/VISUAL_RADAR_EVAL.md).

    w = scenario("parked_street", seed=3, night=True)        # a ScenarioWorld (a sim.World with actors)
    det = DetectorSim(seed=3, night=True)
    for t, msg in w.messages(default_sensors(...) + [det]):  # `lights` messages among the stack's other inputs
        ...
    w.actors_at(t)                                           # truth per actor in the car frame
    det.log                                                  # what was emitted, per message, with the actor ids

Nothing here imports the tracker; nothing here is tuned to make a tracker look good. The numbers come from
core/roadusers.py's documented uncertainties and from the two recorded night drives of 2026-11-22 (1240 light
messages in 6 min, 3.4 Hz, 0.37 road-user boxes per message, box heights >= 22 px in the wide view and >= 13 px
in the zoom view, scores p10/50/90 0.44/0.61/0.81, 40 % of the boxes cut at the bottom of the region).

Frames and signs: World's car frame is x forward, y LEFT, z ignored; the camera frame used for projection is
x forward, y RIGHT, z DOWN with the camera at the origin and the road `height_m` below it (core/roadusers.Camera).
"""
import json
import math
import os
import random

import numpy as np

from .sensors import _GM
from .world import CAM_TO_AXLE, NS, World

CALIB = {"type": "calib", "pitch": 0.02, "yaw": -0.01, "roll": 0.005, "height_m": 1.22, "focal_px": 975, "cx": 640,
         "cy": 360, "width": 1280, "height": 720, "source": "config"}

# ---- actors ---------------------------------------------------------------------------------------------------
DIMS = {"car": (4.5, 1.8, 1.5), "truck": (8.0, 2.5, 3.4), "human": (0.5, 0.6, 1.75), "post": (0.25, 0.25, 1.6),
        "bike": (1.8, 0.6, 1.7)}
VEHICLE_KINDS = ("car", "truck")
LANE_W = 3.5


class Actor:
    """One road user. Placement on the road: `s0` the road arc length (m, absolute, same axis as World.S) of its
    footprint centre at the start, `speed` [(t, m/s along the road; negative = against the ego's direction)],
    `lateral` [(t, m left of the ORIGINAL ego lane's centre)], `yaw_rel` its heading relative to the road while it
    does not move (rad), `t_on`/`t_off` (s from the start) when it exists. `role` names it in the reports
    (parked, oncoming, crossing, adjacent, pedestrian, crossing_ped, stopped_in_lane, slow_lead, lead, overtaken)."""

    def __init__(self, aid, kind, role, s0, speed=((0, 0.0),), lateral=((0, 0.0),), yaw_rel=0.0, t_on=0.0, t_off=1e9,
                 dims=None, group=None, group_kind=None, group_t=(-1e9, 1e9)):
        self.id, self.kind, self.role, self.s0 = aid, kind, role, float(s0)
        self.speed, self.lateral, self.yaw_rel = list(speed), list(lateral), float(yaw_rel)
        self.t_on, self.t_off = float(t_on), float(t_off)
        self.L, self.W, self.H = dims or DIMS[kind]
        # truth group membership (a parked row, a queue, a platoon): its id and kind while (s from the start)
        # group_t[0] <= t < group_t[1]
        self.group, self.group_kind, self.group_t = group, group_kind, (float(group_t[0]), float(group_t[1]))


# per-actor size spread (world option dims_spread): (L, W, H) relative log-normal sigmas around the nominal (or the
# scenario's explicit) size. A: European fleet, small cars to SUVs (about 1.7-1.95 m wide, 1.4-1.75 m tall); vans and
# trucks half the relative spread; pedestrians the height only.
DIMS_SPREAD = {"car": (0.08, 0.04, 0.06), "truck": (0.04, 0.02, 0.03), "human": (0.0, 0.0, 0.05),
               "bike": (0.0, 0.0, 0.05), "post": (0.0, 0.0, 0.0)}


def spread_dims(actors, seed):
    """Scale each actor's (L, W, H) by exp(N(0, sigma)) per DIMS_SPREAD, from a generator of its own per actor
    (seeded from the scenario seed and the actor id; no other stream is touched)."""
    for a in actors:
        sg = DIMS_SPREAD.get(a.kind, (0.0, 0.0, 0.0))
        r = random.Random(int(seed) * 1_000_003 + int(a.id) * 7_919 + 104_729)
        f = [math.exp(r.gauss(0.0, s)) for s in sg]
        a.L, a.W, a.H = a.L * f[0], a.W * f[1], a.H * f[2]


# world option dims_fleet: the cars of a street are a fleet, not one model. (share, (L lo, hi), (W lo, hi), (H lo, hi))
# of today's European passenger fleet as a detector calls it "car" (A: makers' body dimensions; small hatchbacks,
# compacts / saloons / estates, crossovers and SUVs, car-derived vans and MPVs, large SUVs and pick-ups): mean height
# 1.57 m, spread 0.12 m (KITTI's cars: 1.53 +- 0.14 m), width 1.81 +- 0.07 m. A car of the nominal size (DIMS) is
# redrawn from it; an explicit size is the scenario's own and kept; trucks, people and posts get DIMS_SPREAD.
DIMS_FLEET = ((0.20, (3.6, 4.1), (1.63, 1.75), (1.45, 1.52)),
              (0.35, (4.3, 4.8), (1.78, 1.85), (1.42, 1.50)),
              (0.33, (4.2, 4.7), (1.80, 1.90), (1.58, 1.70)),
              (0.07, (4.4, 4.8), (1.80, 1.86), (1.80, 1.88)),
              (0.05, (4.8, 5.3), (1.93, 2.00), (1.75, 1.90)))


def fleet_dims(actors, seed):
    """dims_fleet: every car of the nominal size takes a size of DIMS_FLEET (its length never more than the nominal
    4.5 m + 0.3: the scenarios space their rows by the nominal length); everything else as spread_dims. A generator of
    its own per actor (the scenario seed and the actor id; no other stream is touched)."""
    rest = []
    for a in actors:
        if a.kind != "car" or (a.L, a.W, a.H) != DIMS["car"]:
            rest.append(a)
            continue
        r = random.Random(int(seed) * 1_000_003 + int(a.id) * 7_919 + 15_485_863)
        u, acc = r.random(), 0.0
        for share, L, W, H in DIMS_FLEET:
            acc += share
            if u < acc:
                break
        a.L, a.W, a.H = min(r.uniform(*L), DIMS["car"][0] + 0.3), r.uniform(*W), r.uniform(*H)
    spread_dims(rest, seed)


def _plan(plan, t):
    return np.interp(t, [p[0] for p in plan], [p[1] for p in plan])


class ScenarioWorld(World):
    """A World whose other road users are `Actor`s (vehicles, pedestrians, crossing traffic), with optional ego
    lane change (an S of the ego's path; the road model's plan follows the old lane until the ego starts to
    move over), a lane-based camera lead (World.lead_at uses the target's road offset; here the lane the ego is
    in), and per-actor truth in the car frame.

    spec: dict(T, speed [(t, v)], curv [(arc m, 1/m)], accel_lim, grade_amp, lane_change (s_start, length,
    shift) or None, actors: fn(world) -> [Actor] (called after the ego's motion is known), lead_range_m)."""

    def __init__(self, spec, seed=1, name="custom", night=False, world=None):
        self.name, self.night, self.spec = name, night, spec
        # world options (all off by default; the world is bit-identical then): the environment's CHRIS_SIM_DET key
        # "world" (or a preset's), then `world` (explicit wins). dims_spread: per-actor size spread (spread_dims)
        self.world_opts = {}
        env = os.environ.get("CHRIS_SIM_DET")
        if env:
            self.world_opts.update(det_params_arg(env).get("world") or {})
        self.world_opts.update(world or {})
        curv = list(spec.get("curv") or [(0, 0.0)])
        lc = spec.get("lane_change")
        if lc:
            s1, ln, sh = lc
            k = 4.0 * sh / (ln * ln)
            curv = [(0, 0.0), (s1, 0.0), (s1, k), (s1 + ln / 2, k), (s1 + ln / 2, -k), (s1 + ln, -k), (s1 + ln, 0.0)]
        super().__init__(seed=seed, scenario=dict(T=spec["T"], speed=spec["speed"], curv=curv), targets=[],
                         statics=False, grade_amp=spec.get("grade_amp", 0.03), accel_lim=spec.get("accel_lim", 2.5))
        self.lead_range = float(spec.get("lead_range_m", 100.0))
        # the camera road model's lead (read by sim.VisionSim through lead_at): reported with probability 1 up to
        # 60 % of lead_range, falling linearly to 0 at lead_range; a slowly varying range-scale error (the road
        # model's own stated x_std is 0.5 m + 6 % of the distance; VisionSim alone adds only 1.2 %) and a white
        # speed error. lead_noise=False: VisionSim's own noise only.
        self.lead_noise = spec.get("lead_noise", True)
        self._lead_rng = random.Random(seed * 13 + 5)
        self._lead_gm = _GM(self._lead_rng, 0.08 if night else 0.05, 3.0)
        self._lead_vsig = (0.45, 0.022) if night else (0.3, 0.015)
        # lateral displacement of the ego path from the original lane (only a straight road may change lane)
        h0 = float(self.heading[0])
        if lc:
            self.Lofs = -math.sin(h0) * self.px + math.cos(h0) * self.py
            self.Lofs = self.Lofs - self.Lofs[0]
            self.lc_s0 = lc[0]
        else:
            self.Lofs = np.zeros(len(self.S))
            self.lc_s0 = None
        self.actors = list(spec["actors"](self)) if spec.get("actors") else []
        if self.world_opts.get("dims_fleet"):
            fleet_dims(self.actors, seed)
        elif self.world_opts.get("dims_spread"):
            spread_dims(self.actors, seed)
        self._actor_arrays()

    # ---- geometry helpers ----------------------------------------------------------------------------------
    def lane_shift(self, s):
        return np.interp(s, self.S, self.Lofs)

    def _road_xy_v(self, s, d):
        hd = np.interp(s, self.S, self.heading)
        return np.interp(s, self.S, self.px) - d * np.sin(hd), np.interp(s, self.S, self.py) + d * np.cos(hd), hd

    def _actor_arrays(self):
        tt = self.t - self.t0
        dt = self.dt
        self._A = {}
        for a in self.actors:
            v = _plan(a.speed, tt)
            s = a.s0 + np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
            q = _plan(a.lateral, tt)                       # left of the original lane
            d = q - self.lane_shift(s)                     # left of the ego's path
            X, Y, hd = self._road_xy_v(s, d)
            vx, vy = np.gradient(X, dt), np.gradient(Y, dt)
            sp = np.hypot(vx, vy)
            head = np.where(sp > 0.3, np.arctan2(vy, vx), hd + a.yaw_rel)
            # one that has moved and stands now points the way it came (a car waiting at a junction's line), not
            # along the road
            mv = sp > 0.3
            if mv.any() and not mv.all():
                last = np.maximum.accumulate(np.where(mv, np.arange(len(sp)), -1))
                held = (~mv) & (last >= 0)
                head = np.where(held, np.arctan2(vy, vx)[np.maximum(last, 0)], head)
            self._A[a.id] = (s, q, X, Y, vx, vy, sp, head)

    def ego_lane(self, t):
        tr = self.truth_at(t)
        return int(round(float(self.lane_shift(tr["s"] + CAM_TO_AXLE)) / LANE_W))

    def actors_at(self, t, max_range=150.0):
        """Truth per existing actor ahead of or near the car: [{id, kind, role, x, y (centre, left), heading
        (car frame, left positive), L, W, H, ref_x, ref_y (nearest footprint point), range, vx, vy (over the ground,
        car axes), speed, moving (bool), stationary_label ("in_path" | "parked" | None), lane_offset (m from the
        ego's lane centre), dz (ground height above the ego's road plane, m), len, wid, yaw (the footprint: = L, W,
        heading), group, group_kind (truth group membership at t, or None)}]."""
        tr = self.truth_at(t)
        i = self._i(t)
        rel = t - self.t0
        c, sn = math.cos(tr["psi"]), math.sin(tr["psi"])
        k_e = self.ego_lane(t)
        s_e = tr["s"] + CAM_TO_AXLE
        g_e = float(np.interp(s_e, self.S, self.grade_S))
        alt_e = float(np.interp(s_e, self.S, self.alt_S))
        out = []
        for a in self.actors:
            if not (a.t_on <= rel <= a.t_off):
                continue
            s, q, X, Y, VX, VY, SP, HD = self._A[a.id]
            if abs(float(s[i]) - s_e) > max_range + 40.0 and abs(float(q[i])) < 40.0:
                continue                                   # far along the road (cheap pre-filter)
            dx, dy = float(X[i]) - tr["pe"], float(Y[i]) - tr["pn"]
            x, y = c * dx + sn * dy - CAM_TO_AXLE, -sn * dx + c * dy
            if x < -30.0 or math.hypot(x, y) > max_range:
                continue
            vx, vy = c * float(VX[i]) + sn * float(VY[i]), -sn * float(VX[i]) + c * float(VY[i])
            h = float(HD[i]) - tr["psi"]
            ch, sh = math.cos(h), math.sin(h)
            # nearest footprint point to the camera (the box's bottom edge / the lead's distance refer to it)
            px, py = -x * ch - y * sh, x * sh - y * ch                        # camera in the actor's frame
            px, py = max(-a.L / 2, min(a.L / 2, px)), max(-a.W / 2, min(a.W / 2, py))
            rx, ry = x + px * ch - py * sh, y + px * sh + py * ch
            lane_off = float(q[i]) - k_e * LANE_W
            moving = float(SP[i]) > 0.5
            lab = None
            if not moving:
                inner = abs(lane_off) - a.W / 2
                lab = "in_path" if inner < 1.1 and x > 0.0 else "parked"
            ds = float(s[i]) - s_e
            dz = (float(np.interp(s[i], self.S, self.alt_S)) - alt_e) - math.sin(g_e) * ds
            out.append({"id": a.id, "kind": a.kind, "role": a.role, "x": x, "y": y, "heading": h, "L": a.L, "W": a.W,
                        "H": a.H, "ref_x": rx, "ref_y": ry, "range": math.hypot(rx, ry), "vx": vx, "vy": vy,
                        "speed": float(SP[i]), "moving": moving, "stationary_label": lab, "lane_offset": lane_off,
                        "dz": dz, "len": a.L, "wid": a.W, "yaw": h,
                        "group": a.group if a.group is not None and a.group_t[0] <= rel < a.group_t[1] else None,
                        "group_kind": a.group_kind if a.group is not None and a.group_t[0] <= rel < a.group_t[1] else None})
        return out

    # ---- what the other simulated sensors read ----------------------------------------------------------------
    def lead_at(self, t, half_lane=1.5):
        """The camera road model's lead: the nearest vehicle whose centre is in the lane the ego is in, measured to
        its nearest point, within `lead_range_m` (World.lead_at: by the target's own road offset)."""
        best = None
        for o in self.actors_at(t, max_range=self.lead_range + 10.0):
            if o["kind"] not in VEHICLE_KINDS or o["ref_x"] <= 0.5 or o["ref_x"] > self.lead_range:
                continue
            if abs(o["lane_offset"]) <= half_lane and (best is None or o["ref_x"] < best["x"]):
                best = {"id": o["id"], "x": o["ref_x"], "y": o["y"], "vx": o["vx"], "vy": o["vy"], "kind": o["kind"],
                        "d": o["lane_offset"]}
        if self.world_opts.get("lead_real"):
            return self._lead_real(t, best)
        if best is None or not self.lead_noise:
            return best
        r = self.lead_range
        if self._lead_rng.random() > min(1.0, max(0.0, (r - best["x"]) / (0.4 * r))):
            return None
        e = self._lead_gm.at(t)
        best["x"] *= 1.0 + e
        best["vx"] += self._lead_rng.gauss(0.0, self._lead_vsig[0] + self._lead_vsig[1] * best["x"])
        return best

    def _lead_real(self, t, best):
        """The road model's lead with the error structure measured on the recorded drives of 26 / 27 November 2026
        (world option `lead_real`; docs/RADAR.md, section 13; `LEAD_REAL`). `best`: the true lead (the nearest vehicle
        in the ego's lane) or None. Returns it with "real": what the network says of it (prob, x, y, the range's
        rate, the stated sigmas), or None where it reports no lead. One call per road frame (sim.VisionSim): the
        slow errors and the "has it / has lost it" chain live from call to call."""
        c = LEAD_REAL
        lr = self.world_opts.get("lead_real")
        if isinstance(lr, dict):                         # (overrides: {"v_jump_every_s": 80.0})
            c = dict(c, **lr)
        st = self.__dict__.get("_lead_st")
        if st is None:
            r = random.Random(self.seed * 131 + 17)
            st = self._lead_st = {"rng": r, "gx": _GM(r, 1.0, c["x_tau"]), "gv": _GM(r, 1.0, c["v_tau"]), "t": None, "on": True,
                                  "id": None, "off_until": -1e18, "ofs": r.gauss(0.0, c["x_offset"])}
        r = st["rng"]
        dt = 0.08 if st["t"] is None else min(max(t - st["t"], 0.0), 1.0)
        st["t"] = t
        gx, gv = st["gx"].at(t), st["gv"].at(t)
        if best is None:
            st["id"] = None
            return None
        ego = self.truth_at(t)
        v_ego = ego["v"]
        # its speed is of an image pair pair_s apart: the lead as it was half that ago
        old = next((o for o in self.actors_at(t - 0.5 * c["pair_s"], max_range=self.lead_range + 10.0) if o["id"] == best["id"]), None)
        v_lead = math.hypot(old["vx"], old["vy"]) if old is not None else math.hypot(best["vx"], best["vy"])
        vrel = (old["vx"] if old is not None else best["vx"]) - self.truth_at(t - 0.5 * c["pair_s"])["v"]
        x = best["x"]
        stands = v_lead < 0.3
        closing = max(0.0, -vrel)
        # does it report this vehicle: always when near; a vehicle that drives, less from have_m on; one that stands
        # and is closed on, far less (a chain: it has it for a while, or it has not)
        if stands and closing > c["stand_closing"]:
            p_have = float(np.interp(x, c["stand_have"][0], c["stand_have"][1]))
        else:
            p_have = float(np.interp(x, c["have"][0], c["have"][1]))
        if st["id"] != best["id"]:                       # another vehicle: looked at anew
            st["id"], st["on"] = best["id"], r.random() < p_have
        else:
            k = 1.0 - math.exp(-dt / c["have_tau"])
            if r.random() < k:
                st["on"] = r.random() < p_have
        if r.random() < dt / c["drop_every_s"]:          # a short loss inside a steady lead
            st["off_until"] = t + r.uniform(*c["drop_s"])
        if not st["on"] or t < st["off_until"]:
            return None
        moving = (not stands) or v_ego > 0.3
        sx_true = (c["x_rel_move"] if moving else c["x_rel_still"]) * x
        xm = x + st["ofs"] + gx * sx_true + r.gauss(0.0, c["x_white"] + c["x_white_rel"] * x)
        if stands:
            ve = c["v_stand_bias"] * v_ego + gv * (c["v_stand"] + c["v_stand_rel"] * v_ego) + r.gauss(0.0, c["v_white_stand"])
            sv = c["sv_stand"] + c["sv_stand_rel"] * x * (1.0 if v_ego > 0.3 else 0.0)
        else:
            sv = c["sv_move"] + c["sv_move_rel"] * x
            ve = -min(c["v_move_bias"] + c["v_move_bias_rel"] * v_lead, c["v_move_bias_max"]) + gv * sv + r.gauss(0.0, c["v_white_move"])
        if c["v_jump_every_s"] > 0.0 and not stands:
            # a frame or two whose speed is off by metres a second, stated as any other (docs/RADAR.md, section 16);
            # its own random numbers: the stream is what it was where there is no jump
            r3 = st.get("rng_jump")
            if r3 is None:
                r3 = st["rng_jump"] = random.Random(self.seed * 131 + 19)
                st["jump"] = [0, 0.0]
            if st["jump"][0] <= 0 and r3.random() < dt / c["v_jump_every_s"]:
                st["jump"] = [2 if r3.random() < c["v_jump_two"] else 1,
                              r3.choice((-1.0, 1.0)) * (c["v_jump"][0] + r3.expovariate(1.0 / c["v_jump"][1]))]
            if st["jump"][0] > 0:
                st["jump"][0] -= 1
                ve += max(st["jump"][1], -v_lead)        # (never a lead that reverses)
        out = dict(best)
        out["real"] = {"prob": round(r.uniform(*c["prob"]), 3), "x": max(xm, 0.6), "y": c["y_gain"] * best["y"] + r.gauss(0.0, c["y_white"]),
                       "v_rel": vrel + ve, "x_std": max(c["sx_floor"], c["sx_rel"] * x), "y_std": c["y_std"], "v_std": sv}
        return out

    def path_ahead(self, t, xs):
        """The road model's plan: the centre of the lane the ego is in, until the ego starts its lane change."""
        tr = self.truth_at(t)
        s_e = tr["s"] + CAM_TO_AXLE
        if self.lc_s0 is None or s_e >= self.lc_s0:
            return World.path_ahead(self, t, xs)
        out = []
        for x in xs:
            s = s_e + x
            px, py, _ = self._road_xy(s, -float(self.lane_shift(s)))
            out.append(self._to_car(tr, px, py)[1])
        return out

    def targets_at(self, t):
        return [{"id": o["id"], "x": o["x"], "y": o["y"], "vx": o["vx"], "vy": o["vy"], "kind": o["kind"],
                 "d": o["lane_offset"], "s": 0.0} for o in self.actors_at(t)]


    def road_context(self, t):
        """The road as a map and a lane tracker would give it, for the predictor (chris_integrator/predict; the dict
        its docstring lists), in the car frame of time t: the centre line of the lane the ego is in, the lanes
        beside it, junction arms and marked crossings. From the scenario's `layout` (n_left, n_right: lanes of the
        ego's direction beside the ORIGINAL ego lane; oncoming, n_oncoming, park_left, park_right, kerb_left_m,
        kerb_right_m), `junctions` [{"s", "arms": [(side, priority)], "control"}] and `crossings` [arc length].
        None for a scenario without a layout."""
        lay = self.spec.get("layout")
        if lay is None:
            return None
        tr = self.truth_at(t)
        s_e = tr["s"] + CAM_TO_AXLE
        k = self.ego_lane(t)
        pts = []
        for x in np.arange(0.0, 160.0, 5.0):
            s = s_e + float(x)
            px, py, _ = self._road_xy(s, k * LANE_W - float(self.lane_shift(s)))
            pts.append(list(self._to_car(tr, px, py)))
        out = {"centre": pts, "lane_width_m": LANE_W, "n_left": max(0, lay.get("n_left", 0) - k),
               "n_right": max(0, lay.get("n_right", 0) + k), "oncoming": 1.0 if lay.get("oncoming") else 0.0,
               "n_oncoming": lay.get("n_oncoming", 1), "park_left": lay.get("park_left", 0.0),
               "park_right": lay.get("park_right", 0.0), "quality": 0.9, "source": "sim"}
        for key in ("kerb_left_m", "kerb_right_m"):
            if lay.get(key) is not None:
                out[key] = lay[key] + (-k if key == "kerb_left_m" else k) * LANE_W
        arms = []
        for j in self.spec.get("junctions") or ():
            if not -40.0 <= j["s"] - s_e <= 160.0:
                continue
            for side, prio in j["arms"]:
                sg = 1.0 if side == "left" else -1.0
                ap = []
                for dist in np.arange(0.0, 65.0, 5.0):
                    px, py, _ = self._road_xy(j["s"], sg * float(dist) - float(self.lane_shift(j["s"])))
                    ap.append(list(self._to_car(tr, px, py)))
                arms.append({"pts": ap, "side": side, "s_m": j["s"] - s_e, "priority": prio, "control": j.get("control")})
        if arms:
            out["arms"] = arms
        xs = [{"s_m": sx - s_e, "half_m": 2.0} for sx in self.spec.get("crossings") or () if -30.0 <= sx - s_e <= 160.0]
        if xs:
            out["crossings"] = xs
        return out


# ---- the camera ------------------------------------------------------------------------------------------------
def rotation(pitch, yaw, roll):
    """device <- car (x forward, y right, z down): Rz(yaw) Ry(pitch) Rx(roll), as core/roadusers.Camera."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def project(R, f, cx, cy, P):
    """Points P (N, 3) in the camera-centred car frame (x fwd, y right, z down) -> (u, v, depth) arrays."""
    D = P @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return cx + f * D[:, 1] / D[:, 0], cy + f * D[:, 2] / D[:, 0], D[:, 0]


def ground_pixel(calib, x, y_left):
    """Pixel of a ground point (car frame, y left) through a `calib` message's camera, or None behind it."""
    R = rotation(float(calib.get("pitch") or 0.0), float(calib.get("yaw") or 0.0), float(calib.get("roll") or 0.0))
    u, v, d = project(R, float(calib.get("focal_px") or 910.0), float(calib.get("cx") or 640.0),
                      float(calib.get("cy") or 360.0), np.array([[x, -y_left, float(calib.get("height_m") or 1.22)]]))
    return None if not d[0] > 0.3 else (float(u[0]), float(v[0]))


def box_corners(o, height):
    """The actor's 3D box corners (8, 3) in the camera-centred frame (x fwd, y right, z down)."""
    ch, sh = math.cos(o["heading"]), math.sin(o["heading"])
    pts = []
    zg = height - o["dz"]
    for lx in (-o["L"] / 2, o["L"] / 2):
        for ly in (-o["W"] / 2, o["W"] / 2):
            x = o["x"] + lx * ch - ly * sh
            y = o["y"] + lx * sh + ly * ch
            pts.append((x, -y, zg))
            pts.append((x, -y, zg - o["H"]))
    return np.array(pts)


# ---- the detector ----------------------------------------------------------------------------------------------
VIEWS = (  # (view, roi) as the unit sends them; the wide view of the recordings is [0, 0, 1280, 446]
    (0, (0, 0, 1280, 446)),
    (1, (160, 90, 1120, 410)),
)

DET_DAY = dict(
    rate_hz=5.0,             # detector slots; a slot is skipped with p_skip (recorded: 3.4 Hz from 5 Hz slots)
    p_skip=0.32,
    latency_s=(0.125, 0.165),  # arrival after the frame's time (recorded lights_ms ~100 + transport; rate.latency_ms 125-160)
    # size: a box is detectable from h_min px (full-frame px) and reliable from h_full px, per view
    h_min=(16.0, 10.0), h_full=(32.0, 20.0),   # assumed (no day recording): below the night minima
    p_miss=0.15, miss_run=2.0,     # steady miss share of a detectable object, mean run length (messages)
    vru_factor=0.9,                # detection probability factor for pedestrians
    min_frac_w=0.5, min_frac_h=0.4,  # share of the box that must be inside the region
    edge_px=2.0, edge_rel=0.03,    # left/right/top edge noise (1 sigma): px + share of the box size
    bottom_px=3.0, bottom_rel=0.04,  # bottom edge noise: core/roadusers PROJ_CFG's documented numbers
    bottom_bias_rel=0.02,          # per-actor persistent bottom-edge offset (1 sigma, share of the box height)
    offaxis_deg=12.0, offaxis_factor=1.0,  # detection factor for objects more than offaxis_deg off the axis
    p_gross=0.02,                  # share of boxes placed beside the object by 0.3-1.0 box widths
    p_car_as_truck=0.03, p_truck_as_car=0.30, p_person_as_rider=0.02,
    score=(0.62, 0.12),            # mean, sigma of a true box's score (scaled by the size ramp below)
    fp_transient_per_min=1.0,      # single-message boxes at random places
    fp_fixed_per_min=0.1,          # image-fixed boxes lasting fp_dur_s (reflection, sticker, street furniture far away)
    fp_post_per_min=0.3,           # roadside posts called "person": world-fixed, lasting fp_dur_s
    fp_dur_s=(0.5, 2.0), fp_p_det=0.8,
    occl_cover=0.6,                # a box covered by nearer (reported-size) boxes for >= this share is not reported;
                                   # None: no occlusion at all (the brief's "occlusion ignored")
    pitch_err_deg=0.4,             # true pitch - pitch of the calib message (sign random per seed unless given)
    yaw_err_deg=0.2,               # true yaw - calib yaw (sign random per seed)
    pitch_per_mps2_deg=0.15,       # body pitch: nose down 0.15 deg per m/s^2 of braking (1.5 deg/g)
    pitch_bump_deg=0.08, pitch_bump_tau_s=0.4,  # road-roughness pitch (Gauss-Markov)
    # ---- detection inputs (lane detin; docs/VISUAL_RADAR_EVAL.md "Detection inputs"): every option OFF here; with
    # all of them off the messages are bit-identical to the simulator without them. M = measured (roadsense
    # docs/lanes/detin-detection-inputs.md, roadsense-signs docs/DETECTION_INPUTS.md, detin-emb-distances.json),
    # A = assumed. Everything new is drawn from a second generator (seed * 31 + 7), never from the base stream.
    visible_boxes=False,     # an actor's box = bounding box of the part of its projected box that nearer actors (and
                             # `roadside` occluders) do not cover and that lies inside the 1280 x 720 frame
    vis_grid=24,             # raster cells per box side for that (A: resolution only)
    occl_pd_from=0.15, occl_pd_at=0.5,  # detection probability x1 at cover <= occl_pd_from, falling linearly to
                             # x occl_pd_at at cover = occl_cover (dropped beyond, as before) (A)
    roadside=None,           # world occluders that are no road users (with visible_boxes; vectors: their own latent):
                             # e.g. ROADSIDE (posts, trees with crowns, low kerbside railings / hedges; density A)
    flags=False,             # trunc / occ / occ_by / occ_edges from the EMITTED boxes, signd/detin.cc's rule (ported)
    low=None,                # low-score list floor (e.g. 0.10): `road_users_low`; None = off
    low_thr=(("person", 0.40), ("rider", 0.35), ("car", 0.40), ("truck", 0.40), ("bus", 0.40), ("train", 0.50),
             ("motor", 0.35), ("bike", 0.35)),   # class thresholds of the first list (signd lights.h ru_thr): a low
                             # box scores uniformly in (low, threshold]
    p_low_run=0.68,          # a missed actor inside a miss run (miss chain state) is in the low list: M (gap passes with
                             # a low box on the object at floor 0.10: warsaw-city 68 %, night rides 75-100 %)
    p_low_draw=0.4,          # ... missed by the size ramp / off-axis / partial-cover draw: M (BDD100K: 41 % of the misses)
    p_low_small=0.5, low_h_from=(0.5, 0.8),  # below the first list's h_min: p_low_small x a ramp from low_h_from[0] to
                             # [1] x h_min (A; aims at M: boxes under 30 px found 15 % -> 46 % with the low list)
    p_low_occl=0.3, low_occl_max=0.85,  # an actor dropped for cover >= occl_cover but < low_occl_max (A: its visible
                             # part still scores)
    low_edge_x=1.5, low_edge_rel=0.10,  # low box edge noise: 1.5 x the px terms, relative term 0.10 (M, BDD100K)
    low_cls_wrong=0.05,      # class wrong (M: right 95 % against 98 %)
    low_clutter=0.65,        # low boxes on nothing per pass (M x A: ride rate of low boxes on no first-list object,
                             # day 1.22 x 0.93, x 0.57 = BDD100K's share of those on no label at all)
    low_clutter_fixed=0.3, low_clutter_dur_s=(1.0, 2.0), low_clutter_p_det=0.6,  # share of clutter at one image place
                             # for 1-2 s, re-boxed with p per pass (A: as the camera's false boxes recur)
    p_low_beside=0.15,       # per first-list actor box: a low box on part of / beside it, IoU <= the NMS limit (M range:
                             # rides 0.04-0.45 per first-list box, day 0.18; A pick)
    low_max=20, low_nms=0.5,  # signd: at most 20 low boxes a pass; dropped when a first-list or better low box
                             # overlaps by IoU > 0.5
    emb=None,                # None | "yuv3x3" | "reid32+yuv3x3": `emb` per box (both lists) and `emb_kind`
    emb_level=0.0,           # common level of the nine Y cells ((Y - 110) / 50) of the scene (A: day 0, night -1.5)
    emb_max=16,              # reid32+yuv3x3: vectors on at most this many boxes a pass (signd --lights-ru-emb-max)
    lamps=False,             # lamp pairs (night only; never by day: the detector's frame-darkness gate)
    lamp_p=0.65,             # found on a LIT vehicle facing within lamp_cone_deg: M (61-73 % of night vehicle boxes)
    lamp_p_unlit=0.05,       # ... on a parked (unlit) one: reflections of the ego's headlamps, colour red / unknown (A)
    lamp_cone_deg=40.0,      # rear or front within this of the line of sight (A)
    lamp_S=(0.67, 0.12),     # lamp separation per actor: 0.67 x width x exp(N(0, 0.12)) (A: ~1.2 m for a car)
    lamp_h_rel=0.6,          # lamp height as a share of the body height (A)
    lamp_wrong=0.1, lamp_wrong_x=(0.6, 0.9),  # a pair on the wrong blobs: separation x 0.6-0.9 (M: by-eye sheet, ~1 in 10..15)
    lamp_unsteady=None,      # None: as above. True or (p_same, lo, hi): the pair as measured from box to box on the lead of
                             # the recorded drives (docs/RADAR.md, section 16): the same two lamps with p_same (0.45), else
                             # other blobs, the separation x a factor log-uniform in lo..hi (0.55..1.25), drawn anew per box:
                             # the change of ln(separation) between successive pairs is then off by more than 0.1 in 0.6
                             # of them (measured 0.58) and by more than 0.2 in 0.4 (0.39), stated 2 % as ever
    lamp_unknown=0.13, lamp_colour_wrong=0.03,  # colour unknown / wrong (M: 19 of 142 unknown; sheet: 28 of 30 right)
    lamp_noise=(0.35, 0.02), lamp_small_px=10.0, lamp_small_noise=0.8,  # separation noise hypot(0.35 px, 2 %) (M);
                             # under 10 px 0.8 px (M: the pair flips between lamps and reflections); stated sep_std
                             # = the detector's hypot(0.25 px per centroid, 2 %) whatever the size
    scale_corr=False,        # with `scale_rate`: per actor and pass a noisy log size, the rate = WLS slope over the
                             # window's samples (successive values share errors); lamp-pair rates with `lamps` at night
    scale_occ_max=0.3,       # no patch value from a box covered more than this (A)
    scale_cover_step=0.4,    # (scale_cover) ... and no value across a change of the part's log size beyond this (A)
    scale_cover=None,        # None: as above. A share (0.15 M): the patch of a box covered by this much or more is the
                             # part in view (with `visible_boxes`: its log size the visible box's, half the logarithm
                             # of its area), also beyond scale_occ_max: what the detector on the car does (M, drives
                             # of 1 Dec 2026: such values read 30-45 % of the rate off, towards "closing faster", with
                             # the stated sigma of a whole box). The part in view grows as the nearer thing uncovers it
    scale_inc_T=0.6,         # the per-pass alignment error's variance per second: a value over 0.6 s has the base
                             # model's std (A: the typical baseline of the recorded values)
    lamp_scale_min_n=3, lamp_scale_min_px=10.0, lamp_scale_step=0.25, lamp_scale_x=1.5,  # signd scale.cc's lamp
                             # line: >= 3 passes, separations >= 10 px, no step above 0.25 in ln, std x 1.5 (M)
    lamp_scale_tail=(0.1, 3.0),  # a lamp sample is off by tail[1] x its noise with probability tail[0] (A: heavier tail)
    pose=None,               # the pose head (lane viewhead, contract "pose1"): None = off; True or a dict of POSE overrides
)
DET_NIGHT = dict(
    DET_DAY,
    h_min=(22.0, 13.0), h_full=(50.0, 32.0),   # recorded night minimum box heights: 22.4 px wide, 12.8 px zoom
    p_miss=0.45, miss_run=3.0,
    vru_factor=0.6,
    offaxis_factor=0.5,            # outside the low beam, unlit: rows of parked cars are mostly missed (recordings)
    p_gross=0.05,
    edge_px=3.0, edge_rel=0.04,
    bottom_px=4.5, bottom_rel=0.06, bottom_bias_rel=0.03,   # dark car bodies: 1.5x the documented edge noise
    score=(0.58, 0.13),
    fp_transient_per_min=3.0, fp_fixed_per_min=0.5, fp_post_per_min=1.0,
    p_low_run=0.75,          # M: a1-night-fog 75 %, krakow-night-tunnel 6 of 7, gdansk-night-snow 4 of 4
    low_clutter=0.35,        # M x A: night rides 0.55-1.04 low boxes a pass, 87-99 % on no first-list object, x 0.57
    p_low_beside=0.2,        # M range (night rides 0.17-0.45 per first-list box); A pick
    emb_level=-1.5,          # A: a dark scene (Y ~ 35)
)

# Night and rain, drops on the glass: the detector as it was on the recorded rides of 1 December 2026 (docs/RADAR.md,
# section 15; M = measured there against the road model's lead at a probability of 0.9 or more, A = assumed). Taken with
# the parameter `rain` (True, or a dict of RAIN overrides; the preset names take "+rain": "detin_pose_scale+rain"): the
# DET_RAIN entries replace the night's where the caller has not given them, and the `rain` dict adds what the night's
# model has no word for. Off (the default) nothing of it is read and the stream is what it was, draw for draw.
DET_RAIN = dict(
    p_miss=0.22, miss_run=4.0,     # M: the lead in the first list in 0.53-0.79 of the passes while driving (0.97-0.99 by
                                   # day), in runs: 4-12 s between two first-list boxes of a lead that stands
    score=(0.55, 0.14),            # M: first-list scores on the lead 0.41-0.59 where the day has 0.8
    p_low_run=0.45, p_low_draw=0.4,  # M: of the first list's misses of the lead the low list has 0.30-0.55
    low_clutter=0.9, low_clutter_fixed=0.1,   # M: 1.08 low boxes a pass (2.05 at dusk), 5 % of them on the lead, 13 % a
                                   # first-list box again; 9 % of those on nothing recur at one place for 4 passes or more
    p_low_beside=0.15,
)
RAIN = dict(
    # a box that reaches the bottom of its view (a vehicle nearer than the view's first ground point), per view: the
    # chance of a first-list box as a share of the night's (M: the zoom view gives next to nothing of a vehicle within
    # 15 m; the wide view 0.53 of a lead that stands within 8 m, 0.11 at 8-15 m)
    cut=(0.95, 0.25),
    # outages: per actor within near_m, out_per_min times a minute the detector loses it altogether for out_s (drops
    # lit by its brake lights: 20 s without a box of either list 3.5 m behind a car, 20:59:00; A: rate and spread),
    # in which the low list has it with p_low_out per pass (M: 5 passes of 85)
    near_m=20.0, out_per_min=0.6, out_s=(3.0, 15.0), p_low_out=0.12,
)

# Roadside occluders that are no road users (posts, trees, low kerbside railings / hedges), per km and side of the road,
# |lateral| in `lat` m from the original lane centre (the kerb line beyond parked cars): A. Used with visible_boxes.
ROADSIDE = dict(post_per_km=25.0, tree_per_km=15.0, hedge_per_km=6.0, lat=(4.0, 5.2))

# The preset: everything on at the recommended values (the detector's documented switch-on set: floor 0.10, flags,
# model-free vector, lamps). scale_corr acts only together with a `scale_rate` dict (tools/visual_radar_eval.py
# SCALE_DAY / SCALE_NIGHT). DETIN_REID: the same with the learnt vector kind.
DETIN = dict(visible_boxes=True, roadside=ROADSIDE, flags=True, low=0.10, emb="yuv3x3", lamps=True, scale_corr=True,
             world={"dims_spread": True})   # "world": read by scenario() / ScenarioWorld (DetectorSim ignores it)
DETIN_REID = dict(DETIN, emb="reid32+yuv3x3")
# The detector's scale rate as the car's unit sends it (`--lights-ru-scale`): precision and coverage as measured on
# recorded rides (docs/VISUAL_RADAR_EVAL.md). `scale_rate: "auto"` (or true) in the parameters is the day's or the
# night's of these, by the run; the presets "scale" (today's stream + the scale rate) and "detin_scale",
# "detin_pose_scale" (det_params_arg) say that.
SCALE_DAY = {"px": 0.08, "rel": 0.002, "p": 0.78, "min_dt": 0.2, "max_dt": 1.0, "max_std": 0.06}
SCALE_NIGHT = {"px": 0.45, "rel": 0.004, "p": 0.6, "min_dt": 0.2, "max_dt": 1.0, "max_std": 0.06}
DETIN_KEYS = ("visible_boxes", "roadside", "flags", "low", "emb", "lamps", "scale_corr", "pose")

# The pose head (lane viewhead; roadsense docs/ARCHITECTURE.md "Pose of a road user", contract "pose1"; how a tracker
# takes it: docs/lanes/detin-consumption-design.md section 9, the numbers: chris-pose MODEL_CARD.md). M = measured
# there (held-out KITTI drives, the detector's own boxes), F = fitted here to M numbers (a fitted model parameter,
# the M targets named beside it), A = assumed. Error units: degrees; ground-point rows in box heights (the emitted
# box's on a whole box, the TRUE box's where the bottom is hidden, as the card measures them), columns in box widths.
# The time structure of every error: a unit-variance mixture of a per-actor constant (share f_off), a first-order
# autoregressive part (share f_ar, time constant T s) and a white rest; per-actor state carried across passes.
# A heteroscedastic scale exp(s_lam y) (y one standard normal per actor and quantity: the head knows it, the stated
# sigma carries it) and unstated outliers (a second process of the same time structure times kout, switched on with
# probability pi by a per-actor state redrawn on average every out_T s, so the tails do not break the time
# correlation) give the heavy tails with an honest core: *_tail = (s_lam, kappa = stated sigma / scale, pi, kout), F
# by simulation to the M within-1/2/3-sigma shares and 90 %-point-to-median ratios. Medians are the M medians: the
# scale is normalised so that the median |error| of the mixture is the stated median.
POSE = dict(
    max_n=4,                 # boxes a pass; more take turns over the passes (signd --lights-ru-pose-max default, M)
    min_px=8.0,              # no pose on a box under 8 px a side (signd pose.cc, M)
    classes=("car", "truck", "bus", "train"),   # vehicle classes of either list, first list by area then low (signd, M)
    night="open",            # "open" (open roads: as by day) | "city" (a lit city street, rides 9.5: flips x city_q, `p`
                             # and `flip` stated as by day, i.e. too sure; A, no labels at night)
    city_q=2.0,              # A (design 9.6)
    out_T=5.0,               # time constant of the outlier switch (A: long, so the tails keep the errors' time correlation)
    # ---- heading: truth (the heading against the line of sight, clockwise from above) + e, or the opposite + e
    yaw_med=dict(rear=1.36, front=1.6, threequarter=3.44, side=5.9),  # median |e| in the lobe of a VISIBLE box by the
                             # TRUE view class: the card's rear / front / three-quarter medians 1.7 / 2.0 / 4.3 (M, all
                             # boxes) x 0.8 (M: visible 2.0 against all 2.5 deg); side A: x4 of rear/front (design 9.6;
                             # the card's 14.2 deg median includes its 17.6 % flips and 19 % errors over 30 deg)
    yaw_occ=((0.1, 1.6), (0.5, 1.75)),   # x factor above cover 0.1 / 0.5 (M: 3.2 / 3.5 deg partly / largely occluded
                             # against 2.0 visible; truth cover of the silhouette by nearer things)
    yaw_cut_side=(0.1, 1.9),  # a side cut by the view or the frame by more than 0.1 of the box width: x1.9 (M: 4.8
                             # against 2.5 deg for truncation > 0.1)
    yaw_cut_bottom=2.0,      # x (1 + 2 s) for a bottom cut by share s of the true box height (M: 1.8 -> 3.7 deg at 0.55)
    yaw_time=(0.209, 0.607, 0.65),  # (f_off, f_ar, T): F to the M correlations 0.73 / 0.65 / 0.50 / 0.33 / 0.24 at
                             # 0.1 / 0.2 / 0.5 / 1 / 2 s (fit: 0.729 / 0.655 / 0.490 / 0.339 / 0.237); white 0.184
    yaw_tail=(0.654, 1.219, 0.249, 2.07),   # F to M: 68.6 / 91.7 % within 1 / 2 stated, 2.8 % beyond 3, 90 % point /
                             # median 4 (rear 7.7 / 1.7, front 6.7 / 2.0); fit 68.6 / 91.7 / 2.77 %, 4.00
    # flips (within 52.5 deg of the opposite heading) and "elsewhere" (52.5-127.5 deg off): a per-actor three-state
    # process redrawn on average once every flip_T s (lobe / flip / elsewhere with the box's q, qe)
    flip_T=0.35,             # F to M: 45 % of KITTI's 137 tracks (about 5 s each at 10 Hz, 5.4 % of the boxes flipped)
                             # have no flipped box: exp-distributed track lengths, 0.946 / (1 + 0.054 x 5 s / flip_T) =
                             # 0.45 gives 0.25-0.36 s (a redraw "about once a second" would leave 70-75 % unflipped);
                             # then 4 % of the poses 0.2 s apart change their end (rides by day: 1.4-4.7 %)
    q_flip=dict(rear=0.038, front=0.033, threequarter=0.057, side=0.066),  # F: M over-90-deg shares 4.9 / 3.4 / 8.9 /
                             # 17.6 % less half of qe (an "elsewhere" error is over 90 deg half the time); all boxes
    q_else=dict(rear=0.022, front=0.002, threequarter=0.064, side=0.22),   # F: twice the M share between 30 and 90 deg
                             # (1.4 / 0.1 / 4.2 / 19.3 %) less the in-lobe tails beyond 30 deg; all boxes
    q_vis=0.65,              # q, qe of a visible box = the all-box numbers x this (M: 4.8 % over 90 deg visible, 6.2 all:
                             # x 0.77, less the confused actors' share below, F)
    p_confused=0.015,        # share of actors the head reads the wrong way round most of the time (M: 1.5 % of the tracks
                             # flipped in more than half their boxes; transient flips alone give none)
    q_confused=0.7,          # their flip probability (A); the stated `flip` knows it (honest)
    q_cut_side=(0.116, 0.086),  # (q, qe) at least this with a side cut > 0.1 (F: M 15.9 % over 90, 22.2 % over 30)
    q_occ=((0.1, 1.46), (0.5, 1.67)),   # x factor above cover 0.1 / 0.5 (M: 7.0 / 8.0 % over 90 deg partly / largely
                             # occluded against 4.8 % visible)
    q_cut_bottom=(0.12, 0.08),  # + (dq, dqe) x s for a bottom cut by share s (F to M: over 30 deg 3.1 -> 15.2 % at
                             # s = 0.55 on whole vehicles cut artificially)
    q_max=0.6,               # cap of q + qe (A)
    p_conc=7.0,              # the stated (p, flip, else) ~ Dirichlet(p_conc x (1-q-qe, q, qe) + one-hot(true state)):
                             # honest by construction (P(state | stated) = stated), skewed: most flips near 0, a few
                             # near 0.4 (A: the card's stated flip bins run 0.004 .. 0.415)
    vp_acc=dict(rear=0.904, front=0.928, side=0.486, threequarter=0.885),  # view class right, by class (M)
    vp_conc=8.0,             # vp_conf ~ Beta(c acc + right, c (1 - acc) + wrong): honest (A shape)
    # ---- near-face row `gn`
    gn_med=0.028,            # median |e| on whole boxes, emitted box heights (M: 0.028; robust sigma 0.0436)
    gn_view=dict(rear=(1.06, -0.0027), front=(0.95, 0.0036), side=(1.44, -0.0137), threequarter=(0.91, 0.0196)),
                             # (x median, bias) by view on whole boxes (M: robust sigmas 0.0463 / 0.0413 / 0.0628 /
                             # 0.0398 against 0.0436; biases as the card's)
    gn_occ=1.39,             # x on a box covered by more than 0.1 but its bottom seen (M: 0.039 against 0.028)
    gn_cut_side=(0.1, 0.3, 5.0),   # x up to 5 for a side cut from 0.1 to 0.3 of the box width (M: 0.140 against 0.028
                             # for truncation > 0.1; the ramp A); with a hidden bottom the larger of the two models (A)
    gn_box_corr=0.72,        # on whole boxes the error's core shares the detector's own bottom-edge error of that box
                             # (same pixels): core = sqrt(1-k^2) x own + k x the standardised bottom-edge error (M: the
                             # two errors correlate 0.72; the sim's bottom edge is white from pass to pass, so this lowers
                             # gn's time correlation on whole boxes, see the lane report)
    gn_time=(0.197, 0.803, 0.394),  # F (no white part) to the M correlations 0.68 / 0.26 at 0.2 / 1 s (0.82 at 0.1 s
                             # against M 0.86)
    gn_tail=(0.293, 1.017, 0.0, 0.0),   # F to M whole boxes: 70.2 / 93.3 % within 1 / 2, 1.27 % beyond 3, 90 % /
                             # median 0.075 / 0.028, without outliers (they would break the box correlation): fit 69.3 /
                             # 95.8 / 0.25 %, 2.68 (the tails beyond 2 sigma lighter than M)
    # hidden bottom, cut by the view (crop margin keeps the pixels) or the frame (black beyond); rows: cut share s,
    # median |e| / TRUE box height, bias, kappa (stated / scale, F to the M within-one-sigma share); M table
    gn_cut_view=((0.0, 0.028, 0.004, 1.25), (0.10, 0.037, 0.004, 1.73), (0.25, 0.075, 0.005, 1.26),
                 (0.40, 0.076, 0.000, 1.49), (0.55, 0.059, -0.006, 1.90)),   # M medians, biases; kappa F to M within one
                             # sigma 70.2 / 90.5 / 79.6 / 86.6 / 92.2 % (within two 93.3 / 99.3 / 98.0 / 98.9 / 98.9 %)
    gn_cut_frame=((0.0, 0.028, 0.004, 1.25), (0.10, 0.059, 0.031, 1.53), (0.25, 0.067, 0.017, 1.38),
                  (0.40, 0.072, 0.015, 1.55), (0.55, 0.055, -0.012, 1.79)),  # M; kappa F to 70.2 / 86.7 / 82.8 / 86.6 /
                             # 91.2 %; beyond 0.55 the median grows by (1 + s - 0.55) (A)
    gn_cut_tail=(0.1, None, 0.03, 2.5),   # A (the cut rows are near-Gaussian: 90 % point / median 2.4-3.0)
    # gn_cut_reach: (share of the view's height, its spread between vehicles) | None. The ground point of a box cut
    # by the VIEW is an extrapolation below the picture, and it reaches only so far: on the drives of 2026-11-26/27,
    # against the road model's lead, the point of a lead nearer than 6 m lay 85-125 px below the wide view's cut (rows
    # 0-446) and 50-95 px below the narrow view's (90-410), where the wheels stood 150-250 px below it: read as a
    # range 2.5 m far in the wide view and 6 m in the narrow one (chris-integrator docs/RADAR.md, section 12). None
    # (the presets): not modelled, the cut rows of the M table as they are (they end at a cut share of 0.55)
    gn_cut_reach=None,
    gn_under=(0.051, 0.0),   # near face under a nearer box: median, bias (M: median 0.051, 90 % point 0.236)
    gn_under_tail=(0.880, 0.790, 0.073, 1.28),   # F to M: 61.1 / 80.9 % within 1 / 2 stated (too small), 90 % point
                             # / median 0.236 / 0.051; fit 55.8 / 87.1 %, 4.60
    # ---- footprint centre `gc`: column + e x emitted box width; row = gn's row + the half depth as the head sees it
    gc_u_med=(0.021, 0.046),  # median |e| whole / covered (M); a side cut multiplies as gc_u_cut_side
    gc_u_cut_side=(0.1, 0.3, 6.0),   # up to x6 (M: 0.127 against 0.021 box widths; 22 px against the box centre's 60)
    gc_u_tail=(0.862, 1.369, 0.122, 1.82),   # F to M: 79.0 / 97.1 % within 1 / 2, 0.51 % beyond 3, 90 % / median
                             # 7.04 / 1.51 px; fit 79.0 / 97.2 / 0.59 %, 4.66
    gc_depth=(0.093, 0.039),  # ln error of the half depth: per-actor offset / scatter sigmas (A: as the head's length)
    gc_v_extra=0.10,         # stated gc sigma_v = hypot(gn's, 0.10 x |half depth| px) (A)
    # ---- footprint corners `gl` / `gr` (leftmost / rightmost bottom corner on the faces seen)
    corner_u_med=(0.027, 0.048),   # median |e| in box widths, whole / covered (M: gl 0.029 / 0.045, gr 0.025 / 0.052)
    corner_v_med=(0.035, 0.041),   # median |e| in box heights (M: gl 0.036 / 0.040, gr 0.034 / 0.042)
    corner_v_share=0.6,      # the corner rows share this x gn's error (A: same pixels)
    corner_cut_side=(0.1, 0.3, 2.7),   # x up to 2.7 with a side cut (M: 0.059-0.080 against 0.027 box widths)
    corner_tail=(0.582, 1.202, 0.127, 1.94),   # F to M (gl u): 72.8 / 95.1 % within 1 / 2, 1.19 % beyond 3, 90 % /
                             # median 7.71 / 2.16 px; fit 72.8 / 95.2 / 1.28 %, 3.57 (used for all corner coordinates)
    # ---- dimensions (ln error per actor offset + scatter; M for cars: no information beyond the prior)
    dim_err=dict(car=((0.0, 0.0, 0.0), (0.093, 0.047, 0.069), (0.039, 0.021, 0.030)),
                 truck=((-0.40, -0.10, -0.382), (0.10, 0.05, 0.08), (0.04, 0.02, 0.03))),
                             # (bias, offset sigma, scatter sigma) of ln length / width / height: car M (track offsets
                             # 0.093 / 0.047 / 0.069, scatter 0.039 / 0.021 / 0.030); truck (the sim's lorry): height bias
                             # M (lorries read 0.382 low), the rest A (read as a van)
    dim_std=dict(car=(0.10, 0.05, 0.075), truck=(0.12, 0.06, 0.09)),   # stated: car M-honest, truck A (too sure)
    # ---- occlusion, truncation, kind, seen
    occ_true=0.1,            # truth "partly occluded or more": silhouette cover above this or the bottom under a box (A)
    occ_agree=0.877,         # `occ` on the right side of 0.5 (M)
    trunc_noise=0.03,        # `trunc` = the true share outside the picture + N(0, this) (A)
    kind_right=0.996,        # kind[0] >= 0.5 on a vehicle (M: 99.6 %)
    seen_right=0.94,         # the seen probabilities on the right side of 0.5 (M: 93.0 / 94.2 / 93.0 / 90.8 %)
)
DETIN_POSE = dict(DETIN, pose=POSE)


def pose_params(v):
    """The `pose` option's parameter dict: None for off, POSE for True, POSE updated by a dict."""
    if not v:
        return None
    out = dict(POSE)
    if isinstance(v, dict):
        out.update(v)
    return out


# The road model's lead as measured on the recorded drives (docs/RADAR.md, section 13), for the world option
# `lead_real` (ScenarioWorld._lead_real): against the stop distance + the car's odometer on approaches to a lead that
# stands, the lead's own speed integrated, and the tracker's settled objects on the path.
LEAD_REAL = dict(
    # whether it reports the vehicle (probability >= 0.9), by distance: one that drives or that the car follows /
    # one that stands and is closed on faster than stand_closing; held or lost for have_tau at a time
    have=((0.0, 25.0, 32.0, 50.0, 65.0), (0.99, 0.98, 0.6, 0.2, 0.0)),
    stand_have=((0.0, 8.0, 15.0, 25.0, 40.0), (0.99, 0.95, 0.7, 0.3, 0.1)), stand_closing=3.0, have_tau=1.0,
    drop_every_s=170.0, drop_s=(0.05, 0.7),          # short losses inside a steady lead
    prob=(0.97, 1.0),
    # the distance: an offset per ride (where the network's zero is against the camera's), a slow part (share of the
    # distance; while both stand a smaller one) that lives x_tau, a white part
    x_offset=0.3, x_rel_move=0.085, x_rel_still=0.04, x_tau=1.2, x_white=0.05, x_white_rel=0.02,
    sx_rel=0.09, sx_floor=0.27,                      # ... and what it states
    # the range's rate, of an image pair pair_s apart. Of a lead that stands: a bias with the car's own speed, a slow
    # part, a little white; states sv_stand (+ sv_stand_rel x the distance while the car moves). Of one that drives:
    # it under-reads the opening (v_move_bias + v_move_bias_rel x its speed), a slow part of what it states, white
    pair_s=0.2, v_tau=2.0,
    v_stand_bias=0.05, v_stand=0.06, v_stand_rel=0.02, v_white_stand=0.02, sv_stand=0.04, sv_stand_rel=0.015,
    v_move_bias=0.1, v_move_bias_rel=0.03, v_move_bias_max=0.35, v_white_move=0.1, sv_move=0.25, sv_move_rel=0.03,
    # its lateral place says little of where the vehicle is in the lane
    y_gain=0.2, y_white=0.17, y_std=0.19,
    # the speed of a lead that drives is off by more than 1.5 m/s for a frame or two, with the sigma it states of any
    # frame (measured on 60 min with a lead, 26 November to 1 December 2026: 45 times, 0.75 a minute, 59 frames, three
    # of them beyond 3 m/s, one by 6; docs/RADAR.md, section 16). v_jump_every_s: one per this long (0: none, the
    # stream as it was; 80: as measured); its size v_jump[0] + an exponential of mean v_jump[1], either sign; two
    # frames long with probability v_jump_two. The preset suffix `+jump` (after `+lead`) sets 80
    v_jump_every_s=0.0, v_jump=(1.5, 0.6), v_jump_two=0.3,
)


def det_params_arg(s):
    """A DetectorSim parameter dict from a command line / environment string: "detin" (DETIN), "detin_reid"
    (DETIN_REID), "detin_pose" (DETIN_POSE), or a JSON object ({"detin": true, ...} / {"detin_pose": true, ...} start
    from the preset and override; "pose": true or a dict of POSE overrides switches the pose head on)."""
    s = s.strip()
    if s.endswith("+pairs"):                        # ... with the lamp pair found on other blobs from box to box
        d = det_params_arg(s[:-6])
        d["lamp_unsteady"] = True
        return d
    if s.endswith("+lead+jump"):                    # ... the lead as measured, with its speed's jumps (LEAD_REAL)
        d = det_params_arg(s[:-10])
        d["world"] = dict(d.get("world") or {}, lead_real={"v_jump_every_s": 80.0})
        return d
    if s.endswith("+lead"):                         # ... with the road model's lead as measured (world `lead_real`)
        d = det_params_arg(s[:-5])
        d["world"] = dict(d.get("world") or {}, lead_real=True)
        return d
    if s.endswith("+rain"):                         # ... as a detector in rain at night (DET_RAIN, RAIN)
        d = det_params_arg(s[:-5])
        d["rain"] = True
        return d
    if s in ("detin", "detin_reid", "detin_pose"):
        return dict({"detin": DETIN, "detin_reid": DETIN_REID, "detin_pose": DETIN_POSE}[s])
    if s in _SCALE_PRESETS:                         # ... with the detector's scale rate (SCALE_DAY / SCALE_NIGHT)
        return dict(_SCALE_PRESETS[s](), scale_rate="auto")
    d = json.loads(s)
    if not isinstance(d, dict):
        raise ValueError("detector parameters: a JSON object, 'detin', 'detin_reid', 'detin_pose', 'scale', "
                         "'detin_scale' or 'detin_pose_scale'")
    base = {}
    for k, pre in (("detin", DETIN), ("detin_reid", DETIN_REID), ("detin_pose", DETIN_POSE)):
        if d.pop(k, None):
            base = dict(pre)
    base.update(d)
    return base


_SCALE_PRESETS = {"scale": dict, "detin_scale": lambda: DETIN, "detin_pose_scale": lambda: DETIN_POSE}

FLAGS_CFG = dict(edge_px=2.0, tie_px=2.0, tie_rel=0.04, edge_hidden=0.5)   # signd RuFlagsConfig defaults
FRAME = (1280, 720)
EDGE_BITS = {"l": 1, "t": 2, "r": 4, "b": 8}


def _bits(s):
    return sum(EDGE_BITS[c] for c in s)


def _letters(bits):
    return "".join(c for c, v in (("l", 1), ("t", 2), ("r", 4), ("b", 8)) if bits & v)


def ru_nearer(a, b, cfg=FLAGS_CFG):
    """signd detin.cc ru_nearer: a, b = (box, cut bits = clip | trunc). +1 a nearer, -1 b nearer, 0 not ordered."""
    ca, cb = a[1] & 8, b[1] & 8
    if ca and cb:
        return 0
    if ca:
        return 1
    if cb:
        return -1
    tie = max(cfg["tie_px"], cfg["tie_rel"] * max(a[0][3] - a[0][1], b[0][3] - b[0][1]))
    d = a[0][3] - b[0][3]
    return 1 if d > tie else (-1 if d < -tie else 0)


def flag_one(u, self_i, occluders, cfg=FLAGS_CFG):
    """signd detin.cc flag_one: u = (box, cut bits); occluders: [(box, cut bits)] -> (occ, occ_by, occ_edges bits);
    occ 0 / occ_by -1 when nothing covers it."""
    x0, y0, x1, y1 = u[0]
    w, h = x1 - x0, y1 - y0
    if not (w > 0) or not (h > 0):
        return 0.0, -1, 0
    G = 16
    cov = [[0] * G for _ in range(G)]
    best, occ_by, anyc = 0.0, -1, False
    for j, o in enumerate(occluders):
        if j == self_i:
            continue
        ob = o[0]
        ix0, iy0, ix1, iy1 = max(x0, ob[0]), max(y0, ob[1]), min(x1, ob[2]), min(y1, ob[3])
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        if ru_nearer(o, u, cfg) < 0:
            continue
        anyc = True
        a = (ix1 - ix0) * (iy1 - iy0)
        if a > best:
            best, occ_by = a, j
        c0 = max(0, int(math.ceil((ix0 - x0) / w * G - 0.5)))
        c1 = min(G - 1, int(math.floor((ix1 - x0) / w * G - 0.5)))
        r0 = max(0, int(math.ceil((iy0 - y0) / h * G - 0.5)))
        r1 = min(G - 1, int(math.floor((iy1 - y0) / h * G - 0.5)))
        for r in range(r0, r1 + 1):
            row = cov[r]
            for c in range(c0, c1 + 1):
                row[c] = 1
    if not anyc:
        return 0.0, -1, 0
    n = sum(sum(r) for r in cov)
    el = sum(cov[i][0] for i in range(G))
    er = sum(cov[i][G - 1] for i in range(G))
    et, eb = sum(cov[0]), sum(cov[G - 1])
    need = int(math.ceil(cfg["edge_hidden"] * G))
    edges = (1 if el >= need else 0) | (2 if et >= need else 0) | (4 if er >= need else 0) | (8 if eb >= need else 0)
    return n / float(G * G), (occ_by if n else -1), edges


def trunc_of(box, fw=FRAME[0], fh=FRAME[1], e=FLAGS_CFG["edge_px"]):
    """signd detin.cc trunc_of: frame edges within e px of the box, as bits."""
    return (1 if box[0] <= e else 0) | (2 if box[1] <= e else 0) | (4 if box[2] >= fw - e else 0) | (8 if box[3] >= fh - e else 0)


def ru_flags(users, low=None):
    """Fill `trunc` (always) and `occ`, `occ_by`, `occ_edges` (only when covered) into road-user dicts in place, as
    signd ru_flags: low boxes are flagged against the first list and are never occluders."""
    def cut(d):
        tb = trunc_of(d["box"])
        d["trunc"] = _letters(tb)
        return (d["box"], _bits(d.get("clip") or "") | tb)
    occl = [cut(d) for d in users]
    lows = [cut(d) for d in (low or ())]
    for lst, items, self_idx in ((users, occl, True), (low or (), lows, False)):
        for i, (d, u) in enumerate(zip(lst, items)):
            occ, by, edges = flag_one(u, i if self_idx else -1, occl)
            if occ > 0 and by >= 0:
                d["occ"], d["occ_by"], d["occ_edges"] = round(occ, 2), by, _letters(edges)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


# ---- appearance vectors: a latent per object (per-object log-normal scale), an Ornstein-Uhlenbeck drift (the longer
# since the last observation, the further it has moved) and white per-observation noise, both scaled by a per-object
# log-normal volatility and the white part also by a per-observation one; a few dominant directions (exponential
# spectra, a fixed rotation). Fitted to roadsense docs/lanes/detin-emb-distances.json (warsaw-city by day,
# krakow-night-tunnel at night; the fit and its tables: docs/VISUAL_RADAR_EVAL.md "Detection inputs").
# yuv: (sigma latent, tau latent, kappa latent spectrum, sigma drift, T drift s, sigma white, kappa noise spectrum,
# tau volatility, tau per-observation[, share of frozen objects, their volatility]); learnt (32 numbers about a common direction of length 1, then L2-normalised):
# (sigma latent, kappa, sigma drift, sigma white), sharing T, the taus and the scale draws with the yuv part.
EMB_MODEL = {
    "day": {"yuv": [0.99870, 0.55409, 14.40613, 1.51218, 24.79792, 0.46091, 0.99950, 0.05418, 0.42828, 0.08500, 0.05479],
            "learnt": [1.00161, 1.62142, 0.18533, 0.45248]},
    "night": {"yuv": [0.99107, 0.89105, 0.04000, 0.89842, 1.88598, 0.07750, 4.06507, 0.29006, 1.83907],
              "learnt": [0.24408, 5.30138, 0.39046, 0.08944]},
}


def _emb_basis(d, seed):
    q, _ = np.linalg.qr(np.random.RandomState(seed).randn(d, d))
    return q


def _emb_lam(d, kappa):
    v = np.exp(-np.arange(d) / kappa)
    return v / np.sqrt(np.sum(v * v))


class EmbGen:
    """Appearance vectors as the detector publishes them (int8 lists) for keys (actor ids, false boxes, roadside
    items). observe(key, t) steps the key's drift by the time since its last observation and adds white noise;
    `mix` (share, other key) blends towards another key's look (a partly covered box). Draws from `rng` only."""

    def __init__(self, kind, night, rng, level=0.0):
        self.kind, self.rng, self.level = kind, rng, float(level)
        m = EMB_MODEL["night" if night else "day"]
        self.y, self.l = m["yuv"], m["learnt"]
        self.QY = _emb_basis(27, 27)
        self.LM, self.LN = _emb_lam(27, self.y[2]), _emb_lam(27, self.y[6])
        if kind == "reid32+yuv3x3":
            self.QL, self.LL = _emb_basis(32, 32), _emb_lam(32, self.l[1])
        self.st = {}

    def _g(self, n):
        g = self.rng.gauss
        return np.array([g(0.0, 1.0) for _ in range(n)])

    def _new(self, key):
        sm, tm, _, sa, _, _, _, tv, _ = self.y[:9]
        so = math.exp(tm * self.rng.gauss(0.0, 1.0))
        sv = math.exp(tv * self.rng.gauss(0.0, 1.0))
        if len(self.y) > 9 and self.rng.random() < self.y[9]:
            sv = self.y[10]              # a "frozen" object: next to no change between its crops (standing scenes)
        s = {"sv": sv, "m": sm * so * self._g(27) * self.LM, "a": sa * sv * self._g(27) * self.LN, "t": None}
        if self.kind == "reid32+yuv3x3":
            sml, _, sal, _ = self.l
            s["ml"], s["al"] = sml * so * self._g(32) * self.LL, sal * sv * self._g(32) * self.LL
        self.st[key] = s
        return s

    def _step(self, s, t):
        if s["t"] is not None and t > s["t"]:
            rho = math.exp(-(t - s["t"]) / self.y[4])
            c = math.sqrt(max(0.0, 1.0 - rho * rho))
            s["a"] = rho * s["a"] + c * self.y[3] * s["sv"] * self._g(27) * self.LN
            if "al" in s:
                s["al"] = rho * s["al"] + c * self.l[2] * s["sv"] * self._g(32) * self.LL
        s["t"] = t if s["t"] is None else max(s["t"], t)

    def _raw(self, s, noise=True):
        xy, xl = s["m"] + s["a"], (s["ml"] + s["al"]) if "ml" in s else None
        if noise:
            go = s["sv"] * math.exp(self.y[8] * self.rng.gauss(0.0, 1.0))
            xy = xy + self.y[5] * go * self._g(27) * self.LN
            if xl is not None:
                xl = xl + self.l[3] * go * self._g(32) * self.LL
        return xy, xl

    def observe(self, key, t, mix=0.0, other=None):
        s = self.st.get(key) or self._new(key)
        self._step(s, t)
        xy, xl = self._raw(s)
        if mix > 0.0:
            so = self.st.get(other) if other is not None else None
            if so is None:
                so = self._new(other if other is not None else ("anon", len(self.st)))
            self._step(so, t)
            oy, ol = self._raw(so, noise=False)
            xy = (1.0 - mix) * xy + mix * oy
            if xl is not None:
                xl = (1.0 - mix) * xl + mix * ol
        y = self.QY @ xy
        y[:9] += self.level
        out = [int(v) for v in np.clip(np.round(y * 32.0), -127, 127)]
        if xl is not None:
            v = self.QL @ xl
            v[0] += 1.0
            v = v / max(1e-9, float(np.linalg.norm(v)))
            out = [int(q) for q in np.clip(np.round(v * 127.0), -127, 127)] + out
        return out


def emb_hex(v):
    return "".join("%02x" % (q & 0xFF) for q in v)


def emb_unhex(s):
    b = bytes.fromhex(s)
    return [q - 256 if q > 127 else q for q in b]


def emb_distance(a, b, kind):
    """The contract's distance between two published vectors (int8 lists or hex)."""
    a = emb_unhex(a) if isinstance(a, str) else a
    b = emb_unhex(b) if isinstance(b, str) else b
    if kind == "yuv3x3":
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / 32.0
    dl = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:32], b[:32]))) / 127.0
    dy = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[32:], b[32:]))) / 32.0
    return math.sqrt(dl * dl + (0.5 * dy) ** 2)


def _hull(P):
    """Convex hull (CCW) of image points (n, 2)."""
    pts = sorted(set(map(tuple, np.round(P, 4).tolist())))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return np.array(lo[:-1] + up[:-1])


def _in_polys(X, Y, polys):
    """Grid points inside any of the convex CCW polygons."""
    m = np.zeros(X.shape, bool)
    for ax, ay, ex, ey in polys:
        m |= np.all(ex * (Y[None] - ay) - ey * (X[None] - ax) >= 0, axis=0)
    return m


def _poly_edges(P):
    """A convex CCW polygon as broadcastable edge arrays for _in_polys (None when degenerate)."""
    if len(P) < 3:
        return None
    B = np.roll(P, -1, axis=0)
    return (P[:, 0, None, None], P[:, 1, None, None], (B[:, 0] - P[:, 0])[:, None, None], (B[:, 1] - P[:, 1])[:, None, None])


def _wls_slope(samples):
    """[(t, y, sigma)] -> (slope, its 1-sigma) of the weighted least-squares line."""
    sw = sum(1.0 / (s * s) for _, _, s in samples)
    tm = sum(t / (s * s) for t, _, s in samples) / sw
    ym = sum(y / (s * s) for _, y, s in samples) / sw
    stt = sum((t - tm) ** 2 / (s * s) for t, _, s in samples)
    if stt <= 0:
        return None, None
    sl = sum((t - tm) * (y - ym) / (s * s) for t, y, s in samples) / stt
    return sl, 1.0 / math.sqrt(stt)

FP_CLASSES = (("car", 0.55), ("person", 0.45))


# ---- the pose head (POSE; contract "pose1") ----------------------------------------------------------------------
def _view_class(yaw):
    """The contract's view class of a heading against the line of sight (deg)."""
    a = abs(yaw)
    if a <= 22.5:
        return "rear"
    if a >= 157.5:
        return "front"
    if 67.5 <= a <= 112.5:
        return "side"
    return "threequarter"


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


_MED_UNIT = {}


def _med_unit(tail):
    """Median |e| of the unit error mixture lam z + [u < pi] kout lam z' (lam = exp(s_lam y), y, z, z' standard
    normal): the scale that turns a stated median into the mixture's (by simulation, fixed seed, cached)."""
    key = tuple(round(float(v), 6) for v in tail)
    if key not in _MED_UNIT:
        s, _, pi, kout = key
        g = np.random.default_rng(12345)
        n = 400_000
        lam = np.exp(s * g.standard_normal(n))
        e = lam * g.standard_normal(n) + np.where(g.random(n) < pi, kout * lam * g.standard_normal(n), 0.0)
        _MED_UNIT[key] = float(np.median(np.abs(e)))
    return _MED_UNIT[key]


def _ramp_x(v, spec):
    """1 below spec[0], rising linearly to spec[2] at spec[1]."""
    lo, hi, x = spec
    if v <= lo:
        return 1.0
    return 1.0 + (x - 1.0) * min(1.0, (v - lo) / max(1e-9, hi - lo))


class PoseGen:
    """The pose head's answers for the vehicle boxes of a pass (POSE has the model and its numbers). Errors are a
    function of per-actor state carried across passes (offset, autoregressive scatter, flip state, heteroscedastic
    scale), drawn from a random stream of its own (seed * 53 + 11), so switching it on changes nothing else."""

    def __init__(self, cfg, night, seed, calib, p):
        self.c, self.night, self.calib, self.p = cfg, night, calib, p
        self.city = bool(night) and cfg.get("night") == "city"
        self.r = random.Random(seed * 53 + 11)
        self.st = {}             # actor -> {process name: state}
        self.rr = 0              # signd's turn pointer (pass k starts where pass k - 1 stopped)

    # -- random processes --
    def _proc(self, st, name, t, ftime):
        """A unit-variance draw of the process `name` at t: offset (share f_off) + AR(1) (share f_ar, time constant
        T) + white rest."""
        f_off, f_ar, T = ftime
        r = self.r
        s = st.get(name)
        if s is None:
            s = st[name] = [r.gauss(0.0, 1.0), r.gauss(0.0, 1.0), t]
        else:
            rho = math.exp(-max(0.0, t - s[2]) / T)
            s[1] = rho * s[1] + math.sqrt(1.0 - rho * rho) * r.gauss(0.0, 1.0)
            s[2] = t
        wh = 1.0 - f_off - f_ar
        z = math.sqrt(f_off) * s[0] + math.sqrt(f_ar) * s[1]
        if wh > 1e-9:
            z += math.sqrt(wh) * r.gauss(0.0, 1.0)
        return z

    def _err(self, st, name, t, ftime, tail, med):
        """(error, stated sigma, scale, lam, the error's outlier part) with median |error| = med (tail: s_lam,
        kappa, pi, kout)."""
        s_lam, kappa, pi, kout = tail
        r = self.r
        y = st.get(name + ":lam")
        if y is None:
            y = st[name + ":lam"] = r.gauss(0.0, 1.0)
        lam = math.exp(s_lam * y)
        sc = med / _med_unit(tail)
        e = sc * lam * self._proc(st, name, t, ftime)
        e_out = 0.0
        if pi > 0:
            z2 = self._proc(st, name + ":out", t, ftime)
            bs = st.get(name + ":B")
            if bs is None or r.random() < 1.0 - math.exp(-max(0.0, t - bs[1]) / self.c["out_T"]):
                bs = st[name + ":B"] = [r.random() < pi, t]
            bs[1] = t
            if bs[0]:
                e_out = sc * lam * kout * z2
        return e + e_out, kappa * sc * lam, sc, lam, e_out

    def _seen(self, truth):
        hi = truth if self.r.random() < self.c["seen_right"] else not truth
        return self.r.betavariate(12.0, 1.0) if hi else self.r.betavariate(1.0, 12.0)

    def _flip_state(self, st, t, q, qe):
        """The per-actor (day) state 0 lobe / 1 flip / 2 elsewhere, the realised one (city: extra flips) and the
        probabilities it was drawn with."""
        c, r = self.c, self.r
        s = st.get("hs")
        redraw = s is None or r.random() < 1.0 - math.exp(-max(0.0, t - s[1]) / c["flip_T"])
        if redraw:
            u = r.random()
            hs = 1 if u < q else (2 if u < q + qe else 0)
            hx = False
            if self.city:
                qx = min(1.0, (c["city_q"] - 1.0) * q / max(1e-6, 1.0 - q - qe))
                hx = r.random() < qx
            st["hs"] = [hs, t, hx, (1.0 - q - qe, q, qe)]
        else:
            s[1] = t
        hs, _, hx, m = st["hs"]
        return hs, (1 if hs == 0 and hx else hs), m

    # -- geometry --
    def truth(self, o, R):
        """Truth of the pose fields for an actor at the pass's camera R, or None (camera inside its footprint, a
        point behind the camera)."""
        c = self.calib
        f, cx, cy, Hc = float(c["focal_px"]), float(c["cx"]), float(c["cy"]), float(c["height_m"])
        x, y, h = o["x"], o["y"], o["heading"]
        ch, sh = math.cos(h), math.sin(h)
        px, py = -x * ch - y * sh, x * sh - y * ch                   # the camera in the actor's frame
        L2, W2 = o["L"] / 2.0, o["W"] / 2.0
        if abs(px) <= L2 and abs(py) <= W2:
            return None
        lam = min(L2 / abs(px) if px else 1e9, W2 / abs(py) if py else 1e9)
        xn, yn = x * (1.0 - lam), y * (1.0 - lam)                    # where the line of sight to the centre enters
        zg = Hc - o["dz"]
        pts = [(x, -y, zg), (xn, -yn, zg)]
        for lx in (-L2, L2):
            for ly in (-W2, W2):
                pts.append((x + lx * ch - ly * sh, -(y + lx * sh + ly * ch), zg))
        u, v, d = project(R, f, cx, cy, np.array(pts))
        if not np.all(d > 0.5):
            return None
        bear = math.atan2(y, x)
        k_l, k_r = 2 + int(np.argmin(u[2:])), 2 + int(np.argmax(u[2:]))
        return {"yaw": _wrap180(math.degrees(bear - h)), "bearing": bear, "heading": h, "uc": float(u[0]),
                "vc": float(v[0]), "un": float(u[1]), "vn": float(v[1]), "gl": (float(u[k_l]), float(v[k_l])),
                "gr": (float(u[k_r]), float(v[k_r])), "near": (xn, yn), "range_near": math.hypot(xn, yn)}

    # -- one pass --
    def annotate(self, t, R, roi, dets, ents, low, lents, vis_on):
        c = self.c
        cls_ok = set(c["classes"])
        bx = []
        for lst, el, is_low in ((dets, ents, False), (low, lents, True)):
            grp = [(d, en, is_low) for d, en in zip(lst, el) if d["cls"] in cls_ok]
            grp.sort(key=lambda g: -(g[0]["box"][2] - g[0]["box"][0]) * (g[0]["box"][3] - g[0]["box"][1]))
            bx += grp
        nb, cap = len(bx), int(c["max_n"])
        start = 0
        if nb > cap > 0:
            start = self.rr % nb
            self.rr = (start + cap) % nb
        else:
            self.rr = 0
        n = 0
        for k in range(nb):
            if n >= cap:
                break
            d, en, is_low = bx[(start + k) % nb]
            b = d["box"]
            if b[2] - b[0] < c["min_px"] or b[3] - b[1] < c["min_px"]:
                continue
            n += 1
            o = en.get("o")
            tr = None
            if o is not None and not en.get("beside") and o["kind"] in VEHICLE_KINDS and en.get("b") is not None:
                tr = self.truth(o, R)
            if tr is None:
                d["pose"] = self._junk(d)
                en["pose_true"] = {"junk": True}
            else:
                d["pose"], en["pose_true"] = self._pose(t, R, roi, d, en, o, tr, is_low)

    def _ctx(self, roi, d, en):
        """Bottom and side state of a box: s cut shares of the TRUE box, under a nearer box, cover."""
        b, V = en["b"], en.get("V") or {}
        Ht, Wt = max(1e-6, b[3] - b[1]), max(1e-6, b[2] - b[0])
        clip = d.get("clip") or ""
        out, hid = V.get("out") or "", V.get("hidden") or ""
        FW, FH = FRAME
        s_view = max(0.0, b[3] - roi[3]) / Ht if "b" in clip else 0.0
        s_frame = max(0.0, b[3] - FH) / Ht if "b" in out else 0.0
        left = max(0.0, roi[0] - b[0]) if "l" in clip else 0.0
        right = max(0.0, b[2] - roi[2]) if "r" in clip else 0.0
        if "l" in out:
            left = max(left, -b[0])
        if "r" in out:
            right = max(right, b[2] - FW)
        ib = [max(0.0, b[0]), max(0.0, b[1]), min(float(FW), b[2]), min(float(FH), b[3])]
        inside = max(0.0, ib[2] - ib[0]) * max(0.0, ib[3] - ib[1]) / (Ht * Wt)
        return {"Ht": Ht, "Wt": Wt, "s_view": min(1.0, s_view), "s_frame": min(1.0, s_frame),
                "under": "b" in hid, "side": min(1.0, (left + right) / Wt), "cover": float(V.get("cover") or 0.0),
                "trunc": max(0.0, 1.0 - inside), "clip": clip}

    def _pose(self, t, R, roi, d, en, o, tr, is_low):
        c, r, p = self.c, self.r, self.p
        st = self.st.setdefault(o["id"], {})
        x = self._ctx(roi, d, en)
        b = d["box"]
        we, he = b[2] - b[0], b[3] - b[1]
        view = _view_class(tr["yaw"])
        cover, side = x["cover"], x["side"]
        sb = max(x["s_view"], x["s_frame"])
        occ_t = cover > c["occ_true"] or x["under"]
        # ---- heading ----
        # the conditions (cover, a side cut, a bottom cut) do not stack: each M number pools the others, so the worst
        # of them sets the box's error (A)
        fo = 1.0
        for thr, fx in c["yaw_occ"]:
            if cover > thr:
                fo = fx
        med = c["yaw_med"][view] * max(fo, c["yaw_cut_side"][1] if side > c["yaw_cut_side"][0] else 1.0,
                                       1.0 + c["yaw_cut_bottom"] * sb)
        q0, qe0 = c["q_flip"][view] * c["q_vis"], c["q_else"][view] * c["q_vis"]
        fq = 1.0
        for thr, fx in c["q_occ"]:
            if cover > thr:
                fq = fx
        q, qe = max(q0 * fq, q0 + c["q_cut_bottom"][0] * sb), max(qe0 * fq, qe0 + c["q_cut_bottom"][1] * sb)
        if side > c["yaw_cut_side"][0]:
            q, qe = max(q, c["q_cut_side"][0]), max(qe, c["q_cut_side"][1])
        if "confused" not in st:
            st["confused"] = r.random() < c["p_confused"]
        if st["confused"]:
            q = max(q, c["q_confused"])
        if q + qe > c["q_max"]:
            q, qe = q * c["q_max"] / (q + qe), qe * c["q_max"] / (q + qe)
        hs_day, hs, m_draw = self._flip_state(st, t, q, qe)
        e_y, yaw_std, _, _, _ = self._err(st, "yaw", t, c["yaw_time"], c["yaw_tail"], med)
        if hs == 0:
            yaw = tr["yaw"] + e_y
        elif hs == 1:
            yaw = tr["yaw"] + 180.0 + e_y
        else:
            yaw = tr["yaw"] + r.choice((-1.0, 1.0)) * r.uniform(52.5, 127.5)
        yaw = round(_wrap180(yaw), 1)
        # stated from the probabilities the state was drawn with (honest: P(state | stated) = stated)
        al = [c["p_conc"] * m_draw[0], c["p_conc"] * m_draw[1], c["p_conc"] * m_draw[2]]
        al[hs_day] += 1.0
        g = [r.gammavariate(max(1e-3, a), 1.0) for a in al]
        sg = sum(g) or 1.0
        p_main, p_flip = g[0] / sg, g[1] / sg
        vp = _view_class(yaw)
        right = vp == view
        acc, vc = c["vp_acc"][vp], c["vp_conc"]
        vp_conf = max(0.25, r.betavariate(vc * acc + (1.0 if right else 0.0), vc * (1.0 - acc) + (0.0 if right else 1.0)))
        # ---- near-face row ----
        bottom = "whole"
        if x["s_view"] > 0.0 or x["s_frame"] > 0.0 or x["under"]:
            bottom = "under" if x["under"] else "cut"
        if bottom == "whole":
            fm, bias = c["gn_view"][view]
            mg = c["gn_med"] * fm * (c["gn_occ"] if cover > c["occ_true"] else 1.0) * _ramp_x(side, c["gn_cut_side"])
            e_own, s_gn, sc, lam, e_out = self._err(st, "gn", t, c["gn_time"], c["gn_tail"], mg)
            # the detector's own bottom-edge error of this box (standardised): the head reads the same pixels
            if is_low:
                s_b = p["low_edge_x"] * p["bottom_px"] / max(1.0, he) + p["low_edge_rel"]
            else:
                s_b = p["bottom_px"] / max(1.0, he) + p["bottom_rel"]
            s_b = math.hypot(s_b, p["bottom_bias_rel"])
            e_b = (b[3] - en["b"][3]) / max(1.0, he)
            # on the core (outliers stay the head's own), corrected for the heteroscedastic scale's loss of correlation
            k = min(0.95, c["gn_box_corr"] * math.exp(0.5 * c["gn_tail"][0] ** 2))
            e_g = bias + math.sqrt(1.0 - k * k) * (e_own - e_out) + k * sc * lam * (e_b / s_b) + e_out
            unit = he
        else:
            tab = c["gn_cut_frame"] if x["s_frame"] > 0.0 else c["gn_cut_view"]
            s = min(1.0, sb)
            rows = list(tab)
            if s >= rows[-1][0]:
                mgc, biasc, kap = rows[-1][1] * (1.0 + (s - rows[-1][0])), rows[-1][2], rows[-1][3]
            else:
                j = max(i for i in range(len(rows)) if rows[i][0] <= s)
                a_ = (s - rows[j][0]) / (rows[j + 1][0] - rows[j][0])
                mgc, biasc, kap = (rows[j][m] + a_ * (rows[j + 1][m] - rows[j][m]) for m in (1, 2, 3))
            tail = (c["gn_cut_tail"][0], kap, c["gn_cut_tail"][2], c["gn_cut_tail"][3])
            mg, bias = mgc, biasc
            if x["under"] and (bottom == "under" or c["gn_under"][0] > mgc):
                mg, bias, tail = c["gn_under"][0], c["gn_under"][1], c["gn_under_tail"]
                bottom = "under"
            mg = max(mg, c["gn_med"] * _ramp_x(side, c["gn_cut_side"]))
            e_own, s_gn, _, _, _ = self._err(st, "gn", t, c["gn_time"], tail, mg)
            e_g = bias + e_own
            e_b = None
            unit = x["Ht"]
        vn = tr["vn"] + e_g * unit
        reach = c.get("gn_cut_reach")
        if reach and bottom == "cut" and x["s_view"] > 0.0 and x["s_frame"] <= 0.0:
            # the head's point of a box cut by the view reaches only so far below the cut (`gn_cut_reach`): of a
            # vehicle a few metres ahead it stays there, far above where the wheels stand
            if "reach" not in st:
                st["reach"] = r.gauss(0.0, 1.0)
            vn = min(vn, roi[3] + (reach[0] + reach[1] * st["reach"]) * (roi[3] - roi[1]))
        s_gn_px = s_gn * unit
        # seen: the point in the crop (the box x 1.3 about its centre), in the picture, not under a nearer box
        bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])

        def in_crop(u, v):
            return (abs(u - bcx) <= 0.65 * we and abs(v - bcy) <= 0.65 * he and 0.0 <= u <= FRAME[0]
                    and 0.0 <= v <= FRAME[1])
        # ---- footprint centre ----
        mu = c["gc_u_med"][1 if cover > c["occ_true"] else 0] * _ramp_x(side, c["gc_u_cut_side"])
        e_u, s_u, _, _, _ = self._err(st, "gcu", t, c["gn_time"], c["gc_u_tail"], mu)
        uc = tr["uc"] + e_u * we
        do, ds = c["gc_depth"]
        tot = math.hypot(do, ds)
        e_d = tot * self._proc(st, "depth", t, (do * do / (tot * tot), ds * ds / (tot * tot), c["gn_time"][2]))
        dv = tr["vc"] - tr["vn"]
        vc = vn + dv * math.exp(e_d)
        s_vc = math.hypot(s_gn_px, c["gc_v_extra"] * abs(dv))
        # ---- corners ----
        corners = []
        for nm, (tu, tv) in (("gl", tr["gl"]), ("gr", tr["gr"])):
            mcu = c["corner_u_med"][1 if cover > c["occ_true"] else 0] * _ramp_x(side, c["corner_cut_side"])
            eu, su, _, _, _ = self._err(st, nm + "u", t, c["gn_time"], c["corner_tail"], mcu)
            if bottom == "whole":
                mcv = c["corner_v_med"][1 if cover > c["occ_true"] else 0] * _ramp_x(side, c["corner_cut_side"])
            else:
                mcv = c["corner_v_med"][0] * mg / c["gn_med"]
            ev, sv, _, _, _ = self._err(st, nm + "v", t, c["gn_time"], c["corner_tail"], mcv)
            k2 = c["corner_v_share"]
            ev = k2 * (e_g - bias) + math.sqrt(1.0 - k2 * k2) * ev
            seen = in_crop(tu, tv) and not x["under"]
            corners.append([tu + eu * we, tv + ev * unit, su * we, sv * unit, self._seen(seen)])
        seen_n = in_crop(tr["un"], tr["vn"]) and not x["under"]
        seen_c = in_crop(tr["uc"], tr["vc"]) and not x["under"]
        # ---- dimensions, occlusion, truncation, kind ----
        kd = o["kind"] if o["kind"] in c["dim_err"] else "car"
        bias_d, so, ss = c["dim_err"][kd]
        dim = []
        for i, (true_v, nm) in enumerate(((o["L"], "dL"), (o["W"], "dW"), (o["H"], "dH"))):
            tt = math.hypot(so[i], ss[i])
            z = self._proc(st, nm, t, (so[i] ** 2 / tt ** 2, ss[i] ** 2 / tt ** 2, 1.0))
            dim.append(true_v * math.exp(bias_d[i] + tt * z))
        hi = occ_t if r.random() < c["occ_agree"] else not occ_t
        occ = 0.5 + 0.5 * r.betavariate(1.5, 1.2) if hi else 0.5 * r.betavariate(1.2, 1.5)
        trunc = min(1.0, max(0.0, x["trunc"] + r.gauss(0.0, c["trunc_noise"])))
        if r.random() < c["kind_right"]:
            k0 = r.betavariate(40.0, 0.6)
        else:
            k0 = r.uniform(0.05, 0.49)
        k1 = (1.0 - k0) * r.random()
        pose = {"yaw": round(yaw, 1), "yaw_std": round(max(0.0, yaw_std), 1), "p": round(p_main, 2),
                "flip": round(p_flip, 2), "vp": vp, "vp_conf": round(vp_conf, 2),
                "gc": [round(uc, 1), round(vc, 1), round(s_u * we, 1), round(s_vc, 1), round(self._seen(seen_c), 2)],
                "gn": [round(uc, 1), round(vn, 1), round(s_gn_px, 1), round(self._seen(seen_n), 2)],
                "gl": [round(v, 1) for v in corners[0][:4]] + [round(corners[0][4], 2)],
                "gr": [round(v, 1) for v in corners[1][:4]] + [round(corners[1][4], 2)],
                "dim": [round(v, 2) for v in dim], "dim_std": [round(v, 2) for v in c["dim_std"].get(kd, c["dim_std"]["car"])],
                "occ": round(occ, 2), "trunc": round(trunc, 2), "kind": [round(k0, 2), round(k1, 2), round(1.0 - k0 - k1, 2)]}
        truth = dict(tr, view=view, state=hs, state_day=hs_day, q=q, qe=qe, bottom=bottom, s_cut=sb, under=x["under"],
                     side=side, cover=cover, Ht=x["Ht"], he=he, we=we, e_b=e_b, unit=unit, e_gn=e_g, occ_true=occ_t,
                     trunc_true=x["trunc"], seen_n=seen_n, is_low=is_low, aid=o["id"], L=o["L"], W=o["W"], H=o["H"],
                     kind=o["kind"], x=o["x"], y=o["y"], dz=o["dz"], R=tuple(float(v) for v in R.ravel()))
        return pose, truth

    def _junk(self, d):
        """A pose on a box of no vehicle (a false box, a box beside one): the head still answers (A: vague)."""
        r = self.r
        b = d["box"]
        we, he = b[2] - b[0], b[3] - b[1]
        g = [r.gammavariate(a, 1.0) for a in (2.0, 0.5, 0.7)]
        sg = sum(g)
        yaw = r.uniform(-180.0, 180.0)
        uc = 0.5 * (b[0] + b[2]) + r.gauss(0.0, 0.1 * we)
        vn = b[3] + r.gauss(0.0, 0.06 * he)
        vc = vn - r.uniform(0.02, 0.15) * he
        k0 = r.uniform(0.2, 0.95)
        k1 = (1.0 - k0) * r.random()
        cr = [[b[0] + r.gauss(0.0, 0.05 * we), b[3] + r.gauss(0.0, 0.05 * he)],
              [b[2] + r.gauss(0.0, 0.05 * we), b[3] + r.gauss(0.0, 0.05 * he)]]
        return {"yaw": round(yaw, 1), "yaw_std": round(r.uniform(10.0, 60.0), 1), "p": round(g[0] / sg, 2),
                "flip": round(g[1] / sg, 2), "vp": _view_class(yaw), "vp_conf": round(r.uniform(0.3, 0.7), 2),
                "gc": [round(uc, 1), round(vc, 1), round(0.08 * we, 1), round(0.08 * he, 1), round(r.uniform(0.3, 0.9), 2)],
                "gn": [round(uc, 1), round(vn, 1), round(0.07 * he, 1), round(r.uniform(0.3, 0.9), 2)],
                "gl": [round(cr[0][0], 1), round(cr[0][1], 1), round(0.06 * we, 1), round(0.06 * he, 1), round(r.uniform(0.3, 0.9), 2)],
                "gr": [round(cr[1][0], 1), round(cr[1][1], 1), round(0.06 * we, 1), round(0.06 * he, 1), round(r.uniform(0.3, 0.9), 2)],
                "dim": [round(v * math.exp(r.gauss(0.0, 0.1)), 2) for v in DIMS["car"]], "dim_std": [0.1, 0.05, 0.08],
                "occ": round(r.random(), 2), "trunc": round(trunc_of(b) and 0.1 or 0.0, 2),
                "kind": [round(k0, 2), round(k1, 2), round(1.0 - k0 - k1, 2)]}


class DetectorSim:
    """`lights` messages with `road_users` as the phone's unit sends them. Deterministic per seed.

    params: DET_DAY / DET_NIGHT overrides (see the dicts: every number is documented there and in
    docs/VISUAL_RADAR_EVAL.md). calib: the calibration the unit publishes (the stack is given this one); the true
    camera differs from it by pitch_err_deg / yaw_err_deg plus the body pitch of braking and road roughness, and
    the road ahead is not flat (World's grade profile: the actors' ground height relative to the ego's plane)."""

    def __init__(self, seed=51, night=False, params=None, calib=None, pitch_sign=None, yaw_sign=None, views=VIEWS):
        # parameters: the day / night dict, then the environment's CHRIS_SIM_DET (a JSON object, or "detin" /
        # "detin_reid" for the presets: lets whole-stack tools that build DetectorSim(seed, night) themselves switch
        # the detection-input options on), then `params` (explicit parameters win)
        self.p = dict(DET_NIGHT if night else DET_DAY)
        env = os.environ.get("CHRIS_SIM_DET")
        if env:
            self.p.update(det_params_arg(env))
        self.p.update(params or {})
        if self.p.get("rain"):                           # the detector in rain (DET_RAIN where the caller gave nothing)
            given = set(params or ()) | (set(det_params_arg(env)) if env else set())
            self.p.update({k: v for k, v in DET_RAIN.items() if k not in given})
            self.p["rain"] = dict(RAIN, **(self.p["rain"] if isinstance(self.p["rain"], dict) else {}))
        if self.p.get("scale_rate") in (True, "auto"):
            self.p["scale_rate"] = dict(SCALE_NIGHT if night else SCALE_DAY)
        self.seed, self.night, self.calib, self.views = seed, night, dict(calib or CALIB), views
        rng = random.Random(seed * 7 + 3)
        self.pitch_err = math.radians(self.p["pitch_err_deg"]) * (pitch_sign if pitch_sign else rng.choice((-1, 1)))
        self.yaw_err = math.radians(self.p["yaw_err_deg"]) * (yaw_sign if yaw_sign else rng.choice((-1, 1)))
        self.log = []            # [(t, view, [(actor id | "fp:...", cls, box, clip)])]
        self._seen = {}          # actor -> [(time, true box height)] of its whole boxes within the baseline window
        # detection inputs (only with an option on): the low list as the first list's log, and per message the truth
        # of every emitted box of both lists (see _generate_detin)
        self.log_low = []        # [(t, view, [(actor id | "fp:clutter" | "fp:clutter_fixed" | "fp:beside:<id>", cls, box, clip)])]
        self.log_x = []          # [{"t", "view", "first": [truth per box], "low": [truth per box]}]
        self._detin = any(self.p.get(k) for k in DETIN_KEYS) or self.p.get("low") is not None
        self.pose_cfg = pose_params(self.p.get("pose"))     # the pose head (POSE): None = off

    def calib_msg(self, ts_ns):
        return dict(self.calib, ts_mono_ns=ts_ns, ts_real_ns=ts_ns + 1_700_000_000 * NS)

    def camera(self, w, t, bump=0.0):
        c = self.calib
        a = w.truth_at(t)["a"]
        pitch = float(c["pitch"]) + self.pitch_err + math.radians(self.p["pitch_per_mps2_deg"]) * (-a) + bump
        st = getattr(w, "world_opts", {}).get("pitch_step")      # the mount moves: (s into the run, degrees down)
        if st and t - w.t0 >= st[0]:
            pitch += math.radians(st[1])
        return rotation(pitch, float(c["yaw"]) + self.yaw_err, float(c.get("roll") or 0.0))

    def _box(self, R, o):
        c = self.calib
        u, v, d = project(R, float(c["focal_px"]), float(c["cx"]), float(c["cy"]), box_corners(o, float(c["height_m"])))
        if not np.all(d > 0.5):
            return None
        return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]

    def _ramp(self, h, view):
        lo, hi = self.p["h_min"][view], self.p["h_full"][view]
        return max(0.0, min(1.0, (h - lo) / (hi - lo)))

    @staticmethod
    def _frac(b, roi):
        w, h = b[2] - b[0], b[3] - b[1]
        if w <= 0 or h <= 0:
            return 0.0, 0.0
        ow = max(0.0, min(b[2], roi[2]) - max(b[0], roi[0]))
        oh = max(0.0, min(b[3], roi[3]) - max(b[1], roi[1]))
        return ow / w, oh / h

    def visibility(self, w, t, actors=None, detail=False):
        """Noise-free detectability per actor at t: {id: (detectable in some view, ground point possible)}.
        Detectable: box inside a view's region by min_frac and at least h_min px tall; ground point: in some view
        where it is detectable its bottom is inside the region (no "b"). Occlusion by nearer actors is not
        applied here; detail=True returns occlusion()'s dicts instead (occluded / outside the field / cut)."""
        if detail:
            return self.occlusion(w, t, actors)
        R = self.camera(w, t)
        out = {}
        for o in actors if actors is not None else w.actors_at(t):
            b = None if o["ref_x"] < 1.0 else self._box(R, o)
            det = gnd = False
            if b is not None:
                h = b[3] - b[1]
                for view, roi in self.views:
                    fw, fh = self._frac(b, roi)
                    if fw >= self.p["min_frac_w"] and fh >= self.p["min_frac_h"] and h >= self.p["h_min"][view]:
                        det = True
                        gnd = gnd or b[3] < roi[3] - 1.0
            out[o["id"]] = (det, gnd)
        return out

    def occlusion(self, w, t, actors=None):
        """Noise-free truth of why an actor is or is not seen at t, per actor id: {occ, occ_by, cover, edge,
        in_fov, small, detectable, ground}.

        occ: "fov" (no view holds its box by min_frac_w / min_frac_h, or the box is behind / too near the camera),
        "object" (its box is covered by the boxes of nearer actors for at least occl_cover of its area, the rule
        by which the detector drops it; occl_cover None: 0.6), "edge" (seen, but its box is cut at the left or
        right edge of the widest view), or None. occ_by: the nearer actor covering the largest share of it (when
        cover > 0). cover: the covered share (0..1, capped). edge: "l", "r", "lr" or "". small: in a view's field
        but below h_min in every such view. detectable, ground: as visibility()."""
        R = self.camera(w, t)
        acts = actors if actors is not None else w.actors_at(t)
        thr = self.p["occl_cover"] or 0.6
        x_lo = min(r[0] for _, r in self.views)
        x_hi = max(r[2] for _, r in self.views)
        cand = []
        out = {}
        for o in acts:
            b = None if o["ref_x"] < 1.0 else self._box(R, o)
            if b is not None:
                cand.append((o["range"], o, b))
            else:
                out[o["id"]] = {"occ": "fov", "occ_by": None, "cover": 0.0, "edge": "", "in_fov": False,
                                "small": False, "detectable": False, "ground": False}
        cand.sort(key=lambda c: c[0])
        hidden = []
        for j, (_, o, b) in enumerate(cand):
            a = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            cov, best = 0.0, (0.0, None)
            for k in range(j):
                if hidden[k]:
                    continue
                c = cand[k][2]
                ov = max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
                cov += ov
                if ov > best[0]:
                    best = (ov, cand[k][1]["id"])
            cov = min(1.0, cov / a)
            hidden.append(cov >= thr)
            h = b[3] - b[1]
            in_fov = det = gnd = False
            for view, roi in self.views:
                fw, fh = self._frac(b, roi)
                if fw >= self.p["min_frac_w"] and fh >= self.p["min_frac_h"]:
                    in_fov = True
                    if h >= self.p["h_min"][view]:
                        det = True
                        gnd = gnd or b[3] < roi[3] - 1.0
            edge = ("l" if b[0] <= x_lo + 1.0 else "") + ("r" if b[2] >= x_hi - 1.0 else "")
            occ = "fov" if not in_fov else ("object" if hidden[-1] else ("edge" if edge else None))
            out[o["id"]] = {"occ": occ, "occ_by": best[1] if cov > 0.0 else None, "cover": round(cov, 3),
                            "edge": edge, "in_fov": in_fov, "small": in_fov and not det, "detectable": det,
                            "ground": gnd}
        return out

    def generate(self, w):
        if self._detin:
            yield from self._generate_detin(w)
            return
        p = self.p
        rng = random.Random(self.seed)
        miss = {}
        bias = {}
        bump, bump_t = 0.0, None
        fps = []                                         # active persistent false positives
        t = w.t0 + 0.031
        seq = 0
        k_view = 0
        f = float(self.calib["focal_px"])
        H = float(self.calib["height_m"])
        pm, run = p["p_miss"], p["miss_run"]
        p_h2m = pm / (run * (1.0 - pm)) if pm < 1.0 else 1.0
        p_m2h = 1.0 / run
        while t < w.t0 + w.T - 0.5:
            dt_slot = 1.0 / p["rate_hz"]
            if rng.random() < p["p_skip"]:
                t += dt_slot
                continue
            view, roi = self.views[k_view % len(self.views)]
            k_view += 1
            # body pitch from road roughness (Gauss-Markov)
            if bump_t is not None:
                rho = math.exp(-(t - bump_t) / p["pitch_bump_tau_s"])
                bump = rho * bump + math.sqrt(1 - rho * rho) * rng.gauss(0.0, math.radians(p["pitch_bump_deg"]))
            bump_t = t
            R = self.camera(w, t, bump)
            dets, logd = [], []
            cand = []
            for o in w.actors_at(t):
                aid = o["id"]
                # miss runs: a two-state Markov chain per actor, stepped every message
                st = miss.get(aid)
                if st is None:
                    st = rng.random() < pm
                else:
                    st = (rng.random() >= p_m2h) if st else (rng.random() < p_h2m)
                miss[aid] = st
                if o["ref_x"] < 1.0:
                    continue
                b = self._box(R, o)
                if b is not None:
                    cand.append((o["range"], o, b, st))
            cand.sort(key=lambda c: c[0])
            occl = self._occluded([c[2] for c in cand]) if p["occl_cover"] else [False] * len(cand)
            for (_, o, b, st), hidden in zip(cand, occl):
                aid = o["id"]
                if hidden:
                    continue
                h, wd = b[3] - b[1], b[2] - b[0]
                fw, fh = self._frac(b, roi)
                if fw < p["min_frac_w"] or fh < p["min_frac_h"]:
                    continue
                pd = self._ramp(h, view) * (p["vru_factor"] if o["kind"] == "human" else 1.0)
                if abs(math.degrees(math.atan2(o["ref_y"], o["ref_x"]))) > p["offaxis_deg"]:
                    pd *= p["offaxis_factor"]
                if st or rng.random() >= pd:
                    continue
                if aid not in bias:
                    bias[aid] = rng.gauss(0.0, p["bottom_bias_rel"])
                x0 = b[0] + rng.gauss(0.0, p["edge_px"] + p["edge_rel"] * wd)
                x1 = b[2] + rng.gauss(0.0, p["edge_px"] + p["edge_rel"] * wd)
                y0 = b[1] + rng.gauss(0.0, p["edge_px"] + p["edge_rel"] * h)
                y1 = b[3] + bias[aid] * h + rng.gauss(0.0, p["bottom_px"] + p["bottom_rel"] * h)
                if rng.random() < p["p_gross"]:        # a gross box: beside the object by a share of its width
                    sh = rng.choice((-1, 1)) * rng.uniform(0.3, 1.0) * (x1 - x0)
                    x0, x1 = x0 + sh, x1 + sh
                if x1 - x0 < 3 or y1 - y0 < 3:
                    continue
                cls = {"car": "car", "truck": "truck", "human": "person", "bike": "rider"}[o["kind"]]
                r = rng.random()
                if cls == "car" and r < p["p_car_as_truck"]:
                    cls = "truck"
                elif cls == "truck" and r < p["p_truck_as_car"]:
                    cls = "car"
                elif cls == "person" and r < p["p_person_as_rider"]:
                    cls = "rider"
                score = max(0.3, min(0.95, rng.gauss(p["score"][0] - 0.12 * (1.0 - self._ramp(h, view)), p["score"][1])))
                box, clip = self._clip([x0, y0, x1, y1], roi, rng)
                if box is None:
                    continue
                dets.append({"cls": cls, "score": round(score, 3), "box": [round(v, 1) for v in box], "clip": clip,
                             "rider": False})
                sp = p.get("scale_rate")
                if sp:
                    # the detector's scale-rate measurement: this object's image against its image in an
                    # earlier pass of the same view (patch alignment: a fraction of a pixel on the size)
                    # (the detector aligns patches of the full frame, so a box of either view continues the
                    # chain; the oldest patch within its baseline window is the reference; a fit whose stated
                    # spread is too large gives no value)
                    hist = [q for q in self._seen.get(aid, ()) if t - q[0] <= sp["max_dt"]]
                    old = [q for q in hist if t - q[0] >= sp["min_dt"]]
                    if old and not clip and h >= 8.0 and rng.random() < sp["p"]:
                        prev = old[0]
                        dts = t - prev[0]
                        sl = math.hypot(sp["px"] / h, sp["px"] / prev[1], sp["rel"])
                        if sl <= sp["max_std"]:
                            dets[-1].update(scale_rate=round(math.log(h / prev[1]) / dts + rng.gauss(0.0, sl / dts), 5),
                                            scale_rate_std=round(sl / dts, 5), scale_dt_s=round(dts, 3))
                    if not clip:
                        self._seen[aid] = hist + [(t, h)]
                logd.append((aid, cls, box, clip))
            # false positives
            rate = 1.0 / 60.0 / (p["rate_hz"] * (1.0 - p["p_skip"]))      # per message, from per minute
            if rng.random() < p["fp_transient_per_min"] * rate:
                bx = self._fp_box(rng, roi)
                if bx:
                    dets.append(dict(bx[0], score=round(rng.uniform(0.32, 0.55), 3)))
                    logd.append(("fp:transient", bx[0]["cls"], bx[0]["box"], bx[0]["clip"]))
            if rng.random() < p["fp_fixed_per_min"] * rate:
                bx = self._fp_box(rng, (0, 0, 1280, 446))
                if bx:
                    fps.append(("fixed", t + rng.uniform(*p["fp_dur_s"]), bx[1], bx[0]["cls"]))
            if rng.random() < p["fp_post_per_min"] * rate:
                fps.append(("post", t + rng.uniform(*p["fp_dur_s"]), self._post(w, t, rng), "person"))
            keep = []
            for kind, t_end, geo, cls in fps:
                if t > t_end:
                    continue
                keep.append((kind, t_end, geo, cls))
                if rng.random() >= p["fp_p_det"]:
                    continue
                if kind == "fixed":
                    b = [v + rng.gauss(0.0, 1.0) for v in geo]
                else:
                    o = self._post_actor(w, t, geo)
                    b = None if o is None or o["ref_x"] < 2.0 else self._box(R, o)
                    if b is not None:
                        b = [b[0] + rng.gauss(0, 1.5), b[1] + rng.gauss(0, 2), b[2] + rng.gauss(0, 1.5),
                             b[3] + rng.gauss(0, p["bottom_px"] + p["bottom_rel"] * (b[3] - b[1]))]
                if b is None:
                    continue
                fw, fh = self._frac(b, roi)
                if fw < 0.5 or fh < 0.5:
                    continue
                box, clip = self._clip(b, roi, rng)
                if box is None:
                    continue
                dets.append({"cls": cls, "score": round(rng.uniform(0.4, 0.7), 3), "box": [round(v, 1) for v in box],
                             "clip": clip, "rider": False})
                logd.append(("fp:" + kind, cls, box, clip))
            fps = keep
            ts = int(round(t * NS))
            msg = {"type": "lights", "seq": seq, "ts_mono_ns": ts, "ts_real_ns": ts + 1_700_000_000 * NS,
                   "lights_ms": 100.0, "frame": [1280, 720], "roi": list(roi), "view": view, "lights": [],
                   "road_users": dets}
            self.log.append((t, view, logd))
            yield t + rng.uniform(*p["latency_s"]), msg
            seq += 1
            t += dt_slot

    # ---- detection inputs (lane detin) ---------------------------------------------------------------------------
    # _generate_detin runs the base detector draw for draw on the base generator `rng` (the same calls in the same
    # order as generate(), on the full truth boxes and the old occlusion rule), records those draws, and decides what
    # is emitted on top of them: wherever the new behaviour leaves an actor's outcome alone, its box, class and score
    # are the base ones; what the base did not draw (an actor the base dropped but the new rules report) and
    # everything new comes from the second generator `r2`. So the base stream (miss chains, false positives, the
    # base boxes) never shifts with the options.
    def _roadside_items(self, w):
        cfg = self.p["roadside"]
        r = random.Random(self.seed * 31 + 9)
        items = []
        s_lo = float(w.s[0]) + CAM_TO_AXLE
        s_hi = float(w.s[-1]) + CAM_TO_AXLE + 160.0
        for side in (-1, 1):
            for kind in ("post", "tree", "hedge"):
                dens = float(cfg.get(kind + "_per_km") or 0.0)
                if dens <= 0.0:
                    continue
                s = s_lo + r.expovariate(dens / 1000.0)
                while s < s_hi:
                    d = side * r.uniform(*cfg["lat"])
                    if kind == "post":
                        dims = (0.25, 0.25, r.uniform(4.0, 7.0))           # lamp / sign posts
                    elif kind == "tree":
                        tw = r.uniform(0.3, 0.55)
                        dims = (tw, tw, 2.6)                                # the trunk (the crown is above the traffic)
                    else:
                        dims = (r.uniform(4.0, 12.0), 0.6, r.uniform(0.9, 1.4))  # railing / hedge along the kerb
                    items.append({"key": "rs:%s:%d" % (kind, len(items)), "s": s, "d": d, "dims": dims})
                    s += r.expovariate(dens / 1000.0)
        items.sort(key=lambda it: it["s"])
        return items

    def _roadside_boxes(self, w, t, R, items):
        """[(range, key, box)] of the roadside items in front of the camera at t."""
        tr = w.truth_at(t)
        s_e = tr["s"] + CAM_TO_AXLE
        g_e = float(np.interp(s_e, w.S, w.grade_S))
        alt_e = float(np.interp(s_e, w.S, w.alt_S))
        out = []
        for it in items:
            ds = it["s"] - s_e
            if ds < -2.0 or ds > 150.0:
                continue
            X, Y, hd = w._road_xy(it["s"], it["d"])
            x, y = w._to_car(tr, X, Y)
            L, W_, H_ = it["dims"]
            if x - L / 2 < 1.0:
                continue
            dz = float(np.interp(it["s"], w.S, w.alt_S) - alt_e) - math.sin(g_e) * ds
            o = {"x": x, "y": y, "heading": hd - tr["psi"], "L": L, "W": W_, "H": H_, "dz": dz}
            b = self._box(R, o)
            if b is None or b[2] < 0 or b[0] > FRAME[0] or b[3] < 0 or b[1] > FRAME[1]:
                continue
            out.append((max(0.5, math.hypot(x, y) - 0.5 * max(L, W_)), it["key"], b))
        return out

    # silhouettes for the visible-part raster: a vehicle is a body cuboid (lower body_h of its height) and a cabin
    # (the rest, inset to cabin_l x cabin_w of its length / width; cars only); a van / truck one cuboid, a person a
    # cuboid of 0.8 x its width (A: a box's corners are not the object)
    SIL = {"car": (0.6, 0.55, 0.85), "truck": (1.0, 1.0, 1.0), "bike": (1.0, 1.0, 1.0), "human": (1.0, 1.0, 0.8)}

    def _silhouette(self, R, o):
        """Convex image polygons (CCW, (k, 2) arrays) of an actor's silhouette, or None."""
        c = self.calib
        Hc = float(c["height_m"])
        bh, cl, cw = self.SIL.get(o["kind"], (1.0, 1.0, 1.0))
        parts = [(o["L"], o["W"] * (cw if bh >= 1.0 else 1.0), 0.0, o["H"] * bh)]
        if bh < 1.0:
            parts.append((o["L"] * cl, o["W"] * cw, o["H"] * bh, o["H"]))
        ch, sh = math.cos(o["heading"]), math.sin(o["heading"])
        zg = Hc - o["dz"]
        polys = []
        for L, W_, z0, z1 in parts:
            pts = []
            for lx in (-L / 2, L / 2):
                for ly in (-W_ / 2, W_ / 2):
                    x = o["x"] + lx * ch - ly * sh
                    y = o["y"] + lx * sh + ly * ch
                    pts.append((x, -y, zg - z0))
                    pts.append((x, -y, zg - z1))
            u, v, d = project(R, float(c["focal_px"]), float(c["cx"]), float(c["cy"]), np.array(pts))
            if not np.all(d > 0.5):
                return None
            e = _poly_edges(_hull(np.stack([u, v], axis=1)))
            if e is not None:
                polys.append(e)
        return polys

    def _vis(self, cand, occs, R, roi):
        """Per candidate (range, o, b, st): the visible part of its silhouette against nearer occluders [(range, key,
        box, polygons | None)] on a grid over b, inside the frame: {box (bounding box of the visible cells, frame-
        clipped; None: nothing visible), cover (covered share of the in-frame silhouette), cover_box (covered share
        of the silhouette cells within `box`), hidden (truth edges hidden by occluders), out (truth edges beyond the
        frame), by (key covering most), keys {key: covered cells}}."""
        G = int(self.p["vis_grid"])
        FW, FH = FRAME
        idx = (np.arange(G) + 0.5) / G
        sil = {}
        res = []
        hmin = 0.5 * min(self.p["h_min"])
        for rg, o, b, _ in cand:
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bh < hmin or b[2] < roi[0] or b[0] > roi[2] or b[3] < roi[1] or b[1] > roi[3]:
                res.append({"box": None, "cover": 0.0, "cover_box": 0.0, "hidden": "", "out": "", "by": None, "keys": {}})
                continue                 # can be in neither list in this view: not rasterised
            xc, yc = b[0] + idx * bw, b[1] + idx * bh
            X, Y = np.meshgrid(xc, yc)
            inx, iny = (xc >= 0) & (xc <= FW), (yc >= 0) & (yc <= FH)
            if o["id"] not in sil:
                sil[o["id"]] = self._silhouette(R, o)
            own = _in_polys(X, Y, sil[o["id"]]) if sil[o["id"]] else np.ones((G, G), bool)
            inf = np.outer(iny, inx) & own
            nin0 = int(np.count_nonzero(inf))
            cov = np.zeros((G, G), bool)
            keys = {}
            for rk, key, ob, polys in occs:
                if rk >= rg or key == o["id"] or ob[2] <= b[0] or ob[0] >= b[2] or ob[3] <= b[1] or ob[1] >= b[3]:
                    continue
                if polys == "actor":
                    if key not in sil:
                        sil[key] = self._silhouette(R, next(c[1] for c in cand if c[1]["id"] == key))
                    polys = sil[key]
                mx, my = (xc >= ob[0]) & (xc <= ob[2]), (yc >= ob[1]) & (yc <= ob[3])
                m = np.outer(my, mx) & inf
                if polys and m.any():
                    ri, ci = np.where(my)[0], np.where(mx)[0]
                    sl_ = (slice(ri[0], ri[-1] + 1), slice(ci[0], ci[-1] + 1))
                    sub = np.zeros((G, G), bool)
                    sub[sl_] = _in_polys(X[sl_], Y[sl_], polys)
                    m &= sub
                n = int(np.count_nonzero(m))
                if n:
                    keys[key] = n
                    cov |= m
                    if n == nin0 or np.count_nonzero(cov) == nin0:
                        break                    # all of it covered: nearer things change nothing more
            out = ("l" if b[0] < 0 else "") + ("t" if b[1] < 0 else "") + ("r" if b[2] > FW else "") + ("b" if b[3] > FH else "")
            nin = int(np.count_nonzero(inf))
            vis = inf & ~cov
            if nin == 0 or not vis.any():
                res.append({"box": None, "cover": 1.0 if nin else 0.0, "cover_box": 1.0, "hidden": "", "out": out,
                            "by": max(keys, key=keys.get) if keys else None, "keys": keys})
                continue
            rows, cols = np.where(vis.any(axis=1))[0], np.where(vis.any(axis=0))[0]
            r0, r1, c0, c1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
            # a side whose visible extent reaches the silhouette's own (in-frame) extent keeps the exact truth edge
            rows_s, cols_s = np.where(inf.any(axis=1))[0], np.where(inf.any(axis=0))[0]
            vb = [max(0.0, b[0] if c0 == cols_s[0] else b[0] + c0 * bw / G),
                  max(0.0, b[1] if r0 == rows_s[0] else b[1] + r0 * bh / G),
                  min(float(FW), b[2] if c1 == cols_s[-1] else b[0] + (c1 + 1) * bw / G),
                  min(float(FH), b[3] if r1 == rows_s[-1] else b[1] + (r1 + 1) * bh / G)]
            cover = float(np.count_nonzero(cov)) / nin
            cover_box = float(np.count_nonzero(cov[r0:r1 + 1, c0:c1 + 1])) / max(1, int(np.count_nonzero(inf[r0:r1 + 1, c0:c1 + 1])))
            hid = ""
            if keys:
                # an edge of the (in-frame) silhouette is hidden when at least half of its outermost cells are covered
                rows_in, cols_in = np.where(inf.any(axis=1))[0], np.where(inf.any(axis=0))[0]
                for letter, line, mask, mine in (
                        ("l", cov[:, cols_in[0]], inf[:, cols_in[0]], inx[0] or cols_in[0] > 0),
                        ("t", cov[rows_in[0], :], inf[rows_in[0], :], iny[0] or rows_in[0] > 0),
                        ("r", cov[:, cols_in[-1]], inf[:, cols_in[-1]], inx[-1] or cols_in[-1] < G - 1),
                        ("b", cov[rows_in[-1], :], inf[rows_in[-1], :], iny[-1] or rows_in[-1] < G - 1)):
                    if mine and np.count_nonzero(line) >= 0.5 * max(1, np.count_nonzero(mask)):
                        hid += letter
            res.append({"box": vb, "cover": cover, "cover_box": cover_box, "hidden": hid, "out": out,
                        "by": max(keys, key=keys.get) if keys else None, "keys": keys})
        return res

    @staticmethod
    def _clip_v(b, roi, ub):
        """_clip with the bottom overshoot from ub() (called only when the bottom is cut, as _clip draws it)."""
        x0, y0, x1, y1 = b
        clip = ""
        if x0 <= roi[0] + 1.0:
            x0, clip = float(roi[0]), clip + "l"
        if y0 <= roi[1] + 1.0:
            y0, clip = float(roi[1]), clip + "t"
        if x1 >= roi[2] - 1.0:
            x1, clip = float(roi[2]), clip + "r"
        if y1 >= roi[3] - 1.0:
            y1, clip = roi[3] + ub(), clip + "b"
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None, ""
        return [x0, y0, x1, y1], clip

    @staticmethod
    def _lit(o):
        """A vehicle with its lamps on: moving or standing in traffic; parked cars (roles naming a parked car or
        a parked row) are unlit."""
        role = o.get("role") or ""
        return not ("park" in role or role in ("occ_row", "pair_d"))

    def _cls_wrong(self, cls, r2):
        alt = {"car": ("truck",), "truck": ("car", "bus"), "bus": ("truck",), "person": ("rider",),
               "rider": ("person", "bike"), "bike": ("rider", "motor"), "motor": ("bike",), "train": ("bus",)}
        return r2.choice(alt.get(cls, ("car",)))

    def _generate_detin(self, w):
        p = self.p
        rng = random.Random(self.seed)
        r2 = random.Random(self.seed * 31 + 7)
        miss, bias, bias2, biasL = {}, {}, {}, {}
        bump, bump_t = 0.0, None
        fps = []
        t = w.t0 + 0.031
        seq = 0
        k_view = 0
        pm, run = p["p_miss"], p["miss_run"]
        p_h2m = pm / (run * (1.0 - pm)) if pm < 1.0 else 1.0
        p_m2h = 1.0 / run
        f = float(self.calib["focal_px"])
        Hc = float(self.calib["height_m"])
        sp = p.get("scale_rate")
        low_on = p.get("low") is not None
        lamps_on = bool(p.get("lamps")) and self.night
        vis_on = bool(p.get("visible_boxes"))
        thr_cls = dict(p["low_thr"])
        items = self._roadside_items(w) if p.get("roadside") else []
        emb = EmbGen(p["emb"], self.night, r2, p["emb_level"]) if p.get("emb") else None
        posegen = PoseGen(self.pose_cfg, self.night, self.seed, self.calib, p) if self.pose_cfg else None
        lamp_S = {}
        chains = {}          # actor -> [(t, ln size + error, sigma)]   (scale_corr: the pass's own log-size error)
        lchains = {}         # actor -> [(t, ln sep, sigma, colour)]    (lamp-pair separations)
        clutter = []         # persistent low clutter: [t_end, box, cls, key]
        msgs_s = p["rate_hz"] * (1.0 - p["p_skip"])
        rate = 1.0 / 60.0 / msgs_s
        nfp = 0
        rain = p.get("rain") or None                     # (RAIN: its own stream of draws, so that off is what it was)
        r3 = random.Random(self.seed * 53 + 11) if rain else None
        outs = {}                                        # actor -> (outage from, to)
        while t < w.t0 + w.T - 0.5:
            dt_slot = 1.0 / p["rate_hz"]
            if rng.random() < p["p_skip"]:
                t += dt_slot
                continue
            view, roi = self.views[k_view % len(self.views)]
            k_view += 1
            if bump_t is not None:
                rho = math.exp(-(t - bump_t) / p["pitch_bump_tau_s"])
                bump = rho * bump + math.sqrt(1 - rho * rho) * rng.gauss(0.0, math.radians(p["pitch_bump_deg"]))
            bump_t = t
            R = self.camera(w, t, bump)
            dets, logd = [], []
            ents = []                 # per first-list box: {"aid", "o", "V", "key", "h_true"}
            missed = []               # low-list candidates: (o, visible box, why, V, truth box)
            elig = []                 # actors seen in this view's region (visible part inside it by min_frac)
            cand = []
            for o in w.actors_at(t):
                aid = o["id"]
                st = miss.get(aid)
                if st is None:
                    st = rng.random() < pm
                else:
                    st = (rng.random() >= p_m2h) if st else (rng.random() < p_h2m)
                miss[aid] = st
                if o["ref_x"] < 1.0:
                    continue
                b = self._box(R, o)
                if b is not None:
                    cand.append((o["range"], o, b, st))
            cand.sort(key=lambda c: c[0])
            occl = self._occluded([c[2] for c in cand]) if p["occl_cover"] else [False] * len(cand)
            occs = [(c[0], c[1]["id"], c[2], "actor") for c in cand]
            if items:
                occs += [(rk, key, bx, None) for rk, key, bx in self._roadside_boxes(w, t, R, items)]
            V_all = self._vis(cand, occs, R, roi)
            for (_, o, b, st), hidden, V in zip(cand, occl, V_all):
                aid = o["id"]
                # -- the base path, draw for draw as generate() --
                rec = {}
                h, wd = b[3] - b[1], b[2] - b[0]
                fw, fh = self._frac(b, roi)
                if not hidden and fw >= p["min_frac_w"] and fh >= p["min_frac_h"]:
                    pd = self._ramp(h, view) * (p["vru_factor"] if o["kind"] == "human" else 1.0)
                    if abs(math.degrees(math.atan2(o["ref_y"], o["ref_x"]))) > p["offaxis_deg"]:
                        pd *= p["offaxis_factor"]
                    if not st:
                        rec["u"] = rng.random()
                        if rec["u"] < pd:
                            if aid not in bias:
                                bias[aid] = rng.gauss(0.0, p["bottom_bias_rel"])
                            sg = (p["edge_px"] + p["edge_rel"] * wd, p["edge_px"] + p["edge_rel"] * wd,
                                  p["edge_px"] + p["edge_rel"] * h, p["bottom_px"] + p["bottom_rel"] * h)
                            e = (rng.gauss(0.0, sg[0]), rng.gauss(0.0, sg[1]), rng.gauss(0.0, sg[2]), rng.gauss(0.0, sg[3]))
                            rec["e"], rec["sg"] = e, sg
                            x0, x1, y0, y1 = b[0] + e[0], b[2] + e[1], b[1] + e[2], b[3] + bias[aid] * h + e[3]
                            rec["gross"] = None
                            if rng.random() < p["p_gross"]:
                                rec["gross"] = (rng.choice((-1, 1)), rng.uniform(0.3, 1.0))
                                sh = rec["gross"][0] * rec["gross"][1] * (x1 - x0)
                                x0, x1 = x0 + sh, x1 + sh
                            if not (x1 - x0 < 3 or y1 - y0 < 3):
                                rec["r"] = rng.random()
                                mu = p["score"][0] - 0.12 * (1.0 - self._ramp(h, view))
                                rec["sv"], rec["mu"] = rng.gauss(mu, p["score"][1]), mu

                                def ub0(rec=rec):
                                    rec["ub"] = rng.uniform(-0.6, 2.2)
                                    return rec["ub"]
                                box0, clip0 = self._clip_v([x0, y0, x1, y1], roi, ub0)
                                if box0 is not None and sp:
                                    hist = [q for q in self._seen.get(aid, ()) if t - q[0] <= sp["max_dt"]]
                                    old = [q for q in hist if t - q[0] >= sp["min_dt"]]
                                    if old and not clip0 and h >= 8.0 and rng.random() < sp["p"]:
                                        prev = old[0]
                                        dts = t - prev[0]
                                        sl = math.hypot(sp["px"] / h, sp["px"] / prev[1], sp["rel"])
                                        if sl <= sp["max_std"]:
                                            rec["scale"] = dict(scale_rate=round(math.log(h / prev[1]) / dts + rng.gauss(0.0, sl / dts), 5),
                                                                scale_rate_std=round(sl / dts, 5), scale_dt_s=round(dts, 3))
                                            rec["scale_true"] = math.log(h / prev[1]) / dts
                                    if not clip0:
                                        self._seen[aid] = hist + [(t, h)]
                # -- the new decision on top --
                vb = V["box"] if vis_on else b
                if vb is None:
                    continue
                hv, wv = vb[3] - vb[1], vb[2] - vb[0]
                fw, fh = self._frac(vb, roi)
                if fw < p["min_frac_w"] or fh < p["min_frac_h"]:
                    continue
                elig.append(aid)
                cover = V["cover"]
                if vis_on and p["occl_cover"]:
                    if cover >= p["occl_cover"]:
                        if cover < p["low_occl_max"]:
                            missed.append((o, vb, "occl", V, b))
                        continue
                elif hidden:
                    continue
                pd = self._ramp(hv, view) * (p["vru_factor"] if o["kind"] == "human" else 1.0)
                if abs(math.degrees(math.atan2(o["ref_y"], o["ref_x"]))) > p["offaxis_deg"]:
                    pd *= p["offaxis_factor"]
                if vis_on and p["occl_cover"] and cover > p["occl_pd_from"]:
                    u_ = min(1.0, (cover - p["occl_pd_from"]) / max(1e-6, p["occl_cover"] - p["occl_pd_from"]))
                    pd *= 1.0 - u_ * (1.0 - p["occl_pd_at"])
                if rain:
                    if vb[3] >= roi[3] - 1.5:            # cut at the bottom of the view
                        pd *= rain["cut"][min(view, len(rain["cut"]) - 1)]
                    oq = outs.get(aid)
                    if o["range"] <= rain["near_m"] and (oq is None or t >= oq[1]):
                        # (one draw per pass: an outage starts with the rate's chance per pass)
                        if r3.random() < rain["out_per_min"] / 60.0 / msgs_s:
                            oq = outs[aid] = (t, t + r3.uniform(*rain["out_s"]))
                    if oq is not None and oq[0] <= t < oq[1]:
                        if r3.random() < rain["p_low_out"]:
                            missed.append((o, vb, "out", V, b))
                        continue
                if st:
                    missed.append((o, vb, "run", V, b))
                    continue
                u = rec["u"] if "u" in rec else r2.random()
                if u >= pd:
                    missed.append((o, vb, "small" if self._ramp(hv, view) <= 0.0 else "draw", V, b))
                    continue
                # the persistent bottom offset: the base's draw whenever the base has drawn it (an actor that the new
                # rules report before the base ever did uses a second-stream draw until then)
                if aid in bias:
                    bv = bias[aid]
                elif aid in bias2:
                    bv = bias2[aid]
                else:
                    bv = bias2[aid] = r2.gauss(0.0, p["bottom_bias_rel"])
                sg = (p["edge_px"] + p["edge_rel"] * wv, p["edge_px"] + p["edge_rel"] * wv,
                      p["edge_px"] + p["edge_rel"] * hv, p["bottom_px"] + p["bottom_rel"] * hv)
                if "e" in rec:
                    e = tuple(ev if s1 == s0 else ev * (s1 / s0) for ev, s0, s1 in zip(rec["e"], rec["sg"], sg))
                else:
                    e = tuple(r2.gauss(0.0, s) for s in sg)
                x0, x1, y0, y1 = vb[0] + e[0], vb[2] + e[1], vb[1] + e[2], vb[3] + bv * hv + e[3]
                gross = rec["gross"] if "gross" in rec else (
                    (r2.choice((-1, 1)), r2.uniform(0.3, 1.0)) if r2.random() < p["p_gross"] else None)
                if gross:
                    sh = gross[0] * gross[1] * (x1 - x0)
                    x0, x1 = x0 + sh, x1 + sh
                if x1 - x0 < 3 or y1 - y0 < 3:
                    continue
                cls = {"car": "car", "truck": "truck", "human": "person", "bike": "rider"}[o["kind"]]
                r = rec["r"] if "r" in rec else r2.random()
                if cls == "car" and r < p["p_car_as_truck"]:
                    cls = "truck"
                elif cls == "truck" and r < p["p_truck_as_car"]:
                    cls = "car"
                elif cls == "person" and r < p["p_person_as_rider"]:
                    cls = "rider"
                mu = p["score"][0] - 0.12 * (1.0 - self._ramp(hv, view))
                if "sv" in rec:
                    sv = rec["sv"] if mu == rec["mu"] else rec["sv"] - rec["mu"] + mu
                else:
                    sv = r2.gauss(mu, p["score"][1])
                score = max(0.3, min(0.95, sv))

                def ub(rec=rec):
                    return rec["ub"] if "ub" in rec else r2.uniform(-0.6, 2.2)
                box, clip = self._clip_v([x0, y0, x1, y1], roi, ub)
                if box is None:
                    continue
                d = {"cls": cls, "score": round(score, 3), "box": [round(v, 1) for v in box], "clip": clip, "rider": False}
                en = {"aid": aid, "o": o, "V": V, "b": b, "key": aid}
                if "scale" in rec and not p.get("scale_corr") and not clip and (not vis_on or V["cover_box"] <= p["scale_occ_max"]):
                    d.update(rec["scale"])
                    en["scale_true"] = rec["scale_true"]
                dets.append(d)
                logd.append((aid, cls, box, clip))
                ents.append(en)
            # false positives: the base code, draw for draw
            if rng.random() < p["fp_transient_per_min"] * rate:
                bx = self._fp_box(rng, roi)
                if bx:
                    dets.append(dict(bx[0], score=round(rng.uniform(0.32, 0.55), 3)))
                    logd.append(("fp:transient", bx[0]["cls"], bx[0]["box"], bx[0]["clip"]))
                    nfp += 1
                    ents.append({"aid": "fp:transient", "o": None, "V": None, "key": ("fp", nfp)})
            if rng.random() < p["fp_fixed_per_min"] * rate:
                bx = self._fp_box(rng, (0, 0, 1280, 446))
                if bx:
                    fps.append(("fixed", t + rng.uniform(*p["fp_dur_s"]), bx[1], bx[0]["cls"]))
            if rng.random() < p["fp_post_per_min"] * rate:
                fps.append(("post", t + rng.uniform(*p["fp_dur_s"]), self._post(w, t, rng), "person"))
            keep = []
            for kind, t_end, geo, cls in fps:
                if t > t_end:
                    continue
                keep.append((kind, t_end, geo, cls))
                if rng.random() >= p["fp_p_det"]:
                    continue
                if kind == "fixed":
                    bb = [v + rng.gauss(0.0, 1.0) for v in geo]
                else:
                    o = self._post_actor(w, t, geo)
                    bb = None if o is None or o["ref_x"] < 2.0 else self._box(R, o)
                    if bb is not None:
                        bb = [bb[0] + rng.gauss(0, 1.5), bb[1] + rng.gauss(0, 2), bb[2] + rng.gauss(0, 1.5),
                              bb[3] + rng.gauss(0, p["bottom_px"] + p["bottom_rel"] * (bb[3] - bb[1]))]
                if bb is None:
                    continue
                fw, fh = self._frac(bb, roi)
                if fw < 0.5 or fh < 0.5:
                    continue
                box, clip = self._clip(bb, roi, rng)
                if box is None:
                    continue
                dets.append({"cls": cls, "score": round(rng.uniform(0.4, 0.7), 3), "box": [round(v, 1) for v in box],
                             "clip": clip, "rider": False})
                logd.append(("fp:" + kind, cls, box, clip))
                ents.append({"aid": "fp:" + kind, "o": None, "V": None, "key": ("fp", kind, t_end)})
            fps = keep
            # ---- the low list ----
            low, lents = [], []
            if low_on:
                floor = float(p["low"])
                cands = []
                for o, vb, why, V, b in missed:
                    hv, wv = vb[3] - vb[1], vb[2] - vb[0]
                    if why == "out":                     # (RAIN: its chance has been drawn)
                        pl = 1.0
                    elif why == "run":
                        pl = p["p_low_run"]
                    elif why == "draw":
                        pl = p["p_low_draw"]
                    elif why == "occl":
                        pl = p["p_low_occl"]
                    else:
                        hm = p["h_min"][view]
                        a0, a1 = p["low_h_from"]
                        pl = p["p_low_small"] * max(0.0, min(1.0, (hv - a0 * hm) / max(1e-6, (a1 - a0) * hm)))
                    if pl <= 0.0 or r2.random() >= pl:
                        continue
                    aid = o["id"]
                    bv = bias[aid] if aid in bias else bias2.get(aid)
                    if bv is None:
                        bv = biasL[aid] if aid in biasL else biasL.setdefault(aid, r2.gauss(0.0, p["bottom_bias_rel"]))
                    kx, kr = p["low_edge_x"], p["low_edge_rel"]
                    sx, sy, sb = kx * p["edge_px"] + kr * wv, kx * p["edge_px"] + kr * hv, kx * p["bottom_px"] + kr * hv
                    bb = [vb[0] + r2.gauss(0, sx), vb[1] + r2.gauss(0, sy), vb[2] + r2.gauss(0, sx),
                          vb[3] + bv * hv + r2.gauss(0, sb)]
                    if bb[2] - bb[0] < 3 or bb[3] - bb[1] < 3:
                        continue
                    cls = {"car": "car", "truck": "truck", "human": "person", "bike": "rider"}[o["kind"]]
                    if r2.random() < p["low_cls_wrong"]:
                        cls = self._cls_wrong(cls, r2)
                    cands.append((bb, cls, {"aid": aid, "o": o, "V": V, "b": b, "key": aid, "why": why}))
                # clutter on nothing: transient, and recurring at one image place
                lam = float(p["low_clutter"])
                fx = float(p["low_clutter_fixed"])
                per_fixed = max(1.0, p["low_clutter_p_det"] * 0.5 * sum(p["low_clutter_dur_s"]) * msgs_s)
                for _ in range(4):
                    if r2.random() < lam * (1.0 - fx) / 4.0:
                        bx = self._low_fp_box(r2, roi)
                        if bx:
                            nfp += 1
                            cands.append((bx[0], bx[1], {"aid": "fp:clutter", "o": None, "V": None, "key": ("lowfp", nfp),
                                                         "why": "clutter"}))
                    if r2.random() < lam * fx / per_fixed / 4.0:
                        bx = self._low_fp_box(r2, (0, 0, 1280, 446))
                        if bx:
                            nfp += 1
                            clutter.append([t + r2.uniform(*p["low_clutter_dur_s"]), bx[0], bx[1], ("lowfp", nfp), True])
                kept = []
                for c in clutter:
                    if t > c[0]:
                        continue
                    kept.append(c)
                    first = c[4]
                    c[4] = False
                    if first or r2.random() < p["low_clutter_p_det"]:
                        bb = [v + r2.gauss(0.0, 1.5) for v in c[1]]
                        if self._frac(bb, roi)[0] >= 0.5 and self._frac(bb, roi)[1] >= 0.5:
                            cands.append((bb, c[2], {"aid": "fp:clutter_fixed", "o": None, "V": None, "key": c[3],
                                                     "why": "clutter_fixed"}))
                clutter = kept
                # beside a first-list actor box: part of it, or beside it
                for d, en in zip(dets, ents):
                    if en["o"] is None or r2.random() >= p["p_low_beside"]:
                        continue
                    x0, y0, x1, y1 = d["box"]
                    bw_, bh_ = x1 - x0, y1 - y0
                    if r2.random() < 0.5:
                        sh = r2.choice((-1, 1)) * r2.uniform(0.4, 0.8) * bw_
                        bb = [x0 + sh, y0 + r2.gauss(0, 0.05 * bh_), x1 + sh, y1 + r2.gauss(0, 0.05 * bh_)]
                    else:
                        k = r2.uniform(0.3, 0.45)
                        bb = [x0, y0, x1, y0 + k * bh_] if r2.random() < 0.5 else (
                            [x0, y0, x0 + k * bw_, y1] if r2.random() < 0.5 else [x1 - k * bw_, y0, x1, y1])
                    cands.append((bb, d["cls"], {"aid": "fp:beside:%s" % en["aid"], "o": en["o"], "V": None,
                                                 "key": en["key"], "why": "beside", "beside": True}))
                # scores, the region, NMS against the first list and better low boxes, the cap
                scored = []
                for bb, cls, en in cands:
                    box, clip = self._clip_v(bb, roi, lambda: r2.uniform(-0.6, 2.2))
                    if box is None:
                        continue
                    sc = r2.uniform(floor + 0.0005, thr_cls.get(cls, 0.40))     # scores above the floor
                    scored.append((sc, box, clip, cls, en))
                scored.sort(key=lambda s: -s[0])
                first_boxes = [d["box"] for d in dets]
                for sc, box, clip, cls, en in scored:
                    if len(low) >= p["low_max"]:
                        break
                    rb = [round(v, 1) for v in box]
                    if any(_iou(rb, fb) > p["low_nms"] for fb in first_boxes) or any(_iou(rb, l["box"]) > p["low_nms"] for l in low):
                        continue
                    low.append({"cls": cls, "score": round(sc, 3), "box": rb, "clip": clip, "rider": False})
                    lents.append(dict(en, box=box, clip=clip, cls=cls))
            # ---- flags ----
            if p.get("flags"):
                ru_flags(dets, low if low_on else None)
            # ---- lamps (night), scale, appearance ----
            for lst, el in ((dets, ents), (low, lents)):
                for d, en in zip(lst, el):
                    o = en["o"]
                    if o is None or en.get("beside"):
                        continue
                    if lamps_on and d["cls"] in ("car", "truck", "bus", "train") and o["kind"] in VEHICLE_KINDS:
                        lp = self._lamps(o, d, R, r2, lamp_S)
                        if lp is not None:
                            d["lamps"], en["sep_true"] = lp
                    if p.get("scale_corr") and sp:
                        self._scale_x(o, d, en, t, r2, sp, chains, lchains, lst is low)
            if emb is not None:
                n_emb = 0
                order = sorted(range(len(dets)), key=lambda i: -(dets[i]["box"][2] - dets[i]["box"][0]) * (dets[i]["box"][3] - dets[i]["box"][1]))
                todo = [(dets[i], ents[i]) for i in order] + list(zip(low, lents))
                for d, en in todo:
                    bx = d["box"]
                    if bx[2] - bx[0] < 8.0 or bx[3] - bx[1] < 8.0:
                        continue
                    if p["emb"] == "reid32+yuv3x3" and n_emb >= p["emb_max"]:
                        continue
                    n_emb += 1
                    V = en.get("V")
                    mix, other = 0.0, None
                    if en.get("beside"):
                        mix, other = 0.5, ("bg", r2.random())
                    elif V is not None:
                        mix = V["cover_box"] if vis_on else V["cover"]
                        other = V["by"]
                        if mix <= 0.0:
                            mix = 0.0
                    d["emb"] = emb_hex(emb.observe(en["key"], t, mix, other))
            if posegen is not None:
                posegen.annotate(t, R, roi, dets, ents, low, lents, vis_on)
            ts = int(round(t * NS))
            msg = {"type": "lights", "seq": seq, "ts_mono_ns": ts, "ts_real_ns": ts + 1_700_000_000 * NS,
                   "lights_ms": 100.0, "frame": [1280, 720], "roi": list(roi), "view": view, "lights": [],
                   "road_users": dets}
            if low_on:
                msg["road_users_low"] = low
            if emb is not None:
                msg["emb_kind"] = p["emb"]
            if posegen is not None:
                msg["pose_kind"] = "pose1"
            self.log.append((t, view, logd))
            if low_on:
                self.log_low.append((t, view, [(en["aid"], en["cls"], en["box"], en["clip"]) for en in lents]))
            self.log_x.append({"t": t, "view": view, "seen": elig, "first": [self._truth(en) for en in ents],
                               "low": [dict(self._truth(en), why=en["why"]) for en in lents]})
            yield t + rng.uniform(*p["latency_s"]), msg
            seq += 1
            t += dt_slot

    @staticmethod
    def _truth(en):
        V = en.get("V")
        out = {"id": en["aid"], "cover": None}
        if V is not None:
            out = {"id": en["aid"], "cover": round(V["cover"], 3), "cover_box": round(V["cover_box"], 3),
                   "hidden": V["hidden"], "out": V["out"], "by": V["by"]}
        for k in ("scale_true", "sep_true", "pose_true"):
            if k in en:
                out[k] = en[k]
        if en.get("b") is not None:
            out["h"] = en["b"][3] - en["b"][1]
        return out

    @staticmethod
    def _low_fp_box(r2, roi):
        cls = "car" if r2.random() < FP_CLASSES[0][1] else "person"
        h = r2.uniform(12.0, 50.0)
        wd = h * (r2.uniform(1.0, 2.2) if cls == "car" else r2.uniform(0.3, 0.5))
        if roi[2] - roi[0] < wd + 2:
            return None
        cx = r2.uniform(roi[0] + wd / 2, roi[2] - wd / 2)
        y1 = r2.uniform(roi[1] + 0.5 * (roi[3] - roi[1]), roi[3] + 0.2 * h)
        return [cx - wd / 2, y1 - h, cx + wd / 2, y1], cls

    def _lamps(self, o, d, R, r2, lamp_S):
        """The lamp pair of a vehicle box at night, as the detector reports it, or None."""
        p = self.p
        h = o["heading"]
        ch, sh = math.cos(h), math.sin(h)
        cos_a = (ch * o["x"] + sh * o["y"]) / max(1e-6, math.hypot(o["x"], o["y"]))   # > 0: driving away, rear seen
        if abs(cos_a) < math.cos(math.radians(p["lamp_cone_deg"])):
            return None
        lit = self._lit(o)
        if r2.random() >= (p["lamp_p"] if lit else p["lamp_p_unlit"]):
            return None
        aid = o["id"]
        if aid not in lamp_S:
            lamp_S[aid] = p["lamp_S"][0] * o["W"] * math.exp(r2.gauss(0.0, p["lamp_S"][1]))
        S = lamp_S[aid]
        sg = 1.0 if cos_a > 0 else -1.0
        ex, ey = o["x"] - sg * o["L"] / 2 * ch, o["y"] - sg * o["L"] / 2 * sh       # the end facing the camera
        zl = float(self.calib["height_m"]) - o["dz"] - p["lamp_h_rel"] * o["H"]
        P = np.array([[ex - S / 2 * sh, -(ey + S / 2 * ch), zl], [ex + S / 2 * sh, -(ey - S / 2 * ch), zl]])
        c = self.calib
        u, v, dd = project(R, float(c["focal_px"]), float(c["cx"]), float(c["cy"]), P)
        if not np.all(dd > 0.5):
            return None
        if u[0] > u[1]:
            u, v = u[::-1], v[::-1]
        cx_, cy_ = 0.5 * (u[0] + u[1]), 0.5 * (v[0] + v[1])
        sep_t = sep_true = float(math.hypot(u[1] - u[0], v[1] - v[0]))
        un = p.get("lamp_unsteady")
        if un:
            ps, lo, hi = (0.45, 0.55, 1.25) if un is True else un
            if r2.random() >= ps:
                sep_t *= math.exp(r2.uniform(math.log(lo), math.log(hi)))
        elif r2.random() < p["lamp_wrong"]:
            sep_t *= r2.uniform(*p["lamp_wrong_x"])
        noise = p["lamp_small_noise"] if sep_t < p["lamp_small_px"] else math.hypot(p["lamp_noise"][0], p["lamp_noise"][1] * sep_t)
        k = noise / math.sqrt(2.0)
        xl, xr = cx_ - sep_t / 2 + r2.gauss(0, k), cx_ + sep_t / 2 + r2.gauss(0, k)
        yl, yr = cy_ + r2.gauss(0, 0.3 * k), cy_ + r2.gauss(0, 0.3 * k)
        sep = math.hypot(xr - xl, yr - yl)
        bx = d["box"]
        bw = bx[2] - bx[0]
        if not (bx[0] <= xl <= bx[2] and bx[0] <= xr <= bx[2] and bx[1] <= yl <= bx[3] and bx[1] <= yr <= bx[3]):
            return None
        if sep < 0.3 * bw or sep > 0.98 * bw or sep < 4.0:
            return None
        cut = _bits(d.get("clip") or "") | _bits(d.get("trunc") or "") | trunc_of(bx)
        if not (cut & 5) and abs(0.5 * (xl + xr) - 0.5 * (bx[0] + bx[2])) > 0.25 * bw:
            return None
        if lit:
            col = "red" if cos_a > 0 else "white"
            r = r2.random()
            if r < p["lamp_unknown"]:
                col = "unknown"
            elif r < p["lamp_unknown"] + p["lamp_colour_wrong"]:
                col = "white" if col == "red" else "red"
        else:
            col = "red" if r2.random() < 0.5 else "unknown"
        sep_std = math.hypot(math.hypot(0.25, 0.25), p["lamp_noise"][1] * sep)
        return ({"c": col, "l": [round(xl, 1), round(yl, 1)], "r": [round(xr, 1), round(yr, 1)], "sep": round(sep, 2),
                 "sep_std": round(sep_std, 2)}, sep_true)

    def _scale_x(self, o, d, en, t, r2, sp, chains, lchains, is_low):
        """scale_corr: per actor and pass a noisy log size (a chain of increments, each with the pass's own error);
        the rate is this pass against the oldest sample of the window, as the patch alignment does; at night with
        lamps also the WLS line through ln(separation) of the window (signd scale.cc), combined as signd does."""
        p = self.p
        aid = o["id"]
        b = en.get("b")
        if b is None:                                   # a low box: its truth box from the visible-part record
            b = en["V"]["box"] if en.get("V") and en["V"].get("box") else d["box"]
        h = b[3] - b[1]
        V = en.get("V")
        clip = d.get("clip") or ""
        patch = None
        ok_patch = (not clip and h >= 8.0 and (V is None or not p.get("visible_boxes") or V["cover_box"] <= p["scale_occ_max"]))
        ck = aid
        part = (p.get("scale_cover") is not None and not clip and V is not None and p.get("visible_boxes")
                and V.get("box") and V["cover_box"] >= p["scale_cover"])
        if part:
            # (the part in view has a chain of its own: a patch of the whole thing does not align with one of a part)
            vb = V["box"]
            h = math.sqrt(max(vb[2] - vb[0], 1.0) * max(vb[3] - vb[1], 1.0))
            ck = (aid, "part")
            ok_patch = h >= 8.0
        if ok_patch:
            # the patch chain: this pass's log size = the previous pass's + the true change + this pass's own alignment
            # error (variance in proportion to the step: a value over scale_inc_T s has the base model's std
            # hypot(px / h, px / h_ref, rel)); the value = this pass against the oldest sample of the window, its
            # stated std the accumulated one. Successive values share the increments of their overlap.
            ch = chains.get(ck) or []
            lnh = math.log(h)
            if part and ch and abs(lnh - ch[-1][3]) > p["scale_cover_step"]:
                ch = []                                 # (the part in view has changed too much for a patch to match)
            if ch and t - ch[-1][0] <= sp["max_dt"]:
                tl, yl, vl, ytl, hl = ch[-1]
                var = math.hypot(sp["px"] / h, sp["px"] / hl, sp["rel"]) ** 2 * (t - tl) / p["scale_inc_T"]
                ch = [q for q in ch if t - q[0] <= sp["max_dt"]] or [ch[-1]]
                ch.append((t, yl + (lnh - ytl) + r2.gauss(0.0, math.sqrt(var)), vl + var, lnh, h))
            else:
                ch = [(t, lnh, 0.0, lnh, h)]
            chains[ck] = ch
            old = [q for q in ch[:-1] if sp["min_dt"] <= t - q[0] <= sp["max_dt"]]
            if old and r2.random() < sp["p"]:
                ref, now = old[0], ch[-1]
                dts = t - ref[0]
                sl = math.sqrt(max(1e-12, now[2] - ref[2]))
                if sl <= sp["max_std"]:
                    patch = ((now[1] - ref[1]) / dts, sl / dts, dts, (now[3] - ref[3]) / dts)
        lamp = None
        lp = d.get("lamps")
        if lp is not None and lp["sep"] >= p["lamp_scale_min_px"]:
            sig = lp["sep_std"] / lp["sep"]
            y = math.log(lp["sep"])
            if r2.random() < p["lamp_scale_tail"][0]:
                y += r2.choice((-1, 1)) * p["lamp_scale_tail"][1] * sig
            lc = [q for q in lchains.get(aid, ()) if t - q[0] <= sp["max_dt"] and q[3] == lp["c"]]
            lc.append((t, y, sig, lp["c"], math.log(en["sep_true"])))
            lchains[aid] = lc
            if (len(lc) >= p["lamp_scale_min_n"] and t - lc[0][0] >= sp["min_dt"]
                    and all(abs(lc[i + 1][1] - lc[i][1]) <= p["lamp_scale_step"] for i in range(len(lc) - 1))):
                sl, sd = _wls_slope([(q[0], q[1], q[2]) for q in lc])
                dts = t - lc[0][0]
                if sl is not None and sd * dts <= sp["max_std"]:
                    lamp = (sl, sd, dts, _wls_slope([(q[0], q[4], q[2]) for q in lc])[0])
        if patch and lamp:
            wp, wl = 1.0 / patch[1] ** 2, 1.0 / lamp[1] ** 2
            v = (wp * patch[0] + wl * lamp[0]) / (wp + wl)
            sd = max(1.0 / math.sqrt(wp + wl), 0.7 * min(patch[1], lamp[1]))
            if abs(patch[0] - lamp[0]) > 3.0 * math.hypot(patch[1], lamp[1]):
                sd += 0.5 * abs(patch[0] - lamp[0])
            d.update(scale_rate=round(v, 5), scale_rate_std=round(sd, 5), scale_dt_s=round(max(patch[2], lamp[2]), 3),
                     scale_src="both")
            en["scale_true"] = (wp * patch[3] + wl * lamp[3]) / (wp + wl)
        elif patch:
            d.update(scale_rate=round(patch[0], 5), scale_rate_std=round(patch[1], 5), scale_dt_s=round(patch[2], 3))
            en["scale_true"] = patch[3]
        elif lamp:
            d.update(scale_rate=round(lamp[0], 5), scale_rate_std=round(lamp[1] * p["lamp_scale_x"], 5),
                     scale_dt_s=round(lamp[2], 3), scale_src="lamps")
            en["scale_true"] = lamp[3]

    def _occluded(self, boxes):
        """Boxes sorted near to far -> hidden flags: a box covered by nearer boxes for at least `occl_cover` of its
        area (sum of the overlaps, capped at 1) is not reported (what a parked row looks like after NMS)."""
        out = []
        for j, b in enumerate(boxes):
            a = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            cov = 0.0
            for k in range(j):
                c = boxes[k]
                if out[k]:
                    continue
                cov += max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
            out.append(cov / a >= self.p["occl_cover"])
        return out

    @staticmethod
    def _clip(b, roi, rng):
        """A box cut to the detector's region; `clip` letters l t r b for the edges it touches (the unit's order)."""
        x0, y0, x1, y1 = b
        clip = ""
        if x0 <= roi[0] + 1.0:
            x0, clip = float(roi[0]), clip + "l"
        if y0 <= roi[1] + 1.0:
            y0, clip = float(roi[1]), clip + "t"
        if x1 >= roi[2] - 1.0:
            x1, clip = float(roi[2]), clip + "r"
        if y1 >= roi[3] - 1.0:
            y1, clip = roi[3] + rng.uniform(-0.6, 2.2), clip + "b"     # recorded: bottoms 0-2 px past the region
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None, ""
        return [x0, y0, x1, y1], clip

    @staticmethod
    def _fp_box(rng, roi):
        r = rng.random()
        cls = "car" if r < FP_CLASSES[0][1] else "person"
        h = rng.uniform(20.0, 80.0)
        w = h * (rng.uniform(1.0, 2.2) if cls == "car" else rng.uniform(0.3, 0.5))
        cx = rng.uniform(roi[0] + w / 2, roi[2] - w / 2)
        y1 = rng.uniform(roi[1] + 0.55 * (roi[3] - roi[1]), roi[3] + 0.3 * h)
        b, clip = DetectorSim._clip([cx - w / 2, y1 - h, cx + w / 2, y1], roi, rng)
        if b is None:
            return None
        return {"cls": cls, "box": [round(v, 1) for v in b], "clip": clip, "rider": False}, b

    @staticmethod
    def _post(w, t, rng):
        tr = w.truth_at(t)
        s = tr["s"] + CAM_TO_AXLE + rng.uniform(14.0, 40.0)
        d = rng.choice((-1, 1)) * rng.uniform(2.6, 6.0)
        x, y, _ = w._road_xy(s, d)
        return (x, y, s)

    @staticmethod
    def _post_actor(w, t, geo):
        tr = w.truth_at(t)
        x, y = w._to_car(tr, geo[0], geo[1])
        s_e = tr["s"] + CAM_TO_AXLE
        g_e = float(np.interp(s_e, w.S, w.grade_S))
        dz = float(np.interp(geo[2], w.S, w.alt_S) - np.interp(s_e, w.S, w.alt_S)) - math.sin(g_e) * (geo[2] - s_e)
        L, W, Hh = DIMS["post"]
        return {"x": x, "y": y, "heading": 0.0, "L": L, "W": W, "H": Hh, "dz": dz, "ref_x": x}


# ---- scenarios -------------------------------------------------------------------------------------------------
def _parked_row(rng, aid, s_from, s_to, side, lat=(2.6, 3.6), p_gap=0.2, p_truck=0.08):
    out = []
    s = s_from + rng.uniform(0, 4)
    while s < s_to:
        if rng.random() >= p_gap:
            kind = "truck" if rng.random() < p_truck else "car"
            dims = (6.0, 2.1, 2.6) if kind == "truck" else None         # a van, as parked vans are
            out.append(Actor(aid + len(out), kind, "parked", s, lateral=[(0, side * rng.uniform(*lat))],
                             yaw_rel=rng.gauss(0.0, 0.03), dims=dims))
            s += (dims[0] if dims else 4.5) + rng.uniform(0.8, 3.0)
        else:
            s += rng.uniform(5.0, 12.0)
    return out


def _ego_s(w, t):
    return float(np.interp(t, w.t - w.t0, w.s)) + CAM_TO_AXLE


def sc_parked_street(seed, night):
    """A one-way town street at 11 m/s: parked rows on both sides (2.6-3.6 m from the lane centre), pedestrians on
    the pavements (5-6 m), one pedestrian crossing in front of the car."""
    rng = random.Random(seed * 101 + 1)

    def actors(w):
        a = _parked_row(rng, 100, 25.0, 640.0, -1) + _parked_row(rng, 300, 25.0, 640.0, +1)
        for k in range(8):
            side = rng.choice((-1, 1))
            v = rng.choice((-1, 1)) * rng.uniform(1.0, 1.6)
            a.append(Actor(500 + k, "human", "pedestrian", rng.uniform(40, 560), speed=[(0, v)],
                           lateral=[(0, side * rng.uniform(5.0, 6.0))]))
        # crossing: starts when the car is ~85 m away, crosses 10 m in ~8 s
        tc = 22.0
        sc = _ego_s(w, tc) + 85.0
        a.append(Actor(600, "human", "crossing_ped", sc, lateral=[(0, -5.5), (tc, -5.5), (tc + 8.0, 5.5)],
                       speed=[(0, 0.0)]))
        return a
    return dict(T=50.0, speed=[(0, 11.0)], curv=[(0, 0.0), (200, 0.0), (200, 1 / 400.0), (380, 1 / 400.0), (380, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0)


def sc_oncoming(seed, night):
    """A two-way road at 14 m/s: oncoming cars in the opposite lane (3.5 m left) every 4-9 s at 11-17 m/s, a
    parked row on the right (2.6-3.6 m), a lead far ahead at 15 m/s."""
    rng = random.Random(seed * 101 + 2)

    def actors(w):
        a = _parked_row(rng, 100, 30.0, 950.0, -1, p_gap=0.35)
        t, k = 0.0, 0
        while t < 60.0:
            v = rng.uniform(11.0, 17.0)
            # meets the ego (x = 0) at t_meet; starts far ahead
            t_meet = t + 6.0
            s_meet = _ego_s(w, t_meet)
            s0 = s_meet + v * t_meet
            a.append(Actor(400 + k, "truck" if rng.random() < 0.1 else "car", "oncoming", s0, speed=[(0, -v)],
                           lateral=[(0, LANE_W + rng.gauss(0, 0.2))]))
            k += 1
            t += rng.uniform(4.0, 9.0)
        a.append(Actor(700, "car", "lead", 90.0, speed=[(0, 15.0)], lateral=[(0, 0.0)]))
        return a
    return dict(T=60.0, speed=[(0, 14.0)], curv=[(0, 0.0), (300, 0.0), (300, -1 / 500.0), (600, -1 / 500.0), (600, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0)


def sc_junction(seed, night):
    """A junction: the ego approaches at 12 m/s, stops 10 m before the crossing road, waits 14 s, goes on at 8 m/s.
    Crossing cars from both sides at 9-13 m/s on the crossing road's two lanes; a parked car on each corner."""
    rng = random.Random(seed * 101 + 3)
    spec = dict(T=50.0, speed=[(0, 12.0), (12, 12.0), (16, 0.0), (30, 0.0), (33, 8.0)], curv=[(0, 0.0)],
                lead_range_m=70.0 if night else 100.0, accel_lim=2.5)

    def actors(w):
        i_stop = int(np.argmax((w.t - w.t0 > 15.0) & (w.v < 0.05)))
        s_cross = float(w.s[i_stop]) + CAM_TO_AXLE + 10.0
        a = []
        t, k = 2.0, 0
        while t < 46.0:
            side = rng.choice((-1, 1))                      # coming from the right (side -1) or the left
            v = rng.uniform(9.0, 13.0)
            off = 2.0 if side < 0 else -2.0                 # its lane on the crossing road (right-hand traffic)
            a.append(Actor(400 + k, "car", "crossing", s_cross + off, speed=[(0, 0.0)],
                           lateral=[(0, side * 45.0), (t, side * 45.0), (t + 90.0 / v, -side * 45.0)],
                           t_on=t, t_off=t + 90.0 / v))
            k += 1
            t += rng.uniform(2.5, 6.0)
        for j, (ds, q) in enumerate(((-8.0, -3.0), (-15.0, 3.0), (12.0, -3.2), (18.0, 3.1))):
            a.append(Actor(100 + j, "car", "parked", s_cross + ds, lateral=[(0, q)]))
        a.append(Actor(500, "human", "pedestrian", s_cross - 30.0, speed=[(0, 1.2)], lateral=[(0, -5.5)]))
        return a
    spec["actors"] = actors
    return spec


def sc_adjacent(seed, night):
    """A dual carriageway at 25 m/s: a car in the left lane at about the ego's speed, 10-30 m ahead, for the
    whole run; a truck in the right lane at 21 m/s being overtaken; a lead 60 m ahead at 26 m/s."""
    rng = random.Random(seed * 101 + 4)

    def actors(w):
        return [Actor(400, "car", "adjacent", 20.0 + rng.uniform(-5, 5),
                      speed=[(0, 25.0), (20, 25.6), (40, 24.6), (60, 25.2)], lateral=[(0, LANE_W)]),
                Actor(401, "truck", "overtaken", 160.0, speed=[(0, 21.0)], lateral=[(0, -LANE_W)]),
                Actor(402, "car", "lead", 65.0, speed=[(0, 26.0), (30, 25.0), (60, 26.0)], lateral=[(0, 0.0)])]
    return dict(T=60.0, speed=[(0, 25.0)],
                curv=[(0, 0.0), (400, 0.0), (400, 1 / 900.0), (900, 1 / 900.0), (900, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0)


def sc_slow_lead(seed, night):
    """A country road: the ego at 20 m/s closes on a lead at 7 m/s (180 m ahead at the start), follows it from
    about 18 s; a few parked cars on the verge."""
    rng = random.Random(seed * 101 + 5)

    def actors(w):
        a = [Actor(700, "car", "slow_lead", 182.0, speed=[(0, 7.0)], lateral=[(0, 0.0)])]
        a += _parked_row(rng, 100, 200.0, 420.0, -1, lat=(3.0, 3.8), p_gap=0.6)
        return a
    return dict(T=60.0, speed=[(0, 20.0), (8, 20.0), (16, 7.0)], curv=[(0, 0.0)], actors=actors,
                lead_range_m=70.0 if night else 100.0)


def sc_curve_parked(seed, night):
    """The classic trap: a town road with a left then a right curve (R 110 m) at 13 m/s, cars parked on the
    OUTSIDE of each curve (right of the left curve, left of the right curve) and some on the inside; nothing
    stands in the ego's path."""
    rng = random.Random(seed * 101 + 6)

    def actors(w):
        a = _parked_row(rng, 100, 60.0, 330.0, -1, lat=(2.6, 3.2), p_gap=0.1)     # outside of the left curve
        a += _parked_row(rng, 200, 400.0, 680.0, +1, lat=(2.6, 3.2), p_gap=0.1)   # outside of the right curve
        a += _parked_row(rng, 300, 100.0, 650.0, +1, lat=(5.5, 6.5), p_gap=0.6)   # beyond the oncoming lane
        return a
    return dict(T=50.0, speed=[(0, 13.0)],
                curv=[(0, 0.0), (80, 0.0), (80, 1 / 110.0), (300, 1 / 110.0), (300, 0.0), (400, 0.0),
                      (400, -1 / 110.0), (620, -1 / 110.0), (620, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0)


def sc_stopped(speed, mode):
    """A stationary car in the ego lane on a straight road. mode "brake": the ego cruises at `speed` and brakes
    (up to 4.9 m/s^2, jerk 3 m/s^3) to stop 6 m behind it; "lane": the ego keeps its speed and changes to the
    left lane (3.5 m over 2.5 s) starting at 3 s to collision, passing the car."""
    def build(seed, night):
        rng = random.Random(seed * 101 + 7 + int(speed))
        far = max(200.0, 12.0 * speed) + rng.uniform(0, 20)
        L = DIMS["car"][0]
        if mode == "brake":
            spec = dict(curv=[(0, 0.0)], accel_lim=3.5)
            # brake time so that the stop lands 6 m behind the car: solve on a ego-only world
            t_cr = far / speed
            lo, hi = 0.5, t_cr
            for _ in range(30):
                tb = 0.5 * (lo + hi)
                T = tb + 2.0 + speed / 3.0 + 12.0
                w0 = World(seed=1, scenario=dict(T=T, speed=[(0, speed), (tb, speed), (tb + 0.01, 0.0)], curv=[(0, 0.0)]),
                           targets=[], statics=False, accel_lim=3.5)
                gap = (far + CAM_TO_AXLE) - (float(w0.s[-1]) + CAM_TO_AXLE)
                if gap > 6.0:
                    lo = tb
                else:
                    hi = tb
            spec.update(T=T, speed=[(0, speed), (tb, speed), (tb + 0.01, 0.0)], brake_t=tb)
        else:
            t_lc = (far - 3.0 * speed) / speed
            T = far / speed + 6.0
            spec = dict(T=T, speed=[(0, speed)], curv=[(0, 0.0)],
                        lane_change=(t_lc * speed + CAM_TO_AXLE, 2.5 * speed, LANE_W), lc_t=t_lc)
        s_car = far + CAM_TO_AXLE + L / 2

        def actors(w):
            return [Actor(800, "car", "stopped_in_lane", s_car, lateral=[(0, rng.gauss(0, 0.15))],
                          yaw_rel=rng.gauss(0, 0.02))]
        spec.update(actors=actors, lead_range_m=70.0 if night else 100.0, approach=speed, mode=mode)
        return spec
    return build


# ---- tracker-core scenarios (association, occlusion, rows, queues): docs/VISUAL_RADAR_EVAL.md -----------------
# Each spec carries `events` [(t s from the start, what)]: the designed moments (the measured ones, e.g. the
# truth-occluded intervals, come from DetectorSim.occlusion); and `groups` {group id: kind}.
def _travel(plan, t, dt=0.01):
    """Distance an actor with speed plan `plan` covers from 0 to t (as ScenarioWorld integrates it)."""
    if t <= 0.0:
        return 0.0
    tt = np.arange(0.0, t + 0.5 * dt, dt)
    v = _plan(plan, tt)
    return float(np.sum(0.5 * (v[1:] + v[:-1]) * dt))


def _place(w, t, x, plan):
    """s0 of an actor with speed plan `plan` whose footprint centre is x metres (along the road) ahead of the
    camera at time t (s from the start)."""
    return _ego_s(w, t) + x - _travel(plan, t)


def sc_crossing_pair(seed, night):
    """Association ambiguity, three acts on a straight road (ego 13 m/s, slowing to 6 m/s from 22 s):
    (a) 0-14 s: pair_b drives ahead in the ego lane at 13 m/s (~40 m); pair_a overtakes it in the left lane at
        16.5 m/s from 22 m: equal range side by side (3.5 m apart) at ~5 s, then it cuts into the ego lane in front
        of pair_b (9-12 s): the two share a bearing at different ranges, pair_a hidden, until pair_b moves to the
        right lane (15-17 s) and reveals it;
    (b) 11-18 s: pair_c, an oncoming car (3.5 m left, 12 m/s), passes in front of pair_d, a car parked on the
        far verge (6.6 m left): the two at the same bearing at ~16 s (ranges ~23 and ~44 m);
    (c) 27-37 s: ped_a and ped_b cross the road ~26 m ahead in opposite directions (1.4 and 1.25 m/s, 0.8 m apart
        along the road) and pass each other in the middle at ~32 s."""
    rng = random.Random(seed * 101 + 11)
    events = []

    def actors(w):
        a = []
        pb = [(0, 13.0)]
        a.append(Actor(901, "car", "pair_b", _place(w, 0.0, 40.0 + rng.uniform(-2, 2), pb), speed=pb,
                       lateral=[(0, rng.gauss(0, 0.1)), (15.0, 0.0), (17.0, -LANE_W)]))
        va = 16.5 + rng.uniform(-0.3, 0.3)
        pa = [(0, va)]
        a.append(Actor(900, "car", "pair_a", _place(w, 0.0, 22.0, pa), speed=pa,
                       lateral=[(0, LANE_W), (9.0, LANE_W), (12.0, 0.0)]))
        events.extend([(5.1, "pair_a / pair_b side by side at equal range (~40 m, 3.5 m apart)"),
                       (9.0, "pair_a starts to cut in in front of pair_b"),
                       (12.0, "pair_a in the ego lane beyond pair_b: same bearing, ranges ~40 / ~60 m (hidden)"),
                       (15.0, "pair_b changes to the right lane: pair_a revealed")])
        tc = 16.0
        xd = 44.0 + rng.uniform(-2, 2)
        qd = 6.6
        a.append(Actor(903, "car", "pair_d", _ego_s(w, tc) + xd, lateral=[(0, qd)], yaw_rel=rng.gauss(0, 0.03)))
        pc = [(0, -12.0 + rng.uniform(-0.5, 0.5))]
        a.append(Actor(902, "car", "pair_c", _place(w, tc, xd * LANE_W / qd, pc), speed=pc, lateral=[(0, LANE_W)]))
        events.append((tc, "oncoming pair_c in front of parked pair_d at the same bearing"))
        tm = 32.0
        sx = _ego_s(w, tm) + 26.0
        va, vb = 1.4, 1.25
        ha, hb = 6.0 / va, 6.0 / vb
        a.append(Actor(904, "human", "ped_a", sx, lateral=[(0, -6.0), (tm - ha, -6.0), (tm + ha, 6.0)]))
        a.append(Actor(905, "human", "ped_b", sx + 0.8, lateral=[(0, 6.0), (tm - hb, 6.0), (tm + hb, -6.0)]))
        events.append((tm, "ped_a / ped_b pass each other in the middle of the road"))
        events.sort()
        return a
    return dict(T=40.0, speed=[(0, 13.0), (22, 13.0), (26, 6.0)], curv=[(0, 0.0)], actors=actors, events=events,
                groups={}, lead_range_m=70.0 if night else 100.0)


def sc_occlusion(seed, night):
    """Objects hidden behind others and re-appearing (ego 15 m/s, 9 m/s from 17 s), three acts:
    (a) 0-11 s: occ_lead drives ahead in the ego lane (15 m/s, ~36 m); occ_truck (8 x 2.5 x 3.4 m) overtakes on
        the left at 18.5 m/s from beside the car, cuts in between the ego and the lead (2.5-4.5 s), drives there
        at 15 m/s and pulls back out to the left (7-9 s) and away at 22 m/s: the lead hidden for ~4 s;
    (b) 15-30 s: occ_ped walks away from the car on the right pavement (5.6 m right, 1.3 m/s), beyond a short row
        of a parked car and a van (occ_row, 3.0 m right) ~20 m nearer: it goes behind the row at ~22.6 s and comes
        out in front of it at ~27.9 s (the row slides past its line of sight);
    (c) 24-45 s: edge_car drives in the left lane beside and behind the car (out of the image), moves ahead into
        the image (cut at its left edge first) from ~33 s, drops back out of it (~37-38 s) and overtakes again
        (back in the image ~42 s)."""
    rng = random.Random(seed * 101 + 12)
    events = []
    ego = [(0, 15.0), (14, 15.0), (17, 9.0)]

    def actors(w):
        a = []
        pl = [(0, 15.0)]
        a.append(Actor(910, "car", "occ_lead", _place(w, 0.0, 36.0 + rng.uniform(-1.5, 1.5), pl), speed=pl,
                       lateral=[(0, rng.gauss(0, 0.1))]))
        pt = [(0, 18.5), (3.5, 18.5), (5.0, 15.0), (7.5, 15.0), (9.5, 22.0)]
        a.append(Actor(911, "truck", "occ_truck", _place(w, 0.0, 4.0, pt), speed=pt,
                       lateral=[(0, LANE_W), (2.5, LANE_W), (4.5, 0.0), (7.0, 0.0), (9.0, LANE_W)]))
        events.extend([(2.5, "occ_truck starts to cut in between the ego and occ_lead"),
                       (7.0, "occ_truck pulls back out to the left: occ_lead revealed")])
        # (b) the row and the pedestrian behind it
        t_ref = 22.0
        x0 = 50.0 + rng.uniform(-0.5, 0.5)
        kinds = ["car", "van"]
        x = x0
        for k, kd in enumerate(kinds):
            dims = (6.0, 2.1, 2.6) if kd == "van" else None
            ln = dims[0] if dims else DIMS["car"][0]
            a.append(Actor(920 + k, "truck" if dims else "car", "occ_row", _ego_s(w, t_ref) + x + ln / 2,
                           lateral=[(0, -3.0 + rng.gauss(0, 0.1))], yaw_rel=rng.gauss(0, 0.03), dims=dims,
                           group="occ_row", group_kind="row"))
            x += ln + rng.uniform(1.0, 1.4)
        pp = [(0, 1.3)]
        a.append(Actor(912, "human", "occ_ped", _place(w, t_ref, 70.0, pp), speed=pp, lateral=[(0, -5.6)]))
        events.extend([(22.6, "occ_ped (walking away, beyond occ_row) goes behind occ_row"),
                       (27.9, "occ_ped re-emerges in front of occ_row")])
        # (c) the car beside: the ego's own speed plan up to 30 s, about 6 m behind the camera
        pe = [(0, 9.0), (30.0, 9.0), (31.0, 13.0), (35.5, 13.0), (36.5, 6.0), (40.5, 6.0), (41.5, 13.0)]
        a.append(Actor(913, "car", "edge_car", _place(w, 30.0, -6.0, pe), speed=pe, lateral=[(0, LANE_W)], t_on=24.0))
        events.extend([(30.0, "edge_car beside and behind the car (outside the image) moves ahead"),
                       (37.0, "edge_car drops back out of the image (left edge)"), (41.5, "edge_car overtakes again")])
        events.sort()
        return a
    return dict(T=45.0, speed=ego, curv=[(0, 0.0)], actors=actors, events=events, groups={"occ_row": "row"},
                lead_range_m=70.0 if night else 100.0)


def sc_parked_row(seed, night):
    """Rows of parked cars on a one-way street at 10 m/s, a gentle right curve (R 250 m) from 230 to 380 m:
    row_r1: 10 slots parallel on the right (2.9 m right, 5.5-6.5 m pitch), one slot empty, at 55-115 m;
    row_l1: 14 bays perpendicular on the left (4.4 m left, 2.6 m pitch, yaw_rel +-90 deg), one bay empty, 70-106 m;
    row_r2: 8 cars parallel on the right in the curve at 255-305 m; its 6th car (role pull_out) pulls out into the
    ego lane at 24 s, ~44 m ahead of the car, and drives off at 11 m/s (it leaves the group when it moves)."""
    rng = random.Random(seed * 101 + 13)
    events = []

    def actors(w):
        a = []
        s_e0 = _ego_s(w, 0.0)
        s = s_e0 + 55.0
        gap = rng.randrange(2, 8)
        for k in range(10):
            pitch = rng.uniform(5.5, 6.5)
            if k != gap:
                a.append(Actor(1000 + k, "car", "parked_par", s + 2.25, lateral=[(0, -2.9 + rng.gauss(0, 0.1))],
                               yaw_rel=rng.gauss(0, 0.03), group="row_r1", group_kind="row"))
            s += pitch
        s = s_e0 + 70.0
        gap = rng.randrange(3, 11)
        for k in range(14):
            if k != gap:
                a.append(Actor(1100 + k, "car", "parked_bay", s, lateral=[(0, 4.4 + rng.gauss(0, 0.15))],
                               yaw_rel=rng.choice((-1, 1)) * math.pi / 2 + rng.gauss(0, 0.04),
                               group="row_l1", group_kind="row"))
            s += 2.6
        s = s_e0 + 255.0
        t_pull = 24.0
        for k in range(8):
            q = -2.9 + rng.gauss(0, 0.1)
            if k == 5:
                sp = [(0, 0.0), (t_pull, 0.0), (t_pull + 4.0, 8.0), (t_pull + 6.0, 11.0)]
                a.append(Actor(1205, "car", "pull_out", s + 2.25, speed=sp,
                               lateral=[(0, q), (t_pull + 0.3, q), (t_pull + 3.8, 0.0)], yaw_rel=rng.gauss(0, 0.03),
                               group="row_r2", group_kind="row", group_t=(-1e9, t_pull)))
            else:
                a.append(Actor(1200 + k, "car", "parked_par", s + 2.25, lateral=[(0, q)], yaw_rel=rng.gauss(0, 0.03),
                               group="row_r2", group_kind="row"))
            s += rng.uniform(5.5, 6.5)
        events.extend([(5.0, "row_r1 / row_l1 begin ~50 m ahead"), (12.0, "the car passes row_r1 / row_l1"),
                       (21.0, "the curve: row_r2 ahead on the right"),
                       (t_pull, "pull_out (row_r2's 6th car) pulls out ~44 m ahead")])
        return a
    return dict(T=40.0, speed=[(0, 10.0)], curv=[(0, 0.0), (230, 0.0), (230, -1 / 250.0), (380, -1 / 250.0), (380, 0.0)],
                actors=actors, events=events, groups={"row_r1": "row", "row_l1": "row", "row_r2": "row"},
                lead_range_m=70.0 if night else 100.0)


def sc_queue(seed, night):
    """A queue at a light in a gentle left bend (R 150 m, starting 4 m ahead of where the ego stops): the ego
    (12 m/s) brakes from 6 s and stops 6 m behind the last of 5 standing vehicles (q1 the front ... q5 the last,
    6.2-7.2 m pitch, q2 a van that shows above the cars; on the straight approach the farther ones are hidden
    behind the nearer ones, in the bend they come out to the left one by one), waits 8 s; the queue pulls away front to back from 0.5 s after the ego stands (q1 first,
    each next 1.5 s later, 0 -> 8 m/s in ~5.3 s: the accordion; q5 6.5 s after the stop) and the ego follows
    (8 m/s). Group "queue1" (kind queue) for the whole run."""
    rng = random.Random(seed * 101 + 14)
    events = []
    approach = [(0, 12.0), (6, 12.0), (10, 0.0)]
    w0 = World(seed=1, scenario=dict(T=40.0, speed=approach, curv=[(0, 0.0)]), targets=[], statics=False,
               accel_lim=2.5)
    i0 = int(np.argmax((w0.t - w0.t0 > 6.0) & (w0.v < 0.05)))
    t_stop = float(w0.t[i0] - w0.t0)
    s_bend = float(w0.s[i0]) + CAM_TO_AXLE + 4.0        # the light stands in a gentle left bend (R 150 m)
    spec = dict(T=40.0, speed=approach + [(t_stop + 8.0, 0.0), (t_stop + 13.0, 8.0)],
                curv=[(0, 0.0), (s_bend, 0.0), (s_bend + 15.0, 1 / 150.0), (s_bend + 250.0, 1 / 150.0)],
                accel_lim=2.5, events=events, groups={"queue1": "queue"}, lead_range_m=70.0 if night else 100.0)

    def actors(w):
        i_stop = int(np.argmax((w.t - w.t0 > 6.0) & (w.v < 0.05)))
        s_stop = float(w.s[i_stop]) + CAM_TO_AXLE
        a = []
        s = s_stop + 6.0 + 2.0 + DIMS["car"][0] / 2         # 6 m from the car's front (2 m ahead of the camera)
        n = 5
        for k in range(n):                                   # k = 0: the last vehicle (q5), nearest
            qn = n - k
            van = qn == 2
            dims = (6.0, 2.1, 2.6) if van else None
            ln = dims[0] if dims else DIMS["car"][0]
            t_go = t_stop + 0.5 + 1.5 * (qn - 1)
            a.append(Actor(1300 + qn - 1, "truck" if van else "car", "q%d" % qn, s + (ln - DIMS["car"][0]) / 2,
                           speed=[(0, 0.0), (t_go, 0.0), (t_go + 5.3 + rng.uniform(-0.5, 0.5), 8.0)],
                           lateral=[(0, rng.gauss(0, 0.3))], yaw_rel=rng.gauss(0, 0.02), dims=dims, group="queue1",
                           group_kind="queue"))
            s += ln + rng.uniform(1.7, 2.7)
        events.extend([(round(t_stop, 2), "the ego stands 6 m behind q5"), (round(t_stop + 0.5, 2), "q1 (front) pulls away"),
                       (round(t_stop + 6.5, 2), "q5 (nearest) pulls away"), (round(t_stop + 8.0, 2), "the ego follows")])
        return a
    spec["actors"] = actors
    return spec


# ---- scenarios that exercise the predictor's manoeuvres (chris_integrator/predict, tools/predict_eval.py) -------
# Each carries a `layout` (the lanes of the road: ScenarioWorld.road_context) and `labels`: (actor id, from, to (s
# of the run), names of the manoeuvre as the predictor publishes it), the truth of what the actor does when.
def _lc(t0, d0, d1, dur=4.0):
    """A lane change as a lateral plan: minimum jerk from d0 to d1 over dur, sampled."""
    out = []
    for i in range(11):
        u = i / 10.0
        out.append((t0 + u * dur, d0 + (d1 - d0) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)))
    return out


def _brake_to(t_end, d_end, v, dec, sg, v_end=0.0):
    """A lateral plan that arrives at d_end at t_end with speed v_end, braking from speed v with deceleration dec
    (approaching from the side sg, +1 = from the left): [(t, d)] from the start of the braking."""
    tb = (v - v_end) / dec
    out = []
    for i in range(9):
        left = tb * (1.0 - i / 8.0)                      # time still to go
        out.append((t_end - left, d_end + sg * (v_end * left + 0.5 * dec * left * left)))
    return out


def sc_cut_in(seed, night):
    """Two lanes one way at 22 m/s (the ego in the right one): a car in the left lane a little ahead cuts in in
    front of the ego at 9 s (4 s), brakes gently, and cuts out again at 24 s; a second car stays in the left lane;
    a lead far ahead."""
    rng = random.Random(seed * 101 + 11)
    t1, t2 = 9.0 + rng.uniform(-1, 1), 24.0 + rng.uniform(-1, 1)

    def actors(w):
        a = [Actor(400, "car", "cut_in", 14.0 + rng.uniform(0, 4), speed=[(0, 23.0), (t1, 23.0), (t1 + 4, 21.3), (t2, 21.8), (t2 + 3, 23.5)],
                   lateral=[(0, LANE_W)] + _lc(t1, LANE_W, 0.0) + _lc(t2, 0.0, LANE_W)),
             Actor(401, "car", "adjacent", 55.0, speed=[(0, 23.0), (20, 23.6), (40, 22.6)], lateral=[(0, LANE_W)]),
             Actor(402, "car", "lead", 95.0, speed=[(0, 22.0), (20, 22.5), (40, 22.0)], lateral=[(0, 0.0)])]
        w.spec["labels"] = [(400, t1, t1 + 4.0, ("cut_in",)), (400, t2, t2 + 4.0, ("cut_out",))]
        return a
    return dict(T=36.0, speed=[(0, 22.0)], curv=[(0, 0.0), (300, 0.0), (300, 1 / 800.0), (700, 1 / 800.0), (700, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0, layout=dict(n_left=1, n_right=0, oncoming=False))


def sc_junction_priority(seed, night):
    """A junction on a priority road, driven through at 11 m/s: cars on the side road that stop at the line and
    wait (give way), cars that cross before the ego arrives, one that turns right out of the side road into the
    ego's lane ahead of it, an oncoming car that turns left across the ego's lane into the side road, oncoming
    traffic that drives straight on; a parked car on each corner."""
    rng = random.Random(seed * 101 + 12)

    def actors(w):
        s_x = 190.0 + rng.uniform(0, 20)
        t_x = float(np.interp(s_x, w.s + CAM_TO_AXLE, w.t - w.t0))          # the ego is at the junction then
        a, lab = [], []
        # stop and wait at the line: from the right (side -1), 5.5 m short of the ego lane's centre
        for k, (side, t_arr) in enumerate(((-1, t_x - 7.0), (1, t_x - 5.0))):
            v = rng.uniform(8.0, 11.0)
            line = side * (LANE_W * (0.5 if side < 0 else 1.5) + 3.5)
            br = _brake_to(t_arr, line, v, 2.0, side)           # brakes at 2 m/s2 to the line
            t0 = br[0][0] - (45.0 - abs(br[0][1])) / v
            a.append(Actor(410 + k, "car", "yielding", s_x + (2.0 if side < 0 else -2.0), speed=[(0, 0.0)],
                           lateral=[(0, side * 45.0), (t0, side * 45.0)] + br + [(t_x + 3.0, line), (t_x + 9.0, -side * 30.0)],
                           t_on=max(0.0, t0)))
            lab.append((410 + k, br[0][0], t_x + 2.0, ("stop", "stopped", "move_off")))
        # crossing well before the ego
        for k in range(2):
            side = rng.choice((-1, 1))
            v = rng.uniform(9.0, 12.0)
            t0 = t_x - 16.0 + 4.0 * k
            a.append(Actor(420 + k, "car", "crossing", s_x + (2.0 if side < 0 else -2.0), speed=[(0, 0.0)],
                           lateral=[(0, side * 45.0), (t0, side * 45.0), (t0 + 90.0 / v, -side * 45.0)], t_on=max(0.0, t0),
                           t_off=t0 + 90.0 / v))
            lab.append((420 + k, t0, t0 + 90.0 / v, ("cross",)))
        # out of the right side road into the ego's lane, ahead of the ego: a right turn
        tt = t_x - 9.0
        br = _brake_to(tt + 1.5, -8.0, 9.0, 1.8, -1, v_end=3.2)       # brakes to 3.2 m/s for the corner
        t0 = br[0][0] - (45.0 + br[0][1]) / 9.0
        a.append(Actor(430, "car", "turn_in", s_x + 2.0, speed=[(0, 0.0), (tt + 1.5, 0.0), (tt + 4.0, 5.0), (tt + 9.0, 11.5)],
                       lateral=[(0, -45.0), (t0, -45.0)] + br + [(tt + 2.8, -3.6), (tt + 4.5, -0.6), (tt + 6.0, 0.0)],
                       t_on=max(0.0, t0)))
        lab.append((430, br[0][0], tt + 4.5, ("turn_right",)))
        # an oncoming car turns left into the right side road, across the ego's lane
        tl = t_x - 12.0
        s0 = s_x + 11.0 * (tl + 3.0) + 4.0
        a.append(Actor(440, "car", "onc_turn", s0, speed=[(0, -11.0), (tl, -11.0), (tl + 3.0, -4.0), (tl + 5.0, 0.0)],
                       lateral=[(0, LANE_W), (tl + 2.5, LANE_W), (tl + 3.5, LANE_W - 1.2), (tl + 4.5, -1.5), (tl + 5.5, -5.5),
                                (tl + 10.0, -40.0)], t_off=tl + 10.0))
        lab.append((440, tl + 0.5, tl + 5.0, ("turn_left",)))
        t = 1.0
        k = 0
        while t < w.T - 8.0:
            v = rng.uniform(10.0, 13.0)
            t_meet = t + 7.0
            if abs(t_meet - (tl + 4.0)) > 3.0:
                a.append(Actor(450 + k, "car", "oncoming", _ego_s(w, t_meet) + v * t_meet, speed=[(0, -v)],
                               lateral=[(0, LANE_W + rng.gauss(0, 0.15))]))
                k += 1
            t += rng.uniform(5.0, 9.0)
        for j, (ds, q) in enumerate(((-22.0, -3.0), (16.0, -3.1))):
            a.append(Actor(100 + j, "car", "parked", s_x + ds, lateral=[(0, q)]))
        w.spec["junctions"] = [{"s": s_x, "arms": [("left", -1), ("right", -1)], "control": "give_way"}]
        w.spec["labels"] = lab
        return a
    return dict(T=38.0, speed=[(0, 11.0)], curv=[(0, 0.0)], actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.6, park_left=0.0))


def sc_ped_wait_cross(seed, night):
    """A two-way town street at 10 m/s with a marked crossing: a pedestrian walks along the pavement to the
    crossing, waits at the kerb for 4 s and crosses while the ego is still approaching (the ego brakes and lets it
    pass); a second one stands at the kerb further on and never crosses; a third walks along; one crosses away
    from any crossing."""
    rng = random.Random(seed * 101 + 13)
    spec = dict(T=42.0, curv=[(0, 0.0)], lead_range_m=70.0 if night else 100.0, accel_lim=2.5,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.0, park_left=0.0, kerb_right_m=2.1, kerb_left_m=5.6))
    t_wait = 11.0 + rng.uniform(-1, 1)
    t_go = t_wait + 4.0
    spec["speed"] = [(0, 10.0), (t_go - 0.5, 10.0), (t_go + 2.5, 0.0), (t_go + 6.5, 0.0), (t_go + 10.0, 9.0)]

    def actors(w):
        s_x = _ego_s(w, t_go + 3.0) + 9.0                # the ego stops 9 m short of the crossing
        a = [Actor(600, "human", "wait_cross", s_x - 1.3 * t_wait, speed=[(0, 1.3), (t_wait - 0.5, 1.3), (t_wait, 0.0)],
                   lateral=[(0, -3.6), (t_wait - 2.0, -3.6), (t_wait, -2.6), (t_go, -2.6), (t_go + 7.0, 6.6), (t_go + 8.0, 6.8)]),
             Actor(601, "human", "waiting", s_x + 45.0, speed=[(0, 0.0)], lateral=[(0, -2.7)]),
             Actor(602, "human", "pedestrian", s_x + 70.0, speed=[(0, -1.3)], lateral=[(0, -3.8)]),
             Actor(603, "human", "pedestrian", s_x - 30.0, speed=[(0, 1.4)], lateral=[(0, 6.9)])]
        tc = t_go + 14.0
        sc2 = _ego_s(w, tc) + 60.0
        a.append(Actor(604, "human", "crossing_ped", sc2, speed=[(0, 0.0)], lateral=[(0, 7.0), (tc, 7.0), (tc + 7.0, -3.5)]))
        w.spec["crossings"] = [s_x]
        w.spec["labels"] = [(600, t_wait, t_go, ("wait", "start_cross")), (600, t_go - 1.5, t_go, ("start_cross",)),
                            (600, t_go, t_go + 6.5, ("crossing", "start_cross")), (601, 0.0, 99.0, ("wait", "stand")),
                            (604, tc, tc + 7.0, ("crossing", "start_cross"))]
        return a
    spec["actors"] = actors
    return spec


def sc_platoon(seed, night):
    """A platoon: 4 vehicles (p1 the nearest ... p4; p3 a van) ahead in the ego lane at 20 m/s +- 0.25 m/s with
    12-20 m gaps, the ego following p1 at ~25 m, on a gently curved road (left R 350 m, then right R 400 m): on
    the straight the farther ones hide behind the nearer ones, the curves open them. Group "platoon1"."""
    rng = random.Random(seed * 101 + 15)
    events = [(7.5, "left curve begins"), (22.5, "right curve begins")]

    def actors(w):
        a = []
        x = 25.0 + rng.uniform(-2, 2)
        for k in range(4):
            van = k == 2
            dims = (6.0, 2.1, 2.6) if van else None
            ln = dims[0] if dims else DIMS["car"][0]
            d = rng.uniform(-0.25, 0.25)
            sp = [(0, 20.0 + d), (12, 20.0 - d), (24, 20.0 + d), (35, 20.0)]
            a.append(Actor(1400 + k, "truck" if van else "car", "p%d" % (k + 1), _place(w, 0.0, x + ln / 2, sp),
                           speed=sp, lateral=[(0, rng.gauss(0, 0.15))], dims=dims, group="platoon1",
                           group_kind="platoon"))
            x += ln + rng.uniform(13.0, 18.0)
        return a
    return dict(T=35.0, speed=[(0, 20.0)],
                curv=[(0, 0.0), (150, 0.0), (150, 1 / 350.0), (420, 1 / 350.0), (450, -1 / 400.0), (650, -1 / 400.0),
                      (680, 0.0)], actors=actors, events=events, groups={"platoon1": "platoon"},
                lead_range_m=70.0 if night else 100.0)


def sc_curve_parked_oncoming(seed, night):
    """The trap with traffic: a two-way town road with a left then a right curve (R 110 m) at 13 m/s, cars parked on
    the right all along (outside of the left curve, inside of the right one), oncoming cars every 4-8 s, one of
    which drifts 1.3 m towards the centre line for a few seconds; nothing stands in the ego's path."""
    rng = random.Random(seed * 101 + 14)

    def actors(w):
        a = _parked_row(rng, 100, 60.0, 680.0, -1, lat=(2.7, 3.2), p_gap=0.25)
        t, k, lab = 0.0, 0, []
        drift_k = 2
        while t < 44.0:
            v = rng.uniform(10.0, 14.0)
            t_meet = t + 6.5
            lat = [(0, LANE_W + rng.gauss(0, 0.15))]
            if k == drift_k:
                lat = [(0, LANE_W), (t_meet - 5.0, LANE_W), (t_meet - 2.5, LANE_W - 1.3), (t_meet - 1.0, LANE_W - 1.3), (t_meet + 1.0, LANE_W)]
                lab.append((400 + k, t_meet - 5.0, t_meet - 2.0, ("onc_drift", "onc_overtake")))
            a.append(Actor(400 + k, "car", "oncoming", _ego_s(w, t_meet) + v * t_meet, speed=[(0, -v)], lateral=lat))
            k += 1
            t += rng.uniform(4.0, 8.0)
        w.spec["labels"] = lab
        return a
    return dict(T=50.0, speed=[(0, 13.0)],
                curv=[(0, 0.0), (80, 0.0), (80, 1 / 110.0), (300, 1 / 110.0), (300, 0.0), (400, 0.0),
                      (400, -1 / 110.0), (620, -1 / 110.0), (620, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.9, park_left=0.0))


def sc_pull_out(seed, night):
    """A town street at 11 m/s with a parked row on the right: one of the parked cars pulls out into the ego's lane
    45 m ahead of the ego (3.5 s to the lane's centre, 1.5 m/s2 up to 9 m/s); the ego eases off behind it."""
    rng = random.Random(seed * 101 + 15)
    t_p = 12.0 + rng.uniform(-1, 1)
    spec = dict(T=34.0, speed=[(0, 11.0), (t_p + 0.5, 11.0), (t_p + 3.0, 7.0), (t_p + 8.0, 9.0)], curv=[(0, 0.0)],
                lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.9, park_left=0.0))

    def actors(w):
        s_p = _ego_s(w, t_p) + 45.0
        a = [x for x in _parked_row(rng, 100, 30.0, 420.0, -1, lat=(2.8, 3.1), p_gap=0.25) if abs(x.s0 - s_p) > 7.0]
        a.append(Actor(700, "car", "pull_out", s_p, speed=[(0, 0.0), (t_p, 0.0), (t_p + 6.0, 9.0)],
                       lateral=[(0, -2.9), (t_p, -2.9)] + _lc(t_p + 0.3, -2.9, 0.0, 3.5)))
        w.spec["labels"] = [(700, t_p, t_p + 4.0, ("pull_out",))]
        return a
    spec["actors"] = actors
    return spec


def sc_queue_stop(seed, night):
    """A queue: two cars stand in the ego's lane; a lead 40 m ahead of the ego brakes from 13 m/s and stops behind
    them; the ego stops behind the lead; after 8 s the queue moves off."""
    rng = random.Random(seed * 101 + 16)
    t_b = 9.0 + rng.uniform(-1, 1)
    spec = dict(T=36.0, speed=[(0, 13.0), (t_b + 1.0, 13.0), (t_b + 7.5, 0.0), (t_b + 15.0, 0.0), (t_b + 20.0, 8.0)],
                curv=[(0, 0.0)], lead_range_m=70.0 if night else 100.0, accel_lim=2.5,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.0, park_left=0.0))

    def actors(w):
        s_stop = float(w.s[int(np.argmax((w.t - w.t0 > t_b + 8.0) & (w.v < 0.05)))]) + CAM_TO_AXLE
        s_l = s_stop + 4.5 / 2 + 7.0                      # the lead's centre when it stands
        d_brake = 13.0 * 6.0 / 2.0
        s_l0 = s_l - d_brake - 13.0 * t_b
        go = t_b + 14.0
        a = [Actor(700, "car", "lead", s_l0, speed=[(0, 13.0), (t_b, 13.0), (t_b + 6.0, 0.0), (go + 1.0, 0.0), (go + 6.0, 9.0)]),
             Actor(701, "car", "stopped_in_lane", s_l + 7.0, speed=[(0, 0.0), (go, 0.0), (go + 5.0, 9.0)]),
             Actor(702, "car", "stopped_in_lane", s_l + 14.0, speed=[(0, 0.0), (go - 1.0, 0.0), (go + 4.0, 9.0)])]
        w.spec["labels"] = [(700, t_b, t_b + 6.0, ("stop", "follow"))]
        return a
    spec["actors"] = actors
    return spec


def sc_queue_creep(seed, night):
    """Stop and go in a queue (the drives of 2026-11-27, 20:30-20:33): the ego stands 2.3-3.3 m behind a lead and
    creeps 4-8 m behind it; the lead's box is cut by the bottom of both views the whole time (its rear 4.3-12 m from
    the camera), a second car ahead of the lead; the queue stands (0-5 s), creeps at
    2-3 m/s, stands again (4 s), pulls away to 5 m/s, slows, pulls away to 12 m/s; the ego does what the lead did a
    second earlier. A row of cars queues in the lane to the right, a little slower. Nothing here is a conflict: every
    said `obstacle_ahead` is a false one. `labels`: the lead "follow" while it drives."""
    rng = random.Random(seed * 101 + 33)
    t1, t2 = 5.0 + rng.uniform(-1, 1), 17.0 + rng.uniform(-1.5, 1.5)
    lead_v = [(0, 0.0), (t1, 0.0), (t1 + 2.0, 2.5), (t1 + 6.0, 2.5 + rng.uniform(-0.5, 0.5)), (t2, 0.0), (t2 + 4.0, 0.0),
              (t2 + 7.5, 5.0), (t2 + 12.0, 5.0), (t2 + 14.5, 2.0), (t2 + 17.0, 2.0), (t2 + 24.0, 12.0)]
    lag = 0.3 + rng.uniform(-0.1, 0.1)                # (the world smooths the ego's speed: about 0.7 s more)
    spec = dict(T=t2 + 30.0, speed=[(0, 0.0)] + [(t + lag, v) for t, v in lead_v[1:]], curv=[(0, 0.0)], accel_lim=2.5,
                lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=1, oncoming=False, park_right=0.0, park_left=0.0))

    def actors(w):
        s0 = float(w.s[0]) + CAM_TO_AXLE + 2.0            # the ego's front at the start
        gap = 2.3 + rng.uniform(0.0, 1.0)               # standing: the lead's rear 4.3-5.3 m from the camera
        a = [Actor(900, "car", "lead", s0 + gap + DIMS["car"][0] / 2, speed=lead_v, lateral=[(0, rng.gauss(0, 0.15))]),
             Actor(901, "car", "lead", s0 + gap + DIMS["car"][0] * 1.5 + 4.5,
                   speed=[(max(0.0, t - 1.2), v) for t, v in lead_v], lateral=[(0, rng.gauss(0, 0.2))])]
        sr = s0 - 3.0
        for k in range(5):                               # the queue in the lane to the right
            a.append(Actor(910 + k, "car", "adjacent", sr + DIMS["car"][0] / 2,
                           speed=[(t + 0.8 * (2 - k), 0.85 * v) for t, v in lead_v], lateral=[(0, -3.4 + rng.gauss(0, 0.15))]))
            sr += DIMS["car"][0] + rng.uniform(2.0, 3.5)
        w.spec["labels"] = [(900, t1 + 2.0, t2 - 2.0, ("follow", "keep"))]
        return a
    spec["actors"] = actors
    return spec


def sc_left_behind(seed, night):
    """A track left behind (the drive of 2026-11-27, 20:32:14): the ego follows a van at 12 m/s, 11-13 m behind; a car
    drives in the lane to the right, its rear 6-8 m ahead of the camera (its box cut by the bottom of the view and
    near the picture's edge), and from 12 s falls back (to 5 m/s within 1.5 s): within a second it is out of the
    view, beside and then behind the ego. Nothing is ahead in that lane afterwards, and nothing ever between the ego
    and the van: an object put out there is one that is no longer there, and every said `obstacle_ahead` is false."""
    rng = random.Random(seed * 101 + 34)
    t_b = 12.0 + rng.uniform(-1.5, 1.5)
    spec = dict(T=t_b + 14.0, speed=[(0, 12.0)], curv=[(0, 0.0)], lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=1, oncoming=False, park_right=0.0, park_left=0.0),
                events=[(round(t_b, 2), "the car beside falls back")])

    def actors(w):
        s0 = float(w.s[0]) + CAM_TO_AXLE
        van = (5.5, 2.0, 2.4)
        return [Actor(920, "truck", "lead", s0 + 12.0 + rng.uniform(-1.0, 1.0) + van[0] / 2, speed=[(0, 12.0)],
                      lateral=[(0, rng.gauss(0, 0.15))], dims=van),
                Actor(921, "car", "adjacent", s0 + 7.0 + rng.uniform(-1.0, 1.0) + DIMS["car"][0] / 2,
                      speed=[(0, 12.0), (t_b, 12.0), (t_b + 1.5, 5.0)], lateral=[(0, -3.3 + rng.gauss(0, 0.15))])]
    spec["actors"] = actors
    return spec


def sc_cyclist(seed, night):
    """A cyclist rides along the right edge of the ego's lane at 5 m/s; a car is parked ahead of it half in its
    way; it swerves 1.3 m into the lane to pass it and goes back. The ego follows 35 m behind at the cyclist's
    speed. A second cyclist comes the other way on the far side."""
    rng = random.Random(seed * 101 + 17)
    spec = dict(T=40.0, speed=[(0, 9.0), (4.0, 5.2)], curv=[(0, 0.0)], lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.5, park_left=0.0))

    def actors(w):
        t_s = 16.0 + rng.uniform(-1, 1)
        s_c0 = 55.0
        s_park = s_c0 + 5.0 * (t_s + 3.0)
        a = [Actor(800, "bike", "cyclist", s_c0, speed=[(0, 5.0)],
                   lateral=[(0, -1.4), (t_s, -1.4)] + _lc(t_s, -1.4, -0.1, 2.5) + [(t_s + 4.5, -0.1)] + _lc(t_s + 4.5, -0.1, -1.4, 2.5)),
             Actor(100, "car", "parked", s_park, lateral=[(0, -2.5)]),
             Actor(801, "bike", "cyclist", 320.0, speed=[(0, -5.5)], lateral=[(0, LANE_W + 1.3)])]
        w.spec["labels"] = [(800, t_s, t_s + 2.5, ("swerve",))]
        return a
    spec["actors"] = actors
    return spec


PREDICT_SCENARIOS = {
    "cut_in": sc_cut_in,
    "junction_priority": sc_junction_priority,
    "ped_wait_cross": sc_ped_wait_cross,
    "curve_parked_oncoming": sc_curve_parked_oncoming,
    "pull_out": sc_pull_out,
    "queue_stop": sc_queue_stop,
    "cyclist": sc_cyclist,
}


SCENARIOS = {
    "parked_street": sc_parked_street,
    "oncoming": sc_oncoming,
    "junction": sc_junction,
    "adjacent": sc_adjacent,
    "slow_lead": sc_slow_lead,
    "curve_parked": sc_curve_parked,
    "crossing_pair": sc_crossing_pair,
    "occlusion": sc_occlusion,
    "parked_row": sc_parked_row,
    "queue": sc_queue,
    "platoon": sc_platoon,
}
CORE_SCENARIOS = ("crossing_pair", "occlusion", "parked_row", "queue", "platoon")
ALERT_SCENARIOS = {}
for _v in (14, 25, 33):
    for _m in ("brake", "lane"):
        ALERT_SCENARIOS["stopped_%s_%d" % (_m, _v)] = sc_stopped(float(_v), _m)


def sc_park_out_curve(seed, night):
    """Ego-motion hygiene (docs/EGO_MOTION.md): the car leaves a parking place, 18 s of creeping at 0.15 m/s
    through a tight turn (0.03-0.04 rad/s: under a speed sensor's floor the feed calls that a standstill), then
    the town road of `curve_parked` (a left then a right curve, R 110 m, at 13 m/s) with cars parked along it."""
    rng = random.Random(seed * 101 + 31)

    def actors(w):
        a = _parked_row(rng, 100, 30.0, 340.0, -1, lat=(2.6, 3.2), p_gap=0.1)
        a += _parked_row(rng, 200, 410.0, 690.0, +1, lat=(2.6, 3.2), p_gap=0.1)
        a += _parked_row(rng, 300, 60.0, 660.0, +1, lat=(5.5, 6.5), p_gap=0.6)
        return a
    return dict(T=75.0, speed=[(0, 0.15), (18, 0.15), (25, 13.0)],
                curv=[(0, 0.9), (4.0, 0.9), (4.5, 0.0), (90, 0.0), (90, 1 / 110.0), (310, 1 / 110.0), (310, 0.0), (410, 0.0),
                      (410, -1 / 110.0), (630, -1 / 110.0), (630, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0)


EGO_SCENARIOS = {"park_out_curve": sc_park_out_curve}
# an object that is no longer there, a queue that creeps and starts (docs/RADAR.md, section 12; tools/alert_truth.py
# run --false queue_creep --true stopped_cruise_14)
STALE_SCENARIOS = {"queue_creep": sc_queue_creep, "left_behind": sc_left_behind}


# ---- the driver as a driver (docs/DESIGN.md 17.3): what the car does where the alert was said on the drives of
# 26 / 27 November 2026 although nothing was wrong, and the same with something wrong ------------------------------
def _queue_start(seed, stall):
    rng = random.Random(seed * 101 + (36 if stall else 35))
    t1 = 5.0 + rng.uniform(-1.0, 1.0)
    a_l = rng.uniform(1.5, 2.0)                       # the lead's start
    v_l = rng.uniform(9.0, 11.0)
    a_e = a_l * rng.uniform(0.85, 1.0)                # the car's own: with the lead, a little less
    gap = 2.3 + rng.uniform(0.0, 0.8)                 # standing, bumper to bumper
    lead_v = [(0, 0.0), (t1, 0.0), (t1 + v_l / a_l, v_l)]
    ego_v = [(0, 0.0), (t1 + 0.1, 0.0), (t1 + 0.11, v_l - 0.4)]
    T = t1 + 14.0
    spec = dict(speed=ego_v, curv=[(0, 0.0)], accel_lim=a_e, lead_range_m=100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.0, park_left=0.0))
    if stall:
        # the lead brakes to a stop again 1.6-2.2 s after it started (3.5 m/s^2); the car goes on as it was
        t_s = t1 + rng.uniform(1.6, 2.2)
        v_s = a_l * (t_s - t1)
        lead_v = [(0, 0.0), (t1, 0.0), (t_s, v_s), (t_s + v_s / 3.5, 0.0)]
        w0 = World(seed=1, scenario=dict(T=T, speed=ego_v, curv=[(0, 0.0)]), targets=[], statics=False, accel_lim=a_e)
        tt = w0.t - w0.t0
        vl = np.interp(tt, [q[0] for q in lead_v], [q[1] for q in lead_v])
        sl = np.concatenate([[0.0], np.cumsum(0.5 * (vl[1:] + vl[:-1]) * np.diff(tt))])
        hit = np.flatnonzero(w0.s - w0.s[0] >= gap + sl)
        t_col = float(tt[hit[0]]) if len(hit) else T
        spec.update(collision_t=t_col, approach=float(np.interp(t_col, tt, w0.v)), mode="cruise")
        T = t_col - 0.3
    spec["T"] = T

    def actors(w):
        s0 = float(w.s[0]) + CAM_TO_AXLE + 2.1             # the car's front at the start
        L = DIMS["car"][0]
        a = [Actor(930, "car", "stopped_in_lane" if stall else "lead", s0 + gap + L / 2, speed=lead_v,
                   lateral=[(0, rng.gauss(0, 0.15))])]
        # the next one of the queue, hidden by the lead, starts 1.2 s before it
        a.append(Actor(931, "car", "lead", s0 + gap + L * 1.5 + 4.0,
                       speed=[(0, 0.0), (t1 - 1.2, 0.0), (t1 - 1.2 + v_l / a_l, v_l)], lateral=[(0, rng.gauss(0, 0.2))]))
        if not stall:
            w.spec["labels"] = [(930, t1 + 1.0, t1 + 8.0, ("follow", "keep"))]
        return a
    spec["actors"] = actors
    return spec


def sc_queue_start(seed, night):
    """A queue starts (the drives of 2026-11-26, 15:25:06, 15:30:23, 15:59:08): the car stands 2.3-3.1 m behind a
    lead's bumper, the lead pulls away at 1.5-2 m/s^2 to 9-11 m/s, and the car starts with it (a tenth of a second
    later, at 0.85-1 of the lead's acceleration): at 3 m/s it is 3-4.5 m behind the lead's bumper and gaining speed
    at 1.3-2 m/s^2, as a driver does who is following a start. The next vehicle of the queue stands ahead of the
    lead, hidden by it, and starts 1.2 s before it. Nothing here is a conflict."""
    return _queue_start(seed, False)


def sc_queue_start_stall(seed, night):
    """The same start, and the lead brakes to a stop again 1.6-2.2 s after it began (3.5 m/s^2) while the car goes
    on gaining speed as it was: the driver is not looking. The run ends 0.3 s before the car's front would touch
    the lead (`collision_t`)."""
    return _queue_start(seed, True)


def sc_turn_parked(seed, night):
    """A turn among parked cars: a narrow one-way street at 8 m/s, the car slows to 4.5 m/s and turns left by 90
    degrees on a radius of 10 m into another one; cars are parked on both sides before and after the turn (their
    middles 2.5-3.0 m from the car's line) and one stands at the outside of the corner. The car's line passes all of
    them by 0.5 m and more, as a driver steers; in the turn its straight-on and its present arc both run over one."""
    rng = random.Random(seed * 101 + 37)

    def actors(w):
        a = _parked_row(rng, 100, 8.0, 42.0, -1, lat=(2.5, 3.0), p_gap=0.2, p_truck=0.0)
        a += _parked_row(rng, 150, 8.0, 36.0, +1, lat=(2.5, 3.0), p_gap=0.4, p_truck=0.0)
        a.append(Actor(190, "car", "parked", 53.0 + rng.uniform(-1.0, 1.0), lateral=[(0, -rng.uniform(2.9, 3.3))],
                       yaw_rel=rng.gauss(0.0, 0.05)))
        a += _parked_row(rng, 200, 67.0, 125.0, -1, lat=(2.5, 3.0), p_gap=0.2, p_truck=0.0)
        a += _parked_row(rng, 300, 68.0, 125.0, +1, lat=(2.5, 3.0), p_gap=0.2, p_truck=0.0)
        return a
    return dict(T=22.0, speed=[(0, 8.0), (2.5, 8.0), (5.0, 4.5), (11.0, 4.5), (14.0, 8.0)],
                curv=[(0, 0.0), (45, 0.0), (45, 1 / 10.0), (45 + 15.7, 1 / 10.0), (45 + 15.7, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=False, park_right=0.9, park_left=0.9))


def sc_narrow_oncoming(seed, night):
    """A narrow two-way street at 7 m/s: cars parked on the right (their middles 2.5-2.9 m from the car's line) and
    oncoming cars at 4-7 m/s every 5-8 s whose middles pass 2.4-2.8 m to the left: 0.6-1 m between the bodies, as
    drivers pass on such a street. Nobody leaves their line."""
    rng = random.Random(seed * 101 + 38)

    def actors(w):
        a = _parked_row(rng, 100, 20.0, 330.0, -1, lat=(2.5, 2.9), p_gap=0.3, p_truck=0.0)
        t, k = 0.0, 0
        while t < 38.0:
            v = rng.uniform(4.0, 7.0)
            t_meet = t + 6.0
            a.append(Actor(400 + k, "car", "oncoming", _ego_s(w, t_meet) + v * t_meet, speed=[(0, -v)],
                           lateral=[(0, rng.uniform(2.4, 2.8))]))
            k += 1
            t += rng.uniform(5.0, 8.0)
        return a
    return dict(T=44.0, speed=[(0, 7.0)], curv=[(0, 0.0)], actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.9, park_left=0.0))


# (not in ALERT_SCENARIOS: the tools and tests that walk that list are as they were)
DRIVER_SCENARIOS = {"queue_start": sc_queue_start, "queue_start_stall": sc_queue_start_stall,
                    "turn_parked": sc_turn_parked, "narrow_oncoming": sc_narrow_oncoming}


# ---- lane YOUNG: what a young object knows (docs/RADAR.md, section 17) -----------------------------------------------
def sc_parked_pass(seed, night):
    """A town street at 14 m/s between rows of cars parked nose to tail (0.8-3 m apart, their middles 2.4-3.2 m from
    the lane's): from afar every car but the nearest is half behind the one before it and comes out from behind it as
    the car approaches. A lead 70 m ahead at 14 m/s. Nothing moves into the lane."""
    rng = random.Random(seed * 101 + 51)

    def actors(w):
        a = _parked_row(rng, 100, 30.0, 800.0, -1, lat=(2.4, 3.2), p_gap=0.08) \
            + _parked_row(rng, 300, 30.0, 800.0, +1, lat=(2.6, 3.4), p_gap=0.25)
        a.append(Actor(700, "car", "lead", 70.0, speed=[(0, 14.0)], lateral=[(0, 0.0)]))
        return a
    return dict(T=50.0, speed=[(0, 14.0)], curv=[(0, 0.0), (250, 0.0), (250, -1 / 300.0), (420, -1 / 300.0), (420, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0)


def sc_overtake_alongside(seed, night):
    """Two lanes of one direction at 14 m/s: the car passes slower vehicles in the right lane (9-11.5 m/s, one in four a
    van; their middles 3.1-3.4 m beside), one every 6-9 s. Each leaves the picture at its right edge about 5 m ahead,
    its last boxes cut by the frame, and is beside the car for the next two seconds. The road bends to the right
    (150-250 m radius) over half the run: what is carried on straight from there crosses the car's lane. Nobody
    leaves their lane."""
    rng = random.Random(seed * 101 + 52)

    def actors(w):
        a, t, k = [], 6.0, 0
        while t < 50.0:
            v = rng.uniform(9.0, 11.5)
            van = rng.random() < 0.25
            a.append(Actor(400 + k, "truck" if van else "car", "overtaken", _ego_s(w, t) - v * t, speed=[(0, v)],
                           lateral=[(0, -rng.uniform(3.1, 3.4))], dims=(6.0, 2.1, 2.6) if van else None))
            k += 1
            t += rng.uniform(6.0, 9.0)
        a.append(Actor(700, "car", "lead", 60.0, speed=[(0, 14.0)], lateral=[(0, 0.0)]))
        return a
    r = rng.uniform(150.0, 250.0)
    return dict(T=56.0, speed=[(0, 14.0)], curv=[(0, 0.0), (200, 0.0), (200, -1 / r), (480, -1 / r), (480, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=1, oncoming=False, park_right=0.0, park_left=0.0))


def sc_oncoming_queue(seed, night):
    """A two-way road at 14 m/s past a queue in the oncoming lane (their middles 3.2-3.6 m to the left): 14-18
    vehicles nose to tail (1.5-3 m apart, one in six a van or a bus), creeping towards the car at 0-2 m/s, each but
    the first half behind the one before it. A lead 80 m ahead at 14 m/s. Nobody leaves their lane."""
    rng = random.Random(seed * 101 + 53)

    def actors(w):
        a, s, v = [], 120.0 + rng.uniform(0.0, 30.0), rng.uniform(0.0, 2.0)
        for k in range(rng.randint(14, 18)):
            big = rng.random() < 1.0 / 6.0
            dims = (rng.choice(((6.0, 2.1, 2.6), (12.0, 2.55, 3.1)))) if big else None
            a.append(Actor(400 + k, "truck" if big else "car", "oncoming", s, speed=[(0, -v)],
                           lateral=[(0, rng.uniform(3.2, 3.6))], dims=dims))
            s += (dims[0] if dims else 4.5) + rng.uniform(1.5, 3.0)
        a.append(Actor(700, "car", "lead", 80.0, speed=[(0, 14.0)], lateral=[(0, 0.0)]))
        return a
    return dict(T=30.0, speed=[(0, 14.0)], curv=[(0, 0.0), (150, 0.0), (150, 1 / 400.0), (330, 1 / 400.0), (330, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.0, park_left=0.0))


# (not in the lists the other tools walk)
YOUNG_SCENARIOS = {"parked_pass": sc_parked_pass, "overtake_alongside": sc_overtake_alongside,
                   "oncoming_queue": sc_oncoming_queue}


# ---- lane TURNS: the car's own turns and car parks (docs/DESIGN.md 17.4) ----------------------------------------------
def sc_turn_far_queue(seed, night):
    """A turn at a junction with a standing queue on the far side (3 December 2026, 15:16:21 / 15:16:25): the car
    slows from 8 to 4.5 m/s and turns right by 90 degrees on a radius of 9 m into a two-way street; in that street's
    other lane (3.2-3.5 m left of the car's line after the turn: straight ahead of the car before and in it) five
    cars stand nose to tail up to the junction, facing it. The car's line passes the first by 1.5 m and more; in
    the turn its straight-on future and its arc of the moment run through the queue. Nothing here is a conflict."""
    rng = random.Random(seed * 101 + 61)
    s_t = 45.0
    arc = 0.5 * math.pi * 9.0

    def actors(w):
        a, s = [], s_t + arc + rng.uniform(4.0, 6.0)
        for k in range(5):
            a.append(Actor(100 + k, "car", "parked", s, lateral=[(0, rng.uniform(3.2, 3.5))],
                           yaw_rel=math.pi + rng.gauss(0.0, 0.03)))
            s += 4.5 + rng.uniform(1.0, 2.0)
        a += _parked_row(rng, 200, s_t + arc + 14.0, s_t + arc + 70.0, -1, lat=(2.5, 3.0), p_gap=0.3, p_truck=0.0)
        return a
    return dict(T=20.0, speed=[(0, 8.0), (2.0, 8.0), (4.5, 4.5), (10.0, 4.5), (13.0, 8.0)],
                curv=[(0, 0.0), (s_t, 0.0), (s_t, -1 / 9.0), (s_t + arc, -1 / 9.0), (s_t + arc, 0.0)],
                actors=actors, lead_range_m=70.0 if night else 100.0,
                layout=dict(n_left=0, n_right=0, oncoming=True, park_right=0.5, park_left=0.0))


def _aisle(seed, k, what):
    """A car-park lane between rows of parked cars on both sides (their middles 2.5-2.9 m from the car's line), driven
    at 4 m/s after a left turn into it (90 degrees, radius 7 m, at 3.5 m/s). what: None (nothing happens: the
    control); "car": a car of the right row pulls out (2 m/s by then, its middle 0.9 m from the car's line: its body
    0.9 m into the strip the car sweeps) when the car's front reaches its rear corner (`collision_t`; it has been
    moving for 2.6 s then, from when the car was 12 m away); "ped": a pedestrian steps out of a gap in the right row at 1.3 m/s, 1.8 s
    before the car's front is there."""
    rng = random.Random(seed * 101 + k)
    v, s_t, arc = 4.0, 22.0, 0.5 * math.pi * 7.0
    s_o = s_t + arc + 30.0 + rng.uniform(-2.0, 2.0)
    speed = [(0, 3.5), (9.0, 3.5), (10.5, v)]
    curv = [(0, 0.0), (s_t, 0.0), (s_t, 1 / 7.0), (s_t + arc, 1 / 7.0), (s_t + arc, 0.0)]
    spec = dict(T=26.0, speed=speed, curv=curv, lead_range_m=40.0,
                layout=dict(n_left=0, n_right=0, oncoming=False, park_right=0.9, park_left=0.9))
    dur, v_end = 2.6, 2.0
    if what is not None:
        w0 = World(seed=1, scenario=dict(T=40.0, speed=speed, curv=curv), targets=[], statics=False)
        s_hit = s_o - 2.25 + 0.5 * v_end * dur if what == "car" else s_o
        t_col = float(np.interp(s_hit - _EGO_FRONT - CAM_TO_AXLE, w0.s - w0.s[0], w0.t - w0.t0))
        spec.update(T=t_col - 0.3, collision_t=t_col, approach=v, mode="cruise")

    def actors(w):
        a = [x for x in _parked_row(rng, 100, s_t + arc + 4.0, s_t + arc + 70.0, -1, lat=(2.5, 2.9), p_gap=0.15, p_truck=0.0)
             if what is None or abs(x.s0 - s_o) >= x.L / 2 + (3.0 if what == "ped" else 2.25 + 0.8)]
        a += _parked_row(rng, 200, s_t + arc + 4.0, s_t + arc + 70.0, +1, lat=(2.5, 2.9), p_gap=0.15, p_truck=0.0)
        a += _parked_row(rng, 300, 2.0, s_t - 4.0, -1, lat=(2.6, 3.0), p_gap=0.3, p_truck=0.0)
        if what == "car":
            tc = spec["collision_t"]
            a.append(Actor(700, "car", "pulling_out", s_o, speed=[(0, 0.0), (tc - dur, 0.0), (tc, v_end), (tc + 3.0, 3.0)],
                           lateral=[(0, -2.8), (tc - dur, -2.8), (tc, -0.9), (tc + 1.5, 0.0)]))
        elif what == "ped":
            tc, vp = spec["collision_t"], 1.3
            a.append(Actor(610, "human", "crossing_ped", s_o, speed=[(0, 0.0)],
                           lateral=[(0, -2.9), (tc - 2.32 / vp, -2.9), (tc, -0.58), (tc + 4.0, -0.58 + 4.0 * vp)]))
        return a
    spec["actors"] = actors
    return spec


def sc_aisle(seed, night):
    """A car-park lane between parked rows after a turn into it, nothing happening (the control of the two below)."""
    return _aisle(seed, 62, None)


def sc_aisle_pull_out(seed, night):
    """A car-park lane: a parked car pulls out 2.6 s before the car's front is there (15:16:16 on 3 December 2026). The
    driver does not react."""
    return _aisle(seed, 63, "car")


def sc_aisle_ped(seed, night):
    """A car-park lane: a pedestrian steps out of a gap in the parked row 1.8 s before the car's front is there. The
    driver does not react."""
    return _aisle(seed, 64, "ped")


# (not in ALERT_SCENARIOS; `turn_parked` of DRIVER_SCENARIOS is the turn past a parked row)
TURN_SCENARIOS = {"turn_far_queue": sc_turn_far_queue, "aisle": sc_aisle, "aisle_pull_out": sc_aisle_pull_out,
                  "aisle_ped": sc_aisle_ped}


def scenario(name, seed=1, night=False, world=None):
    """A ScenarioWorld by name (SCENARIOS, PREDICT_SCENARIOS, EGO_SCENARIOS, STALE_SCENARIOS, DRIVER_SCENARIOS,
    YOUNG_SCENARIOS, TURN_SCENARIOS or ALERT_SCENARIOS). world: world
    options (e.g. {"dims_spread": True}); also read from CHRIS_SIM_DET's "world" key (explicit `world` wins)."""
    fn = SCENARIOS.get(name) or PREDICT_SCENARIOS.get(name) or EGO_SCENARIOS.get(name) or STALE_SCENARIOS.get(name) \
        or DRIVER_SCENARIOS.get(name) or YOUNG_SCENARIOS.get(name) or TURN_SCENARIOS.get(name) or ALERT_SCENARIOS[name]
    spec = fn(seed, night)
    return ScenarioWorld(spec, seed=seed, name=name, night=night, world=world)


# ---- lane DECIDE: the driver does not react (forward-collision-warning tests) -------------------------------------
def sc_stopped_cruise(speed):
    """A stationary car in the ego lane on a straight road, 200 m+ ahead; the ego keeps its speed and never reacts.
    The run ends 0.3 s before the car's front would touch it (`collision_t`): an alert's lead time is measured to
    that time (tools/decide_replay.py)."""
    def build(seed, night):
        rng = random.Random(seed * 101 + 9 + int(speed))
        far = max(200.0, 12.0 * speed) + rng.uniform(0, 20)
        L = DIMS["car"][0]
        s_car = far + CAM_TO_AXLE + L / 2
        t_col = (far - 2.1) / speed                  # the ego's front (2.1 m ahead of the camera) at the car's rear

        def actors(w):
            return [Actor(800, "car", "stopped_in_lane", s_car, lateral=[(0, rng.gauss(0, 0.15))],
                          yaw_rel=rng.gauss(0, 0.02))]
        return dict(T=t_col - 0.3, speed=[(0, speed)], curv=[(0, 0.0)], actors=actors,
                    lead_range_m=70.0 if night else 100.0, approach=speed, mode="cruise", collision_t=t_col)
    return build


for _v in (14, 25):
    ALERT_SCENARIOS["stopped_cruise_%d" % _v] = sc_stopped_cruise(float(_v))


# ---- lane DECIDE: true conflicts in and around bends (the ego never reacts; collision_t as sc_stopped_cruise) ------
# The ego's camera starts at arc CAM_TO_AXLE and moves at the constant `v`, so its front (2.1 m ahead of the camera)
# reaches arc s at (s - 2.1 - CAM_TO_AXLE) / v.
_EGO_FRONT = 2.1
_CURVE_PARKED_CURV = [(0, 0.0), (80, 0.0), (80, 1 / 110.0), (300, 1 / 110.0), (300, 0.0), (400, 0.0),
                      (400, -1 / 110.0), (620, -1 / 110.0), (620, 0.0)]


def _t_front_at(s, v):
    return (s - _EGO_FRONT - CAM_TO_AXLE) / v


def _alert_spec(v, curv, t_col, actors, night):
    return dict(T=t_col - 0.3, speed=[(0, v)], curv=curv, actors=actors, lead_range_m=70.0 if night else 100.0,
                approach=v, mode="cruise", collision_t=t_col)


def _bend_stopped(v, curv, s_rear, row_side, k, seed, night):
    """A stationary car in the ego lane, rear at arc s_rear; a parked row on side row_side (None: none)."""
    rng = random.Random(seed * 101 + k)
    s_rear = s_rear + rng.uniform(-3.0, 3.0)
    L = DIMS["car"][0]
    s_car = s_rear + L / 2
    t_col = _t_front_at(s_rear, v)
    lat = rng.gauss(0, 0.15)
    yaw = rng.gauss(0, 0.02)

    def actors(w):
        a = [Actor(800, "car", "stopped_in_lane", s_car, lateral=[(0, lat)], yaw_rel=yaw)]
        if row_side is not None:
            a += _parked_row(rng, 100, 60.0, 330.0, row_side, lat=(2.6, 3.2), p_gap=0.1)
        return a
    return _alert_spec(v, curv, t_col, actors, night)


def sc_bend_stopped_13(seed, night):
    """Town road of `curve_parked` (straight 80 m, a LEFT curve R 110 m from arc 80 to 300, then a right one), ego
    13 m/s, never reacting. A stationary car stands IN the ego lane (lateral N(0, 0.15) m) ~75 m into the left curve:
    its rear at arc 155 +- 3 m, so it comes into view around the bend. Cars are parked on the OUTSIDE (right,
    2.6-3.2 m) from arc 60 to 330, beside and beyond it. collision_t: the ego's front at its rear (~11.6 s)."""
    return _bend_stopped(13.0, _CURVE_PARKED_CURV, 80.0 + 75.0, -1, 41, seed, night)


def sc_bend_stopped_clear_13(seed, night):
    """As bend_stopped_13 (left curve R 110 m, the stopped car's rear at arc 155 +- 3 m, in the ego lane) without any
    parked car: the stopped car alone. collision_t: the ego's front at its rear (~11.6 s)."""
    return _bend_stopped(13.0, _CURVE_PARKED_CURV, 80.0 + 75.0, None, 42, seed, night)


def sc_bend_exit_stopped_13(seed, night):
    """Straight 80 m, a LEFT curve R 110 m from arc 80 to 230, then straight; ego 13 m/s, never reacting. A
    stationary car stands in the ego lane on the straight ~15 m after the curve's END (rear at arc 245 +- 3 m), so for
    most of the approach it is seen across the inside of the bend. Parked row on the outside (right, 2.6-3.2 m) from
    arc 60 to 330. collision_t: the ego's front at its rear (~18.5 s)."""
    curv = [(0, 0.0), (80, 0.0), (80, 1 / 110.0), (230, 1 / 110.0), (230, 0.0)]
    return _bend_stopped(13.0, curv, 245.0, -1, 43, seed, night)


def sc_right_bend_stopped_13(seed, night):
    """Mirror of bend_stopped_13: straight 80 m, a RIGHT curve R 110 m from arc 80 to 300; a stationary car in the
    ego lane with its rear at arc 155 +- 3 m (~75 m into the curve); parked row on the outside = LEFT (+2.6..+3.2 m)
    from arc 60 to 330. collision_t: the ego's front at its rear (~11.6 s)."""
    curv = [(0, 0.0), (80, 0.0), (80, -1 / 110.0), (300, -1 / 110.0), (300, 0.0)]
    return _bend_stopped(13.0, curv, 80.0 + 75.0, +1, 44, seed, night)


def _half_in_lane(v, curv, s_rear, row_to, k, seed, night):
    rng = random.Random(seed * 101 + k)
    s_rear = s_rear + rng.uniform(-3.0, 3.0)
    L = DIMS["car"][0]
    s_car = s_rear + L / 2
    t_col = _t_front_at(s_rear, v)
    yaw = rng.gauss(0, 0.02)

    def actors(w):
        row = _parked_row(rng, 100, 60.0, row_to, -1, lat=(2.6, 3.2), p_gap=0.1)
        row = [a for a in row if abs(a.s0 - s_car) >= 7.0]
        # body covers lateral -2.35..-0.55: 0.33 m into the ego's swept band (-0.88..0.88)
        return row + [Actor(810, "car", "half_in_lane", s_car, lateral=[(0, -1.45)], yaw_rel=yaw)]
    return _alert_spec(v, curv, t_col, actors, night)


def sc_half_in_lane_13(seed, night):
    """The `curve_parked` road (LEFT curve R 110 m from arc 80), ego 13 m/s, never reacting; parked row on the
    outside (right, 2.6-3.2 m) from arc 60 to 330 and ONE car of that side standing half in the ego lane: centre
    lateral -1.45 m (body -2.35..-0.55, 0.33 m into the ego's swept band), rear at arc 140 +- 3 m (~60 m into the
    curve); row cars within 7 m of arc of it removed. collision_t: the ego's front at its rear (~10.4 s)."""
    return _half_in_lane(13.0, _CURVE_PARKED_CURV, 80.0 + 60.0, 330.0, 45, seed, night)


def sc_half_in_lane_straight_13(seed, night):
    """A straight road, ego 13 m/s, never reacting; parked row on the right (2.6-3.2 m) from arc 60 to 330 and one
    car half in the ego lane (centre lateral -1.45 m, body -2.35..-0.55) with its rear ~180 m ahead of the camera at
    the start (arc 181.5 +- 3 m); row cars within 7 m of arc of it removed. collision_t: the ego's front at its rear
    (~13.7 s)."""
    return _half_in_lane(13.0, [(0, 0.0)], CAM_TO_AXLE + 180.0, 330.0, 46, seed, night)


def sc_ped_between_parked_13(seed, night):
    """The `curve_parked` road (LEFT curve R 110 m from arc 80), ego 13 m/s, never reacting; parked row on the outside
    (right, 2.6-3.2 m) from arc 60 to 330 with a gap at arc 135 +- 3 m (~55 m into the curve; row cars whose footprint
    comes within 3 m of it removed). A pedestrian stands in the gap at lateral -2.9 m and steps out at 1.4 m/s,
    starting 2.6/1.4 = 1.86 s before the ego's front arrives, so it is at lateral -0.3 m (inside the ego's swept band)
    exactly when the ego's front reaches its arc (collision_t, ~10.1 s); it walks on to the left after."""
    rng = random.Random(seed * 101 + 47)
    v = 13.0
    s_p = 80.0 + 55.0 + rng.uniform(-3.0, 3.0)
    t_col = _t_front_at(s_p, v)
    vp = 1.4
    t_go = t_col - (2.9 - 0.3) / vp

    def actors(w):
        row = _parked_row(rng, 100, 60.0, 330.0, -1, lat=(2.6, 3.2), p_gap=0.1)
        row = [a for a in row if abs(a.s0 - s_p) >= a.L / 2 + 3.0]
        ped = Actor(610, "human", "crossing_ped", s_p, speed=[(0, 0.0)],
                    lateral=[(0, -2.9), (t_go, -2.9), (t_col, -0.3), (t_col + 6.0, -0.3 + 6.0 * vp)])
        return row + [ped]
    return _alert_spec(v, _CURVE_PARKED_CURV, t_col, actors, night)


ALERT_SCENARIOS.update({
    "bend_stopped_13": sc_bend_stopped_13,
    "bend_stopped_clear_13": sc_bend_stopped_clear_13,
    "bend_exit_stopped_13": sc_bend_exit_stopped_13,
    "right_bend_stopped_13": sc_right_bend_stopped_13,
    "half_in_lane_13": sc_half_in_lane_13,
    "half_in_lane_straight_13": sc_half_in_lane_straight_13,
    "ped_between_parked_13": sc_ped_between_parked_13,
})
TRUE_BEND_SCENARIOS = ("bend_stopped_13", "bend_stopped_clear_13", "bend_exit_stopped_13", "right_bend_stopped_13",
                       "half_in_lane_13", "half_in_lane_straight_13", "ped_between_parked_13")


# ---- lane SPREAD: a pedestrian at a parked row (the ego never reacts; collision_t as above) --------------------------
_CHILD = (0.35, 0.45, 1.15)
_VAN = (6.0, 2.1, 2.6)


def _ped_row(v, curv, s_ped, lat0, v_ped, k, seed, night, clear_m=3.0, vans=False, dims=None, steps=True, t_after=4.0):
    """A parked row on the right (2.6-3.2 m) from arc 60 to 330 with a pedestrian in a gap of it at arc s_ped +- 3 m,
    standing at lateral lat0 (m left of the lane's centre: negative). steps: it walks out at v_ped so that it is at
    lateral -0.3 m (inside the strip the car sweeps) exactly when the car's front reaches its arc (collision_t), and
    on to the left after; not steps: it stands there throughout (role `kerb_ped`, no collision; the run ends t_after
    seconds after the car's front has passed it). clear_m: row cars whose footprint comes within this of the
    pedestrian's arc are removed. vans: a van (6.0 x 2.1 x 2.6 m, lateral -3.0) stands on either side of the gap,
    0.9 m of arc from the pedestrian's: what stands behind their road-side faces is hidden from the car."""
    rng = random.Random(seed * 101 + k)
    s_p = s_ped + rng.uniform(-3.0, 3.0)
    t_at = _t_front_at(s_p, v)
    t_go = t_at - (abs(lat0) - 0.3) / v_ped

    def actors(w):
        row = _parked_row(rng, 100, 60.0, 330.0, -1, lat=(2.6, 3.2), p_gap=0.1)
        gap = (0.9 + _VAN[0]) if vans else 0.0
        row = [a for a in row if abs(a.s0 - s_p) >= a.L / 2 + max(clear_m, gap + (0.8 if vans else 0.0))]
        if vans:
            row += [Actor(190 + i, "truck", "parked", s_p + sg * (0.9 + _VAN[0] / 2), lateral=[(0, -3.0)],
                          yaw_rel=rng.gauss(0.0, 0.02), dims=_VAN) for i, sg in enumerate((-1, 1))]
        if steps:
            ped = Actor(610, "human", "crossing_ped", s_p, speed=[(0, 0.0)], dims=dims,
                        lateral=[(0, lat0), (t_go, lat0), (t_at, -0.3), (t_at + 6.0, -0.3 + 6.0 * v_ped)])
        else:
            ped = Actor(610, "human", "kerb_ped", s_p, speed=[(0, 0.0)], lateral=[(0, lat0)], dims=dims)
        return row + [ped]
    if steps:
        return _alert_spec(v, curv, t_at, actors, night)
    return dict(T=t_at + t_after, speed=[(0, v)], curv=curv, actors=actors, lead_range_m=70.0 if night else 100.0)


def sc_ped_early_13(seed, night):
    """A straight road, ego 13 m/s, never reacting; parked row on the right with a WIDE gap (row cars within 9 m of
    arc removed) ~135 m ahead; a pedestrian stands in it at the lane's edge (lateral -2.4 m), in view from far off,
    and steps out at 1.4 m/s 1.5 s before the car's front arrives (collision_t, ~10 s)."""
    return _ped_row(13.0, [(0, 0.0)], 135.0, -2.4, 1.4, 51, seed, night, clear_m=9.0)


def sc_ped_hidden_13(seed, night):
    """The `curve_parked` road (LEFT curve R 110 m from arc 80), ego 13 m/s, never reacting; in the parked row on the
    outside two VANS stand 1.8 m apart at arc ~135; a pedestrian stands between them at lateral -3.6 m, behind their
    road-side faces (-1.95 m), and walks out at 1.4 m/s from 2.36 s before the car's front arrives: it passes the
    vans' faces, into view, about 1.2 s before (collision_t, ~10 s)."""
    return _ped_row(13.0, _CURVE_PARKED_CURV, 135.0, -3.6, 1.4, 52, seed, night, vans=True)


def sc_child_between_parked_13(seed, night):
    """As ped_between_parked_13 (left curve, a gap in the parked row at arc ~135) with a CHILD (0.35 x 0.45 x 1.15 m)
    standing in the gap at lateral -2.9 m, which runs out at 2.2 m/s 1.18 s before the car's front arrives."""
    return _ped_row(13.0, _CURVE_PARKED_CURV, 135.0, -2.9, 2.2, 53, seed, night, dims=_CHILD)


def sc_ped_kerb_stands_13(seed, night):
    """The false-warning control of ped_between_parked_13: the same road, row and gap, the pedestrian standing in
    the gap at lateral -2.9 m and NOT stepping out; the car passes it (no collision)."""
    return _ped_row(13.0, _CURVE_PARKED_CURV, 135.0, -2.9, 1.4, 47, seed, night, steps=False)


def sc_ped_kerb_stands_early_13(seed, night):
    """The false-warning control of ped_early_13: the straight road and the wide gap, the pedestrian standing at the
    lane's edge (lateral -2.4 m) and NOT stepping out."""
    return _ped_row(13.0, [(0, 0.0)], 135.0, -2.4, 1.4, 51, seed, night, clear_m=9.0, steps=False)


ALERT_SCENARIOS.update({
    "ped_early_13": sc_ped_early_13,
    "ped_hidden_13": sc_ped_hidden_13,
    "child_between_parked_13": sc_child_between_parked_13,
    "ped_kerb_stands_13": sc_ped_kerb_stands_13,
    "ped_kerb_stands_early_13": sc_ped_kerb_stands_early_13,
})
PED_SCENARIOS = ("ped_early_13", "ped_hidden_13", "child_between_parked_13")
PED_CONTROL_SCENARIOS = ("ped_kerb_stands_13", "ped_kerb_stands_early_13")
