"""Simulated sensors of the stack's own inputs: each `generate(world)` yields (arrival time, message) with the
message's `ts_mono_ns` as the real producer would stamp it. Noise, bias, scale, latency, drop-outs and faults
are parameters, so a test states the truth it expects the integrator to recover."""
import math
import random

import numpy as np

from .world import CAM_TO_AXLE, G, NS, geo

X_IDXS = [192.0 * (i / 32.0) ** 2 for i in range(33)]


def ns(t):
    return int(round(t * NS))


class _GM:
    """First-order Gauss-Markov noise sampled at irregular times."""

    def __init__(self, rng, sigma, tau):
        self.rng, self.sigma, self.tau = rng, sigma, tau
        self.x, self.t = rng.gauss(0.0, sigma), None

    def at(self, t):
        if self.t is not None:
            rho = math.exp(-abs(t - self.t) / self.tau)
            self.x = rho * self.x + math.sqrt(max(1.0 - rho * rho, 0.0)) * self.rng.gauss(0.0, self.sigma)
        self.t = t
        return self.x


class _GM2:
    """A slowly varying error that is also smooth from one sample to the next: a first-order Gauss-Markov process
    (sigma, tau) seen through a low-pass of `smooth` s, rescaled to sigma. (The reference car's receiver: 7-10 m
    beside the road for 5-20 s at a time, while its steps differ from the odometer's by about 1 m; a plain
    Gauss-Markov process of 10 m over 15 s steps by 3.6 m a second.)"""

    def __init__(self, rng, sigma, tau, smooth):
        self.gm = _GM(rng, sigma, tau)
        self.smooth, self.k = smooth, math.sqrt((tau + smooth) / tau)
        self.y, self.t = self.gm.x, None

    def at(self, t):
        x = self.gm.at(t)
        if self.t is not None:
            self.y += (1.0 - math.exp(-abs(t - self.t) / self.smooth)) * (x - self.y)
        self.t = t
        return self.k * self.y


class VehicleSim:
    """The feeder's motion as mapd relays it (`ego`), 10 Hz. Faults: `silences` [(t0, t1)] with stale first
    samples on resume; `speed_fault` (t0, t1, factor): the speed signal and the wheels read factor x true.

    Ego-motion hygiene (docs/EGO_MOTION.md; each off at its default, where the messages are what they were):
    `speed_floor` m/s: below it the speed signal and the wheels read zero and the feed says standstill, while the
    car still rolls and turns (the reference car: 0.21); `gyro_raw`: the gyro as read (its bias and noise at
    rest, its turn under the floor), not the zero an older relay sent at standstill; `gyro_lsb` rad/s: its
    quantum (the reference car: 0.0044); `gyro_lag` s: the gyro's value is this old at the message's stamp;
    `stamp_lag` s: the whole message's content is this old at its stamp (a bus stamped on arrival);
    `accel_sigma_rest`: the accelerometers' noise while the car stands (None: as while it moves)."""

    def __init__(self, seed=11, hz=10.0, gyro_bias=0.0, gyro_scale=0.0, accel_bias=0.0, accel_lat_bias=0.0,
                 speed_sigma=0.015, gyro_sigma=0.003, accel_sigma=0.2, silences=(), stale_n=3, speed_fault=None,
                 latency=0.004, wheel_scale=0.98, track=1.48, off=(), speed_floor=0.0, gyro_raw=False, gyro_lsb=0.0,
                 gyro_lag=0.0, stamp_lag=0.0, accel_sigma_rest=None):
        self.__dict__.update(locals())

    def generate(self, w):
        rng = random.Random(self.seed)
        t = w.t0 + 0.013
        seq = 0
        held = None
        stale = 0
        was_silent = False
        while t < w.t0 + w.T:
            rel = t - w.t0
            silent = any(a <= rel < b for a, b in self.silences) or any(a <= rel < b for a, b in self.off)
            tr = w.truth_at(t - self.stamp_lag) if self.stamp_lag else w.truth_at(t)
            vg = tr["v"]
            v = (1.0 + w.speed_scale) * vg
            if self.speed_fault and self.speed_fault[0] <= rel < self.speed_fault[1]:
                v *= self.speed_fault[2]
            rest = vg == 0.0
            still = rest or v < self.speed_floor       # the signals read zero: what the feed calls standstill
            vm = 0.0 if still else max(0.0, v + rng.gauss(0.0, self.speed_sigma))
            wz = tr["w"]
            half = 0.5 * wz * self.track
            ws = [0.0] * 4 if still else [round(max(0.0, self.wheel_scale * (vm + sgn * half) + rng.gauss(0, 0.01)), 3)
                                          for sgn in (-1, 1, -1, 1)]
            if still and not self.gyro_raw:
                gy = 0.0
            else:
                wg = w.truth_at(t - self.stamp_lag - self.gyro_lag)["w"] if self.gyro_lag else wz
                gy = (1.0 + self.gyro_scale) * wg + self.gyro_bias + rng.gauss(0, self.gyro_sigma)
                if self.gyro_lsb:
                    gy = self.gyro_lsb * round(gy / self.gyro_lsb)
            ka = 1.0 if not rest or self.accel_sigma_rest is None else self.accel_sigma_rest / self.accel_sigma
            msg = {"type": "ego", "seq": seq, "ts_mono_ns": ns(t), "api": 1, "speed_mps": round(vm, 3), "gear": "D",
                   "reverse": False, "standstill": still, "wheel_speeds_mps": ws,
                   "yaw_rate_rps": round(gy, 5),
                   "yaw_source": "yaw_rate", "turn_signal": None, "source": "vehicle", "tag": "sim-can",
                   "accel_long_mps2": round(tr["a"] + G * math.sin(tr["th"]) + self.accel_bias + ka * rng.gauss(0, self.accel_sigma), 3),
                   "accel_lat_mps2": round(vg * wz + self.accel_lat_bias + ka * rng.gauss(0, 0.3), 3)}
            if not silent:
                if was_silent and held is not None:
                    stale = self.stale_n
                if stale > 0 and held is not None:           # the feed resumes with what it held before the silence
                    stale -= 1
                    msg = dict(held, seq=seq, ts_mono_ns=ns(t))
                else:
                    held = msg
                yield t + self.latency, msg
                seq += 1
            was_silent = silent
            t += 1.0 / self.hz + rng.uniform(-0.004, 0.004)


# The road model's lead where the network is not sure of it (`VisionSim(lead_blend=True | {...})`; docs/DESIGN.md
# section 6a: the standstills of the recorded drives, 22 November - 1 December 2026). Its probability is held high
# or low for a part of a second at a time, and the distance it reports is not its hypothesis' but that mixed with
# what it says when there is no lead: x = p d + (1 - p) D0, the stated sigma likewise. A lead that stands 10 m ahead
# then reads 9 to 27 m within a second with nothing moving.
LEAD_BLEND = dict(
    far_m=(22.0, 44.0),          # D0: one value per ride from this range
    far_std_m=8.5,               # the stated sigma with no lead
    sure=(0.93, 0.99), unsure=(0.42, 0.9),     # the probability while it is sure / while it is not, per frame
    sure_s=(0.2, 6.0), unsure_s=(0.3, 6.0),    # how long each lasts
    p_white=0.05,                # the frame-to-frame part of the probability while unsure (the rest drifts)
    t0=0.0,                      # no blend before this time of the run (s): the lead is acquired as usual
)


class LeadBlend:
    """The chain of `LEAD_BLEND` over the frames of one run (its own random stream: the run without it is unchanged)."""

    def __init__(self, seed, opts=None):
        self.c = dict(LEAD_BLEND, **(opts if isinstance(opts, dict) else {}))
        self.r = random.Random(seed * 7919 + 5)
        self.d0 = self.r.uniform(*self.c["far_m"])
        self.sure, self.until, self.p, self.first = True, None, None, None

    def apply(self, lead, t):
        c, r = self.c, self.r
        if self.first is None:
            self.first = t
        if t - self.first < c["t0"] or lead["prob"] < 0.5:
            return lead
        if self.until is None or t >= self.until:
            self.sure = not self.sure if self.until is not None else True
            self.until = t + r.uniform(*(c["sure_s"] if self.sure else c["unsure_s"]))
            self.p = r.uniform(*(c["sure"] if self.sure else c["unsure"]))
        lo, hi = c["sure"] if self.sure else c["unsure"]
        if not self.sure:                                  # it wanders inside the episode
            self.p = min(hi, max(lo, self.p + r.gauss(0.0, 0.08)))
        p = min(0.995, max(0.31, self.p + (0.0 if self.sure else r.gauss(0.0, c["p_white"]))))
        x, sx = lead["x"][0], lead["x_std"][0]
        return dict(lead, prob=round(p, 3), x=[round(p * x + (1.0 - p) * self.d0, 3)] + list(lead["x"][1:]),
                    x_std=[round(p * sx + (1.0 - p) * c["far_std_m"], 3)] + list(lead["x_std"][1:]))


class VisionSim:
    """The road model (`road`): pose of the 200 ms image pair, the lead hypothesis, the plan. Faults:
    `knock` (t0, t1, speed factor): the incident (speed collapses, stated std explodes, a fake near lead);
    `off` [(t0, t1)]: no frames."""

    def __init__(self, seed=21, hz=13.0, latency=0.10, pair_lag=0.125, speed_scale=0.0, gm_sigma=0.25, gm_tau=3.0,
                 white=(0.12, 0.018), yaw_sigma=0.006, yaw_gain=1.0, mount_yaw=0.0, mount_pitch=0.0, range_scale=1.0,
                 knock=None, off=(), lead_prob=0.93, flicker=0.04, road_model="vision", leads=True, lever=CAM_TO_AXLE,
                 lead_blend=None):
        self.__dict__.update(locals())

    def generate(self, w):
        rng = random.Random(self.seed)
        gm = _GM(rng, self.gm_sigma, self.gm_tau)
        t = w.t0 + 0.05
        seq = 0
        low = 0
        blend = LeadBlend(self.seed, self.lead_blend) if self.lead_blend else None
        while t < w.t0 + w.T:
            rel = t - w.t0
            if any(a <= rel < b for a, b in self.off):
                t += 1.0 / self.hz
                continue
            tp = w.truth_at(t - self.pair_lag)
            v = (1.0 + w.speed_scale) * tp["v"]
            sig = self.white[0] + self.white[1] * v
            knocked = self.knock is not None and self.knock[0] <= rel < self.knock[1]
            still = tp["v"] == 0.0
            vx = (1.0 + self.speed_scale) * v + (0.0 if still else gm.at(t) * (0.4 + 0.06 * v) / self.gm_sigma * self.gm_sigma + rng.gauss(0, sig))
            vx_std = 0.05 if still else 0.25 + 0.03 * v
            # the whole pose shares the model's monocular scale: its direction (vy / vx, vz / vx) is the mount
            k = 1.0 + self.speed_scale
            vy = k * (v * self.mount_yaw - tp["w"] * self.lever) + rng.gauss(0, 0.02 + 0.004 * v)
            vz = -k * v * self.mount_pitch + rng.gauss(0, 0.02 + 0.004 * v)
            st = getattr(w, "world_opts", {}).get("pitch_step")     # the mount moves: (s into the run, degrees down)
            if st and rel >= st[0]:
                vz -= k * v * math.radians(st[1])
            if knocked:
                vx = self.knock[2] * v + rng.gauss(0, 0.5 + 0.2 * v)
                vx_std = 2.0 + 0.5 * v
            yaw = -(self.yaw_gain * tp["w"]) + rng.gauss(0, self.yaw_sigma)
            msg = {"type": "road", "seq": seq, "ts_mono_ns": ns(t), "ts_real_ns": ns(t) + 1_700_000_000 * NS,
                   "road_model": self.road_model, "v_ego": round(vx, 4), "valid": True, "pair_dt_ms": 200.0,
                   "pose": {"vx": round(vx, 4), "vy": round(vy, 4), "vz": round(vz, 4), "yaw_rate": round(yaw, 5),
                            "vx_std": round(vx_std, 3), "vy_std": 0.03, "vz_std": 0.03, "yaw_rate_std": 0.004}}
            # the plan: the road ahead over the next seconds, in the device frame (y right)
            reach = max(8.0, min(150.0, 6.0 * max(v, 1.0)))
            xs = [x for x in X_IDXS if x <= reach]
            msg["plan"] = {"x": [round(x, 2) for x in xs], "y": [round(-y, 3) for y in w.path_ahead(t, xs)]}
            if self.leads:
                ld = w.lead_at(t)
                p = self.lead_prob
                if low > 0:
                    low -= 1
                    p = rng.uniform(0.12, 0.28)
                elif rng.random() < self.flicker:
                    low = rng.randint(1, 4)
                lead = {"prob": 0.01, "x": [80.0], "y": [0.0], "v": [0.0], "a": [0.0], "x_std": [8.0], "y_std": [1.0],
                        "v_std": [3.0], "a_std": [1.0]}
                if ld is not None and ld["x"] < 120.0:
                    d = ld["x"] * self.range_scale
                    x = d * (1.0 + rng.gauss(0, 0.012)) + rng.gauss(0, 0.1)
                    vl = vx + (ld["vx"] - tp["v"]) * (1.0 + w.speed_scale) + rng.gauss(0, 0.15 + 0.004 * d)
                    lead = {"prob": round(p if ld["x"] < 90 else 0.4 * p, 3), "x": [round(x, 2)], "y": [round(-ld["y"] + rng.gauss(0, 0.15), 2)],
                            "v": [round(vl, 3)], "a": [0.0], "x_std": [round(0.5 + 0.06 * d, 2)], "y_std": [0.3],
                            "v_std": [round(0.3 + 0.01 * d, 2)], "a_std": [1.0]}
                if ld is not None and ld.get("real") is not None:
                    # the lead with the error structure measured on recorded drives (the world's `lead_real`): its
                    # speed is the model's own of this pair plus the range's rate as the network has it
                    q = ld["real"]
                    lead = {"prob": q["prob"], "x": [round(q["x"], 3)], "y": [round(-q["y"], 3)], "v": [round(vx + q["v_rel"], 3)],
                            "a": [0.0], "x_std": [round(q["x_std"], 3)], "y_std": [round(q["y_std"], 3)],
                            "v_std": [round(q["v_std"], 3)], "a_std": [1.0]}
                if knocked:                                    # the incident's fake lead a few metres ahead
                    lead = {"prob": 0.8, "x": [round(5.5 + rng.gauss(0, 0.8), 2)], "y": [0.0], "v": [round(vx, 2)], "a": [0.0],
                            "x_std": [1.0], "y_std": [0.3], "v_std": [0.5], "a_std": [1.0]}
                if self.lead_blend:
                    lead = blend.apply(lead, t)
                msg["leads"] = [lead]
            yield t + self.latency + rng.uniform(0.0, 0.03), msg
            seq += 1
            t += 1.0 / self.hz + rng.uniform(-0.006, 0.02)


class GnssSim:
    """A receiver like the reference car's head unit: one fix a second, stamped when it arrives, describing
    where the car was `lag` s earlier; correlated position noise; a claimed hacc that is too small; a speed
    field that is slower still. `outage` [(t0, t1)]; `jump` (t0, t1, east m, north m): a multipath excursion.

    Few satellites (lane L47; each effect off at its default, all seeded): `gap_p` per fix the chance that
    `gap_s` (min, max) seconds without fixes begin; `jump_p` per fix the chance of a multipath excursion of
    `jump_m` (min, max) metres for `jump_s` (min, max) seconds; `repeat_p` per fix the chance that the next
    `repeat_n` (min, max) fixes repeat the position; `smooth_s`: the receiver reports a smoothed track (its
    position follows the true one with this time constant: it trails the car by speed x smooth_s, crawls
    while the car accelerates and keeps moving after the car has stopped); `sats` is what it reports;
    `noise_smooth_s`: the slowly varying error is smooth from fix to fix (low-passed over this long)."""

    def __init__(self, seed=31, hz=1.0, lag=2.0, sigma_gm=2.0, tau_gm=20.0, sigma_white=1.0, hacc=3.0, speed_lag=5.0,
                 speed_gain=0.9, outage=(), jump=None, alt_sigma=4.0, gap_p=0.0, gap_s=(4.0, 8.0), jump_p=0.0,
                 jump_m=(20.0, 40.0), jump_s=(5.0, 20.0), repeat_p=0.0, repeat_n=(2, 5), smooth_s=0.0, sats=7, noise_smooth_s=0.0):
        self.__dict__.update(locals())

    def generate(self, w):
        rng = random.Random(self.seed)
        if self.noise_smooth_s:                            # (the slowly varying error without the jitter of a plain GM)
            ge, gn = (_GM2(rng, self.sigma_gm, self.tau_gm, self.noise_smooth_s) for _ in range(2))
        else:
            ge, gn = _GM(rng, self.sigma_gm, self.tau_gm), _GM(rng, self.sigma_gm, self.tau_gm)
        # the world has no past before its start: the first fix is the first one that describes a time inside it
        t = w.t0 + 0.4 + math.ceil(max(self.lag, self.speed_lag))
        poor = random.Random(self.seed + 7)                # (its own stream: the effects do not move the noise)
        gap_until = jump_until = -1.0
        jmp, trk, held, rep_left = (0.0, 0.0), None, None, 0
        while t < w.t0 + w.T:
            rel = t - w.t0
            if self.gap_p and rel >= gap_until and poor.random() < self.gap_p:
                gap_until = rel + poor.uniform(*self.gap_s)
            if not any(a <= rel < b for a, b in self.outage) and rel >= gap_until:
                tr = w.truth_at(t - self.lag)
                # the antenna sits about over the rear axle: the estimator's position reference
                e = tr["pe"] + ge.at(t) + rng.gauss(0, self.sigma_white)
                n = tr["pn"] + gn.at(t) + rng.gauss(0, self.sigma_white)
                if self.smooth_s:
                    if trk is None or t - trk[0] > 30.0:
                        trk = [t, e, n]
                    else:
                        k_ = 1.0 - math.exp(-max(t - trk[0], 0.0) / self.smooth_s)
                        trk = [t, trk[1] + k_ * (e - trk[1]), trk[2] + k_ * (n - trk[2])]
                    e, n = trk[1], trk[2]
                if self.jump_p and rel >= jump_until and poor.random() < self.jump_p:
                    ang, mag = poor.uniform(0.0, 2.0 * math.pi), poor.uniform(*self.jump_m)
                    jmp, jump_until = (mag * math.cos(ang), mag * math.sin(ang)), rel + poor.uniform(*self.jump_s)
                if rel < jump_until:
                    e, n = e + jmp[0], n + jmp[1]
                if rep_left > 0 and held is not None:
                    rep_left -= 1
                    e, n = held
                elif self.repeat_p and poor.random() < self.repeat_p:
                    rep_left = poor.randint(*self.repeat_n)
                held = (e, n)
                if self.jump and self.jump[0] <= rel < self.jump[1]:
                    e, n = e + self.jump[2], n + self.jump[3]
                if tr["v"] == 0.0:                         # a standing receiver repeats itself
                    e, n = round(e), round(n)
                lat, lon = geo(e, n)
                ts_ = w.truth_at(t - self.speed_lag)
                yield t + 0.02, {"type": "gnss", "fix": "3d", "lat": round(lat, 7), "lon": round(lon, 7), "hacc_m": self.hacc,
                                 "speed_mps": round(self.speed_gain * ts_["v"] + abs(rng.gauss(0, 0.3)), 3),
                                 "course_deg": round((90.0 - math.degrees(ts_["psi"]) + rng.gauss(0, 3.0)) % 360.0, 2),
                                 "alt_m": round(tr["z"] + rng.gauss(0, self.alt_sigma), 1), "sats": self.sats,
                                 "ts_mono_ns": ns(t), "source": "sim"}
            t += 1.0 / self.hz + rng.uniform(-0.01, 0.01)


class MapSim:
    """mapd's `map` message as far as the integrator reads it: the matched road's nearest point and bearing.
    The road's centre line lies `centre_offset` m left of the ego's lane centre. `wrong` [(t0, t1, offset m)]:
    the matcher sits on a parallel road."""

    def __init__(self, seed=41, hz=2.0, centre_offset=1.75, confidence=0.8, wrong=(), latency=0.05):
        self.__dict__.update(locals())

    def generate(self, w):
        t = w.t0 + 0.3
        seq = 0
        while t < w.t0 + w.T:
            rel = t - w.t0
            tr = w.truth_at(t)
            off = self.centre_offset
            for a, b, o in self.wrong:
                if a <= rel < b:
                    off = o
            x, y, hd = w._road_xy(tr["s"], off)
            lat, lon = geo(x, y)
            yield t + self.latency, {"type": "map", "seq": seq, "ts_mono_ns": ns(t), "state": "good",
                                     "match": {"matched": True, "confidence": self.confidence, "ambiguous": False,
                                               "lat": round(lat, 7), "lon": round(lon, 7),
                                               "bearing_deg": round((90.0 - math.degrees(hd)) % 360.0, 2)}}
            seq += 1
            t += 1.0 / self.hz


def default_sensors(**kw):
    """The reference car's sensor set (no radar): vehicle, road model, receiver, map."""
    return [VehicleSim(**kw.get("vehicle", {})), VisionSim(**kw.get("vision", {})), GnssSim(**kw.get("gnss", {})),
            MapSim(**kw.get("map", {}))]
