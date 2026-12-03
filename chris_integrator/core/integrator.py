"""The integrator: source registry, ego estimator, monitors and fault isolation, object layer, outputs
(docs/DESIGN.md). No I/O and no wall clock: times come from the messages (`ts_mono_ns`)."""
import bisect
import collections
import math

import numpy as np

from . import ego as E
from ..native import core as _C
from .ekf import Filter, Row, wrap_pi
from .fdi import Diagnostics
from .monitors import NisMonitor, Pair, SelfCheck, Series
from . import output                       # (imported here once, not per ego state: it imports nothing of this module)
from .registry import NS, Ctx, Meas, lin

API = 3

DEFAULT_CFG = dict(
    horizon_s=10.0,              # measurements are kept (and may still be inserted) this long
    gate_chi2=23.9,              # hard gate of robust rows (chi-square 1 dof), while an exact source anchors them
    process={},                  # overrides of ego.DEFAULT_PROCESS
    fresh_s=0.3,                 # a quantity with a measurement this near the requested time is `fused`
    max_coast_s=1.0,             # ... further than this it is unknown
    epoch_back_s=2.0,            # a source's clock going back by more than this starts a new epoch
    camera_silent_s=0.3,         # without road frames for this long the state is also published on vehicle samples
    tables_hz=5.0,               # `ego_state`'s tables (calibration, sources, checks, diagnostics) are rebuilt this
                                 # often, and at once when anything about a fault changes
    position_fresh_s=1.6,        # position `fused` while the newest absolute fix arrived at most this long ago (one fix a
                                 # second may miss one beat), else `coast` (dead reckoning)
    position_max_hacc_m=75.0,    # dead reckoning beyond this is unknown
    anchor_min_speed=3.0,        # a course initialises the heading only above this speed
    anchor_chord_m=15.0,         # without a course: two fixes this far apart do
    epoch_pos_sigma_m=10.0, epoch_heading_sigma=0.3,
    pair=dict(                   # pair monitors (defaults; per quantity below)
        mode="share", lag_s=0.0, max_gap_s=0.5, pending_s=1.0, max_step_s=0.25,
        z_bad=4.0, fire_window_s=5.0, min_n=15, fire_share=0.5, suspect_share=0.35,
        recover_window_s=10.0, recover_min_n=30, recover_share=0.25),
    pair_quantity=dict(
        # `fault`: True = a disagreement is isolated by vote, else by rank; "vote" = by vote only (else `suspect`)
        # The CUSUM limits were first set on the simulator, where they catch a 10 % scale error and a gyro bias of
        # 0.02 rad/s. On the reference car's two healthy drives those limits raised alarms (the camera's speed
        # carries a slow bias of up to 0.9 m/s, the three yaw sensors differ by 5-9 % in scale and more in
        # transients): the limits below are the ones that are quiet on those drives. They are tuned to that
        # thin data; what they cost in sensitivity is in the fault table.
        speed=dict(min_evidence=3.0, fault=True, cusum_k=1.5, cusum_h=25.0, abs_delta=1.2, min_delta=0.10),
        yaw_rate=dict(min_evidence=0.05, fault="vote", cusum_k=1.0, cusum_h=20.0, abs_delta=0.015, min_delta=0.30),
    ),
    witness=dict(                # sources with poor timing: ratio of medians over a long window
        mode="ratio", lag_s=3.0, max_gap_s=0.5, pending_s=1.0, max_step_s=3.0, z_bad=4.0,
        fire_window_s=30.0, min_n=10, ratio_lo=0.6, ratio_hi=1.6, min_evidence=3.0,
        recover_window_s=30.0, recover_min_n=10, recover_share=1.0, fire_share=1.0, suspect_share=1.0, fault=False),
    self_check=dict(fire_window_s=5.0, min_n=15, fire_ratio=4.0, recover_window_s=10.0, recover_min_n=30,
                    recover_ratio=3.0, max_step_s=0.25),
    nis=dict(window_s=8.0, max_n=80, min_n=8, fire=6.0, recover=3.0),
    # row classes that are set aside while their innovations are far beyond the stated uncertainty (their rows
    # are still evaluated, so the class comes back by itself): the classes with no raw partner to be judged by
    quarantine=("pos", "heading", "alt", "map_cross", "map_heading", "mount_yaw"),
    reanchor_s=8.0,              # absolute positions set aside this long = the position is lost: anchor again
    reanchor_widen=False,        # believe the receiver at its widest for a while after such a re-anchoring (L41; see _reanchor)
    reanchor="soft",             # "soft": the position stays published with its uncertainty opened wide, and the next
                                 # fixes pull it in; "hard": it is unknown until the next usable fix (before L43: on the
                                 # reference car's healthy drives that happened 9 and 4 times, and a position lost just
                                 # before parking stayed unknown for as long as the car stood)
    reanchor_sigma_m=40.0, reanchor_heading_sigma=0.35,
    gap_s=1.5,                   # L47: without any measurement of speed and yaw rate for longer than this, the heading
                                 # is not known afterwards (a car turns 30-50 degrees in that time): position and
                                 # heading are placed anew, and no position or heading row is used in between
    heading_lost_rad=0.7,        # L47: a heading less certain than this (40 degrees, 1 sigma) after a gap of all motion
                                 # input is not a heading: position and heading are placed on the next usable fix
                                 # (as after a loss), instead of being pulled in by fixes through a linearisation
                                 # that does not hold for an error of that size
    settle_s=0.0,                # a relative position reference (the map's geometry) is not used this long after an anchoring ...
    settle_fixes=0,              # ... nor before this many absolute fixes have been fused since, nor while they are set aside
    vote_wait_s=25.0,            # a disagreement of two sources waits this long at most for a third source's evidence
    vote_settle_s=1.0, vote_fresh_n=2,     # ... which must be this many samples valid this long after the disagreement began
    gnss_delay={},               # {receiver tag: [delay_s, sigma_s]}: the delay prior of receivers that name themselves
    gnss_absolute=False,         # may the receiver's positions teach the speed scale and the yaw scales
                                 # (a good receiver: yes; one that scatters 10-15 m with a claimed 3 m: no)
    fdi={},                      # overrides of fdi.DEFAULT_CFG (signal, timing and trend detectors)
    detectors={},                # overrides of DETECTORS: {detector: "gate" | "report"}
    cusum_expire_s=30.0,         # a verdict held by a CUSUM alone lapses after this long without a sample
    objects={},                  # overrides of objects.DEFAULT_CFG
    lead={},                     # the camera-lead source's constants (sources/camera_lead.py) and the lead message's
    sources=None,                # extra sources of this car: [{"kind": "radar", "id": ..., "mount": {...}}, ...]
    ego_motion=dict(             # ego-motion hygiene (docs/EGO_MOTION.md)
        # The bus says "standstill" when its speed and every wheel read zero. They read zero below a floor (the
        # reference car: 0.21 m/s), while the car still rolls and turns: on its two drives with the gyro as read,
        # the gyro showed up to 0.136 rad/s under that flag, and the exact standstill rows taught that turn to
        # the gyro's bias (up to 0.008 rad/s wrong on arriving at a real standstill, stated +- 0.0003).
        stand_confirm=True,      # the exact standstill rows (and with them what a standstill teaches the biases) only
                                 # once the inertial sensors' quiet or the camera confirm the bus's flag
        stand_dwell_s=0.5,       # ... and the flag has held this long
        stand_alone_dwell_s=2.0,     # ... this long where no witness speaks either way
        stand_window_s=1.0,      # the inertial witness: the spans of gyro and accelerometers over this long
        stand_gyro_span=0.0095,  # rad/s: a gyro at rest stays within this (the reference car's steps are 0.0022)
        stand_gyro_max=0.03,     # rad/s: no gyro bias is larger; a mean beyond it is a turn
        stand_mean_tol=0.006,    # rad/s: the gyro's mean at rest lies this near its estimated bias (or within 3 sigma of it);
                                 # further off is a steady slow turn or a changed bias: the camera decides, or ...
        stand_offset_dwell_s=10.0,   # ... this long a quiet (nobody turns that steadily for that long)
        stand_step_tol=0.006,    # rad/s: at a confirmed standstill a gyro mean this far from the bias state (and 4 sigma)
                                 # is a bias that has changed: the state's uncertainty is opened to the difference
        stand_accel_span=0.25,   # m/s2: accelerometers at rest (reference car: steps of 0.04-0.10 at rest, 0.2-0.5 moving)
        stand_move_k=3.0,        # the gyro's span beyond this many quiet spans speaks against
        stand_camera_speed=0.15, stand_camera_yaw=0.005,           # the camera for: medians of |vx|, |yaw rate| under these
        stand_camera_move_speed=0.6, stand_camera_move_yaw=0.02,   # the camera against: its yaw rate over this (its speed
                                 # never: at night it reports speeds of a standing car)
        stand_camera_fresh_s=0.6,
        stand_gap_s=1.0,         # a silence of the bus this long ends a standstill's count
        stand_floor_sigma=0.12,  # m/s: the speed while the flag is claimed only (zero to the sensor's floor, 0.21 / sqrt 3)
        gyro_bias_psd=None,      # (rad/s)^2 / s: the gyro bias's random walk; None: the vehicle source's own (1e-9)
        gyro_bias_wheels=True,   # may the rear wheels' yaw rate correct the gyro's bias (False: a consider state of those rows)
        # Time offsets. The filter's time axis is the bus speed's stamps; the camera's and the receiver's delays
        # against it are filter states (vision.tau, gnss.tau). What is configured or estimated here:
        time_offsets={},         # configured, s: how late a source's stamps are, {"vehicle": every row of the bus,
                                 # "vehicle.yaw": the gyro beyond that, "wheels.yaw": the rear wheels' yaw rate beyond that,
                                 # "vision.yaw": the camera's yaw rate (None / absent: the camera's delay state)}
        offsets_estimate=True,   # the slow estimators of the sources' declared offsets (native Lag) run and are published
        offsets_apply=False,     # ... and their rows are inserted at what they say (within bounds; the configured value
                                 # while they have nothing to say)
        gyro_to_camera=False,    # with offsets_apply: the gyro's rows go onto the camera's clock (the image pair's lag less
                                 # the camera yaw rate's lag behind the gyro) instead of the camera's yaw rows onto the gyro's
        offset_sigma_s=0.05,     # prior sigma of an offset about its configured value
        offset_half_life_s=300.0,    # the rows' information halves over this much excitation
        offset_span_s=0.25,      # the reference's rate: the slope of its samples within +- this of the row
        offset_clear=3.0,        # a row counts where that rate stands this many sigma clear of its own noise
        offset_huber=2.5, offset_corr=4.0,     # robust weight (sigma); rows are correlated in time: variance x this
    ),
)

# Every detector that can set a source (or one quantity of it, or a row class) aside has a mode:
#   "gate"    its verdict takes effect: the source's rows leave the estimate, and what depends on that source
#             (a camera's lead, a speed with no other source) is published as unknown
#   "report"  it runs and publishes its verdict with the evidence (`ego_state.diagnostics`, kind "reported"; the
#             source's health entry lists it under `reported`), and nothing is set aside
# The defaults follow one rule (docs/FAULTS.md, "Which detectors gate"): a detector gates by default only if it
# was quiet, with a stated margin, on the reference car's healthy drives. The others are in `report` until more
# healthy driving, or a better sensor, says otherwise; a car whose sensors support it switches them in
# `integrator.json` ({"detectors": {"speed.track": "gate"}}).
DETECTORS = {
    "self_check": "gate",        # a source's stated uncertainty far above its characterised one
    "signal.invalid": "gate",    # a value that is not a number
    "signal.stuck": "report",    # a value frozen while it should vary (a constant true value looks the same: a simulated
                                 # drive at constant speed, a cruise at one quantisation step; the pair tests decide)
    "signal.noise": "gate",      # noise 25 x the characterised level
    "speed.share": "gate",       # two speed sources: half of 5 s of samples beyond 4 sigma
    "yaw_rate.share": "gate",    # ... two yaw-rate sources
    "speed.cusum": "report",     # two speed sources: an accumulated small difference (bias, 10 % scale, drift)
    "yaw_rate.cusum": "report",  # ... two yaw-rate sources
    "speed.track": "report",     # a receiver's track as third opinion on the speed (its verdicts and its votes)
    "innovation": "gate",        # a row class whose innovations are far beyond the stated uncertainty is set aside
    "position.lost": "gate",     # absolute positions set aside for `reanchor_s`: position declared lost, anchored again
    "map.conflict": "gate",      # the map's matched road lies beside the receiver's recent fixes: map rows set aside
}

GATE_ALL = {k: "gate" for k in DETECTORS}      # every detector acts (a car whose sensors were shown to support it; tests)

_POSE_ROWS = ("pos", "heading", "map_cross", "map_heading")      # rows that are about where the car is and where it points
_H0 = {"v": lin([E.V], [1.0]), "a": lin([E.A], [1.0]), "w": lin([E.W], [1.0]), "al": lin([E.AL], [1.0])}


class _Group:
    def __init__(self, name, rank, witness, stale_s, family=None):
        self.name, self.rank, self.witness, self.stale_s = name, rank, witness, stale_s
        self.family = family or name
        self.arrivals = collections.deque(maxlen=64)
        self.last_t = None
        self.fault = None                  # {"since", "reason", "rule"} or None
        self.carried = False
        self.series = {}                   # quantity -> Series
        self.sources = []

    def reset_data(self):
        self.arrivals.clear()
        self.last_t = None
        for s in self.series.values():
            s.clear()


class Integrator:
    def __init__(self, cfg=None, sources=None, objects=True):
        self.cfg = dict(DEFAULT_CFG)
        for k, v in (cfg or {}).items():
            self.cfg[k] = dict(self.cfg[k], **v) if isinstance(self.cfg.get(k), dict) and isinstance(v, dict) else v
        self.model = E.EgoModel(self.cfg["process"])
        self.detectors = dict(DETECTORS)
        for k, v in (self.cfg["detectors"] or {}).items():
            if v not in ("gate", "report"):
                raise ValueError("detector %r: mode must be \"gate\" or \"report\", not %r" % (k, v))
            self.detectors[k] = v              # (an unknown name is kept: a source may bring detectors of its own)
        self.fdi = Diagnostics(self.cfg["fdi"])
        self.specs, self.by_type, self.groups, self.ctx = [], collections.defaultdict(list), {}, {}
        self.pairs, self.selfs, self.nis = {}, {}, {}
        self.qfaults = {}                  # (group, quantity) -> {"since", "reason", "rule"}: that quantity's rows are out
        self.seq = 0
        self.epoch = 0
        self.frame_id = 0                  # bumps when the local position frame is re-anchored
        self.origin = None                 # (lat, lon) of the local frame
        self.anchored = False
        self.counts = {"late": {}, "dropped": {}}
        self.odometer = 0.0
        self._odo_t = None
        self.objects = None
        em = self.cfg["ego_motion"]
        self.stand = _C.Stand(*(em["stand_" + k] for k in (
            "dwell_s", "alone_dwell_s", "window_s", "gyro_span", "gyro_max", "accel_span", "move_k", "camera_speed",
            "camera_yaw", "camera_move_speed", "camera_move_yaw", "camera_fresh_s", "gap_s", "mean_tol", "offset_dwell_s"))) \
            if em["stand_confirm"] else None
        self.lags, self.lag_refs = {}, {}      # name -> (Lag, reference signal, prior); reference signal -> [Lag]
        if sources is None:
            from ..sources import default_sources
            sources = default_sources(self.cfg)
        for s in sources:
            self.register(s, _build=False)
        self._build()
        if objects:
            from .objects import ObjectLayer
            self.objects = ObjectLayer(self.cfg["objects"])
            self.objects.lead_cfg = self.cfg["lead"]

    # ---- registry ------------------------------------------------------------------------------------
    def register(self, src, _build=True):
        """Add a source: its input description, measurement model and calibration states."""
        self.specs.append(src)
        for t in src.types:
            self.by_type[t].append(src)
        g = self.groups.get(src.group)
        if g is None:
            g = self.groups[src.group] = _Group(src.group, src.rank, src.witness, src.stale_s, src.family)
        g.sources.append(src)
        for a in src.aux:
            src.ix[a.name] = self.model.add_aux(src.id, a)
        em = self.cfg["ego_motion"]
        for name, ref, prior, lo, hi, r_min, ref_sigma in (src.lags if em["offsets_estimate"] else ()):
            key = "%s.%s" % (src.id, name)
            cfgd = em["time_offsets"].get(key)
            prior = prior if cfgd is None else float(cfgd)
            lag = _C.Lag(prior, em["offset_sigma_s"], lo, hi, em["offset_half_life_s"], em["offset_span_s"], r_min,
                         em["offset_clear"], em["offset_huber"], em["offset_corr"], ref_sigma)
            self.lags[key] = (lag, ref, prior)
            self.lag_refs.setdefault(ref, []).append(lag)
        self.ctx[src.id] = Ctx(self, src)
        if _build:
            self._build(keep=True)

    def _build(self, keep=False):
        old = getattr(self, "ekf", None)
        x, P = self.model.initial()
        if keep and old is not None and old.latest() is not None:      # a source added while running
            t, xo, Po = old.latest()
            n = len(xo)
            x[:n] = xo
            P[:n, :n] = Po
        c = self.cfg
        self._foreign_ix = {}
        self.ekf = Filter(self.model, x, P, c["horizon_s"], c["gate_chi2"])
        self.ekf.watch(self.nis, self._nis_new, self._nis_note, self.fdi.trends, self.fdi.trend_new,
                       self.fdi.trend_note, "standstill")
        if keep and old is not None and old.latest() is not None:
            self.ekf.rebase(t, x, P)
        if not keep:
            self._init_state()
        self._cache()

    def _init_state(self):
        self.now = None
        self.src_t = {}
        self.still = {}                    # group -> deque of (t, standing since t or None)
        self.still_exact = {}              # group -> its standstill is known (wheels), not inferred
        self.signals = {}                  # name -> (t, value)
        self.last_frame_t = None
        self._anchor_first = None
        self._pos_high_t = None
        self._lost = False
        self.disputed = {}
        self._dispute_t = -1e18
        self.qfaults = getattr(self, "qfaults", {})

    def _cache(self):
        l = self.ekf.latest()
        if l is None:
            self.x_now, self.P_now = self.ekf.x0, self.ekf.P0
        else:
            self.x_now, self.P_now = l[1], l[2]
            self._yaw_note(l[0], l[1], l[2])

    # ---- how far the car has turned and driven between two times (L47) ------------------------------------------
    # A source of absolute positions is seconds old: the direction of its track is the car's heading of then, and
    # has to be carried to now by the yaw the car made since; and its own motion (turns, distances, and how late it
    # is) can be checked against the car's. That needs the *change* of heading and the distance between two times
    # as the car's own sensors give them, whatever the heading and position themselves are believed to be (they
    # may be wrong, or have been placed anew in between): the filtered heading's increments and the speed's
    # integral are accumulated here, skipping the moments the heading is set; a gap of the sensors ends a stretch.
    def _yaw_note(self, t, x, P):
        psi = float(x[E.PSI])
        v = float(x[E.V]) / (1.0 + float(x[E.SV]))
        last = getattr(self, "_yaw_last", None)
        if last is None:
            self._yaw_t, self._yaw_c = [], []
            cum, seg, dist = 0.0, 0, 0.0
        else:
            cum, seg, dist = last[2], last[3], last[4]
            if t <= last[0]:                           # the newest state corrected in place: not a turn of the car
                self._yaw_last = (last[0], psi, cum, seg, dist, v)
                self._psi_set = False
                return
            if t - last[0] > 0.5 or P[E.W, E.W] > 0.01 or P[E.V, E.V] > 1.0:
                seg += 1                               # nobody measured the yaw rate or the speed over this stretch
            else:
                dist += 0.5 * (v + last[5]) * (t - last[0])
                if not getattr(self, "_psi_set", False):
                    cum += wrap_pi(psi - last[1])
        if P[E.W, E.W] <= 0.01 and P[E.V, E.V] <= 1.0:   # the car's motion is measured now: how long was it not?
            kt = getattr(self, "_known_t", None)
            if kt is not None and t - kt > self.cfg["gap_s"]:
                self._gap = (t, t - kt)                # a gap of all motion input has ended: the heading did not survive it
            if kt is None or t - kt > self.cfg["gap_s"]:
                self.known_since = t                   # the car's motion has been measured without a gap since then
            self._known_t = t
        self._psi_set = False
        self._yaw_last = (t, psi, cum, seg, dist, v)
        self._yaw_t.append(t)
        self._yaw_c.append((cum, seg, dist))
        if len(self._yaw_t) > 12288:               # (about two minutes of notes are kept)
            del self._yaw_t[:4096], self._yaw_c[:4096]

    def yaw_between(self, t0, t1):
        """The heading change (rad) from t0 to t1 as the yaw sensors measured it, or None (a gap in between, or
        outside what is remembered: about a minute)."""
        ts = getattr(self, "_yaw_t", None)
        if not ts or t0 < ts[0] - 0.2 or max(t0, t1) > ts[-1] + 0.5:
            return None
        a = self._yaw_c[max(bisect.bisect_right(ts, t0) - 1, 0)]
        b = self._yaw_c[max(bisect.bisect_right(ts, t1) - 1, 0)]
        return None if a[1] != b[1] else b[0] - a[0]

    def dist_between(self, t0, t1):
        """The distance over ground (m, signed: backwards is negative) the car drove from t0 to t1 as its speed
        sensors measured it, or None (a gap in between, or outside what is remembered)."""
        ts = getattr(self, "_yaw_t", None)
        if not ts or t0 < ts[0] - 0.2 or max(t0, t1) > ts[-1] + 0.5:
            return None
        yc, n, br = self._yaw_c, len(ts), bisect.bisect_right
        out = []
        for t in (t0, t1):
            k = max(br(ts, t) - 1, 0)
            a = yc[k]
            d = a[2]
            if k + 1 < n and yc[k + 1][1] == a[1] and ts[k + 1] > ts[k]:      # between two notes of one stretch
                d += (yc[k + 1][2] - a[2]) * min(max((t - ts[k]) / (ts[k + 1] - ts[k]), 0.0), 1.0)
            out.append((d, a[1]))
        return None if out[0][1] != out[1][1] else out[1][0] - out[0][0]

    def dist_lags(self, t0, t1, step, n):
        """`[dist_between(t0 - k * step, t1 - k * step) for k in range(n)]`, and a token while that answer is final
        (None: it may still change). It is final when every one of its times lies between the first and the last
        note: the notes are only added at the end and dropped at the front, so the same notes answer later.
        `dist_lags_final(token)`: no note the answer was read from has been dropped since."""
        db = self.dist_between
        out = [db(t0 - k * step, t1 - k * step) for k in range(n)]
        ts = getattr(self, "_yaw_t", None)
        lo = min(t0, t1) - (n - 1) * step if n > 0 and step >= 0.0 else None
        if not ts or lo is None or not (lo >= ts[0] and max(t0, t1) < ts[-1]):
            return out, None
        return out, (ts, lo)

    def dist_lags_final(self, token):
        ts = getattr(self, "_yaw_t", None)
        return token is not None and ts is token[0] and bool(ts) and token[1] >= ts[0]

    # ---- time offsets estimated outside the filter (docs/EGO_MOTION.md) ------------------------------------------
    def lag_of(self, key):
        """(the Lag of the offset `key`, the offset its rows are inserted with now) or (None, None)."""
        e = self.lags.get(key)
        if e is None:
            return None, None
        return e[0], (e[0].value if self.cfg["ego_motion"]["offsets_apply"] else e[2])

    def lag_ref(self, ref, t, value):
        """A sample of a reference signal (the source that holds a quantity), at the time its row is inserted."""
        for lag in self.lag_refs.get(ref, ()):
            lag.ref(t, value)

    def offset_cfg(self, key):
        """A configured offset, s (0 where none is)."""
        v = self.cfg["ego_motion"]["time_offsets"].get(key)
        return 0.0 if v is None else float(v)

    def gyro_shift(self):
        """How old the gyro's value is at its stamp beyond the configured offset, as estimated: with
        `gyro_to_camera` the gyro's lateness on the camera's clock, i.e. the image pair's lag (the camera's own
        delay as configured) less the camera yaw rate's lag behind the gyro as estimated; else 0."""
        em = self.cfg["ego_motion"]
        if not (em["offsets_apply"] and em["gyro_to_camera"]):
            return 0.0
        e = self.lags.get(em.get("gyro_clock", "vision.yaw"))
        return 0.0 if e is None else e[2] - e[0].value

    def gyro_delay(self):
        """How old the gyro's value is taken to be at its stamp, s: configured (`time_offsets["vehicle.yaw"]`) plus
        estimated (`gyro_shift`). Its row and the other yaw sensors' rows carry it in their models (the yaw rate
        as it was then, by the yaw acceleration): no row leaves its place in time."""
        return self.offset_cfg("vehicle.yaw") + self.gyro_shift()

    def offsets_snapshot(self):
        return {k: [e[0].value, e[0].std ** 2, e[0].n] for k, e in self.lags.items()}

    def offsets_restore(self, snap):
        """Offsets learnt before, as this run's priors: {name: [value, variance]}."""
        for k, rec in (snap or {}).items():
            e = self.lags.get(k)
            if e is not None and rec[1] > 0 and math.isfinite(rec[0]):
                e[0].seed(float(rec[0]), math.sqrt(rec[1]))

    def carry_fault(self, group, reason):
        """A fault known from before this run: the group starts faulted until its monitors see agreement."""
        g = self.groups.get(group)
        if g is not None and g.fault is None:
            g.fault = {"since": None, "reason": reason, "rule": "carried"}
            g.carried = True
            self._apply_faults()

    def calibration_snapshot(self):
        """Calibration states and their covariance block, to carry over a restart."""
        l = self.ekf.latest()
        if l is None:
            return None
        _, x, P = l
        names = ["sv"] + [name for name, _ in self.model.aux]
        return {name: [float(x[self.model.index[name]]), float(P[self.model.index[name], self.model.index[name]])]
                for name in names}

    def calibration_restore(self, snap):
        if not snap or self.ekf.base is not None:
            return
        x, P = self.ekf.x0, self.ekf.P0
        for name, (val, var) in snap.items():
            i = self.model.index.get(name)
            if i is not None and math.isfinite(val) and var > 0:
                x[i], P[i, i] = val, var
        self._cache()

    # ---- input ---------------------------------------------------------------------------------------
    def on_message(self, msg):
        """Feed any input message; messages of types no source claims are ignored."""
        specs = self.by_type.get(msg.get("type")) if isinstance(msg, dict) else None
        if not specs:
            return
        ts = msg.get("ts_mono_ns")
        if not isinstance(ts, int):
            return
        t = ts / NS
        fused = False
        has_sensor = "sensor" in msg
        sensor = msg["sensor"] if has_sensor else None
        self.fdi.stamp((msg["type"], sensor), specs[0].group, t)
        src_t, objects = self.src_t, self.objects
        for spec in specs:
            # ordering is per stream: several sensors may share a message type (`objects` of each radar and camera)
            key = (spec.id, sensor) if has_sensor else spec.id
            last = src_t.get(key)
            if last is not None and t <= last:
                if t < last - self.cfg["epoch_back_s"]:
                    self._new_epoch()
                    src_t = self.src_t             # (a new epoch starts a new table)
                else:
                    self.counts["dropped"][spec.id] = self.counts["dropped"].get(spec.id, 0) + 1
                    continue
            src_t[key] = t
            if self.now is None or t > self.now:
                self.now = t
            g = self.groups[spec.group]
            ctx = self.ctx[spec.id]
            ms = spec.measure(msg, ctx)
            if ms:
                if spec.counts:
                    g.arrivals.append(t)
                    g.last_t = t if g.last_t is None else max(g.last_t, t)
                for m in ms:
                    fused |= self._measure(spec, g, m)
            if objects is not None:
                sc = spec.scan(msg, ctx)
                if sc is not None:
                    if spec.counts and not ms:
                        g.arrivals.append(t)
                        g.last_t = t if g.last_t is None else max(g.last_t, t)
                    if g.fault is None:
                        objects.add_scan(sc)
        if self.disputed and self.now - self._dispute_t > 0.5:      # a pending vote has a deadline
            self._dispute_t = self.now
            self._isolate()
        if fused:
            self.ekf.prune(self.now)
            self._cache()
            if self._lost:
                self._reanchor()
            elif self.anchored and not getattr(self, "_reanchor_pending", False) \
                    and self.P_now[E.W, E.W] <= 0.01 and self.P_now[E.V, E.V] <= 1.0 and abs(float(self.x_now[E.V])) >= 1.0:
                # (acted on once the car's motion is measured again and it moves: a fix that arrives inside the gap
                # says nothing about the heading, and a standing car cannot show its heading)
                if getattr(self, "_gap", None) is not None:
                    self._gap_reanchor()
                elif self.P_now[E.PSI, E.PSI] > self.cfg["heading_lost_rad"] ** 2:
                    # the position was placed while the car stood: the heading is still to come
                    self._reanchor("the heading is not known (the position was placed while the car stood)", pos_sigma="keep")

    def _new_epoch(self):
        """The device clock restarted: drop what is tied to the old time axis. Calibration states and their
        covariance stay; a fault survives as carried; the position stays with its uncertainty inflated."""
        self.epoch += 1
        self.fdi.reset()
        if self.stand is not None:
            self.stand.reset()
        for e in self.lags.values():
            e[0].clear()
        self.fdi.event("clock", "epoch", None, "the device clock restarted (epoch %d): buffers dropped, calibration kept" % self.epoch,
                       quantity="time")
        l = self.ekf.latest()
        x, P = self.model.initial()
        if l is not None:
            _, xo, Po = l
            n0 = E.NCORE
            x[n0:] = xo[n0:]
            P[n0:, n0:] = Po[n0:, n0:]
            x[E.SV], P[E.SV, E.SV] = xo[E.SV], Po[E.SV, E.SV]
            if self.anchored:
                c = self.cfg
                x[E.PE], x[E.PN], x[E.PSI], x[E.Z] = xo[E.PE], xo[E.PN], xo[E.PSI], xo[E.Z]
                P[E.PE, E.PE] = Po[E.PE, E.PE] + c["epoch_pos_sigma_m"] ** 2
                P[E.PN, E.PN] = Po[E.PN, E.PN] + c["epoch_pos_sigma_m"] ** 2
                P[E.PE, E.PN] = P[E.PN, E.PE] = Po[E.PE, E.PN]
                P[E.PSI, E.PSI] = Po[E.PSI, E.PSI] + c["epoch_heading_sigma"] ** 2
                P[E.Z, E.Z] = Po[E.Z, E.Z] + 25.0
        self.ekf.reset(x, P)
        self._psi_set = True
        self._init_state()
        self._odo_t = None
        for s in self.specs:
            self.ctx[s.id].mem = {}
            s.reset()
        for g in self.groups.values():
            g.reset_data()
            if g.fault is not None:
                g.fault = dict(g.fault, since=None, rule="carried")
                g.carried = True
        for p in self.pairs.values():
            p.reset_data()
            if p.verdict == "agree":
                p.verdict = "unknown"
        for s in list(self.selfs.values()) + list(self.nis.values()):
            s.reset_data()
        if self.objects is not None:
            self.objects.reset()
        self._apply_faults()
        self._cache()

    def _measure(self, spec, g, m):
        """Returns True when a row went into the filter."""
        role = m.role
        if role == "signal":
            self.signals[m.q[7:]] = (m.t, m.z)
            return False
        if role == "flag":                 # standstill
            q = self.still.setdefault(g.name, collections.deque(maxlen=64))
            self.still_exact[g.name] = m.sigma is None
            since = None
            if m.z:
                since = q[-1][1] if q and q[-1][1] is not None else m.t
            q.append((m.t, since))
            if m.z and m.src is not None and not g.witness:
                # exact for a source that knows (wheels at zero); a source that infers it gives its sigma
                k = 1.0 if m.sigma is None else (m.sigma / 1e-3) ** 2
                # a standstill says what the motion is, nothing about any calibration: scale and bias states are
                # consider states of these rows (the sources' own rows learn their biases from the known zero).
                # Correlations built at speed would otherwise be cashed in at v = 0, where they mean nothing.
                fz = self._aux_ix()
                if m.level == 1:
                    # claimed, not confirmed (docs/EGO_MOTION.md): the speed is zero to the sensor's floor; nothing
                    # is said about the turn or the accelerations, so no bias is taught by this flag
                    self._fuse(m.t, Row("standstill", 0.0, self.cfg["ego_motion"]["stand_floor_sigma"] ** 2, _H0["v"],
                                        m.src, g.name, freeze=fz))
                    return True
                for name, var in (("v", 1e-6), ("a", 1e-4), ("w", 1e-8), ("al", 1e-4)):
                    self._fuse(m.t, Row("standstill" if name == "v" else "standstill_" + name, 0.0, var * k, _H0[name],
                                        m.src, g.name, robust=m.sigma is not None, freeze=fz))
                return True
            return False
        if role == "self":
            q = m.q[5:]
            sc = self.selfs.get((g.name, q))
            if sc is None:
                sc = self.selfs[(g.name, q)] = SelfCheck(g.name, q, self.cfg["self_check"])
            if sc.offer(m.t, m.z):
                self._isolate()
            return False
        fused = False
        if role == "fuse" and m.q in _POSE_ROWS and self.anchored and not getattr(self, "_reanchor_pending", False):
            # L47: across a gap of all motion input the heading is not known, and a position or heading row
            # would be applied through a linearisation about a heading that may be the other way round (a
            # road's bearing is a line: its row then locks the heading 180 degrees wrong, with 8 degrees stated).
            # Rows whose time lies in such a gap are not used; when the gap has ended, position and heading are
            # placed anew before any such row is.
            kt = getattr(self, "_known_t", None)
            if kt is not None and m.t - kt > self.cfg["gap_s"]:
                self.counts["dropped"][m.src or spec.id] = self.counts["dropped"].get(m.src or spec.id, 0) + 1
                return False
            if getattr(self, "_gap", None) is not None:
                self._gap_reanchor()
                return False
        if role == "fuse" and not g.witness:
            sig = m.sigma * self.fdi.noise_scale(g.name, m.q)     # a noise burst: weighted by its present noise
            # (Row's arguments by position; `_fuse` written out)
            row = Row(m.q, m.z, sig * sig, m.h, m.src, g.name, m.robust, m.wrap, m.cb, self._freeze(spec, m))
            if not self.ekf.insert(m.t, row):
                self.counts["late"][row.src] = self.counts["late"].get(row.src, 0) + 1
            fused = True
        if m.mon is not None or (role == "monitor"):
            v, s = m.mon if m.mon is not None else (m.z, m.sigma)
            self._monitor(g, m.q, m.t, v, s)
        return fused

    def _freeze(self, spec, m):
        if not m.consider:
            return self._foreign(spec) if m.local else None
        # (a pure function of the source, `local` and the consider indices, all fixed per source and row kind: made
        # once and shared by the rows, as `_foreign`'s array is; the filter only reads it. Dropped with the model.)
        key = (spec.id, bool(m.local), tuple(m.consider))
        f = self._foreign_ix.get(key)
        if f is None:
            f = self._foreign(spec) if m.local else None
            c = np.array(list(m.consider), dtype=np.intp)
            f = c if f is None else np.concatenate([f, c])
            f.flags.writeable = False      # (shared by rows: a write must fail, not change other rows)
            self._foreign_ix[key] = f
        return f

    def _aux_ix(self):
        f = self._foreign_ix.get(None)
        if f is None:
            f = self._foreign_ix[None] = np.array([E.SV] + list(range(E.NCORE, self.model.n)), dtype=np.intp)
        return f

    def _foreign(self, spec):
        """Indices of the calibration states that belong to other sources."""
        f = self._foreign_ix.get(spec.id)
        if f is None:
            own = set(spec.ix.values())
            f = self._foreign_ix[spec.id] = np.array([E.SV] + [i for i in range(E.NCORE, self.model.n) if i not in own],
                                                     dtype=np.intp)
        return f

    def _fuse(self, t, row):
        if not self.ekf.insert(t, row):
            self.counts["late"][row.src] = self.counts["late"].get(row.src, 0) + 1

    def _nis_new(self, key):
        m = self.nis[key] = NisMonitor(key[0], key[1], self.cfg["nis"])
        return m

    def _nis_note(self, key, m, t, changed):
        """A row class's innovation window changed its verdict (`changed`) or holds it (high)."""
        q = key[1]
        if changed and q in self.cfg["quarantine"]:
            if self.gates("innovation"):
                self.ekf.set_quarantine(k for k, n in self.nis.items() if n.high and k[1] in self.cfg["quarantine"])
            if q == "pos":
                self._pos_high_t = t if m.high else None
        if q == "pos" and m.high and self._pos_high_t is not None and t - self._pos_high_t > self.cfg["reanchor_s"]:
            self._lost = True              # acted on after this filter pass (on_message)

    def _monitor(self, g, q, t, v, s):
        ser = g.series.get(q)
        if ser is None:
            ser = g.series[q] = Series()
            for o in self.groups.values():           # a new (group, quantity): pair it with the others that have it
                if o is g or q not in o.series or (o.witness and g.witness):
                    continue
                hi, lo = (o, g) if (o.rank, o.name) > (g.rank, g.name) else (g, o)
                wit = hi.witness or lo.witness
                cfg = dict(self.cfg["witness"]) if wit else dict(self.cfg["pair"], **self.cfg["pair_quantity"].get(q, {}))
                for gg in (hi, lo):          # a source may say how it is to be compared (a slow, noisy one: by its mean)
                    if not wit:
                        cfg.update(getattr(gg.sources[0], "pair", None) or {})
                self.pairs[(hi.name, lo.name, q)] = Pair(hi.name, lo.name, q, cfg)
        ser.add(t, v, s)
        changed = self.fdi.raw(g.name, q, t, v, s)
        for (hi, lo, pq), p in self.pairs.items():
            if pq != q:
                continue
            if lo == g.name:
                changed |= p.offer(t, v, s, self.groups[hi].series[q], self.now)
            elif hi == g.name and p.pending:
                changed |= p.flush(ser, self.now)
        if changed:
            self._isolate()

    # ---- absolute position (any receiver) --------------------------------------------------------------
    def abs_position(self, src, t_stamp, lat, lon, sigma, itau=None, course_deg=None, course_ok=False, cb=None,
                     bias=None, bias_coef=1.0, offset=None, consider=None, sigma_total=None, heading=None,
                     own_heading=False, place=None):
        """Rows of an absolute position fix (list of Meas). Sets the local origin on the first fix and anchors
        the local frame (position and heading) once a heading is known: a usable course, or two fixes far
        enough apart. Until then nothing is fused. `itau`: index of the source's delay state; `bias`: indices
        of its east / north error states (a receiver's error correlated over tens of seconds), which enter the
        rows multiplied by `bias_coef` (L47: the states are in units of the receiver's present error level, so
        the level can change from one fix to the next). `sigma` is the white part of the fix's error. `offset`
        (east, north, m) is subtracted from the fix (a step of the receiver the source has detected and holds
        back). `consider`: state indices the rows must not correct (their uncertainty still counts).
        `sigma_total`: the fix's whole error (white and slowly varying), for cross-checks against it. `heading`:
        the car's heading now (rad) as the source derives it from its own track (the direction of the track of
        `delay` s ago is not the heading now while the car turns); it places the heading at an anchoring in
        preference to the course field. `own_heading`: the source derives headings that way and will give one
        when it has it: the chord between two fixes is then not used (it points backwards while the car reverses).
        `place`: (extra sigma m, heading still wanted): the position is put on this fix with the heading left
        unknown, nothing is fused. Used while the car stands (the receiver at rest, extra 0: the heading comes
        when the car moves) and right after a gap of all motion input (extra = what the car drives in the fix's
        age, in an unknown direction; the heading is placed by a later fix)."""
        c = self.cfg
        if self.origin is None:
            self.origin = (lat, lon)
        e, n = E.to_local(self.origin, lat, lon)
        raw = (e, n)
        if offset is not None:
            e, n = e - offset[0], n - offset[1]
        x = self.x_now
        tau = float(x[itau]) if itau is not None else 0.0
        if not self.anchored or getattr(self, "_reanchor_pending", False) or place is not None:
            psi = None
            if place is not None:
                # no heading can be had now (L47: the car stands, or a gap has just ended): the position is put on
                # the fix with the heading unknown
                self._anchor(e, n, None, sigma, 0.0, itau, bias=None if bias is None else (bias[0], bias[1], bias_coef),
                             extra=place[0])
                self._reanchor_pending = bool(place[1])
                return []
            if heading is not None:
                psi = heading
            elif course_ok and course_deg is not None:
                psi = E.course_to_psi(course_deg)
            elif not own_heading:
                f = self._anchor_first
                if f is None:
                    self._anchor_first = (e, n)
                elif math.hypot(e - f[0], n - f[1]) >= c["anchor_chord_m"]:
                    psi = math.atan2(n - f[1], e - f[0])
            if psi is None:
                return []
            self._reanchor_pending = False
            self._anchor(e, n, psi, sigma, tau, itau, bias=None if bias is None else (bias[0], bias[1], bias_coef))
            return []
        v, ps = float(x[E.V]) / (1.0 + float(x[E.SV])), float(x[E.PSI])
        idx = [E.PE] if itau is None else [E.PE, itau]
        idn = [E.PN] if itau is None else [E.PN, itau]
        ce = [1.0] if itau is None else [1.0, -v * math.cos(ps)]
        cn = [1.0] if itau is None else [1.0, -v * math.sin(ps)]
        if bias is not None:
            idx, idn, ce, cn = idx + [bias[0]], idn + [bias[1]], ce + [bias_coef], cn + [bias_coef]

        ke = tau * v * math.cos(ps) if itau is not None else 0.0      # so that the prediction is pe at insertion
        kn = tau * v * math.sin(ps) if itau is not None else 0.0
        t = t_stamp - tau
        loc = not c["gnss_absolute"]
        self.anchor_fixes = getattr(self, "anchor_fixes", 0) + 1
        # the newest absolute fix as given (for cross-checks of relative references), with its whole error
        self.abs_latest = (t_stamp, raw[0], raw[1], sigma if sigma_total is None else sigma_total, src)
        self.abs_delay = max(tau, 0.0)                     # ... and how old a fix is at its stamp (the freshness of the position)
        return [Meas("pos", t, e, sigma, lin(idx, ce, ke), src + ".pos", robust=True, cb=cb, local=loc, consider=consider),
                Meas("pos", t, n, sigma, lin(idn, cn, kn), src + ".pos", robust=True, local=loc, consider=consider)]

    def _gap_reanchor(self):
        """A gap of all motion input has ended (L47). Where the car can be after T s without any motion input: it
        kept going, give or take what a car does in T s (1 m/s2, and half the distance in direction: it may have
        turned); the filter's own white-jerk growth says hundreds of metres after 6 s, which is "unknown", and
        too much. The heading is not known at all: the position is put on the receiver's next fix, the heading
        on the first one whose track was driven after the gap."""
        T = self._gap[1]
        self._gap = None
        self.gaps_lost = getattr(self, "gaps_lost", 0) + 1
        v = abs(float(self.x_now[E.V])) if self.P_now[E.V, E.V] <= 4.0 else 15.0
        self._reanchor("the heading was lost in a gap of all motion input (%.1f s)" % T,
                       pos_sigma=max(self.cfg["reanchor_sigma_m"], 0.5 * T * T + 0.5 * v * T))

    def _reanchor(self, why=None, pos_sigma=None):
        """The absolute positions have disagreed with the estimate for too long to be the receiver's fault alone:
        the position is declared lost and anchored again on the next usable fix (a new local frame id). `why`
        (L47): another reason given as a fact, not a detector's verdict (the heading was lost in a gap of all
        motion input): it is acted on whatever the detector modes are."""
        self._lost = False
        self._pos_high_t = None
        txt = why or "the absolute position disagreed with the estimate for %.0f s (which of the two was wrong is not known)" % self.cfg["reanchor_s"]
        if why is None and not self.gates("position.lost"):
            self.fdi.event("position", "lost_reported", None, txt + ": reported only (detector position.lost in report mode)", quantity="position")
            return
        self.reanchors = getattr(self, "reanchors", 0) + (0 if pos_sigma == "keep" else 1)
        if self.cfg["reanchor"] == "soft" or pos_sigma == "keep":
            # the dead-reckoned position stays published, with an uncertainty that says how little it is worth, until
            # the next usable fix; the position and the heading are then placed on that fix exactly as a first
            # anchoring does (`abs_position`). Nothing is invalid in between, and nothing is confident. (Letting
            # the filter pull the old state in instead was tried: with a heading tens of degrees off it converged
            # slowly, held-out fixes 31 m p50 / 339 m p90 on one drive against 7 / 19 m.)
            l = self.ekf.latest()
            if l is not None:
                t, x, P = l
                P = P.copy()
                if pos_sigma is None:
                    P[E.PE, E.PE] += self.cfg["reanchor_sigma_m"] ** 2
                    P[E.PN, E.PN] += self.cfg["reanchor_sigma_m"] ** 2
                    P[E.PSI, E.PSI] += self.cfg["reanchor_heading_sigma"] ** 2
                elif pos_sigma != "keep":          # (after a gap: the stated uncertainty replaces the filter's own)
                    for i, var in ((E.PE, pos_sigma ** 2), (E.PN, pos_sigma ** 2), (E.PSI, math.pi ** 2)):
                        P[i, :] = 0.0
                        P[:, i] = 0.0
                        P[i, i] = var
                self.ekf.rebase(t, x.copy(), P)
                self._cache()
            self._reanchor_pending = True
            self._anchor_first = None
        else:
            self.anchored = False
            self._anchor_first = None
        if self.cfg["reanchor_widen"]:
            # Off by default (L43). Measured on the reference car's recording with a map fault injected: a receiver
            # believed at 8 x its stated accuracy after every re-anchoring leaves a wrong map alone with the position
            # (turned map bearing: 36 s confidently wrong against 0 s without this).
            for sp in self.specs:
                if hasattr(sp, "on_reanchor"):
                    sp.on_reanchor(self.ctx[sp.id])
        self.fdi.event("position", "reanchor", None, txt + ": position declared lost and anchored again", quantity="position")
        for k, m in self.nis.items():
            if k[1] in ("pos", "heading", "map_cross", "map_heading"):
                m.reset_data()
        self.ekf.set_quarantine(k for k, n in self.nis.items() if n.high and k[1] in self.cfg["quarantine"])

    def _anchor(self, e, n, psi, sigma, tau, itau=None, bias=None, extra=0.0):
        """Place the local frame on a fix. The position is the fix carried forward by speed x delay along the
        heading, so it inherits the uncertainty of the delay (along the track) and of the heading (across it),
        correlated with those states: a delay and an along-track offset cannot be told apart at constant speed,
        and the covariance has to say so (the filter then learns the delay when the speed changes, and the
        position's uncertainty stays honest until it does)."""
        l = self.ekf.latest()
        if l is None:
            return
        t, x, P = l
        x, P = x.copy(), P.copy()
        v = float(x[E.V]) / (1.0 + float(x[E.SV]))
        var_psi = 0.35 ** 2
        if psi is None:                            # a position without a heading (the car stands)
            psi, var_psi, v = float(x[E.PSI]), math.pi ** 2, 0.0
        c, s = math.cos(psi), math.sin(psi)
        x[E.PE], x[E.PN], x[E.PSI] = e + v * tau * c, n + v * tau * s, psi
        self._psi_set = True
        var_tau = float(P[itau, itau]) if itau is not None else 0.0
        if itau is not None:                       # the delay keeps its variance, loses stale correlations
            P[itau, :] = 0.0
            P[:, itau] = 0.0
            P[itau, itau] = var_tau
        for i, var in ((E.PE, (2.0 * sigma) ** 2 + 4.0 + extra * extra), (E.PN, (2.0 * sigma) ** 2 + 4.0 + extra * extra), (E.PSI, var_psi)):
            P[i, :] = 0.0
            P[:, i] = 0.0
            P[i, i] = var
        if bias is not None:
            # L47. The fix is the position plus the receiver's slowly varying error (state u, in units of `coef`
            # metres): the position placed on it is `fix - coef u`, so it carries that error's uncertainty and
            # is fully anti-correlated with it. Without this the next fixes, which carry the same error, were
            # taken as independent confirmations of the anchor: the stated uncertainty shrank by 1 / sqrt(fixes)
            # while the error stayed (two runs anchored on different fixes differed by more than 3 sigma).
            ie, in_, coef = bias
            for ip, ib in ((E.PE, ie), (E.PN, in_)):
                vb = float(P[ib, ib])
                ub = float(x[ib])
                P[ib, :] = 0.0
                P[:, ib] = 0.0
                P[ib, ib] = vb
                x[ip] -= coef * ub
                P[ip, ip] += coef * coef * vb
                P[ip, ib] = P[ib, ip] = -coef * vb
        d = v * tau
        u, nrm = (c, s), (-s, c)                   # along the track, across it
        for a_, ia in ((u[0], E.PE), (u[1], E.PN)):
            for b_, ib in ((u[0], E.PE), (u[1], E.PN)):
                P[ia, ib] += v * v * var_tau * a_ * b_
        for a_, ia in ((nrm[0], E.PE), (nrm[1], E.PN)):
            for b_, ib in ((nrm[0], E.PE), (nrm[1], E.PN)):
                P[ia, ib] += d * d * var_psi * a_ * b_
            P[ia, E.PSI] = P[E.PSI, ia] = d * var_psi * a_
        if itau is not None:
            for a_, ia in ((u[0], E.PE), (u[1], E.PN)):
                P[ia, itau] = P[itau, ia] = v * var_tau * a_
        self.ekf.rebase(t, x, P)
        self._gap = None
        self.anchored = True
        self.frame_id += 1
        self.anchor_t, self.anchor_fixes = t, 0
        self._cache()

    def widen_position(self, de, dn):
        """The position may be wrong by this vector (L47: the receiver it followed has stepped by it, and whether
        it stepped away from the truth or back to it is not known): its covariance takes that in, along that
        direction."""
        l = self.ekf.latest()
        if l is None or not self.anchored:
            return
        t, x, P = l
        P = P.copy()
        P[E.PE, E.PE] += de * de
        P[E.PN, E.PN] += dn * dn
        P[E.PE, E.PN] += de * dn
        P[E.PN, E.PE] += de * dn
        self.ekf.rebase(t, x.copy(), P)
        self._cache()

    def position_settled(self, t):
        """May a relative position reference be used now? A map match is made from this very position: right after
        an anchoring (one fix, tens of metres) the matcher's choice between parallel roads is not information, and
        a row that says "you are on this road" would turn the guess into a confident position. It is used once the
        anchor has been confirmed by further absolute fixes and while those are not set aside."""
        c = self.cfg
        if not self.anchored or t - getattr(self, "anchor_t", -1e18) < c["settle_s"] or getattr(self, "anchor_fixes", 0) < c["settle_fixes"]:
            return False
        return not any(k[1] == "pos" and m.high for k, m in self.nis.items())

    def reset_aux(self, i, x0, sigma0):
        """Put one calibration state back to a prior (its source says what it describes has changed)."""
        l = self.ekf.latest()
        if l is None:
            self.ekf.x0[i] = x0
            self.ekf.P0[i, :] = 0.0
            self.ekf.P0[:, i] = 0.0
            self.ekf.P0[i, i] = sigma0 ** 2
        else:
            t, x, P = l
            x, P = x.copy(), P.copy()
            x[i] = x0
            P[i, :] = 0.0
            P[:, i] = 0.0
            P[i, i] = sigma0 ** 2
            self.ekf.rebase(t, x, P)
        self._cache()

    # ---- isolation -----------------------------------------------------------------------------------
    def gates(self, detector):
        """Is this detector allowed to set anything aside? (False: it reports.)"""
        return self.detectors.get(detector, "report") == "gate"

    def _pair(self, a, b, q):
        return self.pairs.get((a, b, q)) or self.pairs.get((b, a, q))

    def _detector(self, p):
        """The detector that holds a pair's present verdict: `<quantity>.share | .cusum | .track`."""
        return "%s.%s" % (p.quantity, p.decided_by())

    def _verdict(self, a, b, q):
        """A pair's verdict as a *vote*: one that a detector in report mode holds does not count."""
        p = self._pair(a, b, q)
        if p is None:
            return "unknown"
        if p.c["mode"] == "mean" and not self.gates(q + ".track"):
            return "unknown"                   # the slow third opinion is not trusted to vote on this car
        if p.verdict == "disagree" and not self.gates(self._detector(p)):
            return "unknown"
        return p.verdict

    def _indep(self, c, a, b, q):
        """Is group c an independent opinion on quantity q beside a and b? Groups of one family share sensors,
        unless a source says its reading of q comes from a sensor of its own (`independent`)."""
        cg = self.groups[c]
        if c in (a, b) or cg.witness:
            return False
        for o in (a, b):
            if cg.family == self.groups[o].family and not (
                    q in getattr(cg.sources[0], "independent", ()) or q in getattr(self.groups[o].sources[0], "independent", ())):
                return False
        return True

    def _critical(self, group, q):
        """Does a fault of quantity q take the whole group out (its main signal), or only that quantity's rows?"""
        return q in getattr(self.groups[group].sources[0], "critical", ("speed",))

    def _isolate(self):
        """Which groups (or single quantities of a group) are faulted, from the monitors' verdicts and the
        detectors' findings (docs/DESIGN.md sections 5, 5a). A detector in `report` mode goes through the same
        logic and ends in a published verdict instead of an isolation (`fdi.reported`)."""
        found = {}                         # group -> [(rule, text)]: the whole group is out
        qfound = {}                        # (group, quantity) -> [(rule, text)]: only that quantity's rows
        reported = {}                      # (group, quantity, detector) -> text
        self.disputed = {}

        def blame(group, q, rule, txt, det):
            if not self.gates(det):
                reported[(group, q or "all", det)] = "would be set aside (%s): %s" % (rule, txt)
            elif q is None or self._critical(group, q):
                found.setdefault(group, []).append((rule, txt))
            else:
                qfound.setdefault((group, q), []).append((rule, txt))
        for (gname, q), sc in self.selfs.items():
            if sc.fault:
                blame(gname, None, "self", sc.describe(), "self_check")
        # a source that shows a fault by itself (a frozen value, a noise burst) needs no second opinion, and no rank
        evident = set()
        for name, g in self.groups.items():
            for q, kind, txt in (() if g.witness else self.fdi.self_evident(name)):
                if self.gates("signal." + kind):
                    evident.add((name, q))
                blame(name, q, "self", "%s %s" % (q, txt), "signal." + kind)
        for (hi, lo, q), p in self.pairs.items():
            mode = p.c.get("fault")
            if p.verdict != "disagree" or not mode or p.c["mode"] == "ratio":
                continue
            det = self._detector(p)
            gate = self.gates(det)
            against_hi = against_lo = 0
            for c in self.groups:
                if not self._indep(c, hi, lo, q) or self.groups[c].fault is not None or (c, q) in self.qfaults:
                    continue                   # (a source that is itself set aside has no vote)
                v_lo, v_hi = self._verdict(c, lo, q), self._verdict(c, hi, q)
                if v_lo == "agree" and v_hi == "disagree":
                    against_hi += 1
                elif v_hi == "agree" and v_lo == "disagree":
                    against_lo += 1
            if against_hi > against_lo:
                culprit, other, rule = hi, lo, "vote"
            else:
                culprit, other, rule = lo, hi, "vote" if against_lo else "rank"
            if (other, q) in evident and (culprit, q) not in evident:
                continue                   # the partner is already known to be the faulty one
            cg = self.groups[culprit]
            known = (cg.fault is not None and not cg.carried) or (culprit, q) in self.qfaults
            if rule == "rank" and not known and gate:
                # two sources disagree and rank alone would decide. If the higher-ranked one shows a condition of
                # its own, or an independent third source is about to have an opinion, nobody is blamed yet: the
                # quantity is published as disputed (its uncertainty covers both readings) until the vote is in
                if self.fdi.suspected(other) or self._third_pending(hi, lo, q, p):
                    self.disputed[q] = (hi, lo, abs(p.last_delta or 0.0))
                    continue
            if rule == "rank" and mode == "vote":
                if not gate:               # (reported all the same: two sources disagree, nobody can be named)
                    reported[(lo, q, det)] = "%s disagrees with %s%s; no third opinion decides which" % (
                        q, hi, p.describe()[len("%s disagrees with %s" % (q, p.ref)):])
                continue                   # this quantity is isolated by vote only: suspect, nobody blamed
            if not known:
                # blaming anew needs a disagreement that is still going on (a verdict held only by its
                # recovery hysteresis is not one) ...
                sh = p.strength()
                if sh is not None and sh <= p.c["recover_share"] and not p.by_cusum:
                    continue
                # ... and, by rank alone, no independent third source that sides with the lower-ranked one and
                # is drifting away from the higher: then the vote is still forming and nobody is blamed yet
                if rule == "rank" and self._vote_forming(hi, lo, q):
                    continue
            txt = "%s disagrees with %s" % (q, other) + p.describe()[len("%s disagrees with %s" % (q, p.ref)):]
            blame(culprit, q, rule, txt, det)
        for name, g in self.groups.items():
            f = found.get(name)
            if f:
                rules = [r for r, _ in f]
                rule = "vote" if "vote" in rules else "rank" if "rank" in rules else "self"
                reason = "; ".join(t for _, t in f)
                since = g.fault["since"] if g.fault is not None and not g.carried else self.now
                g.fault = {"since": since, "reason": reason, "rule": rule}
                g.carried = False
            elif g.fault is not None and (not g.carried or self._cleared(name)):
                g.fault = None
                g.carried = False
        old = self.qfaults
        self.qfaults = {k: {"since": old[k]["since"] if k in old else self.now, "reason": "; ".join(t for _, t in f),
                            "rule": "vote" if any(r == "vote" for r, _ in f) else f[0][0]} for k, f in qfound.items()}
        old = self.fdi.reported
        self.fdi.reported = {k: {"since": old[k]["since"] if k in old else self.now, "text": t} for k, t in reported.items()}
        self._apply_faults()

    def _third_pending(self, hi, lo, q, p):
        """An independent third source of the quantity exists, has been delivering, and has not yet gathered
        fresh evidence since this disagreement began (bounded wait)."""
        c = self.cfg
        since = p.changed_t if p.changed_t is not None else self.now
        waited = self.now - since > c["vote_wait_s"]
        for name, cg in self.groups.items():
            if cg.fault is not None or not self._indep(name, hi, lo, q):
                continue
            p_lo, p_hi = self._pair(name, lo, q), self._pair(name, hi, q)
            if p_lo is None or p_hi is None or (p_lo.verdict == "unknown" and p_hi.verdict == "unknown"):
                continue
            if p_lo.c["mode"] == "mean" and not self.gates(q + ".track"):
                continue                   # its vote does not count on this car: nothing to wait for
            newest = max([p_lo.times[-1]] if p_lo.times else [] + [p_hi.times[-1]] if p_hi.times else [], default=None)
            if newest is None or self.now - newest > 15.0:
                continue                   # it has stopped delivering: nothing to wait for
            if max(p_lo.fresh(since + c["vote_settle_s"]), p_hi.fresh(since + c["vote_settle_s"])) < c["vote_fresh_n"]:
                return True
            # the third source has spoken and sides with neither against the other: the disagreement is inside
            # its resolution. Rank would be a guess; the quantity stays disputed (its uncertainty covers both)
            if not waited or (p_lo.verdict == "agree" and p_hi.verdict == "agree"):
                return True
        return False

    def _vote_forming(self, hi, lo, q):
        for c, cg in self.groups.items():
            if cg.fault is not None or not self._indep(c, hi, lo, q):
                continue
            p_lo, p_hi = self._pair(c, lo, q), self._pair(c, hi, q)
            if p_lo is None or p_hi is None or p_lo.verdict != "agree":
                continue
            if p_lo.c["mode"] == "mean" and not self.gates(q + ".track"):
                continue
            s_lo, s_hi = p_lo.strength() or 0.0, p_hi.strength()
            if p_hi.verdict == "unknown" or (s_hi is not None and s_hi > s_lo + 0.1):
                return True
        return False

    def _cleared(self, name):
        """A carried fault ends when a ranked monitor of the group has evidence of agreement."""
        ok = False
        for (hi, lo, q), p in self.pairs.items():
            if name in (hi, lo) and p.c.get("fault") and p.c["mode"] != "ratio":
                if p.verdict == "agree":
                    ok = True
        for (gname, q), sc in self.selfs.items():
            if gname == name and not sc.fault and sc.n >= sc.c["min_n"] and not any(
                    name in (hi, lo) and p.c.get("fault") for (hi, lo, _), p in self.pairs.items()):
                ok = True                  # no ranked partner at all: the self monitor's quiet is what there is
        return ok

    def _apply_faults(self):
        bad = [n for n, g in self.groups.items() if g.fault is not None]
        self.ekf.set_disabled(bad + list(self.qfaults))
        self.fdi.qfaults = self.qfaults
        if self.objects is not None:
            self.objects.set_faulted(bad)
        self._cache()

    def faults(self):
        return {n: dict(g.fault) for n, g in self.groups.items() if g.fault is not None}

    # ---- queries for sources and the object layer ------------------------------------------------------
    def speed_now(self):
        """(speed, std) of the newest filtered state, None before any speed measurement."""
        if self.ekf.base is None or self.P_now[E.V, E.V] > 100.0:
            return None
        return float(self.x_now[E.V]), math.sqrt(max(float(self.P_now[E.V, E.V]), 0.0))

    def ego_at(self, t):
        """(v, w, sigma_v, known) at time t for the object layer's prediction between frames (the filtered
        state: scans come many times a frame, and the frame's own output is the smoothed one)."""
        sm = self.ekf.filtered(t)
        if sm is None or sm[1][E.V, E.V] > 100.0:
            return 0.0, 0.0, 0.0, False
        x, P = sm
        return float(x[E.V]), float(x[E.W]), math.sqrt(max(float(P[E.V, E.V]), 0.0)), True

    def camera_silent(self, silent_s=None):
        """No road frame for `camera_silent_s` (silent_s: another limit, the shedding's)."""
        return self.last_frame_t is None or self.now - self.last_frame_t > (self.cfg["camera_silent_s"] if silent_s is None
                                                                             else silent_s)

    # ---- output --------------------------------------------------------------------------------------
    def state(self, ts_mono_ns, ts_real_ns=None):
        if self.now is not None:
            ex = False
            for p in self.pairs.values():
                ex |= p.expire(self.now, self.cfg["cusum_expire_s"])
            if ex:
                self._isolate()
        return output.ego_state(self, ts_mono_ns, ts_real_ns)

    def on_road(self, road):
        """Feed a `road` message and return the `ego_state` for its frame time (None without a time stamp)."""
        self.on_message(road)
        ts = road.get("ts_mono_ns")
        if not isinstance(ts, int):
            return None
        self.last_frame_t = ts / NS
        return self.state(ts, road.get("ts_real_ns"))

    def frame(self, road):
        """One road frame through the whole box: (`ego_state`, `tracks`, `lead`)."""
        es = self.on_road(road)
        if es is None:
            return None, None, None
        if self.objects is None:
            return es, None, None
        tr, ld = self.objects.frame(self, road, es)
        return es, tr, ld

    def tick(self, ts_mono_ns, ts_real_ns=None):
        """Outputs at a time without a road frame (the camera is silent): (`ego_state`, `tracks`, `lead`)."""
        es = self.state(ts_mono_ns, ts_real_ns)
        if self.objects is None:
            return es, None, None
        tr, ld = self.objects.frame(self, None, es)
        return es, tr, ld

    # ---- L43-V: the feeder's `reset` (vehicle input API 5.3). One method, appended; nothing above changed. -------
    def new_position_source(self, why):
        """Forget the position (a host's `reset`: a synthetic drive ended; the receiver was swapped, see the receiver
        source): the input so far must not live
        on as the car's position. Dropped: the local frame (origin, anchor), position, heading and altitude with
        their covariance, the states and memories of the absolute sources (receiver delay and correlated error, the
        map's lane offset, the receiver's track), their monitors and arrival history. Kept: the motion (speed,
        yaw rate, accelerations, grade), every calibration state of the car's own sensors and of the cameras, the
        faults, the object layer, the odometer. Position comes back with the next usable fix (a new frame id)."""
        absolute = [s for s in self.specs if s.group in ("gnss", "map") or s.family == "gnss"]
        x0, P0 = self.model.initial()
        drop = [E.PE, E.PN, E.PSI, E.Z] + [i for s in absolute for i in s.ix.values()]
        l = self.ekf.latest()
        if l is None:
            x, P = self.ekf.x0, self.ekf.P0
        else:
            t, x, P = l
            x, P = x.copy(), P.copy()
        for i in drop:
            x[i] = x0[i]
            P[i, :] = 0.0
            P[:, i] = 0.0
            P[i, i] = P0[i, i]
        if l is not None:
            self.ekf.rebase(t, x, P)
        self._psi_set = True
        self.origin = None
        self.anchored = False
        self._anchor_first = None
        self._lost = False
        self._pos_high_t = None
        self.abs_latest = None
        self.frame_id += 1
        groups = {s.group for s in absolute}
        for s in absolute:
            self.ctx[s.id].mem = {}
        for g in groups:
            self.groups[g].reset_data()
        for k, m in self.nis.items():
            if k[0] in groups or k[1] in ("pos", "heading", "alt", "map_cross", "map_heading"):
                m.reset_data()
        self.ekf.set_quarantine(k for k in self.ekf.quarantine if k[0] not in groups
                                and k[1] not in ("pos", "heading", "alt", "map_cross", "map_heading"))
        self.fdi.event("position", "reset", None, "position forgotten and anchored anew (%s): position, heading and the "
                       "receiver's states dropped, calibration of the car's sensors kept" % (why or "requested"),
                       quantity="position")
        self._cache()
