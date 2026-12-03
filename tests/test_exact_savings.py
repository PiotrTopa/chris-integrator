"""Savings that must not change a number (lane L50): each replaces a walk or a sort by bookkeeping, and is
held here against the plain form it replaced."""
import bisect
import collections
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chris_integrator.core import ekf as K  # noqa: E402
from chris_integrator.core.monitors import NisMonitor  # noqa: E402
from chris_integrator.core.registry import all_fin, fin  # noqa: E402
from chris_integrator.trackers.speedlimit import SpeedLimit  # noqa: E402


def _near_walk(f, T, window_s, kinds=None, reach_s=1.0):
    """Filter.near as it was: every applied row of every entry in reach."""
    reach = max(window_s, reach_s)
    lo, hi = bisect.bisect_left(f.times, T - reach), bisect.bisect_right(f.times, T + reach)
    age, srcs = None, set()
    for e in f.entries[lo:hi]:
        d = abs(e.t - T)
        for r in e.rows:
            if not r.used:
                continue
            if kinds is None or r.q in kinds:
                if d <= window_s:
                    srcs.add(r.src)
                if age is None or d < age:
                    age = d
    for tt, q, src in f.carry:
        d = abs(tt - T)
        if d <= reach and (kinds is None or q in kinds) and q != "pos":
            if d <= window_s:
                srcs.add(src)
            if age is None or d < age:
                age = d
    return age, sorted(srcs)


def test_near_is_the_walk_over_every_row():
    rng = random.Random(5)
    checked = 0
    for _ in range(1500):
        f = K.Filter.__new__(K.Filter)
        f.entries, f.times, f.carry = [], [], []
        t = 100.0
        dense = rng.choice([0.05, 0.9])
        for _ in range(rng.randrange(0, 300)):
            t += rng.choice([0.0101, 0.02, 0.05, 0.3, 1.0, 0.6, 2.5]) if rng.random() < 0.3 else rng.uniform(0.005, 0.03)
            e = K.Entry(t)
            for _ in range(rng.choice([0, 1, 2, 3])):
                r = K.Row(rng.choice(["speed", "yaw_rate", "pos", "heading", "accel"]), 0.0, 1.0, None, rng.choice("abc"), "g")
                r.used = rng.random() < dense
                e.rows.append(r)
            e.usedq = tuple((r.q, r.src) for r in e.rows if r.used)      # what `_run` leaves
            f.entries.append(e)
            f.times.append(t)
        if rng.random() < 0.3:
            f.carry = [(100.0 + rng.uniform(0, 5), rng.choice(["speed", "pos"]), "z") for _ in range(3)]
        for _ in range(10):
            T = rng.choice(f.times) if f.times and rng.random() < 0.5 else 100.0 + rng.uniform(-2, t - 98.0)
            if f.times and rng.random() < 0.3:
                T = rng.choice(f.times) + rng.choice([0.3, -0.3, 1.0, -1.0, 1.6, -1.6])       # on the window's edge
            w = rng.choice([0.3, 0.3, 1.6, 3.9])
            kinds = rng.choice([None, ("speed",), ("pos",), ("pos", "heading"), ("yaw_rate", "accel")])
            reach = rng.choice([1.01, 1e9, 0.1])
            assert f.near(T, w, kinds, reach) == _near_walk(f, T, w, kinds, reach)
            checked += 1
    assert checked == 15000


def test_innovation_monitor_median_is_the_sorted_median():
    """The window's value, at every evaluation (five times a second), is statistics.median of the window over the
    expected median: from the ordered copy kept as samples come and go, from statistics.median while a NaN is in."""
    cfg = dict(window_s=8.0, max_n=80, min_n=8, fire=6.0, recover=3.0)
    rng = random.Random(1)
    evaluated = 0
    for _ in range(200):
        m = NisMonitor("g", "q", cfg)
        ref = collections.deque(maxlen=80)
        t, t_eval = 0.0, -1e18
        for _ in range(1500):
            t += rng.choice([0.01, 0.05, 0.2, 1.0, 3.0, 9.0]) if rng.random() < 0.9 else 0.0
            d = rng.choice([rng.random() * 5, 0.0, float("nan") if rng.random() < 0.02 else 1.0, rng.random()])
            m.offer(t, d)
            ref.append((t, d))
            while ref and ref[0][0] < t - 8.0:
                ref.popleft()
            assert m.n == len(ref)
            if len(ref) >= 8 and (t - t_eval >= 0.2 or t < t_eval):
                t_eval = t
                a, b = m.value, statistics.median(d for _, d in ref) / m.MED
                assert a == b or (a != a and b != b)
                evaluated += 1
            if rng.random() < 0.001:
                m.reset_data()
                ref.clear()
    assert evaluated > 15000


def test_turn_window_extremes_are_max_and_min_of_the_window():
    rng = random.Random(2)
    for trial in range(40):
        s = SpeedLimit()
        ts = 10 ** 12
        v = 10.0
        for i in range(1500):
            ts += int(rng.uniform(0.03, 0.2) * 1e9)
            if rng.random() < 0.02:
                v = rng.choice([0.0, 0.0, 3.0, 15.0, 30.0])              # a standing car: the window grows
            es = {"speed": {"value": v, "valid": rng.random() < 0.97, "sources": ["vehicle.speed"]},
                  "yaw_rate": {"value": rng.gauss(0.0, 0.2), "valid": rng.random() < 0.95}}
            s.on_message({"type": "road", "ts_mono_ns": ts, "seq": i}, es)
            span = s.heading_span()
            if len(s.heading) < 2:
                assert span is None
            else:
                yaws = [y for _, y in s.heading]
                assert span == (max(yaws), min(yaws)), (trial, i)
    s = SpeedLimit()
    s.heading.extend([(0.0, 1.0), (1.0, -2.0), (2.0, 5.0)])              # a window not filled through on_message
    assert s.heading_span() == (5.0, -2.0)


def test_all_fin_is_fin_of_every_element():
    rng = random.Random(3)
    pool = [1.5, 0, -3, 2 ** 70, True, None, "1", float("nan"), float("inf"), -0.0, 1e308, [], 3.25]
    for _ in range(20000):
        seq = [rng.choice(pool) if rng.random() < 0.15 else rng.uniform(-9, 9) for _ in range(rng.randrange(0, 12))]
        assert all_fin(seq) == all(fin(v) for v in seq), seq
    assert all_fin([]) and all_fin((1.0, 2)) and not all_fin([math.inf])


def _same(a, b):
    """Equal as the outputs see them: the same value and sign, NaN as NaN, None as None."""
    if isinstance(a, float) and isinstance(b, float):
        return (a != a and b != b) or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))
    return a == b and type(a) is type(b)


def test_pair_fire_window_is_the_sorted_window():
    """monitors.Pair keeps its fire window's two value columns in sorted order as samples come and go; its stats,
    verdicts and reports, after every sample, are those of the pair that takes win.last and sorts it (the form it
    replaced, still the path when the evidence clock is not finite): ties of equal values of both zero signs,
    NaN in and out of the window, steps capped by max_step_s, clocks that stand or go back, resets."""
    from chris_integrator.core.integrator import DEFAULT_CFG as DEFAULTS
    from chris_integrator.core.monitors import Pair, Series
    rng = random.Random(7)
    cfgs = [dict(DEFAULTS["pair"], **DEFAULTS["pair_quantity"]["speed"]),
            dict(DEFAULTS["pair"], **DEFAULTS["pair_quantity"]["yaw_rate"]),
            dict(DEFAULTS["witness"]),
            dict(DEFAULTS["pair"], min_evidence=0.5, fire_window_s=12.0, recover_window_s=6.0, min_n=5)]
    samples = 0
    for trial in range(160):
        cfg = dict(rng.choice(cfgs))
        if rng.random() < 0.3:
            cfg["z_bad"] = rng.choice([0.5, 1.0])
        new, old = Pair("a", "b", "q", cfg), Pair("a", "b", "q", cfg)
        old._fire_ok = False                     # the plain form: win.last and two sorts at every evaluation
        ref = Series()
        t = 100.0
        scale = rng.choice([1.0, 5.0, 0.1])
        for i in range(rng.randrange(50, 600)):
            t += rng.choice([0.02, 0.05, 0.1, 0.0, 0.3, 1.0, 4.0, -0.5]) if rng.random() < 0.3 else rng.uniform(0.01, 0.06)
            u = rng.random()
            if u < 0.15:
                v = rng.choice([0.0, -0.0, 0, 1.0, -1.0, 5.0])
            elif u < 0.1525:
                v = float("nan")
            else:
                v = round(rng.gauss(10.0, 3.0) * scale, rng.choice([1, 2, 6]))
            rv = rng.choice([v, -0.0 if v == 0 else v, v * rng.choice([1.0, 1.1, 0.5, -1.0]), round(v + rng.gauss(0, 0.5), 1)])
            if rng.random() < 0.0015:
                rv = float("nan")
            ref.add(t, rv, 0.3)
            now = t + rng.choice([0.0, 0.0, 2.0])
            sd = rng.choice([0.2, 0.5])
            assert new.offer(t, v, sd, ref, now) == old.offer(t, v, sd, ref, now)
            assert set(new.stats) == set(old.stats)
            for k in new.stats:
                assert _same(new.stats[k], old.stats[k]), (trial, i, k, new.stats[k], old.stats[k])
            assert (new.verdict, new.suspect, new.by_cusum, new.changed_t) == (old.verdict, old.suspect, old.by_cusum, old.changed_t)
            assert json.dumps(new.report(), sort_keys=True) == json.dumps(old.report(), sort_keys=True)
            samples += 1
            if rng.random() < 0.004:
                new.reset_data()
                old.reset_data()
    assert samples > 40000


def _fps_walk(q, now, window=2.0):
    """Mixer.fps as it was: a walk from the newest arrival until the window ends."""
    if not q:
        return 0.0
    n, first = 0, None
    for t in reversed(q):
        if now - t > window:
            break
        n += 1
        first = t
    if n < 2:
        return 0.0
    span = now - first
    return round((n - 1) / span, 2) if span > 0 else 0.0


def test_mixer_fps_is_the_walk_over_the_arrivals():
    """Mixer.fps finds the first arrival within the window by bisection when more than a few are in it: the same
    count and the same first arrival as the walk, over arrivals in time order (equal stamps, rounded stamps,
    gaps, a full deque) and windows of any size, the window's edge included."""
    from chris_integrator.mixer.mixer import Mixer

    class Clock:
        replay, t = True, 0.0

        def now(self):
            return self.t

        def on_message(self, msg):
            pass

    rng = random.Random(11)
    clock = Clock()
    m = Mixer(clock)
    checked = 0
    for _ in range(4000):
        q = m.arrivals["s"]
        q.clear()
        t = rng.uniform(0.0, 1e5)
        hz = rng.choice([3.0, 10.0, 20.0, 30.0, 100.0])
        for _ in range(rng.randrange(0, 320)):
            t += rng.choice([0.0, 1.0 / hz, rng.uniform(0.0, 3.0)]) if rng.random() < 0.2 else rng.uniform(0.7, 1.3) / hz
            if rng.random() < 0.5 and round(t, 3) >= (q[-1] if q else 0.0):
                t = round(t, 3)
            q.append(t)
        for _ in range(5):
            clock.t = t + rng.choice([0.0, 0.0, 0.01, 1.0, 2.0, 5.0])
            w = rng.choice([2.0, 2.0, 0.5, 10.0, 0.0])
            if q and rng.random() < 0.3:
                clock.t = rng.choice(list(q)) + w            # an arrival exactly on the window's edge
            assert _same(m.fps("s", w), _fps_walk(q, clock.t, w))
            checked += 1
    assert m.fps("none") == 0.0
    assert checked == 20000


def test_dist_lags_kept_answers_are_the_answers_asked_again():
    """Lane COST2: a step's distances at the lags (`Integrator.dist_lags`) kept while its token says they are
    final (`dist_lags_final`) are what `dist_between` gives when asked again, as notes are added at the end and
    dropped at the front."""
    from chris_integrator.core.integrator import Integrator
    rng = random.Random(11)
    kept_used = 0
    for _ in range(40):
        I = Integrator.__new__(Integrator)
        I._yaw_t, I._yaw_c = [], []
        t, cum, seg, dist = 50.0, 0.0, 0, 0.0

        def grow(n):
            nonlocal t, cum, seg, dist
            for _ in range(n):
                t += rng.choice([0.01, 0.02, 0.05, 0.7])
                if rng.random() < 0.02:
                    seg += 1
                else:
                    dist += rng.uniform(-0.1, 0.6)
                    cum += rng.uniform(-0.01, 0.01)
                I._yaw_t.append(t)
                I._yaw_c.append((cum, seg, dist))
        grow(rng.randrange(1, 600))
        kept = []
        for _ in range(30):
            for _ in range(8):
                b = rng.uniform(I._yaw_t[0] - 1.0, I._yaw_t[-1] + 1.0)
                a = b - rng.uniform(0.2, 2.5)
                step, n = rng.choice([0.5, 0.25]), rng.choice([1, 5, 21])
                ds, token = I.dist_lags(a, b, step, n)
                assert ds == [I.dist_between(a - k * step, b - k * step) for k in range(n)]
                if token is not None:
                    kept.append((a, b, step, n, ds, token))
            grow(rng.randrange(0, 80))
            if rng.random() < 0.4 and len(I._yaw_t) > 3:
                cut = rng.randrange(1, len(I._yaw_t) - 1)
                del I._yaw_t[:cut], I._yaw_c[:cut]
            if rng.random() < 0.1:                       # the notes started anew: nothing kept is final
                I._yaw_t, I._yaw_c = [I._yaw_t[-1]], [I._yaw_c[-1]]
                grow(5)
            for a, b, step, n, ds, token in kept:
                if I.dist_lags_final(token):
                    kept_used += 1
                    assert ds == [I.dist_between(a - k * step, b - k * step) for k in range(n)]
    assert kept_used > 2000


def test_near_many_is_near_asked_once_per_query():
    """Lane COST2: `Filter.near_many` (one walk, each distinct set of applied rows followed once) against the walk
    over every row, per query; entries whose `usedq` is a tuple (what the filter pass leaves) and a list."""
    rng = random.Random(8)
    qs = ["speed", "yaw_rate", "pos", "heading", "accel", "standstill"]
    for _ in range(600):
        f = K.Filter.__new__(K.Filter)
        f.entries, f.times, f.carry = [], [], []
        t = 100.0
        dense = rng.choice([0.05, 0.9])
        for _ in range(rng.randrange(0, 200)):
            t += rng.choice([0.0101, 0.02, 0.05, 0.3, 1.0, 0.6, 2.5]) if rng.random() < 0.3 else rng.uniform(0.005, 0.03)
            e = K.Entry(t)
            for _ in range(rng.choice([0, 1, 2, 3])):
                r = K.Row(rng.choice(qs), 0.0, 1.0, None, rng.choice("abc"), "g")
                r.used = rng.random() < dense
                e.rows.append(r)
            e.usedq = tuple((r.q, r.src) for r in e.rows if r.used)
            if rng.random() < 0.1:
                e.usedq = list(e.usedq)
            f.entries.append(e)
            f.times.append(t)
        if rng.random() < 0.3:
            f.carry = [(100.0 + rng.uniform(0.0, 5.0), rng.choice(qs), rng.choice("abc")) for _ in range(rng.randrange(0, 6))]
        for _ in range(6):
            T = rng.uniform(99.0, t + 2.0)
            w = rng.choice([0.0, 0.05, 0.3, 2.0])
            reach = rng.choice([0.2, 1.0, 1e9])
            kinds_seq = tuple(rng.choice([None, ("speed", "standstill"), ("pos",), ("pos", "heading"), ("nothing",)])
                              for _ in range(rng.randrange(1, 4)))
            assert f.near_many(T, w, kinds_seq, reach) == [_near_walk(f, T, w, k, reach) for k in kinds_seq]


def test_radar_look_is_the_arrays_indexed():
    """Lane COST2: `Tracker.look` in one native call (`radar_look`) gives what indexing the table and the state
    array gave: the objects' primary rows, their rows of the table up to the predictions written down, the starts
    of their records."""
    import numpy as np
    from chris_integrator.native import radar as NR
    from chris_integrator.radar import tracker as TR
    rng = np.random.default_rng(3)
    for n_obj in (1, 3, 7, 8, 20):
        a = rng.normal(size=(40, TR.State(4, 4).a.shape[1]))
        tab = rng.normal(size=(25, TR.OTW))
        tab[:, TR.OT_SLOT] = rng.integers(0, 40, size=25)
        tab[3, TR.OT_SLOT] = -2.0                        # (numpy reads a negative row from the end)
        a[5, TR._MO] = float("nan")
        hs = [int(h) for h in rng.integers(0, 25, size=n_obj)] + [3]
        slots, tb, rec = NR.radar_look(a, tab, hs)
        want_tb = [tab[h, :TR.OT_NCHK].tolist() for h in hs]
        want_slots = [int(r[TR.OT_SLOT]) for r in want_tb]
        assert slots == want_slots and all(type(k) is int for k in slots)
        assert repr(tb) == repr(want_tb)
        assert repr(rec) == repr([a[k, TR._MO:TR._MO + TR.M_RANGE_T + 1].tolist() for k in want_slots])
        t2 = tab[hs, :TR.OT_NCHK]                        # (the form for eight objects and more)
        assert slots == t2[:, TR.OT_SLOT].astype(np.intp).tolist() and repr(tb) == repr(t2.tolist())
    assert NR.radar_look(a, tab, []) == ([], [], [])


def test_near_many_remembers_the_walk_before_its_window_through_passes_and_pruning():
    """Lane COST3: with the whole buffer in reach `near_many` keeps what its walk before the window found and
    looks only at the entries that have left the window since. A buffer that lives as the filter's does (entries
    appended, a pass that rewrites the rows applied from some entry on, entries inserted in the past, the oldest
    pruned), asked after every change: the walk over every row, every time."""
    rng = random.Random(11)
    qs = ["speed", "yaw_rate", "pos", "heading", "accel"]
    asked = used = 0
    for _ in range(120):
        f = K.Filter.__new__(K.Filter)
        f.entries, f.times, f.carry = [], [], []
        t = 100.0
        p_pos = rng.choice([0.0, 0.02, 0.3])                # a receiver that is absent, rare, usual

        def rows(e):
            e.rows = []
            for _ in range(rng.choice([0, 1, 2, 3])):
                r = K.Row(rng.choice(qs[:2] + qs[4:]) if rng.random() >= p_pos else rng.choice(qs[2:4]), 0.0, 1.0, None,
                          rng.choice("abc"), "g")
                r.used = rng.random() < 0.8
                e.rows.append(r)
            e.usedq = tuple((r.q, r.src) for r in e.rows if r.used)

        for step in range(300):
            what = rng.random()
            if what < 0.70 or not f.entries:                # a new sample at the end, passed
                t += rng.uniform(0.005, 0.05)
                e = K.Entry(t)
                f.entries.append(e)
                f.times.append(t)
                f._touched(len(f.entries) - 1)
                rows(e)
            elif what < 0.80:                               # a late row: the pass runs again from an older entry
                i = rng.randrange(len(f.entries))
                f._touched(i)
                for e in f.entries[i:]:
                    rows(e)
            elif what < 0.88:                               # a late sample between two entries
                i = rng.randrange(1, len(f.entries)) if len(f.entries) > 1 else 0
                tn = 0.5 * (f.times[i - 1] + f.times[i]) if i else f.times[0] - 0.01
                e = K.Entry(tn)
                f.entries.insert(i, e)
                f.times.insert(i, tn)
                f._touched(i)
                for e in f.entries[i:]:
                    rows(e)
            elif what < 0.95:                               # the oldest leave the buffer
                n = rng.randrange(0, max(1, len(f.entries) // 3))
                del f.entries[:n], f.times[:n]
            else:                                           # a restart of the buffer
                f.entries, f.times, f._tail = [], [], {}
                continue
            if not f.entries:
                continue
            T = f.times[-1] if rng.random() < 0.8 else rng.uniform(f.times[0] - 1.0, f.times[-1] + 1.0)
            w = rng.choice([0.3, 1.6, 0.05])
            kinds_seq = (("pos",), ("pos", "heading")) if rng.random() < 0.7 else (None, ("speed",), ("heading",))
            had = dict(f.__dict__.get("_tail") or {})
            assert f.near_many(T, w, kinds_seq, 1e9) == [_near_walk(f, T, w, k, 1e9) for k in kinds_seq]
            asked += 1
            used += bool(had)
    assert asked > 20000 and used > 10000
