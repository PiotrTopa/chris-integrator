#!/usr/bin/env python3
"""A first look at the driver in a directory of driver-log drives (docs/DRIVER_LOG.md): is the table fit for
learning how this driver drives? Evidence, not a product.

    tools/driverlog_look.py DRIVES_DIR --out OUT_DIR [--front 2.1]

Writes OUT_DIR/look.json (every number below) and PNG plots:

    gap_by_speed.png      time gap to the lead's bumper while following, by speed band
    approach.png          approaches to a standing lead: speed against distance, the deceleration asked and used
    launch.png            starts from rest, behind a lead and alone: speed against time; the delay after the lead
    envelope.png          acceleration against speed (percentiles), jerk, longitudinal against lateral
    speed_vs_limit.png    free speed against the limit in force, by limit
    follow_fit.png        a car-following law (IDM) fitted to the driver in closed loop behind the recorded lead,
                          against the stack's default law; scored on drives it was not fitted on

Needs numpy, scipy and matplotlib (a workstation; nothing here runs on the car). `--front`: metres from the camera
to the front bumper (the distance columns are from the camera)."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chris_integrator.driverlog.load import drives, load       # noqa: E402

BANDS = ((2, 5), (5, 8), (8, 11), (11, 14), (14, 18), (18, 30))


def smooth(x, n):
    """Centred moving average over n samples, NaN-aware."""
    k = np.ones(n)
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    return np.where(den >= max(1, n // 2), num / np.maximum(den, 1), np.nan)


def load_all(base):
    out = []
    for d in drives(base):
        L = load(d, numpy=True)
        c = L["columns"]
        if len(c.get("t", ())) < 100:
            continue
        t = c["t"]
        # acceleration of the car along the road: the estimator's, smoothed over 0.5 s; jerk from it over 1 s
        a = smooth(c["a_est"], 5)
        dt = np.gradient(t)
        j = smooth(np.gradient(smooth(c["a_est"], 7), t), 5)
        c["a"], c["j"], c["dt"] = a, np.where(dt < 0.5, j, np.nan), np.clip(dt, 0, 1.0)
        c["good"] = (c["ok"] == 1) & (c["cal"] != 3) & (c["cal"] != 4) & (c["gear"] == 3)
        out.append({"name": os.path.basename(d), "c": c, "meta": L["meta"], "events": L["events"]})
    return out


def pct(x, qs=(10, 25, 50, 75, 90)):
    x = x[np.isfinite(x)]
    return None if len(x) < 5 else [round(float(v), 3) for v in np.percentile(x, qs)]


def episodes(mask, t, min_s=0.0, gap=0.35):
    """[(i0, i1)] of runs where mask holds (rows no further apart than `gap` s)."""
    out = []
    i0 = None
    for i in range(len(mask)):
        if mask[i] and (i0 is None or t[i] - t[i - 1] <= gap):
            if i0 is None:
                i0 = i
        else:
            if i0 is not None and t[i - 1] - t[i0] >= min_s:
                out.append((i0, i - 1))
            i0 = i if mask[i] else None
    if i0 is not None and t[-1] - t[i0] >= min_s:
        out.append((i0, len(mask) - 1))
    return out


# ---- the car-following law -------------------------------------------------------------------------------------
def idm(p, v, s, dv, v0):
    """IDM acceleration. p = (T, s0, a, b); dv = v - v_lead (closing positive); s = bumper gap; v0 desired speed."""
    T, s0, a, b = p
    ss = s0 + np.maximum(0.0, v * T + v * dv / (2.0 * np.sqrt(a * b)))
    return a * (1.0 - (v / np.maximum(v0, 1.0)) ** 4 - (ss / np.maximum(s, 0.5)) ** 2)


def rms(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x))) if len(x) else None


def sim_gap(p, t, v_ego0, s0, v_lead, v0):
    """Closed loop: the law drives the car behind the recorded lead. Returns the simulated gap and speed."""
    s, v = s0, v_ego0
    S, V = [s], [v]
    for k in range(1, len(t)):
        dt = min(0.5, t[k] - t[k - 1])
        a = float(np.clip(idm(p, v, s, v - v_lead[k - 1], v0[k - 1]), -6, 4))
        v_new = max(0.0, v + a * dt)
        s += (v_lead[k - 1] - 0.5 * (v + v_new)) * dt
        v = v_new
        S.append(s)
        V.append(v)
    return np.array(S), np.array(V)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drives")
    ap.add_argument("--out", required=True)
    ap.add_argument("--front", type=float, default=2.1)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    D = load_all(a.drives)
    R = {"drives": len(D)}
    INK, MUTED, C1, C2, C3 = "#1f2933", "#7b8794", "#2f6fb0", "#c2571a", "#3a8f5c"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 130,
                         "axes.grid": True, "grid.color": "#e4e7eb", "grid.linewidth": 0.6})

    # ---- what there is --------------------------------------------------------------------------------------
    tot = {k: 0.0 for k in ("duration_s", "moving_s", "distance_m", "with_lead_s", "day_s", "dusk_s", "night_s", "rain_s", "cruise_s")}
    rows = 0
    ev = {}
    per = []
    for d in D:
        dr = d["meta"]["drive"]
        for k in tot:
            tot[k] += dr.get(k) or 0.0
        rows += dr["rows"]
        for k, n in dr["events"].items():
            ev[k] = ev.get(k, 0) + n
        c = d["c"]
        mv = np.abs(np.nan_to_num(c["v"])) > 0.3
        per.append({"drive": d["name"], "start": dr["start"], "min": round(dr["duration_s"] / 60, 1), "km": round(dr["distance_m"] / 1000, 2),
                    "moving_min": round(dr["moving_s"] / 60, 1), "lead_min": round(dr["with_lead_s"] / 60, 1),
                    "light": max(("day", "dusk", "night"), key=lambda k: dr[k + "_s"]),
                    "invalid_share": round(float(np.sum(c["dt"][mv & (c["ok"] != 1)]) / max(1e-9, np.sum(c["dt"][mv]))), 3),
                    "cal_moved_share": round(float(np.sum(c["dt"][mv & ((c["cal"] == 3) | (c["cal"] == 4))]) / max(1e-9, np.sum(c["dt"][mv]))), 3),
                    "v_max_kmh": round(dr["v_max_mps"] * 3.6)})
    R["total"] = {"hours": round(tot["duration_s"] / 3600, 2), "moving_hours": round(tot["moving_s"] / 3600, 2),
                  "km": round(tot["distance_m"] / 1000, 1), "with_lead_hours": round(tot["with_lead_s"] / 3600, 2),
                  "moving_day_h": round(tot["day_s"] / 3600, 2), "moving_dusk_h": round(tot["dusk_s"] / 3600, 2),
                  "moving_night_h": round(tot["night_s"] / 3600, 2), "rain_h": round(tot["rain_s"] / 3600, 2),
                  "cruise_h": round(tot["cruise_s"] / 3600, 3), "rows": rows, "events": ev}
    R["per_drive"] = per
    cat = lambda k: np.concatenate([d["c"][k] for d in D])                    # noqa: E731
    v, acc, jerk, dt, good = cat("v"), cat("a"), cat("j"), cat("dt"), cat("good")
    lead, ld, lvrel, lv, la = cat("lead") == 1, cat("lead_d") - a.front, cat("lead_vrel"), cat("lead_v"), cat("lead_a")
    limit, built = cat("limit"), cat("built")
    moving = np.isfinite(v) & (v > 0.5)
    speed_h = {"%d-%d" % b: round(float(np.sum(dt[np.isfinite(v) & (v >= b[0]) & (v < b[1])]) / 3600), 3) for b in ((0.5, 2),) + BANDS}
    R["hours_by_speed_mps"] = speed_h

    # ---- time gap while following ----------------------------------------------------------------------------
    thw = ld / np.maximum(v, 0.1)
    # steady following: closing or opening by less than 1 m/s, hardly accelerating, a time gap under 3.5 s (beyond
    # that the vehicle ahead is in sight, not followed)
    fol = good & lead & moving & (v > 2) & (np.abs(lvrel) < 1.0) & (np.abs(acc) < 0.8) & (ld > 0.5) & (ld < 80) & (thw < 3.5)
    R["gap"] = {"rows": int(fol.sum()), "hours": round(float(dt[fol].sum() / 3600), 3), "thw_all": pct(thw[fol]), "by_speed": {}}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    data, labels = [], []
    for b in BANDS:
        m = fol & (v >= b[0]) & (v < b[1])
        R["gap"]["by_speed"]["%d-%d" % b] = {"s": round(float(dt[m].sum()), 1), "thw": pct(thw[m]), "gap_m": pct(ld[m])}
        if m.sum() >= 30:
            data.append(thw[m])
            labels.append("%d-%d\n%.0f s" % (b[0] * 3.6, b[1] * 3.6, dt[m].sum()))
    ax[0].boxplot(data, tick_labels=labels, showfliers=False, whis=(10, 90), medianprops={"color": C2},
                  boxprops={"color": C1}, whiskerprops={"color": C1}, capprops={"color": C1})
    ax[0].set_ylabel("time gap to the lead's bumper (s)")
    ax[0].set_xlabel("own speed (km/h); seconds of steady following")
    ax[0].set_title("Time gap while following (box 25-75 %, whiskers 10-90 %)")
    ax[0].set_ylim(0, 4)
    ax[1].scatter(v[fol] * 3.6, ld[fol], s=2, color=C1, alpha=0.15, linewidths=0)
    xs = np.linspace(2, max(20, np.nanmax(v[fol]) if fol.any() else 20), 30)
    if fol.sum() > 50:
        A = np.vstack([np.ones(fol.sum()), v[fol]]).T
        k = np.linalg.lstsq(A, ld[fol], rcond=None)[0]
        R["gap"]["line"] = {"s0_m": round(float(k[0]), 2), "T_s": round(float(k[1]), 2)}
        ax[1].plot(xs * 3.6, k[0] + k[1] * xs, color=C2, lw=1.5, label="this driver: %.1f m + %.2f s x v" % (k[0], k[1]))
    ax[1].plot(xs * 3.6, 2.0 + 1.4 * xs, color=MUTED, lw=1.2, ls="--", label="the stack's default law: 2 m + 1.4 s x v")
    ax[1].set_xlabel("own speed (km/h)")
    ax[1].set_ylabel("gap to the lead's bumper (m)")
    ax[1].set_title("Gap kept against speed")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_ylim(0, 60)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "gap_by_speed.png"))
    plt.close(fig)

    # ---- approaches to a standing lead -----------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    app = []
    for d in D:
        c = d["c"]
        t, vv, dd = c["t"], c["v"], c["lead_d"] - a.front
        m = c["good"] & (c["lead"] == 1) & (c["lead_v"] < 0.7) & np.isfinite(vv) & (vv > 0.3) & np.isfinite(dd)
        for i0, i1 in episodes(m, t, min_s=2.0):
            if vv[i0] < 3.0 or vv[i1] > 1.5 or dd[i0] < 6.0:
                continue                                     # an approach: from 11 km/h or more down to (nearly) rest
            s = slice(i0, i1 + 1)
            aa = c["a"][s]
            brk = np.flatnonzero(c["brk"][s] == 1)
            k_b = int(brk[0]) if len(brk) and brk[0] > 0 else None       # pressed inside the episode, not before it
            need = vv[s] ** 2 / (2 * np.maximum(dd[s] - 2.0, 0.3))          # to stop 2 m short
            j = int(np.nanargmin(aa)) if np.isfinite(aa).any() else 0
            rec = {"drive": d["name"], "t": round(float(t[i0]), 1), "v0": round(float(vv[i0]), 2), "d0": round(float(dd[i0]), 1),
                   "a_min": round(float(np.nanmin(aa)), 2), "a_mean": round(float(np.nanmean(aa)), 2),
                   "d_at_a_min": round(float(dd[s][j]), 1), "end_gap": round(float(dd[i1]), 1),
                   "brake_v": None if k_b is None else round(float(vv[s][k_b]), 2),
                   "brake_d": None if k_b is None else round(float(dd[s][k_b]), 1),
                   "brake_ttc": None if k_b is None or vv[s][k_b] < 0.5 else round(float(dd[s][k_b] / vv[s][k_b]), 2),
                   "need_at_brake": None if k_b is None else round(float(need[k_b]), 2),
                   "night": bool(np.nanmedian(c["light"][s]) == 2)}
            app.append(rec)
            ax[0].plot(dd[s], vv[s] * 3.6, color=C1, lw=0.7, alpha=0.45)
            if k_b is not None:
                ax[0].plot(dd[s][k_b], vv[s][k_b] * 3.6, "o", ms=2.5, color=C2)
            ax[1].plot(dd[s], -aa, color=C1, lw=0.6, alpha=0.35)
    xs = np.linspace(1, 60, 60)
    for dec, ls in ((1.0, ":"), (2.0, "--")):
        ax[0].plot(xs, np.sqrt(2 * dec * np.maximum(xs - 2, 0)) * 3.6, color=MUTED, lw=1, ls=ls, label="constant %.0f m/s2 to 2 m" % dec)
    ax[0].set_xlim(0, 60)
    ax[0].set_xlabel("gap to the standing lead (m)")
    ax[0].set_ylabel("own speed (km/h)")
    ax[0].set_title("Approaches to a standing lead")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_xlim(0, 60)
    ax[1].set_ylim(-0.5, 4)
    ax[1].set_xlabel("gap to the standing lead (m)")
    ax[1].set_ylabel("deceleration (m/s2)")
    ax[1].set_title("Deceleration along the approach")
    if app:
        bv = np.array([r["brake_v"] or np.nan for r in app])
        bd = np.array([r["brake_d"] or np.nan for r in app])
        ok = np.isfinite(bv) & np.isfinite(bd)
        ax[2].scatter(bv[ok] * 3.6, bd[ok], s=14, color=C2)
        if ok.sum() >= 5:
            k = np.polyfit(bv[ok], bd[ok], 1)
            R["approach_brake_line"] = {"d_m_per_mps": round(float(k[0]), 2), "d0_m": round(float(k[1]), 1)}
            xx = np.linspace(0, np.nanmax(bv[ok]), 10)
            ax[2].plot(xx * 3.6, np.polyval(k, xx), color=C1, lw=1.2, label="%.1f m + %.2f s x v" % (k[1], k[0]))
            ax[2].legend(frameon=False, fontsize=8)
    ax[2].set_xlabel("speed when the brake is pressed (km/h)")
    ax[2].set_ylabel("gap then (m)")
    ax[2].set_title("Brake pressed while the lead is tracked (%d of %d)" % (int(np.sum([r["brake_v"] is not None for r in app])), len(app)))
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "approach.png"))
    plt.close(fig)
    R["approach"] = {"n": len(app), "a_min": pct(np.array([r["a_min"] for r in app])), "a_mean": pct(np.array([r["a_mean"] for r in app])),
                     "end_gap_m": pct(np.array([r["end_gap"] for r in app])),
                     "brake_ttc_s": pct(np.array([r["brake_ttc"] or np.nan for r in app])),
                     "need_at_brake_mps2": pct(np.array([r["need_at_brake"] or np.nan for r in app])), "episodes": app}

    # ---- starts from rest ------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    launches = []
    grid = np.arange(0, 8.01, 0.1)
    curves = {"lead": [], "alone": []}
    for d in D:
        c = d["c"]
        t, vv = c["t"], c["v"]
        for e in d["events"]:
            if e["kind"] != "start" or (e.get("stood_s") or 0) < 1.5:
                continue
            i = int(np.searchsorted(t, e["t"]))
            j = int(np.searchsorted(t, e["t"] + 8.0))
            if j - i < 40 or c["gear"][i] != 3:
                continue
            seg = slice(max(0, i - 1), j)
            ts, vs = t[seg] - t[max(0, i - 1)], vv[seg]
            if not np.all(np.isfinite(vs)) or np.nanmax(vs) < 3.0:
                continue                                     # a creep, not a start
            with_lead = bool(e.get("lead")) and (e.get("lead_d") or 99) - a.front < 12.0
            kind = "lead" if with_lead else "alone"
            vg = np.interp(grid, ts, vs)
            curves[kind].append(vg)
            a2 = (np.interp(2.0, ts, vs) - 0.0) / 2.0
            launches.append({"drive": d["name"], "t": e["t"], "kind": kind, "stood_s": e.get("stood_s"),
                             "lead_dep_s": e.get("lead_dep_s"), "lead_d": e.get("lead_d"),
                             "v1": round(float(np.interp(1.0, ts, vs)), 2), "v2": round(float(np.interp(2.0, ts, vs)), 2),
                             "v4": round(float(np.interp(4.0, ts, vs)), 2), "a_0_2": round(float(a2), 2),
                             "a_peak": round(float(np.nanmax(c["a"][seg])), 2), "tl": e.get("tl")})
            ax[0 if with_lead else 1].plot(grid, vg * 3.6, color=C1 if with_lead else C3, lw=0.6, alpha=0.35)
    for k, (kind, col) in enumerate((("lead", C1), ("alone", C3))):
        if curves[kind]:
            med = np.median(np.array(curves[kind]), axis=0)
            ax[k].plot(grid, med * 3.6, color=C2, lw=1.8, label="median of %d" % len(curves[kind]))
            ax[k].legend(frameon=False, fontsize=8)
        ax[k].set_xlabel("time since the car moved (s)")
        ax[k].set_ylabel("own speed (km/h)")
        ax[k].set_ylim(0, 60)
        ax[k].set_title("Starts behind a lead" if kind == "lead" else "Starts with nobody ahead (within 12 m)")
    dep = np.array([r["lead_dep_s"] for r in launches if r["kind"] == "lead" and r["lead_dep_s"] is not None])
    if len(dep):
        ax[2].hist(np.clip(dep, 0, 5), bins=np.arange(0, 5.25, 0.25), color=C1)
    ax[2].set_xlabel("delay: the lead moves -> the car moves (s)")
    ax[2].set_ylabel("starts")
    ax[2].set_title("How long after the lead")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "launch.png"))
    plt.close(fig)
    R["launch"] = {}
    for kind in ("lead", "alone"):
        L = [r for r in launches if r["kind"] == kind]
        R["launch"][kind] = {"n": len(L), "v_at_2s": pct(np.array([r["v2"] for r in L])), "v_at_4s": pct(np.array([r["v4"] for r in L])),
                             "a_0_2s": pct(np.array([r["a_0_2"] for r in L])), "a_peak": pct(np.array([r["a_peak"] for r in L]))}
    R["launch"]["delay_after_lead_s"] = pct(dep) if len(dep) else None
    R["launch"]["delay_n"] = int(len(dep))
    R["launch"]["episodes"] = launches

    # ---- envelopes ---------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    drv = cat("gear") == 3
    m = moving & drv & np.isfinite(acc)
    edges = np.array([0.5, 2, 4, 6, 8, 10, 12, 14, 16, 18, 22, 30])
    mid, P = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = m & (v >= lo) & (v < hi)
        if mm.sum() >= 100:
            mid.append(0.5 * (lo + hi) * 3.6)
            P.append(np.percentile(acc[mm], (1, 5, 50, 95, 99)))
    P = np.array(P)
    if len(P):
        ax[0].fill_between(mid, P[:, 0], P[:, 4], color=C1, alpha=0.18, label="1-99 %")
        ax[0].fill_between(mid, P[:, 1], P[:, 3], color=C1, alpha=0.35, label="5-95 %")
        ax[0].plot(mid, P[:, 2], color=C2, lw=1.2, label="median")
    ax[0].set_xlabel("own speed (km/h)")
    ax[0].set_ylabel("acceleration (m/s2)")
    ax[0].set_title("Acceleration envelope by speed")
    ax[0].legend(frameon=False, fontsize=8)
    mj = m & np.isfinite(jerk)
    ax[1].hist(np.clip(jerk[mj], -4, 4), bins=80, color=C1)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("jerk (m/s3)")
    ax[1].set_ylabel("samples")
    ax[1].set_title("Jerk")
    alat = v * cat("yaw_est")
    mg = m & np.isfinite(alat)
    ax[2].scatter(alat[mg], acc[mg], s=1.5, color=C1, alpha=0.08, linewidths=0)
    ax[2].set_xlabel("lateral acceleration v x yaw rate (m/s2, left positive)")
    ax[2].set_ylabel("longitudinal acceleration (m/s2)")
    ax[2].set_title("Longitudinal against lateral")
    ax[2].set_xlim(-4, 4)
    ax[2].set_ylim(-4, 4)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "envelope.png"))
    plt.close(fig)
    R["envelope"] = {"accel_pct_1_5_50_95_99": pct(acc[m], (1, 5, 50, 95, 99)), "jerk_pct_1_5_50_95_99": pct(jerk[mj], (1, 5, 50, 95, 99)),
                     "a_lat_abs_pct_50_90_99": pct(np.abs(alat[mg]), (50, 90, 99)),
                     "by_speed_kmh": {str(round(x)): [round(float(q), 2) for q in p] for x, p in zip(mid, P)},
                     "hard_brakes_beyond_3": ev.get("hard_brake", 0)}

    # ---- speed against the limit --------------------------------------------------------------------------------
    free = good & moving & drv & (~lead | (thw > 3.0)) & (np.abs(acc) < 0.5) & np.isfinite(limit) & (v > 0.5 * limit / 3.6)
    fig, ax = plt.subplots(1, 1, figsize=(6, 3.6))
    data, labels = [], []
    R["speed_vs_limit"] = {}
    for lim in sorted(set(limit[free].astype(int))):
        mm = free & (limit == lim)
        sec = float(dt[mm].sum())
        if sec < 20:
            continue
        ratio = v[mm] * 3.6 / lim
        R["speed_vs_limit"][str(lim)] = {"s": round(sec), "v_kmh": pct(v[mm] * 3.6), "ratio": pct(ratio),
                                         "built_share": round(float(np.nanmean(built[mm] == 1)), 2)}
        data.append(v[mm] * 3.6)
        labels.append("%d\n%.0f s" % (lim, sec))
        ax.plot([len(data) - 0.4, len(data) + 0.4], [lim, lim], color=C2, lw=1.5)
    if data:
        ax.boxplot(data, tick_labels=labels, showfliers=False, whis=(10, 90), medianprops={"color": INK},
                   boxprops={"color": C1}, whiskerprops={"color": C1}, capprops={"color": C1})
    ax.set_xlabel("limit in force as the stack holds it (km/h); seconds of free, steady driving")
    ax.set_ylabel("own speed, true (km/h)")
    ax.set_title("Free speed against the limit (orange: the limit)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "speed_vs_limit.png"))
    plt.close(fig)

    # ---- a car-following law fitted to the driver -----------------------------------------------------------------
    # Windows of following (the same lead, a time gap under 3.5 s or a crawl, 10-20 s each). The law is fitted
    # in closed loop: it drives the car behind the RECORDED lead from the window's first state, and the fit
    # makes its gap the driver's (relative error). Its one-step acceleration error is reported beside it.
    default = (1.4, 2.0, 1.5, 2.0, 1.1)
    names = ("T_s", "s0_m", "a_mps2", "b_mps2", "v0_over_limit")
    W = []
    for k, d in enumerate(D):
        c = d["c"]
        t = c["t"]
        gap = c["lead_d"] - a.front
        g = c["good"] & (c["lead"] == 1) & np.isfinite(c["v"]) & np.isfinite(c["lead_v"]) & np.isfinite(gap) & (gap > 0.3) \
            & (gap < 70) & np.isfinite(c["a"]) & ((gap < 3.5 * np.maximum(c["v"], 0.0)) | (c["v"] < 3.0))
        same = np.r_[True, np.diff(np.nan_to_num(c["lead_id"], nan=-1)) == 0]
        for i0, i1 in episodes(g & same, t, min_s=10.0):
            j = i0
            while j < i1:
                e = int(np.searchsorted(t, t[j] + 20.0))
                e = min(e, i1 + 1)
                if t[e - 1] - t[j] >= 10.0:
                    s = slice(j, e)
                    W.append({"drive": k, "t": t[s] - t[j], "v": c["v"][s], "gap": gap[s], "vl": np.maximum(c["lead_v"][s], 0.0),
                              "a": c["a"][s], "lim": np.where(np.isfinite(c["limit"][s]), c["limit"][s], 50.0) / 3.6,
                              "name": d["name"], "t0": float(t[j])})
                j = e

    def run(par, w):
        return sim_gap(par[:4], w["t"], w["v"][0], w["gap"][0], w["vl"], w["lim"] * par[4])

    def resid(par, ws):
        out = []
        for w in ws:
            S, V = run(par, w)
            out.append((S - w["gap"]) / np.maximum(w["gap"], 5.0))
        return np.concatenate(out)

    def fit(ws):
        from scipy.optimize import least_squares
        best = None
        for x0 in (default, (1.0, 3.0, 1.2, 2.5, 1.0), (2.0, 2.0, 1.0, 1.5, 0.9)):
            r = least_squares(resid, x0=x0, args=(ws,), bounds=((0.3, 0.5, 0.3, 0.5, 0.6), (3.5, 8.0, 4.0, 6.0, 1.6)),
                              loss="soft_l1", f_scale=0.3, diff_step=0.02, max_nfev=60)
            if best is None or r.cost < best.cost:
                best = r
        return best.x

    def score(par, ws):
        G, V, A = [], [], []
        for w in ws:
            S, Vs = run(par, w)
            G.append(S - w["gap"])
            V.append(Vs - w["v"])
            A.append(np.clip(idm(par[:4], w["v"], w["gap"], w["v"] - w["vl"], w["lim"] * par[4]), -6, 4) - w["a"])
        G, V, A = np.concatenate(G), np.concatenate(V), np.concatenate(A)
        return {"gap_rms_m": round(rms(G), 2), "gap_bias_m": round(float(np.mean(G)), 2), "speed_rms_mps": round(rms(V), 2),
                "accel_rms_mps2": round(rms(A), 2), "accel_bias_mps2": round(float(np.mean(A)), 2)}

    R["follow_fit"] = {"default_law": dict(zip(names, default)), "windows": len(W),
                       "minutes": round(sum(w["t"][-1] for w in W) / 60, 1), "drives_with_windows": len({w["drive"] for w in W})}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    if len(W) >= 12:
        a_obs = np.concatenate([w["a"] for w in W])
        R["follow_fit"]["accel_rms_observed"] = round(rms(a_obs), 2)
        p = fit(W)
        R["follow_fit"]["fit_all"] = dict(zip(names, [round(float(x), 2) for x in p]))
        R["follow_fit"]["in_sample"] = {"fit": score(p, W), "default": score(default, W)}
        # held out by drive: fitted on one half of the drives, scored on the other, both ways
        ids = sorted({w["drive"] for w in W}, key=lambda k: -sum(len(w["t"]) for w in W if w["drive"] == k))
        folds = [set(ids[0::2]), set(ids[1::2])]
        held, pars = [], []
        for f in folds:
            tr, te = [w for w in W if w["drive"] not in f], [w for w in W if w["drive"] in f]
            if len(tr) >= 6 and len(te) >= 6:
                pf = fit(tr)
                pars.append([round(float(x), 2) for x in pf])
                held.append({"test_windows": len(te), "fit": score(pf, te), "default": score(default, te),
                             "params": dict(zip(names, pars[-1]))})
        R["follow_fit"]["held_out_by_drive"] = held
        by = {"under_30kmh": [w for w in W if np.mean(w["v"]) < 8.3], "over_30kmh": [w for w in W if np.mean(w["v"]) >= 8.3]}
        R["follow_fit"]["regimes"] = {}
        for name, ws in by.items():
            if len(ws) >= 10:
                pr = fit(ws)
                R["follow_fit"]["regimes"][name] = {"windows": len(ws), "fit": dict(zip(names, [round(float(x), 2) for x in pr])),
                                                    "score_fit": score(pr, ws), "score_default": score(default, ws)}
            else:
                R["follow_fit"]["regimes"][name] = {"windows": len(ws), "fit": None}
        Gf = np.concatenate([run(p, w)[0] - w["gap"] for w in W])
        Gd = np.concatenate([run(default, w)[0] - w["gap"] for w in W])
        bins = np.linspace(-25, 25, 51)
        ax[0].hist(np.clip(Gd, -25, 25), bins=bins, color=MUTED, alpha=0.7, label="default law (rms %.1f m)" % rms(Gd))
        ax[0].hist(np.clip(Gf, -25, 25), bins=bins, color=C1, alpha=0.7, label="fitted (rms %.1f m)" % rms(Gf))
        ax[0].set_xlabel("gap of the law minus the driver's (m), closed loop over 10-20 s")
        ax[0].set_ylabel("samples")
        ax[0].set_title("Closed-loop gap error")
        ax[0].legend(frameon=False, fontsize=8)
        Af = np.concatenate([np.clip(idm(p[:4], w["v"], w["gap"], w["v"] - w["vl"], w["lim"] * p[4]), -6, 4) for w in W])
        ax[1].scatter(a_obs, Af, s=1.5, color=C1, alpha=0.12, linewidths=0)
        ax[1].plot([-4, 3], [-4, 3], color=C2, lw=1)
        ax[1].set_xlim(-4, 3)
        ax[1].set_ylim(-5, 3)
        ax[1].set_xlabel("acceleration the driver chose (m/s2)")
        ax[1].set_ylabel("acceleration the fitted law gives (m/s2)")
        ax[1].set_title("One step: the law against the driver")
        w = max(W, key=lambda w: (w["t"][-1] > 18) * np.std(w["v"]))
        S, _ = run(p, w)
        Sd, _ = run(default, w)
        ax[2].plot(w["t"], w["gap"], color=INK, lw=1.4, label="the driver")
        ax[2].plot(w["t"], S, color=C1, lw=1.2, label="fitted law")
        ax[2].plot(w["t"], Sd, color=MUTED, lw=1.2, ls="--", label="default law")
        ax[2].set_xlabel("time in one following window (s)")
        ax[2].set_ylabel("gap to the lead's bumper (m)")
        ax[2].set_title("One window (%s, t = %.0f s)" % (w["name"], w["t0"]))
        ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "follow_fit.png"))
    plt.close(fig)
    with open(os.path.join(a.out, "look.json"), "w") as f:
        json.dump(R, f, indent=1)
    brief = {k: v for k, v in R.items() if k not in ("per_drive",)}
    for k in ("approach", "launch"):
        brief[k] = {kk: vv for kk, vv in R[k].items() if kk != "episodes"}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
