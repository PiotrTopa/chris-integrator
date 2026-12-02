"""One row of the driver log from the newest message of every topic (docs/DRIVER_LOG.md; columns: schema.py).

No I/O and no clock: `Sampler.row(t_ns, timed_by, get, signals)` is handed the row's time, `get(stream)` (the
newest message of a stream, or None) and `signals` ({feed signal: (value, age_s, quality)}), and returns the
row's values, the position row and the events the row closes. Nothing is derived that the stack does not already
state, beyond what is marked `derived` in the schema (differences of consecutive samples, a curvature read off a
path)."""
import collections

from .schema import COLUMNS, ENUMS, POS_COLUMNS

NS = 1e9
DEFAULT_CFG = dict(
    lead_max_age_s=1.0,         # a lead / radar / lane message older than this is "unknown" in the row
    slow_max_age_s=3.0,         # ... `fused`, `map`, `lights`, `rules`, `governor`
    env_max_age_s=30.0,         # ... `env` (about one a second, slower under load)
    ego_max_age_s=1.5,          # a motion sample older than this is not the car's motion any more
    hard_brake_mps2=3.0,        # a deceleration beyond this opens a `hard_brake` event
    lane_width_m=3.4,           # the neighbours' lanes where no lane width is seen
    agree_extra_m=1.0,          # lead tracker and object tracker agree: within 2 sigma + this
    gap_s=2.5,                  # no row for this long is a `gap` event (a parked car's rows are a second apart)
)
_VEHICLE_KINDS_NOT = ("pedestrian", "person", "animal")


def _bool(v):
    return "1" if v else "0"


def _int(v):
    return str(int(v))


def _formatters(spec):
    """One function per column: its value (not None) -> the cell's text."""
    out = []
    for name, typ, *_ in spec:
        if typ[0] == "f":
            out.append(("%%.%df" % int(typ[1:])).__mod__)
        elif typ == "i":
            out.append(_int)
        elif typ == "b":
            out.append(_bool)
        else:                                   # an enum label -> its code; a label the table lacks -> empty
            table = {v: str(k) for k, v in enumerate(ENUMS[typ[2:]])}
            out.append(lambda v, table=table: table.get(v, ""))
    return out


NAMES = tuple(c[0] for c in COLUMNS)
POS_NAMES = tuple(c[0] for c in POS_COLUMNS)
_FMT = _formatters(COLUMNS)
_POS_FMT = _formatters(POS_COLUMNS)


def format_row(values, fmt=_FMT):
    """The CSV line (no newline) of a row's values (a sequence in column order; None = empty)."""
    return ",".join(["" if v is None else f(v) for v, f in zip(values, fmt)])


def format_pos(values):
    return format_row(values, _POS_FMT)


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else None


def _interp(xs, ys, x):
    """ys at x on the polyline (xs ascending), None outside it."""
    if not xs or not ys or len(xs) != len(ys) or x < xs[0] or x > xs[-1]:
        return None
    for k in range(1, len(xs)):
        if xs[k] >= x:
            x0, x1 = xs[k - 1], xs[k]
            if x1 <= x0 or ys[k] is None or ys[k - 1] is None:
                return ys[k]
            return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - x0) / (x1 - x0)
    return None


def _first(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


class Sampler:
    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        self.reset()

    def reset(self):
        self.t0 = None                      # ts_mono_ns of the first row
        self._ego_prev = None               # (ts, steering) of the motion sample before the newest
        self._ego_ts = None
        self._acc = collections.deque()     # (t s, a_long) of the last 0.5 s
        self._vhist = collections.deque()   # (t s, v) of the last 3 s
        self._prev = None                   # the last row's values by name (the events' memory)
        self._still_t = None
        self._brake = None                  # [t0, a_min]
        self._hard = False
        self._lead_gone_t = None
        self._lead_moved_t = None
        self._turn_t = None
        self.stats = {"rows": 0, "dist_m": 0.0, "moving_s": 0.0, "lead_s": 0.0, "night_s": 0.0, "day_s": 0.0,
                      "dusk_s": 0.0, "rain_s": 0.0, "cruise_s": 0.0, "v_max": 0.0, "events": {}}

    # ---- one row -------------------------------------------------------------------------------------------
    def row(self, t_ns, timed_by, get, signals):
        """(values in column order, position values or None, [event dict, ...])."""
        c = self.cfg
        if self.t0 is None:
            self.t0 = t_ns
        t = (t_ns - self.t0) / NS
        r = dict.fromkeys(NAMES)
        r["t"], r["row_src"] = t, timed_by

        def age(m):
            ts = m.get("ts_mono_ns") if m is not None else None
            return (t_ns - ts) / NS if isinstance(ts, int) else None

        def fresh(stream, limit):
            m = get(stream)
            a = age(m)
            return (m, a) if a is not None and -0.5 <= a <= limit else (None, None)

        # ---- the car's own motion sample
        ego, a_ego = fresh("ego", c["ego_max_age_s"])
        if ego is not None:
            r["ego_age"] = max(0.0, a_ego)
            v = _num(ego.get("speed_mps"))
            r["v"], r["still"], r["gear"] = v, ego.get("standstill"), ego.get("gear")
            r["a_long"], r["a_lat"] = _num(ego.get("accel_long_mps2")), _num(ego.get("accel_lat_mps2"))
            if ego.get("yaw_source") == "yaw_rate":
                r["yaw"] = _num(ego.get("yaw_rate_rps"))
            r["steer"] = st = _num(ego.get("steering_wheel_deg"))
            ts = ego["ts_mono_ns"]
            if ts != self._ego_ts:
                prev, self._ego_prev = self._ego_prev, (ts, st)
                self._ego_ts = ts
                if prev is not None and st is not None and prev[1] is not None and 0 < ts - prev[0] <= 0.35 * NS:
                    self._steer_rate = (st - prev[1]) * NS / (ts - prev[0])
                else:
                    self._steer_rate = None
                if r["a_long"] is not None:
                    q = self._acc
                    te = (ts - self.t0) / NS
                    q.append((te, r["a_long"]))
                    while q and te - q[0][0] > 0.55:
                        q.popleft()
            r["steer_rate"] = getattr(self, "_steer_rate", None)
            r["jerk"] = self._jerk()
        # ---- the feed's signals (controls, body, powertrain, the speedometer)
        sg = signals or {}

        def sig(name, col, age_col=None, q_col=None):
            s = sg.get(name)
            if s is None:
                return None
            r[col] = s[0]
            if age_col is not None and (r[age_col] is None or s[1] < r[age_col]):
                r[age_col] = max(0.0, s[1])
            if q_col is not None:
                r[q_col] = s[2]
            return s[0]

        sig("accelerator", "acc", "acc_age", "acc_q")
        sig("brake", "brk", "brk_age")
        sig("brake_pressure", "brk_p", "brk_p_age")
        sig("turn_signal", "turn", "turn_age")
        sig("cruise", "cruise", "cruise_age")
        sig("cruise_set_speed_mps", "cruise_set")
        sig("parking_brake", "park_brk")
        sig("speed_display_mps", "v_disp")
        for name, col in (("ev_mode", "ev_mode"), ("engine_on", "eng_on"), ("engine_rpm", "eng_rpm"), ("soc", "soc"),
                          ("hv_power_kw", "hv_kw")):
            sig(name, col, "pt_age")
        sig("wipers", "wipers")
        sig("low_beam", "low_beam")
        sig("high_beam", "high_beam")
        sig("outside_temp_c", "out_temp")
        ff, fr = sg.get("fog_front"), sg.get("fog_rear")
        if ff is not None or fr is not None:
            r["fog"] = bool((ff and ff[0]) or (fr and fr[0]))
        # ---- the estimator
        es, a_es = fresh("ego_state", c["ego_max_age_s"])
        if es is not None:
            r["est_age"] = max(0.0, a_es)
            sp, ac, yr, gr = es.get("speed") or {}, es.get("accel") or {}, es.get("yaw_rate") or {}, es.get("grade") or {}
            if sp.get("valid"):
                r["v_est"] = _num(sp.get("value"))
            if ac.get("valid"):
                r["a_est"], r["a_est_std"] = _num(ac.get("value")), _num(ac.get("std"))
            if yr.get("valid"):
                r["yaw_est"] = _num(yr.get("value"))
            if gr.get("valid"):
                r["grade"], r["grade_std"] = _num(gr.get("value")), _num(gr.get("std"))
            r["odo"] = _num(es.get("odometer_m"))
            if r["v_est"] is not None and r["yaw_est"] is not None and abs(r["v_est"]) >= 2.0:
                r["curv"] = r["yaw_est"] / r["v_est"]
            src = es.get("sources") or {}
            if "vision" in src:
                r["vis_ok"] = bool(src["vision"].get("usable"))
            if "vehicle" in src:
                r["veh_ok"] = bool(src["vehicle"].get("usable"))
            cv = _first(es, "calibration", "vision") or {}
            if cv:
                r["cal"] = cv.get("state") if cv.get("state") in ENUMS["cal"] else "unknown"
                r["cal_dyaw"], r["cal_dpitch"] = _num(_first(cv, "dyaw", "value")), _num(_first(cv, "dpitch", "value"))
        # ---- the road (first: the neighbours' lanes are as wide as the car's), then the lead and the neighbours
        self._road(r, fresh, c)
        self._lead(r, fresh, c)
        # ---- environment
        env, a_env = fresh("env", c["env_max_age_s"])
        if env is not None:
            r["env_age"] = max(0.0, a_env)
            r["light"] = _first(env, "light", "label")
            r["wx"] = _first(env, "weather", "label")
            r["rain_p"] = _num(_first(env, "weather", "scores", "rain"))
            r["luma"] = _num(_first(env, "stats", "luma"))
        gov, _ = fresh("governor", 10.0)
        if gov is not None:
            r["gov"] = _num(gov.get("level"))
        pos = self._pos(t, es)
        events = self._events(t, r)
        self._account(t, r)
        self._prev = r
        return [r[n] for n in NAMES], pos, events

    def _jerk(self):
        q = self._acc
        n = len(q)
        if n < 4 or q[-1][0] - q[0][0] < 0.28:
            return None
        mt = sum(p[0] for p in q) / n
        ma = sum(p[1] for p in q) / n
        den = sum((p[0] - mt) ** 2 for p in q)
        return sum((p[0] - mt) * (p[1] - ma) for p in q) / den if den > 0 else None

    def _lead(self, r, fresh, c):
        lim = c["lead_max_age_s"]
        lead, a_l = fresh("lead", lim)
        d = d_std = None
        if lead is not None:
            r["lead_age"] = max(0.0, a_l)
            r["ok"] = bool(lead.get("valid", True))
            hz = _first(lead, "rate", "hz")
            r["road_hz"] = _num(hz)
            if lead.get("valid", True):
                present = bool(lead.get("present"))
                r["lead"] = present
                if present:
                    d, d_std = _num(lead.get("dist_m")), _num(lead.get("dist_std_m"))
                    lat = _num(lead.get("lateral_m"))
                    r.update(lead_id=lead.get("track_id") if isinstance(lead.get("track_id"), int) else None,
                             lead_dur=_num(lead.get("age_s")), lead_mode=lead.get("mode"), lead_d=d, lead_d_std=d_std,
                             lead_y=None if lat is None else -lat, lead_vrel=_num(lead.get("v_rel_mps")),
                             lead_vrel_std=_num(lead.get("v_rel_std_mps")), lead_v=_num(lead.get("v_lead_mps")),
                             lead_a=_num(lead.get("a_lead_mps2")), lead_thw=_num(lead.get("time_gap_s")),
                             lead_ttc=_num(lead.get("ttc_s")), lead_stand=lead.get("standing"),
                             lead_dep=lead.get("departed"), lead_prob=_num(lead.get("prob")))
        road, a_r = fresh("road", lim)
        if road is not None:
            r["m_age"] = max(0.0, a_r)
            r["model_ok"] = bool(road.get("valid", True))
            ld = (road.get("leads") or [None])[0]
            if isinstance(ld, dict):
                r["m_prob"] = _num(ld.get("prob"))
                x, v = ld.get("x"), ld.get("v")
                r["m_d"] = _num(x[0]) if x else None
                r["m_v"] = _num(v[0]) if v else None
            plan = road.get("plan")
            vv = r["v_est"] if r["v_est"] is not None else r["v"]
            if isinstance(plan, dict) and vv is not None and plan.get("x") and plan.get("y"):
                for col, th, dmin in (("curv_p1", 1.5, 10.0), ("curv_p2", 4.0, 25.0)):
                    s = max(dmin, abs(vv) * th)
                    y = _interp(plan["x"], plan["y"], s)
                    if y is not None:
                        r[col] = -2.0 * y / (s * s)       # the plan's y is to the right
        radar, a_rd = fresh("radar", lim)
        src = 1 if r["lead"] else 0
        if radar is not None:
            r["r_age"] = max(0.0, a_rd)
            self._radar(r, radar, fresh, c)
            if r["r_lead"]:
                src |= 2
                if d is not None and r["r_d"] is not None:
                    tol = 2.0 * ((d_std or 0.0) ** 2 + (r["r_d_std"] or 0.0) ** 2) ** 0.5 + c["agree_extra_m"]
                    if abs(d - r["r_d"]) <= tol:
                        src |= 4
        if lead is not None or radar is not None:
            r["lead_src"] = src

    def _radar(self, r, radar, fresh, c):
        lane_of = {}
        dec, _ = fresh("decide", c["lead_max_age_s"])
        if dec is not None:
            for o in dec.get("objects") or ():
                ln = o.get("lane")
                if isinstance(ln, dict) and ln:
                    k = max(ln, key=ln.get)
                    if ln[k] >= 0.5:
                        lane_of[o.get("id")] = k
        lw = r["lane_w"] or c["lane_width_m"]
        best = None
        n = 0
        near = {"left": None, "right": None, "onc": None}
        behind = {"left": None, "right": None}
        count = {"left": 0, "right": 0}
        for o in radar.get("objects") or ():
            st = o.get("state")
            x, off = _num(o.get("x_m")), _num(o.get("path_offset_m"))
            if x is None:
                continue
            fl = o.get("flags") or ()
            memory = st == "memory"
            if not memory and st != "tentative":
                n += 1
                if "in_path" in fl and x > 0 and (best is None or x < best[0]):
                    best = (x, o)
            if _first(o, "class", "label") in _VEHICLE_KINDS_NOT or st == "tentative" or "parked" in fl:
                continue
            lane = lane_of.get(o.get("id"))
            if lane is None:
                if "oncoming" in fl:
                    lane = "onc"
                elif off is not None and 0.5 * lw < abs(off) <= 1.5 * lw and "in_path" not in fl:
                    lane = "left" if off > 0 else "right"
            if lane == "onc":
                if not memory and x > 0 and (near["onc"] is None or x < near["onc"][0]):
                    near["onc"] = (x, o)
            elif lane in ("left", "right"):
                if x >= 2.0:
                    if memory:
                        continue
                    count[lane] += 1
                    if near[lane] is None or x < near[lane][0]:
                        near[lane] = (x, o)
                elif behind[lane] is None or x > behind[lane][0]:
                    behind[lane] = (x, o)
        r["n_obj"] = n
        r["r_lead"] = best is not None
        if best is not None:
            o = best[1]
            std = o.get("std") or ()
            r.update(r_id=o.get("id") if isinstance(o.get("id"), int) else None, r_d=best[0],
                     r_d_std=_num(std[0]) if len(std) > 0 else None, r_y=_num(o.get("path_offset_m")),
                     r_vrel=_num(o.get("v_rel_mps")), r_v_std=_num(std[2]) if len(std) > 2 else None,
                     r_ttc=_num(o.get("ttc_s")))
        for lane, p in (("left", "nl"), ("right", "nr")):
            r[p + "_n"] = count[lane]
            if near[lane] is not None:
                r[p + "_d"], r[p + "_vrel"] = near[lane][0], _num(near[lane][1].get("v_rel_mps"))
            if behind[lane] is not None:
                r[p + "_b_d"] = behind[lane][0]
        if near["onc"] is not None:
            r["onc_d"], r["onc_vrel"] = near["onc"][0], _num(near["onc"][1].get("v_rel_mps"))

    def _road(self, r, fresh, c):
        lanes, a_ln = fresh("lanes", c["lead_max_age_s"])
        if lanes is not None and lanes.get("valid", True):
            r["lanes_age"] = max(0.0, a_ln)
            r["lane_w"] = _num(lanes.get("lane_width_m"))
            r["lane_l"], r["lane_r"] = lanes.get("lane_to_left"), lanes.get("lane_to_right")
            ln = lanes.get("lines") or ()
            if len(ln) >= 3:
                yl = ln[1].get("y") if ln[1].get("present") else None
                yr = ln[2].get("y") if ln[2].get("present") else None
                if yl and _num(yl[0]) is not None:
                    r["line_l"] = -yl[0]
                if yr and _num(yr[0]) is not None:
                    r["line_r"] = yr[0]
                if r["line_l"] is not None and r["line_r"] is not None:
                    r["lane_off"] = 0.5 * (r["line_r"] - r["line_l"])
        slow = c["slow_max_age_s"]
        fu, _ = fresh("fused", slow)
        if fu is not None:
            sl = fu.get("speed_limit") or {}
            r["limit"] = _num(sl.get("limit_kmh"))
            s = sl.get("source")
            r["limit_src"] = s if s in ENUMS["limit_src"] else "other" if s else None
            r["limit_conf"] = _num(sl.get("confidence"))
            r["built"] = _first(fu, "built_up", "value")
            r["place"] = _first(fu, "place", "label")
            r["lanes_n"] = _num(_first(fu, "lanes", "count"))
            r["lane_idx"] = _num(_first(fu, "lanes", "ego_from_right"))
        sl, a_sl = fresh("speed_limit", 1e9)
        if sl is not None and r["limit"] is not None and _num(sl.get("limit_kmh")) == r["limit"]:
            a = _num(_first(sl, "since", "age_s"))
            if a is not None:
                r["limit_age"] = a + max(0.0, a_sl)
        ru, _ = fresh("rules", 1e9)
        if ru is not None:
            rc = ru.get("road_class")
            r["road_cls"] = rc if rc in ENUMS["road_class"] else "other" if rc else None
        li, a_li = fresh("lights", slow)
        if li is not None:
            r["tl_age"] = max(0.0, a_li)
            e = li.get("ego")
            if isinstance(e, dict):
                s = e.get("state")
                r["tl"] = s if s in ENUMS["tl"] else "unknown"
                r["tl_d"] = _num(e.get("dist_m"))
            else:
                r["tl"] = "none"
        mp, a_mp = fresh("map", slow)
        if mp is not None:
            r["map_age"] = max(0.0, a_mp)
            ok = bool(mp.get("available")) and bool(_first(mp, "match", "matched"))
            r["map_ok"] = ok
            if ok:
                r["map_conf"] = _num(_first(mp, "match", "confidence"))
                r["map_path_conf"] = _num(_first(mp, "ahead", "path_confidence"))
                cls = _first(mp, "road", "class")
                if cls:
                    cls = cls[:-5] if cls.endswith("_link") else cls
                    r["map_class"] = cls if cls in ENUMS["road_class"] else "other"
                r["map_limit"] = _num(_first(mp, "speed_limit", "limit_kmh"))
                ah = mp.get("ahead") or {}
                sh = ah.get("shape") or {}
                vv = r["v_est"] if r["v_est"] is not None else r["v"]
                if vv is not None and sh.get("s") and sh.get("curvature"):
                    for col, th, dmin in (("map_curv1", 1.5, 10.0), ("map_curv2", 4.0, 25.0)):
                        k = _interp(sh["s"], sh["curvature"], max(dmin, abs(vv) * th))
                        if k is not None:
                            r[col] = -k                       # the map box's curvature is positive to the right
                for cu in ah.get("curves") or ():
                    if _num(cu.get("start_m")) is not None:
                        r["map_curve_d"], r["map_curve_r"] = cu["start_m"], _num(cu.get("min_radius_m"))
                        break
                for j in ah.get("junctions") or ():
                    if not j.get("minor") and _num(j.get("dist_m")) is not None:
                        r["map_junc_d"] = j["dist_m"]
                        break

    def _pos(self, t, es):
        if es is None:
            return None
        p = es.get("position") or {}
        loc = p.get("local") or {}
        valid = bool(p.get("valid"))
        h = es.get("heading") or {}
        vals = [t, _num(p.get("lat")) if valid else None, _num(p.get("lon")) if valid else None,
                _num(p.get("hacc_m")) if valid else None, _num(h.get("value")) if h.get("valid") else None,
                _num(loc.get("e_m")), _num(loc.get("n_m")), _num(loc.get("frame"))]
        return vals if any(v is not None for v in vals[1:]) else None

    # ---- events --------------------------------------------------------------------------------------------
    def _events(self, t, r):
        out = []
        p = self._prev
        c = self.cfg

        def ev(kind, **kw):
            e = {"t": round(t, 3), "kind": kind}
            for k, v in kw.items():
                e[k] = round(v, 3) if isinstance(v, float) else v
            out.append(e)
            self.stats["events"][kind] = self.stats["events"].get(kind, 0) + 1

        v = r["v"]
        q = self._vhist
        if v is not None:
            q.append((t, v))
            while q and t - q[0][0] > 3.0:
                q.popleft()
        # the lead's departure, for the start's reaction time
        if r["lead"] is not None:
            moved = bool(r["lead"]) and (r["lead_dep"] or (r["lead_v"] is not None and r["lead_v"] > 0.5))
            if r["still"] and moved:
                if self._lead_moved_t is None:
                    self._lead_moved_t = t
            elif r["still"]:
                self._lead_moved_t = None
        if p is None:
            if r["still"]:
                self._still_t = t
            return out
        if t - p["t"] > c["gap_s"]:
            ev("gap", s=t - p["t"])
        lead_kw = dict(lead=r["lead"], lead_d=r["lead_d"])
        if r["still"] is not None and p["still"] is not None and r["still"] != p["still"]:
            if r["still"]:
                self._still_t = t
                vb = next((x[1] for x in q if t - x[0] <= 2.0), None)
                ev("stop", v_before=vb, tl=r["tl"], **lead_kw)
            else:
                ev("start", stood_s=None if self._still_t is None else t - self._still_t, lead_v=r["lead_v"],
                   lead_dep_s=None if self._lead_moved_t is None else t - self._lead_moved_t, tl=r["tl"], **lead_kw)
                self._still_t = self._lead_moved_t = None
        a = r["a_est"] if r["a_est"] is not None else r["a_long"]
        if r["brk"] is not None and p["brk"] is not None and r["brk"] != p["brk"]:
            if r["brk"]:
                self._brake = [t, a]
                ev("brake_on", v=v, a_long=a, lead_vrel=r["lead_vrel"], **lead_kw)
            else:
                b = self._brake
                ev("brake_off", v=v, dur_s=None if b is None else t - b[0], a_min=None if b is None else b[1])
                self._brake = None
        if self._brake is not None and a is not None and (self._brake[1] is None or a < self._brake[1]):
            self._brake[1] = a
        if a is not None:
            if not self._hard and a <= -c["hard_brake_mps2"] and v is not None and v > 1.0:
                self._hard = True
                ev("hard_brake", v=v, a_long=a, lead_vrel=r["lead_vrel"], lead_ttc=r["lead_ttc"], **lead_kw)
            elif self._hard and a > -c["hard_brake_mps2"] + 0.7:
                self._hard = False
        if r["cruise"] is not None and p["cruise"] is not None and (r["cruise"] == "active") != (p["cruise"] == "active"):
            if r["cruise"] == "active":
                ev("cruise_on", v=v, set=r["cruise_set"])
            else:
                ev("cruise_off", v=v, brk=r["brk"])
        if r["lead"] is not None and p["lead"] is not None:
            if r["lead"] and not p["lead"]:
                ev("lead_new", id=r["lead_id"], d=r["lead_d"], vrel=r["lead_vrel"])
            elif p["lead"] and not r["lead"]:
                ev("lead_lost", id=p["lead_id"], d=p["lead_d"], vrel=p["lead_vrel"])
            elif r["lead"] and r["lead_id"] != p["lead_id"]:
                d0, d1 = p["lead_d"], r["lead_d"]
                how = "swap"
                if d0 is not None and d1 is not None:
                    how = "cut_in" if d1 <= d0 - 3.0 else "cut_out" if d1 >= d0 + 5.0 else "swap"
                ev("lead_change", id=r["lead_id"], prev=p["lead_id"], d=d1, prev_d=d0, vrel=r["lead_vrel"], how=how)
        o0, o1, w = p["lane_off"], r["lane_off"], r["lane_w"] or p["lane_w"]
        if o0 is not None and o1 is not None and w and t - p["t"] <= 0.5 and abs(o1 - o0) > max(1.5, 0.5 * w) \
                and v is not None and v > 2.0:
            ev("lane_change", dir="left" if o1 < o0 else "right", v=v, turn=r["turn"], by="lines")
        if r["turn"] is not None and p["turn"] is not None and r["turn"] != p["turn"]:
            if p["turn"] != "off":
                ev("turn_off", side=p["turn"], dur_s=None if self._turn_t is None else t - self._turn_t)
                self._turn_t = None
            if r["turn"] != "off":
                self._turn_t = t
                ev("turn_on", side=r["turn"], v=v)
        if r["gear"] is not None and p["gear"] is not None and r["gear"] != p["gear"]:
            ev("gear", **{"from": p["gear"], "to": r["gear"]})
        if r["cal"] is not None and p["cal"] is not None and r["cal"] != p["cal"]:
            ev("calib", **{"from": p["cal"], "to": r["cal"]})
        return out

    def _account(self, t, r):
        s = self.stats
        s["rows"] += 1
        p = self._prev
        if p is None:
            return
        dt = t - p["t"]
        if not 0 < dt <= 1.0:
            return
        v = r["v"]
        if v is not None:
            s["dist_m"] += abs(v) * dt
            if abs(v) > 0.3:
                s["moving_s"] += dt
                if r["lead"]:
                    s["lead_s"] += dt
                if r["light"] == "night":
                    s["night_s"] += dt
                elif r["light"] == "day":
                    s["day_s"] += dt
                elif r["light"] is not None:
                    s["dusk_s"] += dt
                if r["wx"] == "rain" or (r["wipers"] not in (None, "off")):
                    s["rain_s"] += dt
                if r["cruise"] == "active":
                    s["cruise_s"] += dt
            if abs(v) > s["v_max"]:
                s["v_max"] = abs(v)
