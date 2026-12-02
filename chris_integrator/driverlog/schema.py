"""The driver log's table: every column with its type, unit, source and meaning. This file IS the schema: a
drive's `meta.json` carries a copy (`schema`), so a file is read without this code base.

Conventions (docs/DRIVER_LOG.md):

* one row per sample of the car's own motion feed (`ego`, 10 a second on the reference car), on the host's
  CLOCK_MONOTONIC; `t` is seconds since the drive's first row (`meta.t0_mono_ns` / `t0_real_ns` place it);
* SI units; the vehicle frame of ISO 8855: x forward, y to the LEFT, angles, yaw rates, curvatures and steering
  positive to the left; a lateral offset is positive to the left;
* an empty cell = not known at that moment (never sent, too old, or the source says invalid). A value is never
  invented, extrapolated or carried beyond its source's hold time;
* `*_age` = seconds between the row's time and the time the value is of (the bus frame's receipt, the camera
  frame's capture, the estimator's step). A learner masks by age;
* types: `f<n>` a float written with n decimals, `i` an integer, `b` 0 / 1, `e:<enum>` an integer code of ENUMS.
"""
FORMAT = "chris-driverlog"
VERSION = 1

ENUMS = {
    "gear": ["P", "R", "N", "D", "B"],
    "turn": ["off", "left", "right", "both"],
    "cruise": ["off", "standby", "active"],
    "quality": ["good", "uncalibrated", "unverified"],
    "wipers": ["off", "intermittent", "low", "high"],
    "lead_mode": ["none", "track", "coast"],
    "light": ["day", "dusk_dawn", "night"],
    "weather": ["clear", "overcast", "rain", "snow", "fog"],
    "place": ["highway", "city_street", "residential", "rural_road", "forest_road", "tunnel", "parking_lot",
              "underground_parking", "gas_station", "bridge"],
    "tl": ["none", "red", "red_yellow", "yellow", "green", "off", "unknown"],
    "limit_src": ["unknown", "sign", "sign_held", "vision_default", "map", "map_implicit", "other"],
    "road_class": ["unknown", "motorway", "expressway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                   "residential", "living_street", "service", "track", "link", "ordinary", "other"],
    "cal": ["unknown", "converging", "ok", "offset", "moved"],
    "row_src": ["ego", "frame"],
}

# (name, type, unit, group, source, meaning)
COLUMNS = (
    # ---- time ---------------------------------------------------------------------------------------------------
    ("t", "f3", "s", "time", "host clock", "time of the row since the drive's first row (CLOCK_MONOTONIC)"),
    ("row_src", "e:row_src", "", "time", "driver log", "what timed the row: the car's motion sample, or (no car "
     "feed) a camera frame's estimate"),
    # ---- driver action ------------------------------------------------------------------------------------------
    ("acc", "f3", "1", "action", "vehicle feed controls.accelerator", "accelerator pedal, 0..1"),
    ("acc_age", "f2", "s", "action", "", "age of `acc` (a feed that sends on change repeats a steady value once a "
     "second: up to its repeat period a steady pedal is current)"),
    ("acc_q", "e:quality", "", "action", "", "the feed's quality tag of `acc`"),
    ("brk", "b", "", "action", "controls.brake", "brake pedal switch"),
    ("brk_age", "f2", "s", "action", "", "age of `brk`"),
    ("brk_p", "f3", "1", "action", "controls.brake_pressure", "brake pedal pressure / stroke, 0..1 of the feed's "
     "full scale"),
    ("brk_p_age", "f2", "s", "action", "", "age of `brk_p`"),
    ("steer", "f1", "deg", "action", "ego.steering_wheel_deg", "steering wheel angle, left positive"),
    ("steer_rate", "f1", "deg/s", "action", "derived", "(`steer` - the previous motion sample's) / their time "
     "difference; empty when that is over 0.35 s"),
    ("turn", "e:turn", "", "action", "controls.turn_signal", "turn signal"),
    ("turn_age", "f2", "s", "action", "", "age of `turn`"),
    ("cruise", "e:cruise", "", "action", "controls.cruise", "cruise control state"),
    ("cruise_set", "f2", "m/s", "action", "controls.cruise_set_speed_mps", "cruise set speed (true speed scale)"),
    ("cruise_age", "f2", "s", "action", "", "age of `cruise`"),
    ("gear", "e:gear", "", "action", "ego.gear", "selector position"),
    ("park_brk", "b", "", "action", "controls.parking_brake", "parking brake"),
    ("ev_mode", "b", "", "action", "powertrain.ev_mode", "EV mode selected"),
    # ---- ego state ----------------------------------------------------------------------------------------------
    ("v", "f3", "m/s", "ego", "ego.speed_mps", "the car's speed as its bus states it (signed: negative in reverse)"),
    ("v_disp", "f2", "m/s", "ego", "motion.speed_display_mps", "the speedometer's value (on the reference car it "
     "comes over the body bus: an integer km/h, about 0.5 s behind `v`, and it reads 5-12 % above it)"),
    ("ego_age", "f3", "s", "ego", "", "age of the motion sample (`v`, `a_long`, `a_lat`, `yaw`, `steer`, `gear`); 0 "
     "on a row timed by it"),
    ("a_long", "f3", "m/s2", "ego", "ego.accel_long_mps2", "longitudinal accelerometer as read (specific force: "
     "includes the grade; its offset is not removed)"),
    ("a_lat", "f3", "m/s2", "ego", "ego.accel_lat_mps2", "lateral accelerometer as read, left positive"),
    ("yaw", "f4", "rad/s", "ego", "ego.yaw_rate_rps", "yaw rate as fed, left positive"),
    ("still", "b", "", "ego", "ego.standstill", "speed and every wheel exactly 0"),
    ("v_est", "f3", "m/s", "ego", "ego_state.speed", "the estimator's speed (vehicle + camera)"),
    ("a_est", "f3", "m/s2", "ego", "ego_state.accel", "the estimator's acceleration along the road (dv/dt: grade "
     "and accelerometer offset taken out)"),
    ("a_est_std", "f3", "m/s2", "ego", "ego_state.accel", "its standard deviation"),
    ("yaw_est", "f4", "rad/s", "ego", "ego_state.yaw_rate", "the estimator's yaw rate, left positive"),
    ("grade", "f4", "1", "ego", "ego_state.grade", "the estimator's road grade (rise over run, uphill positive)"),
    ("grade_std", "f4", "1", "ego", "ego_state.grade", "its standard deviation"),
    ("est_age", "f3", "s", "ego", "", "age of the estimate (`v_est` .. `odo`)"),
    ("jerk", "f2", "m/s3", "ego", "derived", "slope of `a_long` over the last 0.5 s (least squares, causal); a "
     "convenience: recompute from `v` / `a_long` for anything careful"),
    ("odo", "f1", "m", "ego", "ego_state.odometer_m", "distance driven since the stack started"),
    ("eng_on", "b", "", "ego", "powertrain.engine_on", "combustion engine running"),
    ("eng_rpm", "f0", "1/min", "ego", "powertrain.engine_rpm", "engine speed"),
    ("soc", "f3", "1", "ego", "powertrain.soc", "traction battery state of charge, 0..1"),
    ("hv_kw", "f1", "kW", "ego", "powertrain.hv_power_kw", "traction battery power, discharge positive"),
    ("pt_age", "f2", "s", "ego", "", "age of the newest powertrain signal"),
    # ---- the lead: the vehicle ahead in the car's path ----------------------------------------------------------
    ("lead", "b", "", "lead", "lead.present", "a lead is tracked (the stack's lead tracker on the road model's "
     "lead, with a range sensor where one feeds it). 0: no lead; empty: the tracker's inputs are not valid"),
    ("lead_age", "f3", "s", "lead", "", "age of the camera frame the `lead_*` values are of"),
    ("lead_id", "i", "", "lead", "lead.track_id", "identity: changes when another vehicle becomes the lead"),
    ("lead_dur", "f1", "s", "lead", "lead.age_s", "how long this vehicle has been the lead"),
    ("lead_mode", "e:lead_mode", "", "lead", "lead.mode", "track = measured this frame; coast = predicted"),
    ("lead_d", "f2", "m", "lead", "lead.dist_m", "camera to the lead's rear, along x"),
    ("lead_d_std", "f2", "m", "lead", "lead.dist_std_m", "its 68 % uncertainty (the filter's and the network's "
     "own)"),
    ("lead_y", "f2", "m", "lead", "lead.lateral_m", "lateral offset of the lead, left positive"),
    ("lead_vrel", "f2", "m/s", "lead", "lead.v_rel_mps", "lead speed minus own speed (negative: closing)"),
    ("lead_vrel_std", "f2", "m/s", "lead", "lead.v_rel_std_mps", "its standard deviation"),
    ("lead_v", "f2", "m/s", "lead", "lead.v_lead_mps", "the lead's speed over the ground"),
    ("lead_a", "f2", "m/s2", "lead", "lead.a_lead_mps2", "the lead's acceleration (slow: about 1 s; a hint)"),
    ("lead_thw", "f2", "s", "lead", "lead.time_gap_s", "time gap: distance / own speed (empty below 1 m/s)"),
    ("lead_ttc", "f2", "s", "lead", "lead.ttc_s", "time to collision (empty unless closing faster than 0.5 m/s)"),
    ("lead_stand", "b", "", "lead", "lead.standing", "both stand"),
    ("lead_dep", "b", "", "lead", "lead.departed", "the lead has moved off while the car still stands"),
    ("lead_prob", "f3", "1", "lead", "lead.prob", "the road model's lead probability of the frame"),
    ("m_d", "f2", "m", "lead", "road.leads[0].x[0]", "the road model's own lead distance of the newest frame, "
     "unfiltered"),
    ("m_v", "f2", "m/s", "lead", "road.leads[0].v[0]", "its lead speed, unfiltered"),
    ("m_prob", "f3", "1", "lead", "road.leads[0].prob", "its lead probability"),
    ("m_age", "f3", "s", "lead", "", "age of that frame"),
    ("r_lead", "b", "", "lead", "radar", "the object tracker has an object in the car's path (flag `in_path`, "
     "ahead, not a memory): the nearest one is `r_*`"),
    ("r_id", "i", "", "lead", "radar.objects[].id", "its identity in the object tracker"),
    ("r_d", "f2", "m", "lead", "radar x_m", "its near face along x, from the camera"),
    ("r_d_std", "f2", "m", "lead", "radar std[0]", "standard deviation of `r_d`"),
    ("r_y", "f2", "m", "lead", "radar path_offset_m", "its offset from the car's path, left positive"),
    ("r_vrel", "f2", "m/s", "lead", "radar v_rel_mps", "its speed along x minus the car's"),
    ("r_v_std", "f2", "m/s", "lead", "radar std[2]", "standard deviation of its speed"),
    ("r_ttc", "f2", "s", "lead", "radar ttc_s", "the tracker's time to reach it"),
    ("r_age", "f3", "s", "lead", "", "age of the object tracker's message"),
    ("lead_src", "i", "", "lead", "derived", "bit 0: the lead tracker has a lead; bit 1: the object tracker has an "
     "in-path object; bit 2: both, and their distances agree within 2 sigma + 1 m"),
    # ---- the neighbours: nearest vehicles of the next lanes (object tracker; forward camera only) -------------
    ("nl_d", "f1", "m", "neighbours", "radar", "left lane, nearest vehicle ahead: x"),
    ("nl_vrel", "f2", "m/s", "neighbours", "radar", "its speed along x minus the car's"),
    ("nl_b_d", "f1", "m", "neighbours", "radar", "left lane, nearest vehicle beside or behind (x < 2 m; a "
     "remembered object: nothing looks back): x"),
    ("nl_n", "i", "", "neighbours", "radar", "vehicles in the left lane ahead"),
    ("nr_d", "f1", "m", "neighbours", "radar", "right lane, nearest vehicle ahead: x"),
    ("nr_vrel", "f2", "m/s", "neighbours", "radar", "its speed along x minus the car's"),
    ("nr_b_d", "f1", "m", "neighbours", "radar", "right lane, nearest beside or behind: x"),
    ("nr_n", "i", "", "neighbours", "radar", "vehicles in the right lane ahead"),
    ("onc_d", "f1", "m", "neighbours", "radar", "nearest oncoming vehicle ahead: x"),
    ("onc_vrel", "f2", "m/s", "neighbours", "radar", "its speed along x minus the car's"),
    ("n_obj", "i", "", "neighbours", "radar", "objects the tracker holds (memories excluded)"),
    # ---- road context -------------------------------------------------------------------------------------------
    ("lane_w", "f2", "m", "road", "lanes.lane_width_m", "width of the car's lane (both inner lines seen)"),
    ("lane_off", "f2", "m", "road", "lanes.lines", "the car's offset from its lane's centre at the camera, left "
     "positive (both inner lines present)"),
    ("line_l", "f2", "m", "road", "lanes.lines[1]", "distance to the left lane line (positive)"),
    ("line_r", "f2", "m", "road", "lanes.lines[2]", "distance to the right lane line (positive)"),
    ("lane_l", "b", "", "road", "lanes.lane_to_left", "a lane is seen to the left"),
    ("lane_r", "b", "", "road", "lanes.lane_to_right", "a lane is seen to the right"),
    ("lanes_n", "i", "", "road", "fused.lanes.count", "lanes of the carriageway"),
    ("lane_idx", "i", "", "road", "fused.lanes.ego_from_right", "the car's lane counted from the right (0 = "
     "rightmost)"),
    ("lanes_age", "f3", "s", "road", "", "age of the lane tracker's frame"),
    ("curv", "f5", "1/m", "road", "derived", "curvature driven now: `yaw_est` / `v_est` (empty below 2 m/s)"),
    ("curv_p1", "f5", "1/m", "road", "road.plan", "curvature of the road model's plan 1.5 s ahead (at least "
     "10 m), left positive"),
    ("curv_p2", "f5", "1/m", "road", "road.plan", "... 4 s ahead (at least 25 m)"),
    ("map_ok", "b", "", "road", "map", "a map match exists"),
    ("map_conf", "f2", "1", "road", "map.match.confidence", "the matcher's confidence in the matched road"),
    ("map_path_conf", "f2", "1", "road", "map.ahead.path_confidence", "its confidence in the path AHEAD (the "
     "road the car is expected to follow through the next junctions: the `map_curv*` and `map_curve_*` columns "
     "describe that path, not necessarily the one the driver takes)"),
    ("map_class", "e:road_class", "", "road", "map.road.class", "road class of the matched road"),
    ("map_curv1", "f5", "1/m", "road", "map.ahead.shape", "curvature of the mapped road 1.5 s ahead (at least "
     "10 m), left positive"),
    ("map_curv2", "f5", "1/m", "road", "map.ahead.shape", "... 4 s ahead (at least 25 m)"),
    ("map_curve_d", "f0", "m", "road", "map.ahead.curves", "distance to the next mapped curve's start"),
    ("map_curve_r", "f0", "m", "road", "map.ahead.curves", "its smallest radius"),
    ("map_junc_d", "f0", "m", "road", "map.ahead.junctions", "distance to the next junction that is not minor"),
    ("map_limit", "f0", "km/h", "road", "map.speed_limit", "the map's speed limit"),
    ("map_age", "f2", "s", "road", "", "age of the map message"),
    ("limit", "f0", "km/h", "road", "fused.speed_limit", "the speed limit in force as the stack decides it"),
    ("limit_src", "e:limit_src", "", "road", "fused.speed_limit.source", "where it comes from"),
    ("limit_conf", "f2", "1", "road", "fused.speed_limit.confidence", "the stack's confidence in it"),
    ("limit_age", "f1", "s", "road", "speed_limit.since.age_s", "how long that limit has been in force"),
    ("built", "b", "", "road", "fused.built_up", "built-up area"),
    ("place", "e:place", "", "road", "fused.place.label", "the kind of place the camera sees"),
    ("road_cls", "e:road_class", "", "road", "rules.road_class", "road class as the traffic rules box holds it"),
    ("tl", "e:tl", "", "road", "lights.ego", "the traffic light for the car's lane"),
    ("tl_d", "f1", "m", "road", "lights.ego.dist_m", "distance to it"),
    ("tl_age", "f2", "s", "road", "", "age of the light detector's message"),
    # ---- environment --------------------------------------------------------------------------------------------
    ("light", "e:light", "", "env", "env.light.label", "day / dusk / night"),
    ("wx", "e:weather", "", "env", "env.weather.label", "weather as the camera classifies it"),
    ("rain_p", "f2", "1", "env", "env.weather.scores.rain", "its score for rain"),
    ("luma", "f0", "", "env", "env.stats.luma", "mean image brightness, 0..255"),
    ("env_age", "f1", "s", "env", "", "age of the environment message"),
    ("wipers", "e:wipers", "", "env", "body.wipers", "wipers"),
    ("low_beam", "b", "", "env", "body.low_beam", "dipped headlamps"),
    ("high_beam", "b", "", "env", "body.high_beam", "main beam"),
    ("fog", "b", "", "env", "body.fog_front / fog_rear", "a fog lamp is on"),
    ("out_temp", "f1", "degC", "env", "body.outside_temp_c", "outside temperature"),
    ("gov", "i", "", "env", "governor.level", "the camera stack's load governor level (0 = nothing shed)"),
    # ---- stack health -------------------------------------------------------------------------------------------
    ("ok", "b", "", "health", "lead.valid", "the estimator's verdict on the camera-based outputs of the frame"),
    ("vis_ok", "b", "", "health", "ego_state.sources.vision", "the camera's motion source is usable"),
    ("veh_ok", "b", "", "health", "ego_state.sources.vehicle", "the vehicle's motion source is usable"),
    ("cal", "e:cal", "", "health", "ego_state.calibration.vision.state", "state of the camera mount against the "
     "calibration in use"),
    ("cal_dyaw", "f4", "rad", "health", "ego_state.calibration.vision.dyaw", "estimated mount yaw error"),
    ("cal_dpitch", "f4", "rad", "health", "ego_state.calibration.vision.dpitch", "estimated mount pitch error"),
    ("model_ok", "b", "", "health", "road.valid", "the road model calls its frame valid"),
    ("road_hz", "f1", "1/s", "health", "derived", "camera frames a second over the last 2 s"),
)

# the optional position group (`pos.csv.gz`; rows are joined to the samples by `t`)
POS_COLUMNS = (
    ("t", "f3", "s", "time", "host clock", "time of the row, as in the samples"),
    ("lat", "f6", "deg", "position", "ego_state.position.lat", "latitude (WGS 84)"),
    ("lon", "f6", "deg", "position", "ego_state.position.lon", "longitude"),
    ("hacc", "f1", "m", "position", "ego_state.position.hacc_m", "horizontal accuracy (68 %)"),
    ("heading", "f4", "rad", "position", "ego_state.heading", "heading, east = 0, counter-clockwise"),
    ("e", "f1", "m", "position", "ego_state.position.local.e_m", "east in the estimator's local frame"),
    ("n", "f1", "m", "position", "ego_state.position.local.n_m", "north in the local frame"),
    ("frame", "i", "", "position", "ego_state.position.local.frame", "id of the local frame (it restarts)"),
)

EVENT_KINDS = {
    "stop": "the car came to a standstill: {v_before (2 s earlier), lead, lead_d, tl}",
    "start": "the car left a standstill: {stood_s, lead, lead_d, lead_v, lead_dep_s (how long the lead had been "
             "gone or moving), tl}",
    "brake_on": "brake pedal pressed: {v, a_long, lead, lead_d, lead_vrel}",
    "brake_off": "brake pedal released: {v, dur_s, a_min}",
    "hard_brake": "deceleration beyond `hard_brake_mps2`: {v, a_long, lead, lead_d, lead_vrel, lead_ttc}",
    "cruise_on": "cruise control became active: {v, set}",
    "cruise_off": "cruise control left active: {v, brk}",
    "lead_new": "a lead appeared where there was none: {id, d, vrel}",
    "lead_lost": "the lead is gone: {id, d (last), vrel}",
    "lead_change": "another vehicle became the lead: {id, prev, d, prev_d, vrel, how: cut_in (nearer by 3 m or "
                   "more) | cut_out (farther by 5 m or more) | swap}",
    "lane_change": "the car crossed a lane line: {dir: left | right, v, turn, by: lines}",
    "turn_on": "turn signal switched on: {side, v}",
    "turn_off": "turn signal switched off: {side, dur_s}",
    "gear": "selector moved: {from, to}",
    "calib": "the camera mount's state changed: {from, to}",
    "reset": "the stack was reset (a new ride, a camera restart): {reason}",
    "gap": "no row for more than `gap_s` (2.5 s): {s}",
}


def describe():
    """The schema as a JSON-ready dict (written into every drive's meta.json)."""
    def cols(spec):
        return [{"name": n, "type": t, "unit": u, "group": g, "source": s, "doc": d} for n, t, u, g, s, d in spec]
    return {"format": FORMAT, "version": VERSION, "frame": "ISO 8855: x forward, y left, left positive",
            "empty_cell": "unknown at that moment", "columns": cols(COLUMNS), "pos_columns": cols(POS_COLUMNS),
            "enums": ENUMS, "events": EVENT_KINDS}
