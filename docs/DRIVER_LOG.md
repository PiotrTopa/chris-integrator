# The driver log: how the car's driver drives

A compact table per drive of what the driver did (pedals, steering, cruise), what the car did, and what was around
it (the vehicle ahead, the neighbours, the lane, the limit, the light), on one clock, for learning a personal
driving model later: longitudinal first (following, approaching, starting, the choice of speed, the braking
profile), lateral after it. Lane DRIVERLOG, 2026-12-02. Code: `chris_integrator/driverlog/` (schema, sampler,
writer, loader), `chris_integrator/plugins/driverlog.py` (the plug-in), `tools/driverlog_convert.py` (recorder
sessions -> drives), `tools/driverlog_look.py` (a first look at the driver). Tests: `tests/test_driverlog.py`.

Nothing here controls anything: the car has no actuation, and the log is a record.

## 1. Why a log of its own

The drive recorder (`io/recorder.py`) keeps what a replay of the stack needs: 40 kB/s of messages and a picture a
second, 4 GB, about ten hours, then the oldest drives go. For a driver model that is the wrong shape three times
over: it is too large to keep (months of driving are the data), it thins exactly the topics a learner wants (the
`vehicle` topic with the pedals goes out twice a second, `radar` is recorded at 5 a second), and it is a stream
of nested messages in which every reader has to find the lead, the lane and the limit again.

| | drive recorder | driver log |
|---|---|---|
| purpose | replay the stack, review a drive | learn the driver |
| per hour | about 145 MB of messages + 150-400 MB of pictures | 2-3.6 MB (measured: section 6) |
| kept | 4 GB, about 10 h | 8 GB by default: over 2000 h |
| pedals, brake, cruise | the `vehicle` topic: 2 a second | every sample the car feeds (10 a second), with its age |
| the lead | `road.leads[0]` raw at the frame rate; the tracked lead inside `fused` / `view` at 2 a second | the tracked lead at every row, with its uncertainty and age |
| form | JSON lines of the topics | one numeric table, a row every 0.1 s |

## 2. Switching it on

Off unless `<config dir>/driverlog.json` names a directory. On the car:

```json
/etc/chris/driverlog.json
{"dir": "/var/lib/chris/driverlog", "max_mb": 8000}
```

and restart the integrator. With the file absent the plug-in is not built into the stack at all (the outputs of
`tools/cost_bench.py` on the three captures of `/home/piotr/scratch/cost-rest` are identical to the tree before
this lane). Keys (all optional but `dir`):

| key | default | |
|---|---|---|
| `dir` | none | where the drives go; the log is off without it |
| `max_mb` | 8000 | the oldest drives are deleted while the log is larger (never the current one) |
| `rate_hz` | 10 | rows a second at most: a motion sample closer than 0.6 / `rate_hz` to the last row is skipped |
| `parked_hz` | 1 | rows a second while the selector is in P and the car at rest |
| `position` | true | write the position group (`pos.csv.gz`); false: no position is written anywhere |
| `flush_s` | 10 | rows reach the disk this often (what a power loss can cost) |
| `meta_s` | 60 | `meta.json` is rewritten this often |
| `hard_brake_mps2` | 3.0 | deceleration that opens a `hard_brake` event |
| `lead_max_age_s`, `slow_max_age_s`, `env_max_age_s`, `ego_max_age_s` | 1, 3, 30, 1.5 | a message older than this is "unknown" in a row |

Copying the log off the car: `rsync -a phone:/var/lib/chris/driverlog/ ~/driverlog/` (a drive is a directory of
four or five small files that never change after `closed: true`; an open one grows by appending). Nothing in the
stack uploads it anywhere.

## 3. A drive on disk

```
<dir>/<YYYYmmdd-HHMMSS>/      the drive's start, local time (re-dated when a boot's stale clock is stepped)
    meta.json                 the drive's facts: start, duration, distance, day / night seconds, event counts;
                              where the controls came from; software versions; hashes of the configuration
                              files; the camera calibration; the car's description. `closed`: false while it is
                              written, true at a clean stop, "repaired" after a power loss
    schema.json               every column (name, type, unit, source topic and field, meaning), the enum code
                              tables, the event kinds: the file is read without this code base
    samples.csv.gz            the table: one header line, one row per sample, every cell a number or empty
    pos.csv.gz                the position group (optional): t, lat, lon, hacc, heading, local east / north
    events.jsonl              event markers, one JSON object per line: {"t", "kind", ...}
```

One integrator run is one drive (the host starts the stack when the car is switched on). A drive of another boot
(the monotonic clock goes back) starts a new directory.

**Why gzip'd CSV.** The phone's Python is the system's (standard library, numpy): no Parquet or HDF5 writer there,
and none is needed. A numeric CSV is read by `pandas.read_csv`, `numpy.genfromtxt`, R, DuckDB and a spreadsheet;
gzip takes it to about 95 bytes a row. The file is a sequence of complete gzip members, one per flush, which every
gzip reader takes as one file, and which makes the log safe on a phone that has no battery: what was flushed
is whole. A member torn by the power going in the middle of a write is cut off at the next start (`repair`), so
a strict reader never meets a broken file for longer than until the next drive;
`chris_integrator.driverlog.load.read_text` reads past one in the meantime.

### Loading

```python
import pandas as pd, json, glob
drive = sorted(glob.glob("driverlog/*/"))[-1]
df = pd.read_csv(drive + "samples.csv.gz")              # empty cells are NaN
schema = json.load(open(drive + "schema.json"))
gear = df.gear.map(dict(enumerate(schema["enums"]["gear"])))   # an enum column back to its labels
ok = (df.ok == 1) & (df.cal < 3) & (df.lead_age < 0.3)         # mask by health and age

import numpy as np
a = np.genfromtxt(drive + "samples.csv.gz", delimiter=",", names=True)     # a structured array

import torch                                             # a tensor of chosen columns, NaN -> 0 with a mask
x = torch.tensor(df[["v", "a_est", "lead_d", "lead_vrel", "acc"]].values, dtype=torch.float32)
mask, x = ~torch.isnan(x), torch.nan_to_num(x)
```

or, with the standard library only and tolerant of an unclosed drive, `chris_integrator.driverlog.load.load(drive,
numpy=True)`. All drives as one frame: `pd.concat(pd.read_csv(d + "samples.csv.gz").assign(drive=d) for d in ...)`.

## 4. The table

Conventions:

* **Clock.** One row per motion sample of the car's feed (`ego`), stamped with that sample's time: the host's
  CLOCK_MONOTONIC at the receipt of the bus frame the speed came from. `t` is seconds since the drive's first row;
  `meta.drive.t0_mono_ns` and `t0_real_ns` place it. Rows are 0.1 s apart on the reference car, with the feed's
  own jitter (80-120 ms): use `t`, not the row number. Where no car feeds motion, a row is timed by the
  estimator's output for a camera frame instead (`row_src` 1).
* **Every other value is the newest one there was at that moment, with its age.** Nothing is interpolated or
  carried to the row's time: `lead_age` says how old the camera frame of the lead is (the model's latency, 0.1-
  0.2 s), `acc_age` how old the pedal sample. A learner that needs values at one instant shifts by the age; one
  that needs causality has it as it was.
* **Empty = unknown.** Never sent, too old (the limits above; the feed's hold times: controls 3 s, body 15 s), or
  declared invalid by its source. `lead` is 1 / 0 / empty: a lead, no lead, or the tracker's inputs not valid.
* **Frame and units.** SI; ISO 8855: x forward, y to the left; yaw rate, curvature, steering and lateral offsets
  positive to the LEFT (the stack's camera topics are right-positive: converted here). Speeds in m/s, limits in
  km/h as posted. Distances to other vehicles are from the camera (the car's front bumper is 2.1 m ahead of it).
* **Types.** `f<n>` float with n decimals, `i` integer, `b` 0 / 1, `e:<enum>` an integer code of `schema.enums`.

The columns by group (the authoritative list with every unit and source is `driverlog/schema.py`, copied into each
drive's `schema.json`; frozen as `tests/data/driverlog_schema_v1.json`):

| group | columns | from |
|---|---|---|
| time | `t`, `row_src` | |
| driver action | `acc` (+`_age`, `_q`), `brk` (+`_age`), `brk_p` (+`_age`), `steer`, `steer_rate`, `turn` (+`_age`), `cruise`, `cruise_set`, `cruise_age`, `gear`, `park_brk`, `ev_mode` | the vehicle feed: `controls`, `motion`, `powertrain` |
| ego state | `v`, `v_disp`, `ego_age`, `a_long`, `a_lat`, `yaw`, `still` (the bus, as read); `v_est`, `a_est`, `a_est_std`, `yaw_est`, `grade`, `grade_std`, `est_age`, `odo` (the estimator); `jerk` (derived); `eng_on`, `eng_rpm`, `soc`, `hv_kw`, `pt_age` | `ego`, `ego_state`, the feed's `powertrain` |
| lead | `lead`, `lead_age`, `lead_id`, `lead_dur`, `lead_mode`, `lead_d`, `lead_d_std`, `lead_y`, `lead_vrel`, `lead_vrel_std`, `lead_v`, `lead_a`, `lead_thw`, `lead_ttc`, `lead_stand`, `lead_dep`, `lead_prob` (the lead tracker); `m_d`, `m_v`, `m_prob`, `m_age` (the road model's own, unfiltered); `r_lead`, `r_id`, `r_d`, `r_d_std`, `r_y`, `r_vrel`, `r_v_std`, `r_ttc`, `r_age` (the object tracker's nearest in-path object); `lead_src` | `lead`, `road`, `radar` |
| neighbours | `nl_d`, `nl_vrel`, `nl_b_d`, `nl_n`, `nr_d`, `nr_vrel`, `nr_b_d`, `nr_n`, `onc_d`, `onc_vrel`, `n_obj` | `radar` (+ `decide` for the lane of an object) |
| road | `lane_w`, `lane_off`, `line_l`, `line_r`, `lane_l`, `lane_r`, `lanes_n`, `lane_idx`, `lanes_age`; `curv`, `curv_p1`, `curv_p2`; `map_ok`, `map_conf`, `map_path_conf`, `map_class`, `map_curv1`, `map_curv2`, `map_curve_d`, `map_curve_r`, `map_junc_d`, `map_limit`, `map_age`; `limit`, `limit_src`, `limit_conf`, `limit_age`, `built`, `place`, `road_cls`; `tl`, `tl_d`, `tl_age` | `lanes`, `fused`, `road.plan`, `map`, `speed_limit`, `rules`, `lights` |
| environment | `light`, `wx`, `rain_p`, `luma`, `env_age`, `wipers`, `low_beam`, `high_beam`, `fog`, `out_temp`, `gov` | `env`, the feed's `body`, `governor` |
| health | `ok`, `vis_ok`, `veh_ok`, `cal`, `cal_dyaw`, `cal_dpitch`, `model_ok`, `road_hz` | `lead.valid`, `ego_state`, `road` |

Notes a reader needs:

* **The lead is the stack's, not re-derived.** `lead_*` is the `lead` topic: the lead tracker on the road model's
  lead (with a range sensor where one feeds it), the same lead the display shows. Its `lead_d_std` is the filter's
  and the network's own uncertainty in quadrature. `m_*` is the network's raw output of the newest frame beside
  it, and `r_*` the object tracker's nearest object flagged `in_path`: three views of one question, with
  `lead_src` saying which of the two trackers had something and whether they agree. `lead_id` changes when another
  vehicle becomes the lead; `lead_dur` is how long this one has been it; the `lead_new` / `lead_lost` /
  `lead_change` events mark the changes (`how`: `cut_in` when the new one is 3 m or more nearer, `cut_out` when
  5 m or more farther).
* **Lead values that are not a vehicle's** (drives recorded before `lead.json` had `acquire_known`,
  `learn_or_coast`, `brake_stop` and `coast_front_m`: docs/RADAR.md section 19; all drives up to 3 December 2026).
  The columns are the `lead` topic's as it was, with no mix-up of columns: (a) a lead acquired from frames that do
  not know its distance (the road model's "perhaps", at its no-lead answer): `lead_d_std` above 3 m and 30 % of
  `lead_d`, at rest often with `m_prob` 0.4 to 0.7 for its whole life, among them ten minutes in P on 3 December
  (`gear` 0, 15:04:45 to 15:14:58); (b) a lead predicted into the car: `lead_d` under 2.1 m (the bumper) while `v`
  is above 3 m/s, down to 0.3 m, with `m_d` 10 m and more beyond it; (c) `lead_v` under -2 m/s: a braking lead's
  prediction taken through zero. A learner drops rows with `lead_d_std > max(3, 0.3 lead_d)`, `lead_d < 2.1` or
  `lead_v < -2` from those drives (8.4 % / 0.2 % / 0.01 % of the lead rows of 3 December). With the knobs none of
  the three is written. In P (`gear` 0) the lead is what it is elsewhere: a vehicle the road model knows (a car
  parked ahead); `lead.json` `park_none` writes `lead` 0 there instead. `r_lead` in P is the object tracker's
  object straight ahead, which nobody follows.
* **Neighbours are what a forward camera gives.** The nearest vehicle ahead in the lane to the left and to the
  right (`n?_d`, `n?_vrel`), their count, the nearest oncoming one, and `n?_b_d`: a vehicle beside or behind, which
  can only be one the tracker remembers after it left the picture. Nothing looks back: a learner of lane changes
  has no rear gap from this car. The lane of an object is the decision layer's where it judged the object, else
  its offset from the car's path against the lane width.
* **The pedal's quality.** `acc_q` carries the feed's tag (`unverified` on the reference car: the full-scale value
  of the pedal frame has not been seen). `brk_p` is the brake pedal's analogue value, 0..1 of its frame's range
  (`uncalibrated`; whether stroke or pressure is not established); `brk` is the switch.
* **Acceleration three ways.** `a_long` is the accelerometer as read: specific force, so it includes the grade
  and its own offset. `a_est` is the estimator's acceleration along the road (those two taken out). `grade` is the
  estimator's; all three are kept, raw beside estimate, because the pedal-to-acceleration map of a hybrid is
  exactly what a learner will want to fit itself (with `eng_on`, `soc`, `hv_kw` where the feed sends them).
* **Curvature.** `curv` is what the car drives now; `curv_p1` / `curv_p2` are read off the road model's plan as
  the mean curvature from the car to a point 1.5 s / 4 s ahead (2 y / x^2; on the night drive of 27 November
  `curv_p1` correlates 0.81 with the curvature driven 1.5 s later, at about half its size: a mean up to a point is
  not the curvature at it). `map_curv*` and `map_curve_*` describe the map's most likely path ahead; in a street
  grid that is often not the path taken (`map_path_conf`; the same check gives no correlation there).
* **What is not in it.** A stop line or a junction ahead from the camera: the stack has none (`map_junc_d` is the
  map's, when a position exists). The lane count without a map. Rear and side traffic. Road friction. The
  driver's gaze or any in-cabin signal.

### Events (`events.jsonl`)

`stop`, `start` (with how long the car stood and how long the lead had been moving: the driver's start delay),
`brake_on`, `brake_off` (duration, strongest deceleration), `hard_brake`, `cruise_on`, `cruise_off`, `lead_new`,
`lead_lost`, `lead_change`, `lane_change` (the car crossed a lane line, from the lane tracker), `turn_on`,
`turn_off`, `gear`, `calib` (the camera mount's state changed: the mount moved during a drive on 1 December),
`reset`, `gap`. They are conveniences computed from consecutive rows: everything in them can be recomputed from
the table.

## 5. The rate: why 10 a second

* The car's motion feed is 10 a second (one `ego` per `motion` message; the bus has speed, steering and the
  accelerometers at about 80 a second, the pedal at 40, the brake value at 160). A row per motion sample means the
  ego columns are exact samples, not interpolations.
* What the driver does is slow. On five recorded trips of 17 November (95 minutes, pedal frames at full bus rate;
  the car repository's `docs/POSITION_FEEDER.md` 13.7) the share of the accelerator's variance above 2 Hz is 0.4-
  0.6 %, above 5 Hz 0.07-0.17 %; the brake's 0.3-0.4 % and 0.08-0.10 %. Sampling the newest value 10 times a
  second and interpolating gives the full-rate pedal back within 0.002-0.005 rms, where one count of the pedal is
  0.005. Twenty a second would gain 0.001-0.002.
* The perception it is paired with is no faster: the road model runs 10-15 times a second on the phone (20 when
  it keeps up), the lights 3-4.
* A motion message costs the receiver a full estimator step, so the feed's rate is not raised for the log's sake.

## 6. What it costs

**Disk.** The 14 converted drives (2.79 h, 87 838 rows): 8.85 MB with the position group, 3.2 MB per hour of
stack time (2.0-3.6 by drive; about 95 bytes a row, the position group a tenth of it). 8 GB hold some 2500 hours.

**CPU.** A row is built in Python from the newest messages (about 20 look-ups, 140 cells) on the mixer's thread;
compression and writing are on a thread of the writer's own (about 100 rows, 10 kB, every 10 s).

| measured on the laptop (i7-8850H; other lanes were running on it) | |
|---|---|
| CPU time per row, compression and file writes included (`time.process_time` over 3000 full rows, three runs) | 0.065-0.069 ms |
| the plug-in's own wall time in `tools/cost_bench.py run /home/piotr/scratch/cost-rest/bench.cap.gz --gc freeze` (1961 rows in 3035 road frames; three runs) | 0.13-0.18 ms per road frame |
| the whole per-frame path in the same runs, off / on (CPU) | 3.13-3.28 / 2.69-3.43 ms: the difference is inside the machine's noise |
| the slowest single call in those runs (`max_ms`; not attributed: the first row of a drive writes `schema.json`, repairs unclosed drives and applies the retention on the mixer's thread) | 3.5-6 ms |

Scaled to the phone (10-16 times slower): **0.7-1.1 ms of a little core per row, 7-11 ms a second (about 1 %
of that core)**, which is 0.5-0.9 ms per road frame at 13 frames a second, against the 12 ms the integrator takes
per frame on a real drive and 44 ms on a dense scene, of 50. The pessimistic reading (the loaded cost_bench wall
figure scaled the same way) is 1.3-2.9 ms per road frame, and its slowest call 35-100 ms. **None of
this is measured on the phone**: after switching it on, `GET /v2/mixer` (plug-in `driverlog`: `ms_per_call`,
`max_ms`) says what it is; `"rate_hz": 5` halves it.

With the plug-in off: `cost_bench.py diff` of this tree against ec0775e on `bench`, `sim1`, `sim2`: IDENTICAL
(three of three).

## 7. Recordings made before the log existed

`tools/driverlog_convert.py SESSION... --out DIR [--pack PACK]` pushes a recorder session's INPUTS (`road`, `ego`,
`vehicle`, `gnss`, `lights`, `signs`, `env`, `calib`, `camera`, `governor`) through this checkout's whole stack,
off line on the messages' clock, with the plug-in on: the same code writes the same table. What differs from a
drive logged on the car, and each converted drive's `meta.source` says so:

* the perception is today's code on the recorded inputs, at the full frame rate (the `radar` and `decide` of the
  day were recorded thinned, or not at all before 30 November), with the code's default knobs unless
  `--config-dir` gives the car's files;
* the controls are the recorded `vehicle` topic: two a second, at once on a switch. `acc` is a staircase with
  `acc_age` up to 0.5 s and more (on change the feed repeats a steady value once a second);
* `turn`, `brk_p`, `wipers`, `v_disp`, the powertrain columns are empty: the feed did not carry them.

## 8. What the car's feed must send

The log reads the vehicle input store directly (the mixer's service `vehicle_store`), so whatever the feeder
sends in `controls` at its own rate is in the table at that rate; the `vehicle` topic's two a second are only the
topic's. Vehicle input API 1.2 (docs/VEHICLE_INPUT.md) adds what a driver model wants and 1.1 lacked:
`motion.speed_display_mps`, and the message type `powertrain` (`engine_on`, `engine_rpm`, `ev_mode`, `soc`,
`hv_power_kw`). `controls.brake_pressure`, `controls.turn_signal` and `body.wipers` were in 1.1 and never fed.

## 9. The recordings converted, and a first look at the driver

All of it is on the laptop only: drives in `/home/piotr/scratch/driverlog/drives/`, the look in
`/home/piotr/scratch/driverlog/look/` (`look.json` and six PNG plots; `tools/driverlog_look.py`).

### 9.1 What there is

18 recorder sessions (22 November - 1 December 2026); 4 skipped (the stack was on, the car covered under 50 m),
14 converted with the map pack: **2.79 h of stack time, 1.68 h moving, 45.7 km, 0.88 h with a lead; 87 838 rows**.

| | hours (moving) |
|---|---|
| by the camera's light label: day / dusk-dawn / night | 0.02 / 0.86 / 0.77 (the label calls an overcast late-November noon "dusk_dawn": by the clock about 0.55 h are daytime drives, 0.3 h around sunset, 0.8 h after dark) |
| rain (the camera's weather label; no wiper signal) | 0.46 |
| cruise control active | 0.09 (5 engagements) |
| by speed: under 18 / 18-29 / 29-40 / 40-50 / 50-65 / over 65 km/h | 0.57 / 0.31 / 0.25 / 0.31 / 0.18 / 0.005 |
| steady following (time gap under 3.5 s, closing under 1 m/s) | 0.29 |

Events: 203 stops, 198 starts, 406 brake applications, 9 decelerations beyond 3 m/s^2, 137 leads acquired, 19 lead
changes, 5 cruise engagements, 0 lane changes found by the lines (city streets), 53 changes of the camera
mount's calibration state. Rows with the estimator's verdict "not valid" while moving: 0-4 % in most drives,
19 %, 36 % and 37 % in three (22 Nov 20:22, 30 Nov 11:56, 27 Nov 19:57): a learner must mask them, and the log
lets it.

The converted lead is the car's own of the day: against the recorded `fused.lead` (2 a second) on 27 November
20:26 and 1 December 10:01, present in both 46 % / 52 % of the messages, in one only 0.6 % / 1.2 %; distance
difference median 0.00 m, 90th percentile 0.6-0.7 m; relative speed 90th percentile 0.3 m/s.

### 9.2 The driver (evidence that the table carries him; 1.7 h of city driving, not a profile to rely on)

Gaps are to the lead's bumper (distance from the camera less 2.1 m); speeds are the car's true speed (the
speedometer shows 5-12 % more).

| | |
|---|---|
| **Time gap while following** (`gap_by_speed.png`) | median 1.7 s, first decile 1.0 s, ninth 2.9 s. By speed: 1.9 s at 7-18 km/h, 1.5 s between 18 and 50 km/h, 2.1 s at 50-65 km/h (131 s of data). Tenth percentile 0.8-1.0 s above 18 km/h |
| **Approach to a standing lead** (`approach.png`) | 13 approaches from 11 km/h or more: strongest deceleration 2.4 m/s^2 median (1.4-3.1 first to ninth decile), mean 1.6; the car stops 2.3 m behind the bumper (1.5-3.1). In 11 of 13 the brake was already pressed when the lead was first tracked as standing: where the driver STARTS to brake for a queue is beyond what the lead tracker sees (standing leads from 25 m by day, less at night), so today's data cannot give the brake-onset rule |
| **Start from rest** (`launch.png`) | behind a lead (52): 2.7 m/s after 2 s, 4.4 m/s after 4 s, mean acceleration over the first 2 s 1.4 m/s^2 (0.8-1.9), peak 1.9. Alone (22): 3.5 and 5.7 m/s, 1.8 m/s^2 (1.1-2.2), peak 2.2. Delay between the lead moving and the car moving (36 starts): median 1.2 s, first decile 0.45 s, ninth 2.9 s |
| **Envelope** (`envelope.png`) | acceleration 1st / 5th / 95th / 99th percentile -2.15 / -1.28 / +1.21 / +1.85 m/s^2; it narrows with speed (+-2.4 at walking pace, -1.0 / +0.9 at 54 km/h). Jerk -1.5 / -0.8 / +0.6 / +1.6 m/s^3. Lateral acceleration 1.0 m/s^2 at the ninth decile, 2.8 at the 99th percentile |
| **Speed against the limit** (`speed_vs_limit.png`; free, steady driving) | limit 50 (687 s): median 44 km/h true, about 48 shown, ninth decile 57; limit 40 (365 s): 43.5; limit 30 (270 s): 34, with a ninth decile of 55 that says the stack's limit was wrong there more than that the driver ran 55 in a 30; "90" (64 s): 52, a default the stack assumed outside a built-up area. The limit column is the weak one of this comparison, not the speed |

**A car-following law fitted to the driver** (`follow_fit.png`). 189 windows of following (10-20 s each, 59.6
minutes, 10 drives). The intelligent-driver model, fitted in closed loop: the law drives the car behind the
RECORDED lead from each window's first state, and the fit makes its gap the driver's.

| | time gap T | gap at rest s0 | acceleration a | comfortable deceleration b | desired speed |
|---|---|---|---|---|---|
| the stack's default following law (DESIGN 17.3) | 1.4 s | 2.0 m | 1.5 m/s^2 | 2.0 m/s^2 | 1.1 x limit |
| fitted, all windows | 0.99 s | 2.36 m | 2.35 | 1.06 | at the bound: not identified |
| fitted on either half of the drives | 0.89 / 1.04 s | 2.59 / 2.31 m | 2.61 / 2.50 | 0.73 / 1.74 | |
| under 30 km/h (156 windows) / over (33) | 1.05 / 0.90 s | 2.35 / 1.12 m | 3.0 / 1.0 | 1.2 / 1.1 | |

| scored on the drives it was NOT fitted on (two halves) | default law | fitted law |
|---|---|---|
| closed-loop gap error, rms | 8.4 m / 6.8 m | 4.7 m / 6.3 m |
| closed-loop speed error, rms | 1.08 / 0.99 m/s | 0.75 / 0.89 m/s |
| one-step acceleration error, rms (the driver's own acceleration: 0.61 m/s^2 rms) | 1.9 / 1.9 m/s^2 | 2.8 / 2.3 m/s^2 |

What that says:

* The time gap and the standstill gap are identified and stable between halves of the data (T 0.9-1.05 s, s0
  2.3-2.6 m): this driver follows about 0.4 s closer than the default law. The maximum acceleration comes out
  near 2.5 m/s^2, as the starts show. The comfortable deceleration is NOT identified (0.7 to 1.7 between halves),
  nor is the desired speed: the windows hold little closing on a slower lead and no free driving.
* Held out, the fitted law tracks the driver's gap better than the default in one half clearly (4.7 against
  8.4 m) and in the other marginally (6.3 against 6.8 m). Above 30 km/h the default law is far off (17 m rms, 8 m
  too long a gap); under 30 km/h the two are equal (4.1 m): in a creeping queue the gap is not what a time-gap
  law explains.
* As a predictor of the driver's acceleration at an instant, the law is worse than predicting none (1.9-2.8
  m/s^2 against 0.61): its interaction term squares a gap that is known to a metre, and a driver does not react
  to the instant. A model of the driver's acceleration needs history and anticipation: a learnt policy, which is
  the reason for the log, has room that a four-parameter law has not.

**Against `ego_follow`** (the decision layer's follower future, DESIGN 17.3). That lane found the default law
1.0-2.1 m/s^2 below what the driver does and patched it per frame: the law's rest gap and time gap are "its own or
the present ones, whichever are shorter", the car's own acceleration is the law's maximum up to `ego_a_max`.
The log gives the same finding as numbers of the driver instead of the frame: T about 1.0 s, s0 about 2.4 m,
acceleration about 2.5 m/s^2, a start delay of 1.2 s behind a lead. A per-driver profile learnt from the log
should feed `ego_follow` as its PRIOR (the law's parameters, per speed band once the data is there), with the
present-gap rule kept on top: the prior is right on average and the present gap is right now. Not before the
profile rests on more than an hour of following, and not for `b` until approaches from range are in the data.

### 9.3 How much driving a personal longitudinal model needs, and what today's data cannot support

An estimate, from the rates above (per hour of MOVING time: about 45 starts, 8 approaches to a standing lead,
5 hard brakings, 11 lead changes, 10 minutes of steady following) and from how the fit behaved:

* **A parametric profile** (time gap, rest gap, start acceleration and delay, braking level, speed against the
  limit; per speed band and for day / night, dry / wet): what one hour of following gave for the city band (T to
  +-0.1 s) is wanted for 6-10 cells: **10-20 hours of mixed driving**, of which several outside the city.
* **A learnt longitudinal policy** (a small network on this table: the pedals or the acceleration from the lead,
  the ego state and the context): a few hundred examples of each manoeuvre that matters, the rare ones deciding:
  300 approaches to a queue is about 40 hours, cut-ins and hard brakings more. **30-100 hours** is the plausible
  range; under 10 hours it would learn city following and starts and nothing else.
* **Not supported today, whatever the method:** anything above 65 km/h (18 s of data), cruise use (5.5 minutes),
  daylight in clear weather (none: every drive is overcast, dusk or night), dry-road braking limits, where the
  driver starts to brake for a queue or a red light (the lead and light ranges), lane changes and anything
  lateral (no turn signal, no rear view, city streets), pedal dynamics faster than 2 Hz in the converted drives
  (the live log has them at 10), the brake's analogue value, the engine's state.

## 10. Doable? What the log is and is not

**Not covered by what was recorded before.** The recorder's sessions hold the raw material (this lane's converter
proves it), but thinned where a driver model needs it most (pedals at 2 a second), in a shape that has to be
replayed through the whole stack to be read, and they are deleted after about ten hours of driving. The driver
log is the thing to keep.

**Doable, in stages, and the first two need nothing the car lacks:**

1. **Log** (this lane). Every drive from now on. Feed additions on the car side: the brake's analogue value, the
   speedometer, the powertrain.
2. **A driver profile**: the parameters of 9.2 per regime, refitted as drives accumulate, with their spread;
   feeding the decision layer's priors (`ego_follow`, the alert thresholds: a headway alert that knows this
   driver follows at 1.0 s and not 1.4).
3. **A shadow planner**: "what I would do now" (an acceleration, later a path) computed on the car from the
   profile or a learnt policy, never acted on, logged beside what the driver did. Its error against the driver IS
   the evaluation, and the log already has the column to compare with. Advisory use at most (a hint on the
   display).
4. **Anything further** needs what this car does not have: actuation (none; a 2nd-generation Prius has no
   steering actuator and no accepted way to command its brake or throttle), a rear and side view for lane
   changes, and for a policy from pixels the pixels:

   * The camera daemon keeps no video on the phone: `camerad-dvr` decodes each frame of the USB dashcam into the
     ring and keeps one preview JPEG; the recorder copies one a second (and the load governor may switch that
     off). The dashcam records on its own card by itself (the `camera` message's `recording` flag; its burned-in
     clock was unset on the bench); its loop length, and pulling files from it over the USB protocol's playback
     mode, were not examined.
   * The road model's feature vector exists at every model run: 512 floats (`hidden_state`), kept inside modeld
     as the policy's history and not published. Written by modeld to a side file as half-floats it is 1 kB a run:
     20 kB/s at 20 frames a second, 74 MB an hour, 0.6 GB per 8 hours: affordable beside the log, and the right
     input for a learnt policy that is to see more than the lead (it is what openpilot's own policy reads). Not
     built: it is a change in roadsense's modeld, and its cost there has to be measured on the phone.

The honest size of it: a personal LONGITUDINAL model (how close, how hard, how fast, how soon) is a realistic
result of a season of logged driving. A self-driving model is not a result of logs from this car at all.
