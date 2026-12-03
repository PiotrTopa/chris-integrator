# The native core

On a slow core (the reference deployment runs chris-integrator on a phone's little core) the price of Python
is the budget, so the arithmetic and the text work of the per-message hot path are written in C: one translation
unit, `chris_integrator/native/src/chris_native.c` (it includes `predict.c` and `decide.c`, the prediction and the decision layer's parts), compiled to one module, `chris_integrator/native/_chris_native.abi3.so`.
The module is part of the package: it is required, and every function in it exists once. There is no second,
pure-Python implementation of what is native, and no switch between two.

    python -m chris_integrator.native      the module in use, and its self-test on this machine
    GET /v2/health  ->  "native": {"active": true, "implementation": "native", "parts": [...], "version": 9, "module": "..."}
    the daemon's first log lines: "native core version 19 (_chris_native.abi3.so; json, round, interp, ekf, lanes, radar, predict, decide)"

A package without the module (or with one of another version) does not import: the error says that the native
core is not built, does not load, or is of the wrong version, and how to build it (below).

## The rules

* **One implementation.** What is native is written in C only; the Python around it prepares the arrays and
  takes the results. A part that is moved into C loses its Python code in the same change.
* **What is not ours stays CPython's.** Where the C code cannot be certain to give CPython's result for an input
  (a type the JSON writer does not know, a number beyond the reader's exact path, a float next to a decimal tie
  in `round`), it hands that input to CPython's own function: `json.dumps`, `json.loads`, `builtins.round`. That
  is the standard library deciding, not a second implementation of ours.
* **Exact where it can be.** Elementwise steps are written in the order numpy (or Python) computes them, with
  plain IEEE arithmetic (`-ffp-contract=off`: no fused multiply-add), so they give the same bits. Sums of
  products are added in index order: correct to the last bit or two, not the bits a BLAS gives ("to rounding").
* **Held to known results.** `tests/test_native.py` holds every function: JSON and rounding against CPython's
  json and round; the rest against what the pure-Python references gave before they were removed, frozen as
  golden data (`tests/native_cases.py` makes the inputs, `tests/data/native_golden.json.gz` holds the results:
  the digest of every exact result, the values where a result agrees to rounding). A change to a native function
  that changes a result fails those tests; a deliberate change records new golden data and says why.

## What each part does, and what "the same" means

| part | native function | what it gives | held to |
|---|---|---|---|
| `json` | `dumps(obj)` | `json.dumps(obj, separators=(",", ":"))`, byte for byte; `json.dumps` itself for what the writer leaves to it | `json.dumps` |
| `json` | `loads(bytes or str)` | `json.loads`: the same objects (types, values, sign of zero, key order); `json.loads` itself for what the reader leaves to it, so errors are CPython's | `json.loads` |
| `json` | `trim_road(line, ...)` (fastjson) | the `road` line without the members the default stack does not read, cut from the bytes | golden: the bytes |
| `json` | `slim_road_line(road)` (io/recorder) | the recorder's reduced `road`, written in one pass: lists rounded (`round(v, n)`, None stays null), keys as json converts them | golden: the text |
| `round` | `round(x, n)`, `round_list(list, n)` | `builtins.round`: the same value and type | `builtins.round` |
| `interp` | `interp_all(xs, ys, qs)` (trackers/view) | the view's table walk | golden: values and types |
| `interp` | `view_prep`, `view_blend` (trackers/view) | a drawn line's points, reach and jump (CPython's compensated `sum`); its two smoothing stages | golden |
| `lanes` | `lanes_measure`, `lanes_predict`, `lanes_fit`, `lanes_apply`, `round_lists` (trackers/lanes) | the lane tracker's array steps | golden: the bits |
| `lanes` | `geom_centre`, `geom_reach` (trackers/roadgeom) | the road geometry's centre line from the camera and its reach (a configured number stays its own object) | golden: the bits |
| `ekf` | `ekf_project`, `ekf_update`, `ekf_sym` (core/ekf) | one scalar row of the filter | golden: the bits for rows of one state index (most rows); the projection to rounding for rows over several states |
| `ekf` | `ekf_predict` (core/ego) | the process model | golden: state and transition to the last bit (sin, cos, exp of the C library), covariance to rounding |
| `ekf` | `ekf_rts` (core/ego) | one smoother step | golden: to rounding |
| `ekf` | `ekf_run` (core/ekf `Filter._run`) | the filter's pass over its queued entries (re-runs after late rows included): prediction, every row's projection, gate, Student-t weight and correction, the entry's symmetrisation; each row's first innovation to its class's window and trend; Python only for the rows' models h(x), a row's callback, the integrator's hooks when a verdict changes or holds | golden: every bit over an arithmetic model; over the estimator's model the decisions exactly, the states to rounding (sin, cos, exp) |
| `ekf` | `NisWindow` (core/monitors `NisMonitor` subclasses it), `Trend` (core/fdi) | a row class's innovation window (median from an ordered copy; statistics.median while a NaN is in it) and its signed trend | golden: the window every bit; the trend's verdicts exactly, its sums to rounding (exp) |
| `ekf` | `SelfWindow` (core/monitors `SelfCheck` subclasses it), `StreamState` (core/fdi `Stream` subclasses it) | a source's stated over characterised uncertainty on evidence time (two medians from ordered copies); a raw stream's run, repeat share, noise and wild samples (the texts and the held findings stay in Python) | golden: every bit |

What the estimator's native parts do with inputs the stack does not produce (where the removed Python differed):
a row whose innovation variance is exactly zero gives an infinite or NaN statistic instead of Python's
ZeroDivisionError; a row's prediction, value and variance are read as floats (`float()`), so a numpy scalar
becomes a float of the same value: the monitors hold floats where the Python held numpy scalars (the same bits;
only `round()` of a value next to a decimal tie could differ, numpy rounding by its own rule); a state that is
not float64 is made a float64 copy; a stream's value beyond 2^53 is read as the nearest double.
| `radar` | `Hyp` (radar/tracker: the objects' trees of hypotheses, the clusters and their global hypotheses; `cycle`: one scan of the tracker in one call (`Tracker.process`): which objects take part and what the scan needs to know of each, the detections as rows, then the scan: the step of every leaf, gate and likelihood ratios, the scan's common angle, clusters, ranked assignments (Murty), births, updates in Joseph form, N-scan pruning, and what it did to every object, written into the tracker's table of objects; `after`: what follows the sightings: earlier predictions checked, trajectories, predictions written down, each sighted story's past smoothed backwards to the lag (the gain of every step kept with the step and used again while its inputs are the same bits); `history`: an object's trajectory, smoothed when asked for; `drop`, `rows`, `chain`, `leaves`, `start`, `info`, `clusters`, `dump`, `load`) | which detection is whose, over several scans (docs/RADAR.md) | golden: calls of `cycle`, `after`, `history` and `drop` on simulated drives, the hypotheses, rows and table after them (discrete results the same, numbers to rounding) |
| `radar` | `radar_peek`, `radar_peek_models`, `radar_life`, `radar_merge`, `radar_register`, `radar_combine_rows` (radar/tracker, on rows of the state array) | the motion model without committing, and the objects' upkeep | golden: to rounding |
| `radar` | `radar_look` (radar/tracker `Tracker.look`) | several objects' rows of the table and the starts of their primary rows' records, as lists: the arrays' own numbers | `tests/test_exact_savings.py`: the arrays indexed, every bit |
| `radar` | `radar_cells` (an extended sensor's returns grouped into cells), `radar_groups`, `radar_group_support` (rows, queues, platoons and what a row says about a member) (radar/tracker) | docs/RADAR.md 4 and 7 | golden: to rounding |
| `radar` | `radar_frame` (radar/box) | the message's objects: their numbers, flags with their hysteresis, the dicts | golden: to rounding; digests of three drives' messages (x86-64) |
| `radar` | `radar_h` (radar/sensors: camera kinds b, rb, rbh, bt with and without the scale-rate row, microwave radar, position), `radar_marginals`, `radar_assign`, `radar_kbest`, `radar_predict1`, `radar_still1`, `radar_transition1` (one hypothesis; tests and tools) | measurement functions, pairings' probabilities, assignment, ranked assignments, one hypothesis' step | golden |
| `predict` | `predict_frame` (chris_integrator/predict: one frame of the predictor: the road's curvilinear frame, every object's lane filter, manoeuvre filter, futures with their covariance, car following, the joint weights of interacting road users, the car's own futures), `predict_score` (a past prediction against what happened), `predict_cfg`, `predict_names` | the predictor's arithmetic; source file `native/src/predict.c`, included by `chris_native.c` | golden (`tests/data/predict_golden.json`, recorded from this code: there never was a Python implementation): to 2e-5 (sin, cos, exp, erfc of the C library); behaviour by `tests/test_predict.py` |
| `predict` | `predict_pack` (the radar message's objects into the array `predict_frame` reads), `predict_message` (the `radar_fut` message and its parts: futures, lane and intent dicts, `ego_fut`), `predict_futs`, `predict_handoff` (the prediction as the decision layer takes it in process: arrays with the message's rounded numbers), `predict_check_take`, `predict_score_batch`, `predict_score_add` (the self-check: a kept batch takes its objects' places; scored predictions into the sums) | the predictor's glue around the frame (predictor.py `_objects`, `Prediction.message` / `lane_dict` / `intent_names` / `ego_fut`, selfcheck.py `_score` / `add` until 2026-11-24) | the messages recorded before it moved (`tests/data/decide_port_golden.json.gz`, `tests/test_decide_port.py`: `radar_fut` as text), rows and sums by hand in `tests/test_predict.py` |

The lane tracker's steps are exact because its arithmetic is elementwise, and its two means over the gate points
are added in sequence, as numpy adds a masked selection. The road geometry's arc length is a sequential sum of
`hypot`, as `np.cumsum` takes it.

"To rounding": the C code adds sums of products in index order with plain IEEE arithmetic; numpy's BLAS (which
gave the frozen results) adds them in an order of its own, with fused multiply-adds on ARM. Both are correct to
the last bit or two of a double. After the monitors and trackers, on recorded drives, that shows as a handful of
messages per drive in which a number that rounds to zero carries the other sign (`-0.0` / `0.0`) and, rarely, a
last printed digit; lane report L50 has the counts.

| `decide` | `decide_eval` (the evaluation alone: tests, golden data), `decide_inst_prob`, `decide_draws` (`native/src/decide.c`, included by chris_native.c) | per object, mode and car mode: collision probability over the horizon (quasi-Monte Carlo on fixed Halton draws, or the exact Gaussian over the footprints' Minkowski sum per time), required braking / steering / combined demand, threat numbers, time-to-brake / -steer, time to collision, headway, levels | closed forms (required deceleration v^2 / 2d, latest onset), the exact integral against products of normal distributions and against sampling; golden `tests/data/decide_golden.npz` (`python3 tests/data/make_decide_golden.py`): to rounding, bisected demands and times within their tolerances (0.06), Monte Carlo shares within 0.01 |

| `decide` | `decide_frame` (one radar message: the contract's futures as arrays or the degraded ones, each object's footprint, the evaluation, the records of `decide.objects[]`, the level shown, the list's order), `decide_path` (the road model's plan as a polyline) | the decision layer's glue (decide/futures.py `build`, `contract_modes`, `cv_future(s)`, `ego_futures`, `_project`, `_along`, `extent` and the heading helpers; threat.py `evaluate`, `available`, `object_record`, `pairs_record` until 2026-11-24) | the `decide` messages recorded before it moved (`tests/data/decide_port_golden.json.gz`: with the prediction, with the degraded futures, from `radar_fut` messages alone), the evaluation's arrays of the fixtures bit for bit as the Python glue made them (they are `decide_golden.npz`'s inputs), behaviour by `tests/test_decide.py` |

The decision layer's evaluation was written native from the start (no Python reference was removed): what holds
it are the closed forms and the independent references of `tests/test_decide_native.py`, and its golden data
freeze it. The glue around it (and the predictor's) was Python until 2026-11-24 and moved as a port: the same
arithmetic in the same order, held to the messages it gave before. Where Python's arithmetic is not the C
library's, the C code does what Python did: `sum()` of floats is compensated (CPython from 3.12: `df_sum`),
`math.hypot` is CPython's own algorithm (`df_hypot`; numpy's is the C library's), `x ** 2` of a float is the C
library's `pow` (kept from being folded into `x * x`: the two differ in the last bit now and then), `%` is
`fmod` with Python's sign rule, `numpy.interp` is `df_interp`. On the development machine the evaluation's input
arrays are the same bits as the Python glue's in every frame of the simulator runs compared. On another C library
(the phone: musl) sin / cos / atan2 / pow may differ in a last bit, as they did between its Python and this
machine's; `python -m chris_integrator.native` holds two frames of it to 1e-9 there
(`chris_integrator/native/_decide_selftest.py`).

### The radar: native only

The radar (`chris_integrator/radar`) has no Python implementation of its arithmetic: the motion model, the
measurement functions, a scan (step, association over several scans, update, the start of an object), the objects'
upkeep and the message's objects are C only. Python keeps the objects' life (states, votes, records, merging),
the message's assembly around the objects, and the glue. The objects' numbers live in one float64 array of the
tracker (`tracker.State`): a row of 408 numbers per node of an object's tree of hypotheses (`tracker._LAY`: motion
hypotheses, free estimate, combination, extent, the step that led into the node, the node's record). Which rows
are in use, the trees' links, the clusters and their global hypotheses are held by the native object `Hyp`
(docs/RADAR.md), which reads and writes the rows in place; `Hyp.dump()` / `Hyp.load()` give and take all of it as
plain lists. Beside the rows the tracker keeps a table of its objects (one row per object: `tracker.OT_*`) and their
trajectories, which `Hyp.cycle` and `Hyp.after` read and write: a scan is two native calls whatever the number of
objects, and the Python between them is what a sighting means for an object's record (class vote, the detector's
score, its sensors).

How it is held: `tests/data/radar_golden.npz` holds calls of every native radar function and of `Hyp.cycle` /
`Hyp.after` / `Hyp.drop` sampled on simulated drives (arguments, the hypotheses before, the result, the rows written, the
hypotheses after), replayed by `test_radar_golden`: discrete results the same, numbers within 1e-7 of their size.
`test_radar_messages_digests` holds three simulated drives' messages byte for byte on the development machine;
`python -m chris_integrator.native` checks a few results on a target (`native/_radar_selftest.py`). All three are
recorded anew, after a deliberate change, with one command:

    python3 tests/data/make_radar_golden.py

(Until native version 7 the radar's functions were held to what a Python reference had given before it was
removed; version 8 replaced the association and the update, and the recorded results are the native core's own
from then on.) A state that is not finite is computed like any other: NaN and inf go where the arithmetic takes
them, and the upkeep drops such an object.

### The radar's covariance arithmetic

Every covariance the radar writes is symmetric to the bit and positive semi-definite by the way it is computed,
not by a repair afterwards:

* **A detection taken** (`r_take`: `radar_update`, `radar_first_rate`): Joseph form. With `A = I - K H` the new
  covariance is `A P A^T + K R K^T`, and for a detection taken with weight beta
  `(1 - beta) P + beta (A P A^T + K R K^T) + beta (1 - beta) dx dx^T`: a sum of positive semi-definite terms for
  any gain, so an error in `K` or `S` cannot make it indefinite. The form used before, `P - K S K^T`, subtracts
  nearly equal numbers where a detection takes most of a variance away (a box height that pins the size, a
  range that pins the angle offset) and left small negative eigenvalues behind, which the next prediction
  amplified. Only the upper triangle is computed; the lower one is its mirror.
* **Prediction** (`r_predict`): `F P F^T + Q`, symmetrised. **Mixing and combination** (`r_mix`, `r_combine`,
  `r_peek_part`): weighted sums of covariances and of outer products of mean differences, the upper triangle
  computed and mirrored.

What Joseph form does not give: with a detection more than about ten orders of magnitude more precise than the
state (`R / (H P H^T)` below 1e-10), `A P A^T` itself cancels below the rounding of `P`, and a variance can come
out negative at the level of 1e-16 of the largest one. No sensor of the stack is near that (a bearing of 0.15
degrees against a place known to metres is 1e-6); a square-root (Cholesky factor or UD) filter would hold there
too, at the price of re-factorising at every mixing step of the interacting hypotheses, and was judged not worth
it. `tests/test_native.py::test_radar_update_keeps_the_covariance_symmetric_and_positive` holds the property over
random states with detections up to 1e-10 of the state's variance, many in a row.

### Ego-motion hygiene: a source file of the estimator's part

`chris_integrator/native/src/egomotion.c` ([EGO_MOTION.md](EGO_MOTION.md)) is included by `chris_native.c` just
before the filter pass, which calls its `eh_eval` (the rows' measurement functions: a row's model is `(kind,
indices, parameters)`). Its types `Stand` (the standstill, confirmed) and `Lag` (a time offset estimated outside
the filter) are added by `egomotion_types()` in the module's init, its function `ekf_h` by the macro
`EGOMOTION_METHODS` in the method table: three lines of `chris_native.c` besides the include and the pass's use.
Plain IEEE arithmetic in the order written; `tests/test_ego_motion.py` holds the measurement functions to the
last bit and the two types to frozen numbers.

### The predictor: a second source file

`chris_integrator/native/src/predict.c` holds the `predict` part. It is not a second module: `chris_native.c`
includes it (one translation unit, one binary; the build scripts compile `chris_native.c` as before) just above
its method table, where the macro `PREDICT_METHODS` adds the part's functions (`decide.c` likewise: `DECIDE_METHODS`). It uses that file's array
helpers and nothing of the other parts; its names carry a `P` / `p_` / `pp_` prefix. Its constants are one list in
the C file (`PCFG`: name and default), which Python reads (`predict_cfg()`) and hands back as an array: there is
no second copy of a default. Its results were never a Python program's: the golden data
(`python3 tests/data/make_predict_golden.py`) and the target's self-test
(`python3 -m chris_integrator.native._predict_selftest record`) are recorded from the C code after a deliberate
change, and what the code must DO is held by `tests/test_predict.py` and judged by `tools/predict_eval.py`.

Since 2026-11-24 (lane CURVES) the predictor's row 0 of `modes` carries, beside the number of futures, the
probability of the place in the car's way for an object given futures of two places (`modes[i, 0, 1]`, 0: one
place); `predict_handoff` hands it on as state 3 + p in the rows' third column, `predict_message` as the object's
`lane_res`; `decide_frame` then takes such an object's futures at their weight (the future named `parked`, the
place beside the way, at the lanes' floor), starts a prepended "now" at the future's own first place, and writes
`p_place` into the record. One spare slot of an object's kept state is in use (`PS_MOVED`: seen to move); two
spare slots of the road row carry the street's count (`PR_ROWL`, `PR_ROWR`). The constants are in `predict_cfg()`
(`lane_los`, `lane_mem`, `lane_hyp`, `lane_hyp_min`, `lane_hyp_stand`, `ego_kap_back`, `motion_scale`,
`motion_scale_rel`, `motion_scale_v`); with `lane_los` 0, `lane_mem` 1, `lane_hyp` 0, `motion_scale` 0 and
`ego_path_p` 0.8 the code computes what it computed before. The native version is unchanged (11): no function's
arguments or results changed shape.

Since 2026-11-24 (lane SPREAD) an object's row of `predict_pack` / `predict_frame` has a 28th number (`PO_RHO`: the
radar's `std_rho`, NaN where not given; the widths are the native core's own, `predict_names()`), the last four
slots of an object's kept state are in use (`PS_DANCH`, `PS_TON`, `PS_DPREV`, `PS_TCH`: where a pedestrian stood,
for how long it has been away from there, its offset when that last changed and how long ago), and
`predict_cfg()` has `std_rho`, `ped_gap`, `ped_gap_s_m`, `ped_onset` (with `ped_onset_m`, `_span_m`, `_range`,
`_tau_s`, `_v_min`, `_v_max`), `ped_carry`, `ped_cov`. With `std_rho` 0 or no `std_rho` in the message, `ped_gap`
1, `ped_onset` 0, `ped_carry` 0 and `ped_cov` 0 the code computes what it computed before (the goldens and digests
recorded before held with them so); `ped_onset` and `ped_carry` are 1 by default since, and
`tests/data/predict_golden.json` and `decide_port_golden.json.gz` were recorded anew for that (a crossing
pedestrian's intent by 0.005; 60 of 511 `radar_fut` messages, one `decide` message by 0.003 of a collision
probability, no level, no stage; and once more for the alerts' `unsaid_needs_object`: `suppressed` of 21 `decide`
messages). `decide_frame` reads further
constants where its array reaches them (`DX_HOLD`..: an array of the earlier length is taken as "off") and writes
`hold` into a record where the knob is on; `decide_gaps(objects, v, path, cfg)` is new (what is hidden between
standing vehicles; the plug-in asks for it only with `gaps` on and only where the native core has it). The native
version is unchanged (12): the row's width is the native core's own word (Python reshapes by `predict_names()`'s
width and reads no column beyond the 25th), the further constants are optional, the new function is asked for only
where it exists: this Python runs with a version-12 binary built before the change, and the binary with the Python
before it.

Since 2026-11-28 (lane DSTART, docs/DESIGN.md 17.3) `predict_cfg()` has `v_track`, `start_go`, `ego_follow` (with
`ego_front_m`, `ego_a_max`, `ego_ff`, `ego_dv_fol`, `ego_dv_free`, `ego_fol_hz`), `ego_arc` (with `ego_arc_r_min`,
`ego_yaw_trend_s`), all off; the three spare numbers of `predict_frame`'s `ego` row are in use (`PE_FOL`,
`PE_FOLDT`: the belief "the driver is following" of the frame before and the time since; `PE_WDOT`: the yaw rate's
change over the last half second; zeros: none); `decide_frame` reads four further constants where its array reaches
them (`DX_TURN_REL`, `DX_SCREEN`, `DX_SCREEN_EXIST`, `DX_SCREEN_SEEN`), writes `screen` into a record and, with
`screen` on, keeps the ids of refuted objects in the dict of the levels shown under `"_refuted"`. With the knobs
off the code computes what it computed before (the goldens and the three captures' dumps). No function's arguments
or results changed shape and the native version is unchanged (16): this Python runs with a version-16 binary built
before the change as long as the new constants are not named in `predict.json` (the predictor refuses a constant
the binary does not have; the decision layer's further constants are ignored by it).

### Inputs the C code takes, and what it does with others

* Arrays: float64 (index arrays: the platform's 64-bit integer), C-contiguous. The Python around a call makes
  lists and views into such arrays first (`np.ascontiguousarray`).
* Numbers in lists (the view, the road geometry's settings): floats (and float subclasses, read as their value)
  and ints up to 2^53, bools as ints. Anything else, and an int beyond 2^53, is a `TypeError`. (The removed
  Python computed with big ints exactly and returned numpy scalars as numpy scalars; neither reaches these
  functions in the stack.)
* A lane line's `y` / `y_std` (`lanes_measure`): a list or a tuple of n items that `float()` converts (ints,
  bools, numeric text), all finite; else the line is not taken (no `y`) or its deviations default (no
  `y_std`); an int beyond the float range raises `OverflowError`, as numpy does. Another sequence type (a numpy
  array) is not read as one: the line is not taken.
* `trim_road` takes `bytes` (anything else is made `bytes` first) and returns the line itself when there is
  nothing to cut.

### Why the exact parts of the JSON work are exact

* **Writing a float.** `repr(x)` is the shortest decimal string that reads back as `x`. If `x` equals
  `k / 10^n` for an integer `k` below 10^15 (tested by one exact division), the string of `k` with `n` decimals
  is that shortest string: decimals of 15 significant digits or fewer and doubles correspond one to one. Every
  number the stack rounds before it writes is of this kind. Everything else (17 digits, exponent forms) goes
  through CPython's own `PyOS_double_to_string`.
* **Writing a rounded float** (`slim_road_line`): `rint(x * 10^n)` is the integer `k` of that string, so the text
  is `k` with `n` decimals and the trailing zeros dropped, written without a second test; next to a decimal tie,
  or below 1e-4 (where `repr` writes an exponent), `round` and the float writer decide.
* **Reading a float.** A decimal with a mantissa up to 2^53 and at most 22 decimals is one exact division of
  two exact doubles, correctly rounded: what `strtod` returns. Everything else goes through
  `PyOS_string_to_double`.
* **`round(x, n)`.** `round` rounds correctly in decimal. `rint(x * 10^n) / 10^n` gives the same double except
  next to a decimal tie; within 1e-6 of a tie (and beyond 1e9, and for anything that is not a plain float)
  `builtins.round` itself is called.

### Memory safety of the parser

`loads` reads external input (the daemons' lines, the vehicle feed). It is a recursive-descent reader over a
(pointer, end) pair: every read is checked against `end`, nesting is limited to 64 levels (deeper input goes
to `json.loads`), strings are validated as UTF-8 by CPython's decoder, numbers longer than 63 characters or
19 digits go to `json.loads`. `tests/test_native.py::test_loads_survives_damaged_input` feeds it 40000 cut
and corrupted lines and requires `json.loads`' result or an error; build with `SANITIZE=1` to run the suite
under the address and undefined-behaviour sanitizers:

    SANITIZE=1 OUT=/tmp/asan sh native/build.sh
    cp /tmp/asan/_chris_native.abi3.so chris_integrator/native/
    LD_PRELOAD=$(cc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 python -m pytest tests/test_native.py

## Building

The module uses the CPython limited API (`abi3`): one binary loads in every CPython from 3.11 on, for the
machine type and C library it was built for. It needs a C compiler and the Python headers to build, nothing
to run but libm. No numpy headers: arrays pass through the buffer protocol.

    sh native/build.sh                        this machine -> chris_integrator/native/_chris_native.abi3.so
    pip install .                             builds it (a compiler and the Python headers are needed)
    sh native/cross-build.sh                  another platform, in a container (default: linux/arm64, Alpine: musl)

Flags that matter: `-ffp-contract=off` (no fused multiply-add: it would change bits that are otherwise
numpy's), no `-ffast-math`, no `-march`. The code is plain C99. `VERSION` in the module and in
`chris_integrator/native/__init__.py` must agree: a change of a function's contract raises both.

### A target that must not be touched (the reference phone)

The phone's operating system is pinned and has no Python headers. Nothing is compiled on it:

    sh native/cross-build.sh
    # -> native/dist/linux-aarch64-musl/_chris_native.abi3.so  and BUILD.txt (compiler, image, checksums, test result)

builds in an `alpine:edge` arm64 container on the development machine (docker with qemu-user binfmt), runs
the self-test and `tests/test_native.py` there against the container's numpy, and leaves the artefact in
`native/dist/`, which travels with the source tree that is copied to the target. `scripts/install.sh` then:

1. takes `native/dist/linux-<machine>-<libc>/_chris_native.abi3.so` for the target (or `NATIVE=/path` names a
   file, or the tree holds a module built in place); without one it stops before it changes anything;
2. puts a copy of the package with that module into a staging directory and runs `python3 -m
   chris_integrator.native` and the daemon's imports there with the target's interpreter;
3. replaces the installed package with the staged one only when that passes; otherwise it stops, and the
   installed package stays as it was. The log line is
   `native core: linux-aarch64-musl, sha256 ..., from ...; self-test ok`.

The script never compiles.

### Wheels

`pip wheel .` gives `chris_integrator-<v>-cp311-abi3-<platform>.whl` with the module. For a release:
cibuildwheel with `CIBW_BUILD=cp311-*` (abi3 covers later versions), manylinux and musllinux, x86_64 and
aarch64; plus the sdist, from which `pip install` builds.

## Tests

    python -m pytest tests                          the whole suite (builds first: sh native/build.sh)
    python -m pytest tests/test_native.py           every native function against its golden results
    tools/cost_bench.py run REC --dump A.gz         every message of every stream of a recorded drive;
    tools/cost_bench.py diff A.gz B.gz              two trees (before / after a change) compared

## A native plug-in

The mixer's plug-in contract (`mixer/plugin.py`, DESIGN.md 14.3) is about streams, not about languages:
a box declares `name`, `inputs`, `outputs`, `DEFAULT_CFG` and answers `on_input(stream, msg, ctx)`. Three
ways to put compiled code behind it, in order of cost:

1. **A Python box with a native kernel** (what the estimator and the display box do): the box stays the
   declared, replaceable unit in Python; its arithmetic calls the native core. The contract and the wiring
   do not change; a replay is deterministic.
2. **A box written as an extension type** (C, C++, Rust with PyO3, Cython): any importable class with the
   attributes above and `on_input` is a plug-in; `mixer.json` names it (`{"plugins": [{"class":
   "package.module:Class"}]}`, see `stack.py`). Messages are the bus' dicts, so such a box pays the
   conversion at its edges and nothing else.
3. **A box in another process**, in any language: `mixer.remote.RemotePlugin` speaks the same declarations
   as JSON lines over a pipe or a Unix socket (`{"type":"plugin","contract":1,...}` handshake). The hop costs
   a serialisation each way (`tools/hop_cost.py`); for boxes that are not tied to a camera frame
   (`sync=False`).

A part moved into C follows the rules above: its Python goes, its results are frozen as golden data first.

## Licences

The native core is original code under the package's MIT licence. Nothing is vendored; it links libm and
the CPython stable ABI only.
