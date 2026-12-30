# Policy deployment (ping-pong joint policy)

`rtk policy` runs a trained joint-delta policy on a real arm through the robot station. The primary
source is the **RLinf training checkpoint itself**: deployment reads the checkpoint's weights and the
run's frozen training snapshot; there is nothing to convert or export. Inference is pure NumPy (torch
is only needed to read the checkpoint, not to drive the robot). Policies that read the shared ball
estimator (EKF) are the exception: they run the training estimator with torch on the CPU and are
deployed as an exported bundle, see [Ball-estimator (EKF) policies](#ball-estimator-ekf-policies).

## Sources

```bash
# Primary: RLinf checkpoint directory (…/checkpoints/global_step_N) or a full_weights.pt path
rtk policy check --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong

# Optional cache for machines without torch (writes policy.json + actor.npz; weights unchanged)
rtk policy export --checkpoint <run>/<experiment>/checkpoints/global_step_200 bundles/piper_joint200
rtk policy check --bundle bundles/piper_joint200 --deploy piper_pingpong

# Legacy so101-piper controller .pt (actor.* keys, newest-first history) with a template
rtk policy check --legacy-controller path/to/controller.pt --template piper_joint_delta --deploy piper_pingpong
```

`--checkpoint` loads `actor/model_state_dict/full_weights.pt` with torch (lazy import) and uses the
`model.net.*` Linear weights **as-is** (Sequential Linear/Tanh, indices 0,2,4,…): no key renaming and
no column flipping. The action history is kept in training's order (`history_order: "oldest_first"`,
oldest → newest), which the controller concatenates in that order.

### Spec derivation from the training snapshot

The checkpoint lives at `<run>/<experiment>/checkpoints/global_step_N`; the run directory is the
ancestor containing `snapshot/source/_experiment_*/`. The deployment spec is derived from that frozen
snapshot **without importing it**:

- `paddle.py` constants via `ast`: `HOME`, `BLADE_RADIUS`, `BALL_RADIUS`, `DECISION_DT`;
- `policy.py` constants via `ast`: `ACTION_STEP`, `MAX_OFFSET`, `ACTION_HISTORY`, `FD_ALPHA`,
  `INTEGRAL_TAU`, `INTEGRAL_FROM_START` (must be `True`);
- `scene.yaml`: `policy.layers.<layer>.action_ema` (default 1.0), the robot entity (matching the
  `obs.<name>` read by `features()`/`decode_action()`), and the policy period/history sanity checks;
- `features()` is checked with `ast`: the `flat(...)` argument order must be
  `position, velocity, joints, joint_velocity, policy.output, integral`, and the joint scale 0.2,
  joint-velocity scale 0.1, velocity scale 0.5 must appear; anything else is refused.

`joint_count = len(HOME)`. Missing constants/files, an unrecognized feature order/scale, or
weights whose dimensions disagree with the derived layout are clear errors. The derived spec is
recorded in the run's `summary.json` (`spec`) and printed by `check`.

### Manifest fields (`policy.json`)

| field | meaning |
|---|---|
| `format` | `joint_delta_v1` |
| `robot` | robot entity name (`piper_x`, `ur5`, ...) |
| `joint_count` | number of arm joints (network output size) |
| `home_rad` | policy HOME in policy joint space (rad) |
| `decision_dt_s` | decision period (`DECISION_DT`) |
| `history_order` | `oldest_first` (RLinf training) or `newest_first` (legacy so101-piper) |
| `observation` | `blade_radius_m`, `ball_radius_m`, `velocity_scale`, `fd_alpha`, `joint_scale`, `joint_velocity_scale`, `joint_velocity_smoothing`, `action_history`, `integral_tau_s` (0 disables the integral input) |
| `action` | `step_rad`, `ema`, `max_offset_rad` |
| `network` | `{"activation": "tanh", "layers": [in, h, ..., out]}` |
| `source` | provenance (checkpoint, weights path + sha256, snapshot; or legacy controller + template) |

Observation vector:
`ball position / blade_radius (2)`, `filtered ball velocity (2)`, `(q - shift - home) / joint_scale (n)`,
`smoothed qd * joint_velocity_scale (n)`, `action history (H*n)` in the manifest's `history_order`,
`leaky integral (2, only when integral_tau_s > 0)`. The manifest is validated strictly: the
observation dimension must equal `layers[0]` and the output must equal `joint_count`.

Templates in `configs/policy/templates/` (`piper_joint_delta`, `ur5e_joint_delta`) are now only needed
for legacy so101-piper controllers (`--legacy-controller ... --template ...`). A bundle directory
(`policy.json` + `actor.npz`, tanh MLP weights `W0,b0,...` shaped like torch `Linear` `(out, in)`) is
only the optional cache written by `rtk policy export`, or a saved legacy controller.

## Ball-estimator (EKF) policies

A snapshot whose `features()` reads the shared estimator (`policy.py` `ESTIMATE_HISTORY`; `flat(position,
velocity, std, age, joints, joint_velocity, policy.output, integral)` with `position`/`velocity`/`std`/`age`
from `ball.estimated_on_blade`/`estimated_velocity_blade`/`estimated_std`/`estimated_age`, e.g.
rlinf `projects/my_scene_ur5_joint0_ekf`) derives format `joint_delta_ekf_v1`. Each `features()` statement
and `leaky_integral()` is compared with the implemented one (`ast`); anything else is refused.

```bash
# on the training machine (needs torch + PyYAML): one directory with everything the robot needs
rtk policy export --checkpoint <run>/<experiment>/checkpoints/global_step_N bundles/ur5j0ekf_N
```

| bundle file | content |
|---|---|
| `policy.json`, `actor.npz` | manifest (`format: joint_delta_ekf_v1`, 39 inputs for the UR5) and the actor weights (`model.net.*` unchanged) |
| `estimator.json` | `scene.yaml` `estimators.ball` (process, measurement height, noise covariance, EKF settings), `estimate_history`, `decision_dt_s`, and `code.files`: sha256 of every `estimation/*.py` |
| `estimation/` | copy of the training workspace's `shared/estimation` (torch only); the single implementation, loaded from here and refused when a hash differs |
| `snapshot/`, `checkpoint/full_weights.pt`, `full_weights.sha256`, `SOURCE.txt` | the frozen run snapshot, the checkpoint and its provenance |

The RLinf snapshot does not freeze `shared/estimation`, so export refuses estimation files modified after
the run started (`snapshot/manifest.json` `created_at`) unless `--allow-estimation-change`;
`--estimation-source DIR` overrides the workspace lookup. `--checkpoint` works the same way without
exporting (on a machine with the training workspace).

The robot side (`policy/estimator.py`, `EkfJointDeltaController`) builds the estimator with the
bundle package's own `ball_estimator_from_scene` (one row, torch CPU float32): the same
`BallEstimatorConfig` as training's `EstimatorRuntime` (`noise` sets R; no measurement generator).
`process: "hybrid"` (flight, impact and rolling on the moving modelled blade) is accepted together with
`measurement_height: "free"` and `measurement_source: "observation_noise"` (the juggling project
`my_scene_real_so101_juggle_nb`); export refuses other non-contact combinations. Per tick:

- contact plane = modelled blade pose `T_world_control @ tcp_camera @ T_camera_blade` (station encoders
  and the deploy mount; the station world frame must have +z up, the EKF's gravity is world -z);
- a new detection (`on_blade_m`, already in that blade frame) is fused at its capture time
  `now - image_age`, where `image_age = runner clock - frame t` (same host clock as the station);
  outside `0..estimator.max_image_age_s` it uses `estimator.fallback_image_age_s`. The estimator advances
  by the measured tick interval and predicts to now;
- the features use the same torch operations as training: newest estimated (u, w) / blade radius, EKF
  velocity / 0.5, std (u, w) / 5 mm, min(age, 0.5) / 0.1, joints, joint velocity (smoothed encoder
  differences, as for the other format), the 3-action history, and the leaky integral over the
  estimated-position window since the track start;
- the policy is withheld (`blocked`) until the track is initialised and visible and while the last
  accepted detection is older than `estimator.max_blind_s` (default 0.1 s); shorter detector dropouts
  are bridged by the prediction. Records carry `ekf` (estimate, std, age, fused/accepted/rejected) and
  `measurement_age_s`.

In training the reading is taken at the decision, so the age input is ~0 except after rejected glitches;
the real image age (~20-40 ms) makes it ~0.2-0.4. Watch `ekf.age_s` in `run.jsonl` during the shadow
run. Bundles without `estimator.json` run the original `JointDeltaController` unchanged.

Tests: `tests/test_policy_ekf.py` (needs the rlinf workspace, else skipped) exports a randomly
initialised actor of the project's architecture and feeds one synthetic measurement/joint sequence
through the training path (`EstimatorRuntime`, `HistoryWindow`, `features()`, `Policy`,
`decode_action`, the framework EMA) and through `EkfJointDeltaController`: features, network outputs
and targets agree within 2e-6 (float32 rounding of the training side's world-frame round trip).

## Tool-space EKF policies

Two more EKF formats deploy the 24-feature minimal tool-space observations from
`my_scene_real_so101_tilt_c_jointact` and `paddle_float_balance`:

| format | action | decode |
|---|---|---|
| `tool_space_ekf_v1` (tiltcj, tcjq) | 6 joint increments | `ACTION_STEP`, action EMA, `HOME +/- MAX_OFFSET`, joint limits (identical to `joint_delta_ekf_v1`) |
| `tool_space_ekf_tooldelta_v1` (float) | 6-DoF tool pose increment (`STEP`, `BOUNDS`, action EMA) | integrate into a target offset clamped to `+/-BOUNDS`, then the L3 damped-least-squares `ToolSpaceController.solve_offset` (joint-speed cap, joint limits, null-space) seeded by the previous joint target |

The 24 inputs (`layers: [24, 256, 256, 6]`) in training order are:

`ekf_on_blade[uw]/blade_radius (2)`, `ekf_velocity_blade[uw]/velocity_scale (2)`,
`tool_pose_offset[pos]/position_scale (3)`, `tool_pose_offset[rot]/rotation_scale (3)`,
`tool_twist[lin]/linear_velocity_scale (3)`, `tool_twist[ang]/angular_velocity_scale (3)`,
`tool_target_offset[pos]/position_scale (3)`, `tool_target_offset[rot]/rotation_scale (3)`,
`leaky_integral (2)`.

`tool_space_ekf_v1` has an optional 12-value joint block appended after `leaky_integral` for
`my_scene_real_so101_tilt_c_jointact_q` (tcjq): `joint_offset/joint_scale` (6, `(q-HOME)/0.2 rad`)
then `qd*joint_velocity_scale` (6, `qd*0.1`), giving 36 inputs (`layers: [36, 256, 256, 6]`). The
manifest sets `observation.joint_features: true`, `joint_scale`, `joint_velocity_scale`; action
and decode are identical to tiltcj. Bundles without the flag keep the 24-value layout.
`my_scene_real_so101_tilt_c_jointact_q_tgt` (tcjqtgt) uses the same 36 inputs but records
`observation.target_source: "state"` and `action_history: 0`: the target feature is FK of the
controller's carried target (`self.target`, reset to measured joints) instead of the reconstructed
action history, and export verifies the `executor` layer (`TargetIntegrator` step/reset/`MAX_OFFSET`
semantics) in the snapshot AST and scene layers. `my_scene_real_so101_tilt_c_jointact_q_fd`
(tcjqfd) additionally sets `observation.joint_velocity_source: "finite_difference"` and
`joint_history: 64` (alpha `joint_velocity_smoothing: 0.3`): export verifies the snapshot's
`filtered_joint_velocity` FD+EMA function and constants (`QD_ALPHA=0.3`, `JOINT_HISTORY` matching
the scene history) against `update_joint_velocity`; the controller forces finite-difference EMA
(`auto`/`finite_difference`), refuses `qd_source: "station"`, and uses zero raw velocity on the
first tick after reset.

`my_scene_real_so101_tilt_c_jointact_q_fd_noblade` (noblade) sets the opt-in
`observation.layout: "joint_only"` on `tool_space_ekf_v1`: the redundant blade-space blocks
(measured blade pose offset, blade twist, tool-space target offset) are omitted and the 24 inputs are
`ekf_on_blade[uw]/blade_radius (2)`, `ekf_velocity_blade[uw]/velocity_scale (2)`,
`joint_target_offset/joint_scale (6, (carried target - HOME)/0.2 rad)`, `leaky_integral (2)`,
`joint_offset/joint_scale (6)`, `qd*joint_velocity_scale (6)`. The layout requires
`joint_features: true`, `target_source: "state"` and `joint_velocity_source: "finite_difference"`;
the manifest carries no tool-space offset/velocity scales, and the controller computes the target
block from the same carried joint target (`self.target`) and the joint blocks from the same
FD+EMA `qd` as `tcjqfd`. Bundles without `observation.layout` keep the tool-space layout above.

`my_scene_real_so101_juggle_nb` (juggle_nb) sets `observation.layout: "joint_only_ball3d"` on
`tool_space_ekf_v1` (26 inputs): `ekf_on_blade[u,w]/blade_radius` and `(h - ball_radius)/height_scale`
(3), `ekf_velocity_blade[u,w]/velocity_scale` and `h/vertical_velocity_scale` (3),
`joint_target_offset/joint_scale (6)`, `leaky_integral (2)`, `joint_offset/joint_scale (6)` and
`qd*joint_velocity_scale (6)`. Export reads `HORIZONTAL_VELOCITY_SCALE`, `VERTICAL_VELOCITY_SCALE` and
`HEIGHT_SCALE` from the snapshot `policy.py` (manifest `observation.velocity_scale`,
`vertical_velocity_scale`, `height_scale_m`) and validates the same carried-target `TargetIntegrator`,
FD+EMA velocity and exact feature statements; `ACTION_STEP` is 0.06 rad/decision (30 Hz, HOME +/-0.35).
The bundle carries the shared hybrid EKF (`process: "hybrid"`, `measurement_height: "free"`,
`measurement_source: "observation_noise"`), copied hash-verified exactly like the contact estimator.
The juggle deploy config is `configs/policy/piper_juggle_nb_side.json`: the side-camera geometry of
`piper_pingpong_side.json`, `target_lpf_s: 0.12` (training target low-pass 0.10-0.14 s), `flight_max_m`
0.45 m, `arm_frames: 1` with `engage_max_speed_m_s: null` (engage on first sight, the ball starts in
flight), `short_dropout_ticks: null` (no HOME levelling during flight; the hybrid EKF predicts through
short gaps), `max_lost_s: 1.5` for bounces and `max_blade_lift_m: 0.25` (the policy's own stroke
reaches 0.10-0.21 m above HOME in sim; the 2026-12-30 real run stopped at +0.183 m with the old 0.15 m).
`tests/test_policy_juggle.py` checks the 26 features and decoded targets against the project's own
`features()`/`TargetIntegrator`/`decode_action` over 380 decisions with two resets, and the runner's
bundled hybrid EKF against `shared/estimation` directly on synthetic bouncing measurements with a
glitch and a 3-tick gap.

The two 2026-12-30 juggling variants reuse the same layout:
- `my_scene_real_so101_juggle_nb_step15` keeps the 26-feature `joint_only_ball3d` layout and changes
  only `ACTION_STEP` to 0.15 rad/decision; the derived manifest carries `action.step_rad: 0.15`
  (any positive step is accepted) and the same TargetIntegrator decode.
- `my_scene_real_so101_juggle_nb_abs` declares `ACTION = JointAction(form="absolute",
  window_rad=0.35, ema=0.5, joint_names=joint1..joint6, hold=gripper_joint1/2)` in `policy.py` and
  drops the carried joint-target block: `layout: "joint_only_ball3d"` with `target_source: "none"`
  and `action.mode: "absolute_ema"` gives 20 inputs (the 3-D ball position/velocity blocks, leaky
  integral, joint offsets and FD+EMA joint velocity). The bundle carries the generic
  `action_contract` (form `absolute`, window center/HOME, half-range 0.35, `ema` 0.5, limits,
  hold gripper targets, `target_lpf_s: 0.12`), and both the contract and the legacy
  `_decide_absolute_ema` path match `shared.assembly.action.joint_target` (window/limit clamps,
  resets). The same `configs/policy/piper_juggle_nb_side.json` deploy config applies to all three.

`pose_offset` is FK of the measured joints relative to HOME in HOME blade axes; `twist` is
`J(q) qd` at the blade expressed in HOME axes; the target feature reconstructs the command target
from the 300-frame filtered action history (joint targets from the reset pose with the clamped
joint integrator for `tool_space_ekf_v1`; tool target offset with the clamped `STEP/BOUNDS`
integrator for `tool_space_ekf_tooldelta_v1`). The manifest carries all scales, the estimate/action
history lengths, the exported kinematic chain (`tool_space.chain`: link translations/wxyz/axes and the
blade tool mount), HOME pose, joint limits, and for tool-delta the L3 parameters
(`l3`: `max_joint_step`, `damping`, `iterations`, `null_gain`, `max_tilt`, `iteration_max_step`,
`position_weight`, `orientation_weight`, plus optional `max_joint_offset`, `joint_weights`,
`home_gain`, `seed_measured_blend`; missing optional values keep the old behaviour). Export reads these from the frozen snapshot
`kinematics.py`/`paddle.py`, `shared/tool_control` chain definitions and the matching robot tilt-C
project (verified `BLADE_TOOL`, HOME, chain and tool-space controller call); a changed feature order,
scale or decode statement is refused by `ast` checks.

The runner computes FK/J locally in NumPy (`policy/kinematics.py`, numeric port of
`shared.tool_control`; unit-tested to <=1e-12 in float64 and float32 values to <=1e-5 against the
torch controller) - no per-tick `station.control_pose`/`station.jacobian` RPCs. The exported Piper
chain matches the real station's `control_pose` (link6 + 0.120 m `T_tcp_control`) and `jacobian` to
~1.4e-6. The EKF contact plane uses the physical blade frame `FK_link6(q) @ T_link_blade`, where
`T_link_blade` is in the last-link frame: the wrist calibration `tcp_camera @ T_camera_blade` or, for a
fixed camera, `T_tcp_control @ T_tcp_blade` (`T_tcp_blade` is fitted in the station control frame,
`T_tcp_control` out of link6; 2026-12-30 diagnosis report section 2.2). The policy's 24 features use
the nominal training HOME frame. The joint-velocity feature is the fixed decision-period finite
difference `(q_k - q_{k-1}) / DECISION_DT` (1/30 s, as training's `filtered_joint_velocity`) with the
`joint_velocity_smoothing` EMA (0.3); the state timestamp only gates a repeated sample (the 30-50 ms
station tick jitter no longer scales qd; 2026-12-30 report section 2.3). `station.read` also reports
`qd` (the driver joint velocity, `AgxPiper` finite difference clipped to +/-20 rad/s); the controller
uses it only with `qd_source: "station"`. At standstill on the real Piper (300 reads at 30 Hz) the
reported q was constant and both driver qd and EMA finite difference were 0.000 rad/s.

Bundles are self-contained (`policy.json`, `actor.npz`, `estimator.json`, `estimation/`,
`snapshot/`, `checkpoint/`, `SOURCE.txt`) and every run writes:

- `run.jsonl`: compact per-tick record with the 24 features, `raw_action`, filtered `action`,
  `would_command`, (tool-delta) `tool_target_offset`, `l3_joint_targets`, `l3` errors/flags,
  measured `q`/`qd`/`qd_raw`/`state_qd`/`effort`/`qd_source`, ball detection and `ekf` state, frame/state
  timestamps, `image_age_s`, `tick_dt_s`, `observe_ms`/`compute_ms`/`tick_ms`, blocked/clipped flags;
  `effort` is the station's measured joint torque (N·m, from motor current) when the arm reports it;
- `records.npz`: the same dense per-tick arrays as float32/float64 (`features`, `raw_action`,
  `action`, `would_command`, `sent`, `tool_target_offset`, `l3_joint_targets`, `q`, `qd`, `qd_raw`,
  `qd_station`, `effort`, `ball_on_blade_m`, `ekf_on_blade_m`, `ekf_velocity_blade_m_s`, `ekf_std_blade_m`,
  `ekf_age_s`, timing/timestamps; `effort` is NaN when the station reports no torque);
- `summary.json` `metadata`: bundle hash and per-file hashes, deploy config hash (file or canonical
  config hash), calibration and mount hashes, HOME and shift, format, toolkit/station version/status.

### Tool-space L3 v2 (bounded, weighted, measured-seeded IK)

The first `piper_float_500` live run diverged along the near-singular y-translation/yaw direction at
HOME (Jacobian singular value 0.083): the unbounded IK sent j1 -0.90 / j5 -0.95 / j4 +0.62 rad in
1.5 s and the station stopped on its link4-link6 self-collision check. `ToolSpaceController` (both
`shared/tool_control` in rlinf and the NumPy port in `policy/kinematics.py`) now takes four opt-in
parameters, all defaulting to the old behaviour:

- `max_joint_offset`: per-joint hard bounds around HOME: a non-negative scalar (`+/- value`), one
  symmetric value per joint, or one `[low, high]` offset pair per joint; intersected with the
  hardware limits and applied inside every IK iteration and to the returned target;
- `joint_weights`: base DLS joint weights (multiplied with the joint-limit proximity weights);
- `home_gain`: joint-space regularisation toward HOME added to each DLS step;
- `seed_measured_blend`: the IK is seeded from `(1 - blend) * previous_target + blend * measured`
  while the returned target stays relative to the previous target and honours `max_joint_step`.

`my_scene_real_so101_tilt_c/kinematics.py` sets `MAX_JOINT_OFFSET = ((-1.3, 1.3), (-1.1, 1.1),
(-0.75, 0.75), (-1.3, 1.3), (-0.85, 1.1), (-0.75, 0.75))`, `JOINT_WEIGHTS = (2, 1, 1, 1, 2, 1)`,
`HOME_GAIN = 0.0005`, `SEED_MEASURED_BLEND = 0.5`; the exported bundle `piper_float_500_l3v2`
carries these in `l3`. A uniform HOME +/-0.35 bound makes the float policy fail badly (rlinf level
success drops from ~0.78 to 0.0 and tilt_2deg from ~0.68 to 0.13) because its target offsets need
j1/j2/j4/j5 offsets up to ~1.0-1.3. The exported bounds cover that working range while keeping the
Piper link4-link6 self-collision clear (Drake mesh check, 3 mm threshold): j5 is capped at -0.85
and +1.1 rad around HOME over the j6 +/-0.75 range, giving at least 3.6 mm mesh gap; the third live
run stopped at a -0.967 rad j5 offset (3 mm from link6). This j5 keep-out is stricter than the
unbounded training policy: on the 64-env rlinf evaluation level/level_lpf/tilt_1deg_lpf stay at
0.791 / 0.875 / 0.859 (unbounded 0.785 / 0.862 / 0.821), while the aggressive tilt and near-real
conditions are lower because the unbounded policy drove j5 to -1.34 rad (tilt_2deg 0.568,
tilt_2deg_lpf 0.652, tilt_3deg_lpf 0.231, near_real_piper 0.151, near_real_cal 30 s 0.547 vs
unbounded 0.676 / 0.791 / 0.352 / 0.190 / 0.691); configurations beyond j5 -0.85 collide by
construction and cannot be executed on the Piper. The IK linear algebra runs in float64 internally
in both implementations (outputs cast back to float32), keeping NumPy/torch parity below 1e-5.

```bash
# check and dry/standby shadow with the l3v2 bundle (read-only)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy check \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500_l3v2 --deploy piper_pingpong
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy run \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500_l3v2 --deploy piper_pingpong \
  --standby --seconds 120

# live (MOVES THE REAL PIPER; watch the active contact thresholds and the bounded j5 range)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy run \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500_l3v2 --deploy piper_pingpong \
  --live --standby --seconds 300
```

Sim-station rehearsal: sim stations report `timestamp_clock: "simulation"`; the runner then fuses
each frame one decision old on the sim clock (decision-locked sim station advances one decision per
`read`) instead of the wall-clock image age.

```bash
# export (on the training machine; needs torch + PyYAML)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy export \
  --checkpoint /home/jz/ws/rlinf-workspace/outputs/my_scene_real_so101_tilt_c_jointact/runs/20261228_155704_tiltcj_f12c3324d63a/my_scene_real_so101_tilt_c_jointact/checkpoints/global_step_400 \
  /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_tiltcj_400
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy export \
  --checkpoint /home/jz/ws/rlinf-workspace/outputs/paddle_float_balance/runs/20261228_191249_pfloat_a298613d11bc/paddle_float_balance/checkpoints/global_step_500 \
  /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500

# offline check (spec, estimator hashes, exported chain HOME pose, deploy geometry)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy check \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_tiltcj_400 --deploy piper_pingpong
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy check \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500 --deploy piper_pingpong

# read-only shadow (no motion; put the ball on the paddle by hand; inspect run.jsonl / records.npz)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy run \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_tiltcj_400 --deploy piper_pingpong \
  --standby --seconds 120
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy run \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500 --deploy piper_pingpong \
  --standby --seconds 120

# live (MOVES THE REAL PIPER; user at the e-stop; clamp/check, HOME, mount check, stream targets)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy run \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_tiltcj_400 --deploy piper_pingpong \
  --live --standby --seconds 300
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy run \
  --bundle /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/piper_float_500 --deploy piper_pingpong \
  --live --standby --seconds 300
```


## Deploy config

`configs/policy/piper_pingpong.json` and `configs/policy/ur5e_pingpong.json` (the juggle policy uses
`configs/policy/piper_juggle_nb_side.json`). Relative paths resolve
against the robot_toolkit repo root; absolute paths are allowed.

| field | meaning |
|---|---|
| `station_url`, `camera` | station endpoint and camera name (`--url` or `ROBOT_STATION_URL` overrides the URL; the token comes from `ROBOT_STATION_TOKEN`, `UR5_TOKEN` or the station token file). `wrist_camera` is eye-in-hand (fixed camera->blade); any calibrated fixed camera (`external_camera`, `base_camera` without `tcp_camera`) is eye-to-hand: the blade pose comes from FK at the frame's capture time |
| `calibration` | calibration JSON (`cameras.<camera>.intrinsics`; wrist: `tcp_camera`; external: `base_camera`) |
| `mount` | wrist only: `mount.json`: `T_camera_blade`, `home_shift_rad`, optional `face`, `mount_iou_ref` |
| `T_tcp_blade` | control site -> blade. Wrist: `T_camera_blade = inv(tcp_camera) @ T_tcp_blade` (alternative to `mount`). External: mandatory (blade pose = FK(q) @ T_tcp_blade) |
| `T_tcp_control` | last link (link6) -> station control site (the task's `agent.T_tcp_control`, Piper +0.12 m along link6 z). External configs use it to compose their control-frame `T_tcp_blade` into the last-link frame (`T_tcp_control @ T_tcp_blade`) for the tool-space EKF FK; absent = identity |
| `camera_extrinsics_adjust` | external only: 4x4 applied on the left of the calibration's `base_camera` (moves a stale calibration frame onto the station's robot base frame) |
| `ball_measurement` | external only: `depth` (default; ranges the ball in the aligned depth image) or `color` (the pixel ray meets the plane one ball radius above the face, as for the wrist camera; frames come from the station's shared memory) |
| `ball` | `hsv_lo`, `hsv_hi` for the orange blob |
| `flight_max_m` | detector search height above the blade face: the ROI is projected to this height and detections above it are rejected (default 0.15 m; `piper_juggle_nb_side.json` uses 0.45 m for the 10-40 cm drop) |
| `gripper` | `mode`: `hold` (clamp with `force`, `width_range`, `held_max_width`, optional `reclamp`), `watch` (record width and stop on drift > `max_drift`), `none` |
| `mount_check` | object (optional `face` `red`/`dark`, `min_iou`; default `mount_iou_ref - 0.1` else 0.8) or `null` to disable; the red face is segmented by redness, so it survives overexposed and dim wrist images |
| `servo` | `rate_hz`, `max_speed_rad_s`, `hold_timeout_s` |
| `target_lpf_s` | first-order low-pass on sent targets (soft-servo emulation; 0 = off) |
| `max_home_move_rad` | refuse a planned move to HOME larger than this on any joint |
| `home_speed_rad_s` | requested max joint speed of returns to HOME after a ball loss (the runner caps returns at 1.0 rad/s and plans them at 2 rad/s²) |
| `contact_min_threshold_nm` | opt-in per-joint minimum contact thresholds (N·m) for the live servo session; the station clamps them to its `agent.contact_options.policy_max_threshold_nm` and restores its default thresholds when the session ends. `null`/absent keeps the station defaults. Enabled in `piper_pingpong.json` as `[2.5, 4.5, 3.5, 2.0, 1.2, 1.2]` (station max `[3.5, 6, 5, 2.5, 1.5, 1.5]`); `--contact-min-nm` overrides the deploy value |
| `arm_frames` | standby: consecutive seen frames before control |
| `engage_max_speed_m_s`, `engage_calm_frames` | standby engage gate: the ball must rest on the face with the filtered in-plane speed at most `engage_max_speed_m_s` for `engage_calm_frames` seen frames; `null` disables the gate (juggle config: `arm_frames: 1`, `engage_max_speed_m_s: null` engages on first sight) |
| `max_lost_s`, `short_dropout_ticks` | ball-loss handling: hold `short_dropout_ticks`, level at HOME, end the episode after `max_lost_s`; `short_dropout_ticks: null` never levels at HOME during a dropout (the EKF predicts through short gaps, as for juggling) |
| `limit_spare_rad`, `max_refused` | targets stay `limit_spare_rad` inside the station margin; consecutive refused targets stop the run |
| `max_view_angle_deg` | refuse to start when the blade is more edge-on than this (default 80; the working Piper mount is ~74; wrist checked before connecting, external checked on the first frame and at every capture) |
| `max_blade_lift_m` | safety stop: blade centre height above its HOME height (from `T_world_control @ T_tcp_blade`) beyond this ends the run (`stop_reason: blade_lift ...`); off when null |
| `max_joint_offset_rad` | safety stop: a measured joint more than this from HOME ends the run (`joint_offset ...`); off when null |
| `output_root` | run outputs go to `<output_root>/<timestamp>_<live|dryrun>/` |
| `wait_ball_s`, `notes` | ball wait before engaging; free-form notes |
| `estimator` | EKF bundles only: `max_blind_s` (0.1), `max_image_age_s` (0.3), `fallback_image_age_s` (1/33). An external camera over the remote HTTP path can exceed 0.3 s (`ur5e_pingpong_ext.json` uses 0.5 for shadow runs) |

## Run and check

```bash
# offline: derive/validate the spec + deploy geometry, print obs layout, T_camera_blade, view angle
rtk policy check --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong [--image wrist.png]

# dry run (default, read-only; records + overlay PNGs, no motion)
rtk policy run --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong --seconds 8

# live (MOVES THE ROBOT): clamp/check gripper, move to HOME, mount check, stream servo targets
rtk policy run --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong --live --seconds 20 --standby

# optional one-off contact threshold override for this servo session (clamped by the station)
rtk policy run --bundle bundles/piper_float500 --deploy piper_pingpong \
  --contact-min-nm 2.5,4.5,3.5,2.0,1.2,1.2 --live --standby --seconds 300
```

`python -m robot_toolkit.policy ...` is the same as `rtk policy ...`. Sequence configs (e.g.
`configs/policy/piper_balance_juggle_side.json`) are launched with `--sequence` (replace `--deploy`
and the bundle source; see [Sequence mode](#sequence-mode-unified-launcher-balance--juggle--alternate)).
Each run writes `run.jsonl`, `summary.json` (including the derived `spec`), and overlay PNGs: `wrist_start_overlay.png`,
`wrist_home_overlay.png`, `wrist_NNNN.png` for a wrist camera; `camera_start_overlay.png`,
`camera_home_overlay.png`, `camera_NNNN.png` for an external camera.

## Sequence mode (unified launcher: balance / juggle / alternate)

`configs/policy/piper_balance_juggle_side.json` is a *sequence config*: one file that launches the
side-camera Piper with a single trained policy (balance only or juggle only) or alternating between
them every N seconds, all in one process, one station connection and one camera loop. It does not
change the single-bundle runner: a single selected segment runs through `runner.run` unchanged.

```json
{
  "base": "configs/policy/piper_pingpong_side.json",
  "repeat": null,
  "segments": [
    {"name": "balance", "bundle": "../StrangeLoop/data/real-robot/pingpong/policies/piper_noblade_250",
     "seconds": 15.0, "switch_when": "immediate",
     "arm_frames": 3, "engage_max_speed_m_s": 0.35, "engage_calm_frames": 3, "flight_max_m": 0.15,
     "short_dropout_ticks": 2, "max_lost_s": 0.8, "max_blade_lift_m": null},
    {"name": "juggle", "bundle": "../StrangeLoop/data/real-robot/pingpong/policies/piper_juggle_nb_300",
     "seconds": 15.0, "switch_when": "ball_low", "max_wait_s": 1.0, "ball_low_threshold_m": 0.08,
     "arm_frames": 1, "engage_max_speed_m_s": null, "engage_calm_frames": 1, "flight_max_m": 0.45,
     "short_dropout_ticks": null, "max_lost_s": 1.5, "max_blade_lift_m": 0.15}
  ]
}
```

| field | meaning |
|---|---|
| `base` | shared deploy config (name or path): geometry (`calibration`, `T_tcp_blade`, `home_shift_rad`, `camera`, `camera_extrinsics_adjust`), servo, gripper, `target_lpf_s`, mount check, limits, estimator timing and `output_root` |
| `segments` | ordered list of `{name, bundle, seconds, switch_when?, max_wait_s?, ball_low_threshold_m?}` plus the allowed policy-specific overrides below; `seconds` is the segment duration before the switch attempt |
| `repeat` | full passes through `segments` per ball episode; `null` (default) cycles until the ball is lost or the session limit, an integer ends the episode with `stop_reason: sequence_complete` after that many passes |
| segment overrides | only `engage_max_speed_m_s`, `engage_calm_frames`, `arm_frames`, `flight_max_m`, `short_dropout_ticks`, `max_lost_s`, `max_blade_lift_m`; any shared deploy key in a segment is refused |
| `switch_when` | rule for leaving this segment: `immediate` (at `seconds`) or `ball_low`. Default: `immediate` when the outgoing bundle's observation layout is 24-feature `joint_only` (balance), `ball_low` for `joint_only_ball3d` (juggle) |
| `max_wait_s`, `ball_low_threshold_m` | `ball_low`: wait at most `max_wait_s` (default 1.0) for the outgoing controller's EKF height (detector height when there is no EKF) to be at most `ball_low_threshold_m` (default 0.08 m) and descending (`velocity_blade_m_s[2] < 0`); the switch reason is then `ball_low`, `timeout`, or `ball_lost` (the ball disappeared while waiting, so the new segment's lost-ball behaviour applies) |

Bundles are validated exactly as single bundles (action contract / legacy / tool-space controller and
`target_lpf_s` consistency per bundle, plus the same joint count, robot, `decision_dt_s`, HOME and
blade/ball radius across the segments). The detector is created once with the largest `flight_max_m`
among the segments, so the balance segment can still see a high juggling ball; each controller sees
exactly the feature computation it was trained with. `--segment` runs only the chosen segment(s) with
their overrides; one selected segment delegates to the single-bundle runner, so its records, summary
and behaviour are the same as `--deploy <base> --bundle <bundle>`.

**Handover at a switch (no joint jump).** On the switch tick the incoming controller is reset and
re-seeded before it computes its first action:

- carried target: starts from the **last target actually sent** to the servo (after clipping and the
  target LPF), mapped to the new controller's policy space (`sent - home_shift`), not from the
  measured joints;
- action EMA (`filtered`), action history, carried tool/IK target and leaky-integral track restart
  at zero (the training reset rule);
- joint-velocity FD/EMA state: the controller's own finite-difference + EMA recurrence is replayed
  over the recent joint history (last 1 s / 30 samples), and `q_prev` is that last sample, so the
  first tick continues the velocity the previous controller observed instead of starting at zero;
- EKF: reset (estimator clock, history window, last measurement) and initialised by the current
  detection of the switch tick;
- target LPF state: continuous across the switch (the incoming segment's `target_lpf_s` applies from
  the last sent filtered target).

What each policy sees on its first tick vs its training reset: identical for ball position (fresh
EKF measurement, first estimate fills the history window, leaky integral elapsed 0), joint offset
(measured joints - HOME), action EMA/history (zero) and target physics; the only intentional
difference is the carried target feature, which is the last sent target instead of the measured
joints (so the action integrator continues from the command the servo is tracking), and `qd`, which
is seeded from the real joint history instead of starting from zero. For a non-EKF legacy/joint-delta
controller the ball filter/velocity also restarts (first tick gated, as at a training reset).

**Lost ball, standby and repeat.** If the ball is lost inside a segment, that segment's
`short_dropout_ticks` and `max_lost_s` apply (the short dropout levels at HOME unless null).
With `--standby` the episode ends after `max_lost_s` (or after the last segment of the last `repeat`
pass), the arm returns home as usual and the next ball restarts the sequence at segment 0, so a test
can be repeated without relaunching. `--seconds` limits the whole session as before (episode limit
without `--standby`, session limit with it).

**Logging.** In sequence mode every record in `run.jsonl` has `segment` and `segment_index` (plus
`decision_t_s`, the EKF decision time relative to `t_s`); `records.npz` has a `segment` index column
and a `features` array as wide as the largest layout (shorter rows are NaN-padded). `summary.json`
gains a `sequence` block with the config/base digests, each segment's bundle, overrides, target LPF,
`flight_max_m`, `visits`, `hold_s` (list per visit), `hold_total_s`/`hold_max_s`/`hold_median_s`;
the `visits` list (episode, segment, `start_s`, `leave_s`, `held_s`, end = `switch`/`ball_lost`/
`sequence_complete`/...); and the `switches` list with `attempted_at_s`, `switched_at_s`, `waited_s`,
`reason`, `executed`, `first_action_s` (time from the switch to the first action of the new policy),
`held_2s` (ball still held 2 s after the switch), `succeeded`, `ball_state`, aggregated as
`switches_attempted`, `switches_executed` and `switches_succeeded`.

**How to launch balance only / juggle only / alternate** (add `--live` to move the robot; without it
the run is read-only):

```bash
# offline: validate both bundles and their deploy overrides against the shared geometry
python -m robot_toolkit.cli policy check --sequence configs/policy/piper_balance_juggle_side.json

# balance only (24-feature joint_only, step 0.04, contact-plane EKF, engage gate): exactly a single-bundle run
python -m robot_toolkit.policy run --sequence configs/policy/piper_balance_juggle_side.json --segment balance --live --standby --seconds 180

# juggle only (26-feature joint_only_ball3d, step 0.06, hybrid EKF, flight_max_m 0.45, no engage gate):
# the juggle segment's overrides apply, exactly a single-bundle run of piper_juggle_nb_300
python -m robot_toolkit.policy run --sequence configs/policy/piper_balance_juggle_side.json --segment juggle --live --standby --seconds 180

# alternate 15 s balance / 15 s juggle for the whole session (one process, station and camera loop)
python -m robot_toolkit.policy run --sequence configs/policy/piper_balance_juggle_side.json --live --standby --seconds 180

# read-only shadow (no motion) with the ball on the paddle
python -m robot_toolkit.policy run --sequence configs/policy/piper_balance_juggle_side.json --standby --seconds 60
```

`--segment` is repeatable and also accepts a comma list (`--segment balance,juggle`); it selects
segments in config order.

## Safety behaviour

- Dry run is the default: the station is only read (`station.status`, `station.joint_limits`,
  `station.capture`, `station.read`); nothing is sent.
- Live refuses unless the station is executing and unblocked, the planned HOME move is within
  `max_home_move_rad`, the view angle is face-on enough, and (when enabled) the paddle-face IoU against
  calibration is above the threshold. The gripper is clamped/checked before the move to HOME.
- Targets are clipped to `HOME +/- max_offset_rad` (from the derived spec, as in training) and inside
  the station limits minus `limit_spare_rad`. A refused servo target keeps the previous one; after
  `max_refused` in a row the run stops.
- Ball loss: after `short_dropout_ticks` (when not null) the paddle levels at HOME; after `max_lost_s` the
  non-standby run stops, and with `--standby` the arm returns home and waits. Returns are planned:
  at most 1.0 rad/s (even if `home_speed_rad_s` asks for more) and 2 rad/s², starting from rest,
  so the dynamic-torque contact stop is not tripped by the return itself.
- Stops on time limit, station fault, gripper width drift, Ctrl-C or SIGTERM (recorded as
  `stop_reason` in `summary.json`; `servo_stop` always runs in the live cleanup).

### Per-session contact threshold override (opt-in)

`ContactModel` predicts gravity and static `[k, c, v, b]` friction only, without an inertial (q̈)
term, so fast small balancing oscillations leave unexplained inertial torque (observed ~1.2 Nm on
Piper joint 4) above the default `agent.contact_options.min_threshold_nm` line of 1.0 Nm. A policy
run can request per-joint minimum thresholds for its live servo session only:

- Deploy key `contact_min_threshold_nm` (see `configs/policy/piper_pingpong.json`:
  `[2.5, 4.5, 3.5, 2.0, 1.2, 1.2]`), or CLI `--contact-min-nm 2.5,4.5,3.5,2.0,1.2,1.2`
  (overrides the deploy value).
- The station (`agent/station.py`) validates length/finiteness/non-negativity and clamps each
  value to `agent.contact_options.policy_max_threshold_nm` (currently
  `[3.5, 6, 5, 2.5, 1.5, 1.5]` in `configs/tasks/piper_agent.json`). An override without a
  configured policy maximum, a wrong-length vector, or an unwatched stream is rejected.
- The override is applied to a per-session copy of the contact model inside `servo_start`; the
  station logs the active thresholds, returns them as `contact_thresholds_nm` in the start reply
  and `servo_stop`, and `contact_status()` reports `default_thresholds_nm` /
  `policy_max_threshold_nm` / active `thresholds_nm`. The station's default model is unchanged,
  so thresholds are restored automatically after the session.
- The runner and a dry run report the requested, station-default, station-max and expected clamped
  thresholds (in the console and `summary.json` -> `contact_thresholds`). `--live` sends the
  override in `station.servo_start`; the station must be restarted after changing its config or
  `agent/station.py` for the route and `policy_max_threshold_nm` to take effect.

Restart the Piper station (no motion) after updating `agent/station.py` /
`configs/tasks/piper_agent.json`:

```bash
kill -TERM <old station pid>
cd /home/jz/ws && /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -u -m robot_toolkit.agent.remote   serve piper_agent --execute --image-channels --host 0.0.0.0 --port 8770   >> StrangeLoop/data/real-robot/station.log 2>&1 &
```

## Switching camera or home pose

Nothing in perception or the deploy runner is tied to the wrist camera or to one blade pose:

- **Wrist camera (eye-in-hand)**: `camera` has `tcp_camera`; the camera and the blade are rigid on the gripper,
  so `T_camera_blade = inv(tcp_camera) @ T_tcp_blade` is pose-independent (`deploy.mount` or `deploy.T_tcp_blade`).
  The view angle is checked before connecting and the mount IoU against calibration at HOME.
- **Any calibrated fixed camera (eye-to-hand)**: set `"camera": "external_camera"` (a calibration entry with
  `base_camera` and no `tcp_camera`) and give `T_tcp_blade` (and `camera_extrinsics_adjust` if the stored
  calibration frame does not match the station's base frame). The runner then:
  1. captures RGB + depth from that camera (stamped by the station) and reads the state;
  2. maps the frame stamp onto its own clock (`station.clock` when the station has it, the same clock when the
     station is on this host, otherwise the receipt time minus capture round trip minus read round trip);
  3. interpolates the joint history at the capture time -> `q_capture`, gets `FK(q_capture)` (`station.control_pose`)
     and places the blade `T_world_blade = FK(q_capture) @ T_tcp_blade`, with the camera at
     `T_world_optical = adjust @ base_camera` (`T_world_optical` from the frame when the station sends it);
  4. detects the orange ball in that frame: the ROI is the projected blade disc plus `flight_max_m` (default 0.15 m), the 3-D centre
     is the blob-centre depth along its ray plus one ball radius, expressed in the blade frame at the capture time
     (`detector.set_pose(inv(T_world_optical) @ T_world_blade)`), and also reported in the station world (`world_m`);
  5. feeds the same `EkfJointDeltaController` with the measurement timestamped at capture
     (`now - image_age_s`); `run.jsonl` records `ball.q_capture_rad`, `ball.capture_lag_s` and `ball.world_m`.
  The EKF code, the estimator files and the bundle format are unchanged; only the measurement source differs.
  Mount check / `face_coverage` use the blade pose at HOME (blade projected into the external image) and the
  detector's disc IoU; `max_view_angle_deg` is checked on the first frame and on every capture.

### Colour-only measurement at 30 Hz

An RGB-D frame through `station.capture` costs about 56 ms on the UR5 PC (2 MB as JSON/base64), so the
30 Hz loop ran at about 13 Hz (79 ms, mock station, 2026-12-30). With `"ball_measurement": "color"` the runner
copies the colour image from shared memory (`serve --image-channels`, same computer) and stamps it with its
capture time: 33 ms per tick in the same rehearsal. `summary.json` records `frame_source` (`shared_memory`, or
`http` with a warning when it cannot be opened) and `loop_ms_p50_p95`.

Colour trusts the calibrated height of the face: at a 61 deg view angle, 1 mm of height error moves the ball
1.8 mm. Before a live run, and after touching the camera or the paddle, compare it with depth (read-only) with
the ball resting at the centre and near the edges:

```bash
python -m robot_toolkit.examples.ur5_ball_color_vs_depth --deploy ur5e_pingpong_ext_low
```

A few millimetres, the same everywhere, is fine; otherwise recalibrate, or use `depth` meanwhile.

`ur5e_pingpong_ext_low.json` is the deploy config for bundles trained at the levelled HOME (`ur5_noblade_400`):
that HOME puts the blade above the external image, so `home_shift_rad` lowers it 9.5 cm and keeps it level.
On a UR the EKF contact plane comes from the station's `T_world_control`; the bundle's simulated UR5e chain
does not end in the real flange frame.

### Image delay (`image_delay_s`)

RealSense frame stamps on this Windows station are arrival times (wrist camera: 0.7 ms before the host receives the
frame), so a frame is older than its stamp. The runner places the blade by FK at the capture time; with a wrong time a
dropping paddle makes the ball look airborne and jump several cm. The first live run of `ur5_noblade_400` (2026-12-30)
diverged in 1.1 s this way. Re-projecting its recorded pixels with the pose of `t - d` gives the smoothest ball path
and the steadiest ball height at d = 60-70 ms: `image_delay_s: 0.065` in `ur5e_pingpong_ext_low.json`. It only corrects
the pairing, the latency itself remains. Fit it again after changing the camera's fps, exposure, cable or computer.
A closed-loop simulation (bundle, estimator, detector geometry, 90 ms image and 90 ms action delay) loses the ball in
2.5-6.4 s without it and keeps it for 10 s with it, also when it is 15 ms off.

### After the fixed camera or the paddle was moved

```bash
python -m robot_toolkit.examples.ur5_camera_from_paddle --bundle <bundle>         # checks the 20 poses only
python -m robot_toolkit.examples.ur5_camera_from_paddle --bundle <bundle> --yes   # MOVES THE ARM, no ball
```

It solves the camera pose and `T_tcp_blade` together and writes them to `ur5e_pingpong_ext_low.json` when the poses
agree. **Then level the paddle by hand**: the face normal comes from the D435's depth, which shows planes tilted by
several degrees (2026-12-30: table and floor 5-7 deg off the cabinet's vertical edges, the paddle about 4 deg off its
colour outline). Jog joints 4 and 6 (console, joint mode) until a spirit level or the resting ball says level, then

```bash
python -m robot_toolkit.examples.ur5_camera_from_paddle --bundle <bundle> --level-here   # nothing moves
```

records that pose as HOME and corrects the normal. `up_world` is true up in the station world for the estimator's
gravity; the UR5 base stands within about 1.5 deg of level (vertical edges in the image). The CB3 tool accelerometer
reads about 6 deg off and must not be used for this.

### Fitting the mount from an external RGB-D frame

`python -m robot_toolkit.examples.ur5_pingpong_fit_mount_external --url http://<station>:8770`
(read-only; `--from-dir <capture dir>` replays a saved `external_camera.npz` + `state.json`) fits at the current
pose: red-face plane (iterative trim, rms), rim circle from the face outline (robust circle), the black gripper
pinch point near the rim (identified with the station's FK control site to get the calibration-frame correction
`camera_extrinsics_adjust`), blade +z = face normal toward the camera, blade +x = handle direction toward the
pinch; it reports plane/circle residuals, mount IoU, view angle, ball position, the blade normal tilt from up and
writes `T_tcp_blade` + `camera_extrinsics_adjust` plus `mount_fit.json`. `configs/policy/ur5e_pingpong_ext.json`
is the 2026-12-28 fit at the real HOME `q = [0.415212, -1.915129, 2.061545, -3.336179, -1.540765, -0.030202]`
(see its `notes`): plane rms 1.2 mm, circle residual 2.2 mm, radius 0.0785 m, face IoU 0.96, view angle 45 deg,
blade normal 6.3 deg from up, TCP->blade 0.101 m. At that pose the stored external calibration (2026-10-16
`base_camera`) agrees with the station base frame to a few cm: `camera_extrinsics_adjust` is only
[-0.026, +0.013, -0.032] m, which is the observed pinch point minus the FK control site (pinch-estimation bias
~1-2 cm along the handle). **Check that FK and the camera agree before trusting a fit**: an earlier capture taken
while the station reported a different q than the arm's actual pose produced a bogus 0.44 m adjust (the observed
paddle stayed at the same camera world point while the reported FK jumped 0.5 m); compare the fitted
`T_world_blade = FK(q) @ T_tcp_blade` against the observed blade centre - `camera_extrinsics_adjust` should be
small (a few cm), otherwise the q read did not match the image.

### Changing the home pose

The bundle's `HOME` is in the training project (`paddle.py`, `scene.yaml`); the deploy config only adds
`home_shift_rad`: `home = bundle.home_rad + home_shift_rad`. To run the same weights at another pose set the
shift; to train at a new pose, retrain with `HOME` = that pose and keep `home_shift_rad = [0]*6`
(`ur5e_pingpong_ext.json`). A different home usually changes which joint tilts/spins the blade, so check the
blade level at HOME with FK: `T_world_blade = FK(HOME) @ T_tcp_blade`, tilt = angle of its z axis from +z
(2.5 deg for the new UR5 home). For the same reason a wrist-trained policy is not reusable at a new home.

### External-camera timing (measured 2026-12-28, read-only)

- Rates: `external_camera` RGB 30 fps, its aligned depth ring 10 Hz (the station's aligner); `wrist_camera` 60 fps.
- Remote HTTP timing (this machine -> station): base RPC RTT 6-8 ms (image_channels/read), `station.capture`
  round trip 169 ms RGB-only and 284 ms RGB+depth when idle (payload 1.23 MB / 2.05 MB JSON+base64; ~7 MB/s
  effective), i.e. the extra remote delay vs a local loopback call (~2 ms transport + 5.6 ms encode/decode CPU
  for RGB+depth) is ~160 / ~280 ms per frame. A loaded station (another client moving the arm) pushed capture
  RTT to 0.7-1.6 s, while the unlocked routes stayed at 6-25 ms.
- Frame age at receipt: remote ~0.2-0.3 s (0-33 ms camera buffer + transfer) -> only for shadow/diagnostics;
  the live runner should run ON the UR5 machine (station on 127.0.0.1:8770, same perf_counter clock): frame age
  ~0.04-0.08 s (buffer + wire + state read + FK), which is the 1-3 decision capture latency used by the _ekf_ext
  training measurement model. Depth must be requested with the frame (`station.capture(..., depth=True)`); the
  served station sends it as `depth_mm` (uint16 mm), which `external_frame` and the fit script decode to metres.

Switch checklist: fit the mount -> write a deploy config with the camera name, `T_tcp_blade`,
`camera_extrinsics_adjust` (if external), `camera`, `home_shift_rad`, `max_view_angle_deg`, safety stops
(`max_blade_lift_m`, `max_joint_offset_rad`, `max_lost_s`) -> `rtk policy check --bundle <bundle> --deploy <cfg>`
-> read-only dry run -> shadow (`--standby`) -> live.

## UR5 notes

Run the deployment on the UR5 PC next to the station (install the package there; torch is only needed
to read the checkpoint with `--checkpoint` or `--legacy-controller`, not for `run`/`check` on a
`--bundle` cache). The UR5 deploy config uses `configs/calibration/ur5e_collect_cameras.json` and
derives `T_camera_blade = inv(tcp_camera) @ T_tcp_blade`; `tcp_camera` is expressed relative to the
station's control site (the Robotiq 2F-85 pinch centre, 0.1488 m out of the flange; `T_tcp_control`
is identity and the station's `T_world_optical = T_world_control @ tcp_camera`), not the flange.

`T_tcp_blade` was measured on 2026-12-25 with `python -m robot_toolkit.examples.ur5_pingpong_fit_mount`
(read-only; it replaced the sim-mount value `[[0,0,-1,-0.007],[0,1,0,0],[1,0,0,0.115],[0,0,0,1]]`): the depth plane on the red face
gives the face normal, the red-face outline gives the disc centre (the external camera's dense depth
refines the centre along the handle axis, which the ~78 deg wrist view constrains poorly), and the
hand-eye tool axis gives the in-plane rotation. The result is the sim mount (blade normal `-tool x`)
rolled ~92 deg about the tool axis: the physical paddle is clamped with the jaws across the handle
along tool y, so the face normal is ~`-tool y`. View angle 78.3 deg (frames 78.1-79.4, only ~1.7 deg
under `max_view_angle_deg` 80), mount IoU 0.97, blade radius 0.078 m vs `BLADE_RADIUS` 0.075.

**Check the paddle at HOME before a live run.** The camera-blade geometry is rigid on the gripper, so
the view angle and mount IoU do not depend on the arm pose. But with the measured mount the paddle face
is up only where tool y points down (the pose it was measured at); at the policy HOME joints (tool x
down) the face normal points +y, i.e. the paddle would be held vertically. Re-mount the paddle in the
jaws (rolled 90 deg about the handle so the face matches the sim mount at HOME) or use a HOME that
holds the face up, and confirm with `check --image` and the `wrist_home_overlay.png` of a live run.

**New home pose + external camera (2026-12-28).** `configs/policy/ur5e_pingpong_ext.json` is the deploy
config for the re-mounted paddle at the real home
`q = [0.415212, -1.915129, 2.061545, -3.336179, -1.540765, -0.030202]` with the fixed `external_camera`:
`T_tcp_blade` and `camera_extrinsics_adjust` from the external RGB-D fit at that pose, `home_shift_rad = [0]*6`
(the `my_scene_ur5_joint0_ekf_ext` bundle's HOME is that pose), `max_view_angle_deg` 70 (view angle 45 deg at
HOME), `max_blade_lift_m` 0.05 and `max_joint_offset_rad` 0.40 safety stops. At that pose wrist_2 (j5) turns
about the blade normal (spins the blade, ~57 deg/rad) and wrist_3 (j6) about an in-plane horizontal axis (tilts
it, ~57 deg/rad), while j2-j4 tilt only; the paddle face is 6.3 deg from level. The old wrist-camera policies
cannot be reused. `configs/policy/ur5e_pingpong.json` is unchanged.

Older stations (before the rectified-frame change) reject `station.capture(..., depth=False)` and
return raw driver frames; `policy.runner` falls back to `capture` without the kwarg and undistorts the
frame to the calibration's pinhole K with its distortion coefficients, so the detector and mount check
stay consistent with the hand-eye calibration. UR servo is fast (`servoJ`), so `target_lpf_s` is 0 and
the gripper is only watched (`mode: watch`).

## UR5: running an EKF bundle (my_scene_ur5_joint0_ekf)

On the **training machine**, once a checkpoint exists (the run writes one every 50 epochs):

```bash
cd /home/jz/ws/robot_toolkit
RUN=$(ls -d /home/jz/ws/rlinf-workspace/outputs/my_scene_ur5_joint0_ekf/runs/*ur5j0ekf* | tail -1)
N=550   # pick the checkpoint (compare the eval table in the project README first)
PYTHONPATH=/home/jz/ws /home/jz/ws/RealSense-Stereo-Trial/.venv-linux/bin/python -m robot_toolkit.policy export \
  --checkpoint $RUN/my_scene_ur5_joint0_ekf/checkpoints/global_step_$N \
  /home/jz/ws/StrangeLoop/data/real-robot/pingpong/policies/ur5j0ekf_$N
```

Copy the bundle directory to the UR5 PC (`scp -r .../policies/ur5j0ekf_$N ur5pc:~/policies/`). It is
self-contained; the UR5 PC needs no rlinf workspace.

On the **UR5 PC** (station running locally on 127.0.0.1:8770; the token only via `ROBOT_STATION_TOKEN`
/ `UR5_TOKEN` or `~/.config/robot_toolkit/station.token`, never in a config file):

```bash
cd robot_toolkit && git pull
python -c "import torch" || pip install torch --index-url https://download.pytorch.org/whl/cpu   # once
B=~/policies/ur5j0ekf_550

# 1. offline: spec, estimator (hash check + build), mount geometry; with a wrist frame for the detector
rtk policy check --bundle $B --deploy ur5e_pingpong [--image wrist.png]
# 2. read-only dry run (no motion): put the ball on the paddle and move it by hand
rtk policy run --bundle $B --deploy ur5e_pingpong --seconds 20
# 3. shadow: dry run in standby (no motion) for a whole session; inspect run.jsonl
rtk policy run --bundle $B --deploy ur5e_pingpong --standby --seconds 120
# 4. live (MOVES THE ROBOT; user at the e-stop)
rtk policy run --bundle $B --deploy ur5e_pingpong --live --standby --seconds 300
```

What to check before going live (in `check` output and the dry/shadow run's `summary.json`/`run.jsonl`):

- `check`: `format: joint_delta_ekf_v1`, `layers=[39, 256, 256, 6]`, `estimator: ... (sha256 verified)`
  and `estimator: built`, `view angle ... ok`, `shift` = the deploy `home_shift_rad`;
- dry run: `ball_seen_ticks` > 0; records have `ekf.fused`/`accepted` true while the ball is seen,
  `ekf.on_blade_m` follows the raw `ball.on_blade_m` within a few mm, `ekf.std_blade_m` (u, w) ≲ 5 mm,
  `measurement_age_s` ≈ the runner's `image_age_s` (20-40 ms; constant `fallback_image_age_s` means the
  frame clock is not the runner's clock) and `estimator_dt_fallback` absent;
- `would_command` stays within HOME ± 0.35 rad and `max_step_rad_p95` is small; `tick_ms_p95` well under
  33 ms (the EKF adds ~1-3 ms on a CPU);
- the paddle is level at HOME (see the UR5 notes above: the mount and `home_shift_rad`).

Swapping weights later is only a new export plus `--bundle <new dir>`; the deploy config is unchanged.
