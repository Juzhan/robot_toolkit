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
`BallEstimatorConfig` as training's `EstimatorRuntime` (`noise` sets R; no measurement generator). Per tick:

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

## Deploy config

`configs/policy/piper_pingpong.json` and `configs/policy/ur5e_pingpong.json`. Relative paths resolve
against the robot_toolkit repo root; absolute paths are allowed.

| field | meaning |
|---|---|
| `station_url`, `camera` | station endpoint and wrist camera name (`--url` or `ROBOT_STATION_URL` overrides the URL; the token comes from `ROBOT_STATION_TOKEN`, `UR5_TOKEN` or the station token file) |
| `calibration` | calibration JSON (`cameras.<camera>.tcp_camera`, `intrinsics`) |
| `mount` | `mount.json`: `T_camera_blade`, `home_shift_rad`, optional `face`, `mount_iou_ref` |
| `T_tcp_blade` | alternative to `mount`: `T_camera_blade = inv(tcp_camera) @ T_tcp_blade` |
| `ball` | `hsv_lo`, `hsv_hi` for the orange blob |
| `gripper` | `mode`: `hold` (clamp with `force`, `width_range`, `held_max_width`, optional `reclamp`), `watch` (record width and stop on drift > `max_drift`), `none` |
| `mount_check` | object (optional `face` `red`/`dark`, `min_iou`; default `mount_iou_ref - 0.1` else 0.8) or `null` to disable; the red face is segmented by redness, so it survives overexposed and dim wrist images |
| `servo` | `rate_hz`, `max_speed_rad_s`, `hold_timeout_s` |
| `target_lpf_s` | first-order low-pass on sent targets (soft-servo emulation; 0 = off) |
| `max_home_move_rad` | refuse a planned move to HOME larger than this on any joint |
| `home_speed_rad_s` | max joint speed of returns to HOME after a ball loss |
| `arm_frames` | standby: consecutive seen frames before control |
| `max_lost_s`, `short_dropout_ticks` | ball-loss handling: hold `short_dropout_ticks`, level at HOME, end the episode after `max_lost_s` |
| `limit_spare_rad`, `max_refused` | targets stay `limit_spare_rad` inside the station margin; consecutive refused targets stop the run |
| `max_view_angle_deg` | refuse to start when the blade is more edge-on than this (default 80; the working Piper mount is ~74) |
| `output_root` | run outputs go to `<output_root>/<timestamp>_<live|dryrun>/` |
| `wait_ball_s`, `notes` | ball wait before engaging; free-form notes |
| `estimator` | EKF bundles only: `max_blind_s` (0.1), `max_image_age_s` (0.3), `fallback_image_age_s` (1/30) |

## Run and check

```bash
# offline: derive/validate the spec + deploy geometry, print obs layout, T_camera_blade, view angle
rtk policy check --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong [--image wrist.png]

# dry run (default, read-only; records + overlay PNGs, no motion)
rtk policy run --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong --seconds 8

# live (MOVES THE ROBOT): clamp/check gripper, move to HOME, mount check, stream servo targets
rtk policy run --checkpoint <run>/<experiment>/checkpoints/global_step_200 --deploy piper_pingpong --live --seconds 20 --standby
```

`python -m robot_toolkit.policy ...` is the same as `rtk policy ...`. Each run writes `run.jsonl`,
`summary.json` (including the derived `spec`), and overlay PNGs (`wrist_start_overlay.png`,
`wrist_home_overlay.png`, `wrist_NNNN.png`).

## Safety behaviour

- Dry run is the default: the station is only read (`station.status`, `station.joint_limits`,
  `station.capture`, `station.read`); nothing is sent.
- Live refuses unless the station is executing and unblocked, the planned HOME move is within
  `max_home_move_rad`, the view angle is face-on enough, and (when enabled) the paddle-face IoU against
  calibration is above the threshold. The gripper is clamped/checked before the move to HOME.
- Targets are clipped to `HOME +/- max_offset_rad` (from the derived spec, as in training) and inside
  the station limits minus `limit_spare_rad`. A refused servo target keeps the previous one; after
  `max_refused` in a row the run stops.
- Ball loss: after `short_dropout_ticks` the paddle levels at HOME (ramped at `home_speed_rad_s`);
  after `max_lost_s` the non-standby run stops; with `--standby` the arm returns home and waits.
- Stops on time limit, station fault, gripper width drift, Ctrl-C or SIGTERM (recorded as
  `stop_reason` in `summary.json`; `servo_stop` always runs in the live cleanup).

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
