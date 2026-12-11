# Station ArUco visual servo (backend-agnostic)

ArUco marker servoing driven entirely over the `robot_toolkit` station RPC. The station
owns the robot model (FK + Jacobian), the hand-eye calibration and the servo stream, so
this client only speaks HTTP:

- nothing here imports a robot SDK, and no URDF or calibration file is read locally;
- `--url` selects whichever task is being served, so `ur5e_agent`, `piper_agent` or a
  mock station all work with the same code;
- switching arm, camera or calibration means restarting the *station*, not editing this
  program.

Marker detection and the IBVS algebra are imported from `examples/piper_aruco_servo`
(`make_detector`, `detect_marker`, `ibvs_features`, `camera_jacobian`,
`ibvs_joint_velocity`, `desired_camera_pose`). Default IBVS uses the station-owned velocity
session: Ruckig integrates joint velocity at the servo rate, with acceleration and jerk
limits. The client never integrates joint positions in this mode. Optional marker translation
feedforward reuses Piper's `MarkerVelocity`; see "Moving targets and acceptance" for the
hardware-tested fast settings.

## Migration status

The IBVS control contracts now live behind station: fixed-rate velocity integration, Ruckig
acceleration/jerk limits, historical feedback selected at the image capture timestamp, stale
command braking, and single-use observation identifiers. Legacy position streaming remains
available with `--stream-mode position`; it is not the recommended IBVS path.

This does not claim equivalence to Piper's tuned **PBVS** launcher. PBVS here remains
stop-look-move. Nor do synthetic tests certify UR hardware dynamics or camera timestamp
accuracy. Live marker feedforward was accepted on the UR5 on 2026-12-11 (velocity IBVS
with stop prediction; settings below); it stays off by default (`--feedforward 0`).

## Run

Start a station first (it must have a calibrated **eye-in-hand** camera). An already running
station must be stopped gracefully and restarted to load the new velocity RPCs. Do not start
a second process against the same robot/cameras or force-kill the existing owner. The server
environment needs `ruckig`; no native dependency is added to the standalone HTTP client.

```powershell
$env:ROBOT_SAM3_URL='http://10.76.7.228:16767'
$env:ROBOT_TOOL_TOKEN=(Get-Content D:\ws\robot\robot_toolkit\station.token -Raw).Trim()
$env:PYTHONPATH='D:\ws\robot'
D:\app\conda\python.exe -m robot_toolkit.agent.remote serve ur5e_agent --execute --host 0.0.0.0 --port 8770
```

Then, from the directory that contains the `robot_toolkit` checkout:

```bash
export PYTHONPATH=$PWD            # Windows: $env:PYTHONPATH='D:\ws\robot'
export ROBOT_STATION_URL=http://127.0.0.1:8770

# 1. detection only, never moves
python robot_toolkit/examples/station_aruco_servo/station_aruco_servo.py --read-only

# 2. IBVS streaming (recommended on a CB3 UR: no IK needed while streaming)
python robot_toolkit/examples/station_aruco_servo/station_aruco_servo.py \
    --execute --yes --control ibvs --distance .30 --duration 30

# 3. PBVS stop-and-move (each step is a planned move_joints through the station guards)
python robot_toolkit/examples/station_aruco_servo/station_aruco_servo.py \
    --execute --yes --control pbvs --distance .30 --step-m .02
```

`--url` falls back to `ROBOT_STATION_URL`; the token to `ROBOT_STATION_TOKEN` then the
token file, exactly like other station clients.

## Why two control laws

| | needs IK | motion | suits |
| --- | --- | --- | --- |
| `ibvs` | **no** | velocity session + aligned `servo_observe` + `servo_velocity` | CB3 UR, e-Series, servo-capable backends with FK and timestamped eye-in-hand frames |
| `pbvs` | yes, per step | `solve` + `move_joints`, one bounded step per iteration | low-rate aiming, backends with controller IK |

On a CB3 UR the controller blocks its IK script for minutes if asked while a servo stream
is running (`UrRtdeRobot.ik_while_streaming = False`), so `servo_target(T_world_control=)`
is refused there. `ibvs` sidesteps this by sending joint velocities, integrated inside station; `pbvs`
never streams, so it can call `solve` between steps.

## Station interfaces this relies on

| RPC | Purpose |
| --- | --- |
| `station.describe` | camera roles (`wrist` / `scene`), backend, execute flag |
| `station.camera_extrinsics(name)` | `intrinsics`, `distortion`, `tcp_camera`, `base_camera` |
| `station.read` | `q`, `T_world_control` at the same instant |
| `station.capture` / `capture_fresh` | `rgb`, `K`, `T_world_optical` (camera pose already includes the arm pose) |
| `station.jacobian(q)` | 6×dof control-point Jacobian, central differences on station FK |
| `station.solve` | controller IK (PBVS only, never while streaming on UR) |
| `station.servo_start` / `servo_target` / `servo_stop` | the joint stream |
| `station.servo_start(mode='velocity', max_accel_rad_s2=4, max_jerk_rad_s3=30)` | station Ruckig velocity session |
| `station.servo_observe(camera)` | RGB, capture-time joints/FK, camera Jacobian, one-use observation identifier |
| `station.servo_velocity(velocity, observation)` | capped joint velocity tied to a fresh observation |

`jacobian` and `camera_extrinsics` were added for this client; both are read-only.

## Safety

- Read-only unless **both** `--execute` and `--yes` are given.
- Joint-rate, linear-speed and angular-speed caps are applied before any target is sent
  (`--max-joint-speed`, `--max-linear-speed`, `--max-angular-speed`).
- Every streamed target still passes the station's own guards: joint limits, workspace
  box, tool-point floor (`limits.workspace.floor`), collision spheres.
- Marker loss or reprojection error above 2 px sends zero velocity. Ruckig decelerates the
  existing reference without resetting it to measured joints. Persistent loss ends the session.
- Observations older than the session timeout, duplicate/out-of-order commands and observation
  identifiers from another session are refused. Receipt of an old message cannot renew motion.
- Missing/untrusted capture timestamps or insufficient feedback history produce `ready=false`,
  never a guessed pose. The watchdog brakes if observations stop; the probe then ends the session.
- Normal `servo_stop` decelerates to zero before ending the stream. Feedback/guard/timing faults
  invoke the backend stop. A thread that cannot exit leaves station blocked, even if an isolated
  state read looks stationary. `Ctrl+C` invokes the same session stop, not a certified emergency stop.

## Tuning notes

- `--control-hz` limits client updates (default 30 Hz), independently of the station's
  `--servo-rate-hz` (default 100 Hz). Each image timestamp is processed once; repeated
  frames do not integrate another correction. Slow calls reduce the achieved update rate.
- Timing uses `perf_counter`, including on Windows Python versions whose `monotonic`
  clock has coarse resolution. The log starts with the interpreter and clock information.
- `--max-joint-accel=4` rad/s^2 and `--max-joint-jerk=30` rad/s^3 apply to the station velocity
  reference. UR gain/lookahead and joint-speed configuration are not changed.
- Velocity sessions retain a maximum reference-to-measured gap of 0.0333 rad (or a stricter
  backend limit). Approaching this bound brakes motion that would increase the gap; crossing it
  stops the session. Joint-limit braking uses reference velocity and acceleration with hysteresis.
- `servo_observe` requires `frame.meta.color.capture_t` on the station `perf_counter` clock.
  It brackets this timestamp with historical feedback and interpolates joints; it does not
  extrapolate across missing samples. FK and the camera Jacobian use these joints, including
  nonidentity `T_tcp_control`. No remote depth service is invoked. Feedback is timestamped when
  sampled on the host: sensor exposure offset, device-to-host mapping and feedback transport
  delay still require measurement on hardware. `alignment=host_capture_interpolated` is not a
  claim of externally verified exposure synchronization.
- `--stop-px` / `--resume-px` give the hysteresis that stops chatter around the target;
  keep `resume > stop`. Defaults hold at or below 3 px and resume at or above 6 px.
  The velocity reference is continuous through holds, loss and reacquisition.
- Logs (`--log path.jsonl`) include tracking/holding/lost/unready states, capture timestamps,
  aligned joints, pixel error, velocity, observation age and RPC/solve times. The compatibility
  position mode additionally records targets, integration intervals and `reference_scale`.
  The header records the interpreter and selected control settings, without authentication
  fields. `marker_ff_mps` records the world-frame feedforward; `camera_linear_mps` and
  `camera_angular_rad_s` record the final requested camera twist norms after speed limits.
  The final record includes the station stream summary. This separates visual-update delay
  from low-level stream timing; a short static-target convergence test alone cannot establish
  smooth moving-target tracking.

From the repository directory, use the same motion settings with logging:

```powershell
python .\examples\station_aruco_servo\station_aruco_servo.py `
    --url http://127.0.0.1:8770 --execute --yes --control ibvs `
    --stream-mode velocity --distance .30 --duration 30 `
    --log .\outputs\station_ibvs_velocity.jsonl
```

## Moving targets and acceptance

See [TUNING.md](TUNING.md) for the step-by-step tuning method (reproducing this on another
arm such as Piper) and `analyze_servo_log.py` for the log metrics used below.

**Fast tracking (UR5, measured 2026-12-11).** Velocity IBVS with live feedforward was run on
hardware with a hand-moved marker:

```powershell
python robot_toolkit/examples/station_aruco_servo/station_aruco_servo.py --execute --yes `
    --control ibvs --stream-mode velocity --distance .30 --control-hz 60 --servo-rate-hz 125 `
    --gain 3 --max-linear-speed .50 --max-angular-speed 1.5 --max-joint-speed 1.0 `
    --max-joint-accel 8 --max-joint-jerk 120 --feedforward .7 --ff-window .08 --ff-max-speed .7 `
    --duration 30
```

Station stream 125.0 Hz, ~55 usable observations/s, image age p50 15 ms, max tracking error
0.05 rad, stop confirmed. A stiffer set (gain 4, feedforward .9 with the default 0.15 s window,
jerk 150, acceleration 12) felt harsh and overshot 4 of 17 marker stops by ~1.5 cm: the
windowed marker-velocity estimate lags a sudden stop by ~half its window, so feedforward keeps
pushing. The set above overshot 1 of 14 stops by ~0.5 cm and, over 25 s of fast hand motion
(35 cm range, 0.3 m/s), passed reversal points by at most 3 mm; peak commanded joint
acceleration 23 rad/s^2. Two fixes were needed for that: the feedforward keeps its last
estimate for up to 0.15 s when the short window has too few samples (it used to drop to zero
for a frame, making the arm lurch), and the RealSense driver no longer republishes a colour
frame repeated in a frameset completed by depth/IR. The camera still turns ~0.13 s after the
hand: command-to-motion latency is ~100 ms, of which UR servoJ following its reference is
~60 ms (`servo_gain` 1000 instead of 500 saved only ~5 ms). What made this possible:

* `servo_observe(camera, marker=...)` detects the ArUco corners on the station and omits the
  RGB image (default here; `--detect client` restores the ~1 MB/frame path; `--detect shm`
  reads frames from the shared-memory image channel of a station served with
  `--image-channels` on the same computer and detects in the client).
* `servo_observe` waits up to two servo ticks for feedback newer than the capture time, so
  fresh frames are no longer rejected as `history_unavailable`.
* While streaming the station shortens the GIL switch interval (`core.realtime`), and depth
  alignment runs only for readers that want depth.
* **Stop prediction** (default; `--no-stop-prediction` disables it): the station returns
  `q_stop`/`stop_s`, where its jerk-limited reference would come to rest if commanded zero
  now (Ruckig, same limits). The client acts on the feature error expected at that point,
  with the marker extrapolated at its estimated velocity. Without it the arm overshot by up
  to ~3 cm (50--100 px) when the marker stopped and then pulled back; with it no overshoot
  was observed. `predicted_px` and `stop_s` are logged per sample.

Keep all joint, floor and collision guards; the station's `limits.max_velocity` (1.0 rad/s in
`ur5e_agent`) caps `--max-joint-speed`. Do not widen tracking bounds to suppress failures.

The default feedback-only limits remain 0.15 m/s camera speed, 0.5 rad/s joint speed,
4 rad/s^2 acceleration and 30 rad/s^3 jerk. Read the preceding client fault and final station
summary together; `reason: stopped` alone does not establish that the overall trial succeeded.
