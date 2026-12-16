---
name: robot-station
description: >-
  Observe and move a real robot arm served by a robot_toolkit station (Piper X,
  UR5e or another configured arm) over HTTP: describe the robot and cameras,
  capture calibrated RGB-D, turn image pixels into world points, move the
  control point or joints with station-side planning and safety checks, open
  and close the gripper, return home, look back at the continuous recording and
  judge declarative scene goals. Use when a robot_toolkit station URL is
  available (ROBOT_STATION_URL). Don't use to bring up or calibrate hardware,
  or for robots without a served station.
metadata:
  publisher: robot_toolkit
---

# Robot station client

A **station** owns one arm, its gripper and cameras. It is started on the robot
machine (`rtk serve <task> --execute`), and every
client (this skill, StrangeLoop, UNI, scripts) talks to it over HTTP. Safety,
planning, joint limits, the workspace floor, recording and scene judging all
live in the station; a client never commands servos directly.

## Setup

-   The CLI needs Python 3.10+, `numpy` and the `robot_toolkit` package importable
    (`pip install -e <robot_toolkit checkout>` or `PYTHONPATH=<parent of robot_toolkit>`).
    For your own scripts, copying the single file `robot_toolkit/agent/station_client.py`
    (standard library + NumPy) is enough; it adds a 100 Hz servo mode
    (`servo_start` / `servo_target` / `servo_stop`) and MP4 clips of the recording (`video`).
    No robot SDK, CUDA or camera driver is needed on the client.
-   `ROBOT_STATION_URL=http://<robot host>:8770` and the bearer token in
    `ROBOT_STATION_TOKEN` (or `~/.config/robot_toolkit/station.token`).
-   Start with `python scripts/station_cli.py describe` and read it: robot,
    cameras, `control_site` (where the control point is and which axis the
    fingers close along), joint limits and margin, workspace, home pose and
    whether recording is on.

## Tool: `scripts/station_cli.py`

Every command prints one JSON object. Commands that move need `--yes`.

| Command | What it does |
|---|---|
| `describe`, `state` | Station facts; joints, control pose, gripper opening and measured width now |
| `capture --out DIR` | Saves `<camera>_rgb.png`, `<camera>_depth_m.npy` (metres, 0 = no match) and `capture.json` with `K` and `T_world_optical` |
| `point --camera C --pixel U V [--pixel ...]` | World points of pixels from a fresh calibrated depth frame |
| `move --delta DX DY DZ` / `move --to X Y Z` `[--rotate RX RY RZ] [--gripper open\|close] --yes` | Moves the control point; orientation is kept unless `--rotate` (world axis-angle) is given |
| `move ... --line [--speed S]` | Straight line instead of a planned joint move (the last centimetres in or out); `--speed` rad/s for this move only, up to the robot limit |
| `queue ACTIONS --yes` | Queues actions and returns at once; the arm runs them while you plan (see Pipelining) |
| `events [--wait S]`, `flush` | Reports of finished actions (waits up to S s for one); drop the waiting actions |
| `reachable --to X Y Z [--to ...] [--line] [--start queue]` | Checks many targets in one call; nothing moves: `ok`, `why`, `joints`, `limit_margin_rad` |
| `joints Q1 ... Qn [--gripper ...] --yes` | Absolute joint targets in rad |
| `gripper open\|close [--no-wait] [--force N] --yes` | In place; afterwards `gripper_width_m` is the width held (near 0 = nothing); `--no-wait` returns at once; `--force` sets the grip force for this command (N on the Piper gripper) |
| `home --yes` | Planned return to the configured home pose with the gripper open |
| `stop` | Interrupts the motion in progress |
| `look-back --seconds-ago 0 2 5` / `look-back --sheet 10` | Recorded frames (and arm state) from the last minutes, or one labelled contact sheet per camera |
| `catalogue`, `inventory`, `verdict TASK` | Goal predicates and known objects; what the camera sees; a one-frame judgement of a named or inline task |

From Python, the same calls are `RemoteStation` methods:

```python
from robot_toolkit.agent.remote import RemoteStation
station = RemoteStation('http://<robot host>:8770').open(execute=True)
state = station.read()                         # .q, .T_world_control (4x4), .gripper_width
frames = station.capture_fresh()               # {camera: StationFrame(rgb, depth_m, K, T_world_optical)}
receipt = station.move_pose(target_4x4, gripper=0.0)   # 1.0 open, 0.0 closed
station.look_back([0, 3]); station.task('catalogue')
```

## Pipelining: keep the arm moving while you think

Each of your steps costs a model round trip; a blocking `move` leaves the arm idle for all of
it. Instead, write short actions and queue them ahead:

```bash
python scripts/station_cli.py queue '[
  {"name": "above", "steps": [{"op": "gripper", "opening": 1.0}, {"op": "move_pose", "to": [0.30, 0.02, 0.15]}]},
  {"name": "grasp", "steps": [{"op": "move_line", "to": [0.30, 0.02, 0.09], "speed": 0.4},
                              {"op": "gripper", "opening": 0.0},
                              {"op": "nudge", "delta_m": [0, 0, 0.06]}]}]' --yes
```

-   Steps: `move_pose` / `move_line` (`to` [x, y, z] keeping the orientation, or `pose` 4x4),
    `move_path` (`to`: list of points, straight segments), `move_joints` (`joints`), `nudge`
    (`delta_m`, `rotate_rad`, `frame`: world or tool), `gripper` (`opening`, `wait`), `home`,
    `wait` (`seconds`). Moves accept `gripper`, `speed`, `accel`.
-   `queue` returns at once with the action ids. **Every later command prints `reports`**: the
    actions that ended since your previous call (status `done`, `error` or `stopped`, each step's
    outcome, where the arm and gripper ended) and the `queue` (running, waiting). Read them first.
-   At most 3 actions wait. While the queue is busy, plan the next action and check it with
    `reachable --start queue` (from where the queue will leave the arm), then queue it. Don't
    sleep or poll; `events --wait S` only when there is nothing else to do.
-   A refused or failed step ends its action with `error` and **drops everything queued behind
    it**; the arm holds. Re-plan from the report. `--replace-from ID` swaps out waiting actions
    that no longer fit, `flush` drops them, `stop` also interrupts the running one.
-   While actions run or wait, direct `move`/`joints`/`gripper` commands are refused: the queue is
    the one mover.

## Rules

1.  **Read receipts.** `outcome` is `completed`, `none` (nothing moved),
    `partial` (stopped at a measured pose) or `unknown`. A refusal (`accepted:
    false`, `outcome: none`, with a reason such as a joint margin, the
    workspace or the fingertip floor) means the arm did not move: change the
    command instead of repeating it.
2.  **Stop on `requires_operator`.** An unknown outcome blocks the station
    until a person inspects the arm and clears it; do not try to clear it from
    a client.
3.  **Positions are the control point**, in the world frame, metres. Read
    `control_site` for how far the fingertips reach beyond it before choosing
    grasp heights.
4.  **Verify with sensors, not intent.** After closing, check
    `gripper_width_m`; after a motion, `capture` or `look-back` to see what
    happened. A `completed` receipt means the arm reached its target, not that
    the task succeeded; use `verdict` or images for that.
5.  **One mover at a time.** The station serializes calls, but two clients
    planning against each other will fight; coordinate before moving.
