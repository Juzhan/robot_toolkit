"""Unattended calibration capture shared by every mounting and pose source.

A pose source (seeded sweep around the current joints, or a saved view plan)
produces stations; ``screen`` applies the same safety checks to both, and
``run_stations`` executes them: board precheck, motion preparation, optional
gripper clamp, move, settle, slip check, capture. Eye-in-hand and eye-to-hand
differ only in the solve, which ``protocol.finish`` already handles.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..core.mathutils import matrix_to_pose, pose_to_matrix
from ..core.workspace_guard import held_object_slack
from ..errors import CalibrationError, SafetyViolation
from .identity import calibration_identity
from .protocol import capture_station, finish, verify_indices
from .quality import write_json
from .view_plan import load_plan


def wait_for_feedback(robot, timeout=3.0):
    """First state with joints and a populated TCP (Piper's first frame can be zero)."""
    deadline = time.monotonic() + timeout
    state = robot.state()
    while ((state.q is None or state.tcp is None or not np.any(state.tcp[:3]))
           and time.monotonic() < deadline):
        time.sleep(.02)
        state = robot.state()
    if state.q is None or state.tcp is None:
        raise CalibrationError('robot joint/TCP feedback unavailable')
    return state


def joint_bounds(robot):
    """Per-joint (lower, upper) the controller will actually accept.

    The Piper SDK clamps silently: a pose outside its preset limits moves to the
    clamped joint set, so the arm never reaches the commanded pose and the station
    fails as *move did not settle*. Prefer the guard, fall back to the backend
    config when the task runs without ``safety``.
    """
    guard = getattr(robot, 'guard', None)
    if guard is not None:
        return np.asarray(guard.limits.lower, float), np.asarray(guard.limits.upper, float)
    config = getattr(robot, 'config', None)
    lower = getattr(config, 'limits_lower', None)
    upper = getattr(config, 'limits_upper', None)
    if lower is None or upper is None:
        return None
    return np.asarray(lower, float), np.asarray(upper, float)


def _within(pose, bounds, margin_rad):
    lower, upper = bounds
    pose = np.asarray(pose, float)
    return bool(np.all(pose >= lower + margin_rad) and np.all(pose <= upper - margin_rad))


class SweepWalker:
    """Draw sweep stations one at a time from the last pose that saw the board.

    ``pose_delta_rad`` bounds how far the walk may drift from ``start_q``; every
    single step is at most ``sweep_step_rad``, so a pose is only ever tried next to
    one known to hold the board. Wrist joints carry most of the change (they re-aim
    the camera without moving it far) while shoulder/elbow only nudge.
    """

    def __init__(self, start_q, cfg, bounds=None, envelope=None):
        self.start = np.asarray(start_q, dtype=float)
        self.anchor = self.start.copy()
        self.bounds = bounds
        self.envelope = envelope
        self.margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))
        self.radius = max(0.02, float(cfg.pose_delta_rad))
        self.step = max(0.01, float(getattr(cfg, 'sweep_step_rad', 0.12)))
        weights = np.asarray(getattr(cfg, 'sweep_joint_weights', None)
                             or [0.0, .25, .25, 1., 1., 1.], dtype=float)
        self.weights = (np.resize(weights, self.start.shape)
                        if weights.size else np.ones_like(self.start))
        self.weights[0] = 0.0                # keep the base yaw
        self.rng = np.random.default_rng(int(cfg.pose_seed))
        self.budget = max(3, int(cfg.pose_count))
        self.index = 0
        self.outside_envelope = 0

    @property
    def exhausted(self):
        return self.index >= self.budget

    def next(self):
        """Next station, or ``None`` once the attempt budget is used up."""
        while not self.exhausted:
            self.index += 1
            reach = self.radius * self.weights
            step = self.rng.uniform(-1.0, 1.0, self.start.shape) * np.minimum(self.step, reach)
            step[0] = 0.0
            pose = np.clip(self.anchor + step, self.start - reach, self.start + reach)
            if self.bounds is not None:
                lower, upper = self.bounds
                pose = np.clip(pose, lower + self.margin, upper - self.margin)
            if self.envelope is not None and not self.envelope.contains_q(pose):
                self.outside_envelope += 1
                continue
            if np.max(np.abs(pose - self.anchor)) < 1e-6:
                continue
            return dict(id=f'sweep_{self.index:03d}', q_rad=pose.tolist())
        return None

    def accept(self, q):
        """Re-anchor after a capture that contained the board."""
        self.anchor = np.asarray(q, dtype=float)

    def summary(self):
        return dict(attempts=self.index, budget=self.budget, radius=self.radius,
                    step=self.step, weights=self.weights.tolist(),
                    anchor_q_rad=self.anchor.tolist())


def sweep_poses(start_q, cfg, bounds=None):
    """Explicit poses when configured, otherwise a seeded sweep around ``start_q``.

    ``bounds`` keeps the sweep inside the controller's joint limits: out-of-range
    draws are resampled instead of clamped, so no two stations collapse onto a
    limit.
    """
    if cfg.poses:
        return [[float(value) for value in pose] for pose in cfg.poses]
    base = np.asarray(start_q, dtype=float)
    rng = np.random.default_rng(int(cfg.pose_seed))
    delta = max(0.02, float(cfg.pose_delta_rad))
    margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))
    target, poses, draws = max(3, int(cfg.pose_count)), [], 0
    while len(poses) < target and draws < target * 50:
        draws += 1
        offset = rng.uniform(-delta, delta, size=base.shape)
        offset[0] = 0.0                      # keep the base yaw
        pose = base + offset
        if bounds is not None and not _within(pose, bounds, margin):
            continue
        poses.append(pose.tolist())
    return poses


def screen(robot, state, poses, cfg, clearance_m=None, first_clearance_m=None):
    """Check each pose from the previously accepted one; return (accepted, reasons).

    ``reasons[i]`` is None for accepted poses. Held-object height is relative to
    ``cfg.held_object_reference_q`` when set, else to ``state`` (the run's start).
    """
    clearance_m = cfg.path_clearance_m if clearance_m is None else clearance_m
    workspace = getattr(robot, 'workspace', None)
    guard = getattr(robot, 'guard', None)
    bounds = None if guard is not None else joint_bounds(robot)
    margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))
    previous, accepted, reasons = np.asarray(state.q, float), [], []
    reference_tcp = (robot.forward_kinematics(cfg.held_object_reference_q)
                     if cfg.held_object_reference_q else state.tcp)
    for pose in poses:
        reason = None
        if guard is not None and guard.limits.violates(pose):
            reason = 'joint_limits'
        elif bounds is not None and not _within(pose, bounds, margin):
            reason = 'joint_limits'
        elif workspace is not None:
            try:
                workspace.check_path(previous, pose, clearance_m=(
                    first_clearance_m if first_clearance_m is not None and not accepted
                    else clearance_m))
            except Exception:
                reason = 'workspace'
        if reason is None and _holds_object(cfg):
            slack = held_object_slack(robot.forward_kinematics, reference_tcp, previous, pose,
                                      cfg.held_object_radius_m,
                                      points_tool=cfg.held_object_points_tool_m or None)
            if slack < -cfg.held_object_drop_m - 1e-4:
                reason = 'held_object_height'
        reasons.append(reason)
        if reason is None:
            accepted.append(pose)
            previous = np.asarray(pose, float)
    return accepted, reasons


def _count(reasons):
    counts = {}
    for reason in reasons:
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def board_centre_xy(detector):
    """Centre of the printed pattern in board coordinates, for aiming.

    Uses the full layout rather than whichever corners one frame detected, so a
    partly visible sheet does not drag the aim point.  Returns ``None`` for sparse
    tag targets that have no shared board frame.
    """
    if not callable(getattr(detector, 'object_grid', None)):
        return None
    points = np.asarray(detector.object_grid(), float)[:, :2]
    layout = getattr(detector, 'layout', None)
    spec = layout() if callable(layout) else None
    if spec is not None and all(key in spec for key in ('grid', 'tag_size', 'tag_gap', 'offset')):
        columns, rows = spec['grid']
        size, gap = spec['tag_size'], spec['tag_gap']
        ox, oy = spec['offset']
        far = (ox + columns * size + (columns - 1) * gap, oy + rows * size + (rows - 1) * gap)
        points = np.vstack([points, [[ox, oy], far]])
    return (points.min(axis=0) + points.max(axis=0)) / 2.0


def board_in_base(robot, camera, detector, tcp_to_cam):
    """Board pose in the robot base from one view plus the extrinsic hint."""
    board = _fresh_board(camera, detector, np.asarray(camera.intrinsics, float))
    if board is None or board.T_cam_board is None or tcp_to_cam is None:
        return None
    return (pose_to_matrix(np.asarray(robot.state().tcp, float))
            @ np.asarray(tcp_to_cam, float) @ np.asarray(board.T_cam_board, float))


def sweep_stations(robot, cfg, state, need, envelope=None, board=None, hint=None,
                   centre_xy=None, coverage=None):
    """Adaptive sweep: one station at a time, anchored on the last good capture.

    A blind uniform sweep spends most of its stations with the board outside the
    wrist camera, so those captures hold a handful of corners and the solve is
    ill-conditioned. The walker keeps every step small and re-anchors on the last
    pose that actually saw the board. ``coverage`` stations (corner/tilt look-ats) are
    visited first, then the walk fills the remaining views.
    """
    bounds = joint_bounds(robot)
    if getattr(cfg, 'poses', None) and board is None and hint is None:
        stations = [dict(id=f'pose_{index + 1:03d}',
                         q_rad=[float(value) for value in pose])
                    for index, pose in enumerate(cfg.poses)]
        return dict(source='poses', stations=stations, start_q=None, abort_on_miss=False,
                    max_joint_error_rad=None, rejected={}, need=need)
    if board is not None and hint is not None and cfg.aim_grid:
        stations = look_at_poses(robot, cfg, board, hint, centre_xy=centre_xy)
        print(f'对准网格：{len(stations)} 个位姿（始终看着板心，靠相机平移形成激励）', flush=True)
        if len(stations) >= need:
            return dict(source='grid', stations=stations, start_q=None, abort_on_miss=False,
                        max_joint_error_rad=None, rejected={}, need=need)
        if getattr(cfg, 'aim_sphere', False):
            # The operator asked for spherical stations; a random walk is not a substitute.
            raise CalibrationError(f'only {len(stations)} reachable spherical stations, need '
                                   f'{need}; the sweep did not start (change distances/tilts or the start pose)')
        print(f'  可行位姿不足目标 {need}，改用自适应游走', flush=True)
    walker = SweepWalker(state.q, cfg, bounds, envelope)
    if envelope is not None and not envelope.contains_q(state.q):
        # Every step stays within sweep_step_rad of the start, so a start outside the recorded
        # envelope would only draw rejected stations until the budget runs out.
        q = np.asarray(state.q, float)
        outside = [f'j{i + 1} {np.degrees(q[i]):.1f}° ∉ [{np.degrees(lo):.1f}, {np.degrees(hi):.1f}]'
                   for i, (lo, hi) in enumerate(zip(envelope.q_lower, envelope.q_upper))
                   if not lo - 1e-9 <= q[i] <= hi + 1e-9]
        raise CalibrationError('start pose is outside the safety envelope (' + '; '.join(outside)
                               + '); move inside it or record a wider envelope')
    span = ''
    if bounds is not None:
        span = ('；限位 ' + ' '.join(f'j{i + 1}[{np.degrees(lo):.0f},{np.degrees(hi):.0f}]'
                                    for i, (lo, hi) in enumerate(zip(*bounds))) + '°')
    print(f'自适应扫描：半径 {walker.radius:.2f} rad，步长 {walker.step:.2f} rad，'
          f'最多 {walker.budget} 次尝试{span}', flush=True)
    stations = list(coverage or [])
    if stations:
        print(f'覆盖位姿：{len(stations)} 个（板心落在画面边角/边缘，含倾斜视角），先于游走', flush=True)
    return dict(source='coverage+sweep' if stations else 'sweep', stations=stations,
                walker=walker, start_q=None,
                abort_on_miss=False, max_joint_error_rad=None, rejected={}, need=need)


def plan_stations(robot, camera, cfg, state):
    """Saved plan; any unsafe station or missed capture stops the run."""
    if not cfg.quality_protocol or cfg.action != 'solve' or not cfg.verify_after:
        raise CalibrationError('fixed plan requires quality protocol, solve and verify_after')
    if getattr(robot, 'workspace', None) is None:
        raise CalibrationError('fixed plan requires workspace guard')
    plan = load_plan(cfg.pose_plan_path, calibration_identity(camera, cfg), robot.workspace,
                     cfg.min_samples, cfg.verify_samples)
    for row in plan['views']:
        if not np.allclose(robot.forward_kinematics(row['q_rad']), row['predicted_tcp'],
                           atol=1e-4, rtol=0):
            raise CalibrationError('robot FK/TCP model differs from saved plan')
    targets = [plan['anchor_q_rad']] + [row['q_rad'] for row in plan['views']]
    accepted, reasons = screen(robot, state, targets, cfg, clearance_m=plan['clearance_m'],
                               first_clearance_m=0.0)
    if len(accepted) != len(targets):
        raise CalibrationError(f'saved plan fails current safety checks: {_count(reasons)}')
    stations = [dict(id=row['id'], q_rad=row['q_rad'], role=row['role'], plan_id=plan['plan_id'])
                for row in plan['views']]
    return dict(source='plan', plan=plan, stations=stations, start_q=plan['anchor_q_rad'],
                abort_on_miss=True, max_joint_error_rad=.02)


def _resolve_config_path(path):
    """Resolve a config-relative path against the CWD, the package and its parent.

    Task configs name files like ``robot_toolkit/configs/calibration/...`` but
    the task runner may run from inside the package directory, so a plain relative open looks
    one level too deep and silently fails.
    """
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or candidate.is_file():
        return candidate
    package = Path(__file__).resolve().parents[1]
    for base in (Path.cwd(), package, package.parent):
        for option in (base / candidate, base / 'robot_toolkit' / candidate):
            if option.is_file():
                return option
    return candidate


def _extrinsic_hint(cfg, camera):
    """Rough TCP->camera transform from the store; aiming and gridding only need ~1 cm."""
    if not cfg.aim_hint_path:
        return None
    from .store import CalibrationStore
    record = CalibrationStore(_resolve_config_path(cfg.aim_hint_path)).load().get(camera.name)
    return None if record is None or record.tcp_camera is None else np.asarray(record.tcp_camera, float)


def _fresh_board(camera, detector, intrinsics):
    """One fresh frame's board observation, tolerating the camera's placeholder frames."""
    for _ in range(40):
        frame = camera.snapshot()
        rgb = frame.rgb
        if (rgb is not None and getattr(rgb, 'dtype', None) == np.uint8
                and getattr(rgb, 'ndim', 0) in (2, 3) and frame.age() < .6):
            try:
                return detector.detect(rgb, K=intrinsics)
            except Exception:  # noqa: BLE001 - a bad frame is not fatal
                return None
        time.sleep(.05)
    return None


def _sphere_eyes(cfg, centre, n_up, x_hint, y_hint):
    """Camera positions on spherical caps around the board centre.

    Each distance contributes the straight-down view plus, for every tilt from the board
    normal, ``aim_sphere_azimuths`` evenly spaced azimuths, so the viewing direction varies
    in two angles instead of only following the camera's translation.
    """
    count = max(1, int(getattr(cfg, 'aim_sphere_azimuths', 8)))
    eyes = []
    for distance in [float(value) for value in cfg.aim_sphere_distances]:
        for tilt in [float(value) for value in cfg.aim_sphere_tilts_deg]:
            azimuths = [0.0] if abs(tilt) < 1e-9 else [360.0 * k / count for k in range(count)]
            for azimuth in azimuths:
                t, a = np.radians(tilt), np.radians(azimuth)
                direction = (np.cos(t) * n_up
                             + np.sin(t) * (np.cos(a) * x_hint + np.sin(a) * y_hint))
                eyes.append(centre + distance * direction)
    return eyes


def _pan_to_pixel(rotation, pixel, intrinsics):
    """Rotate a look-at camera so its target projects to ``pixel`` instead of the centre.

    ``rotation`` is the 3x3 camera-to-base rotation whose optical axis points at the
    target; the result keeps the camera position and pans it about its own centre.
    """
    K = np.asarray(intrinsics, float)
    ray = np.array([(pixel[0] - K[0, 2]) / K[0, 0], (pixel[1] - K[1, 2]) / K[1, 1], 1.0])
    ray /= np.linalg.norm(ray)
    axis = np.cross([0.0, 0.0, 1.0], ray)
    sine, cosine = float(np.linalg.norm(axis)), float(ray[2])
    if sine < 1e-9:
        return np.asarray(rotation, float)
    axis /= sine
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    align = np.eye(3) + sine * skew + (1.0 - cosine) * skew @ skew   # camera z -> ray
    return np.asarray(rotation, float) @ align.T


def coverage_aims(cfg, board, intrinsics, size, centre_xy=None, axis=None):
    """Viewpoints and image targets that put the board in the image corners and edges.

    Returns ``(eyes, pixels)``: camera positions at ``aim_distance_m`` from the board centre
    along ``axis`` (the board-centre-to-camera direction of the aimed view; the board normal
    when omitted) plus each coverage tilt from it at ``coverage_azimuths`` azimuths, so the
    stations stay near the aimed arm configuration. For each viewpoint, the
    pixel the board centre should land on (four corners and four edge midpoints,
    ``coverage_image_fraction`` of the way out). Pairs cycle through both lists so
    consecutive stations differ in viewpoint and image position.
    """
    K = np.asarray(intrinsics, float)
    width, height = float(size[0]), float(size[1])
    fraction = float(cfg.coverage_image_fraction)
    half_u = fraction * min(K[0, 2], width - K[0, 2])
    half_v = fraction * min(K[1, 2], height - K[1, 2])
    pixels = [(K[0, 2] + su * half_u, K[1, 2] + sv * half_v)
              for su, sv in ((1, 1), (-1, -1), (1, -1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1))]
    n_up = np.asarray(board[:3, 2], float)
    n_up = (-n_up if n_up[2] < 0 else n_up) / np.linalg.norm(n_up)
    cx, cy = (0.078, 0.117) if centre_xy is None else (float(centre_xy[0]), float(centre_xy[1]))
    centre = (np.asarray(board, float) @ np.array([cx, cy, 0.0, 1.0]))[:3]
    x_hint = np.asarray(board[:3, 0], float) / np.linalg.norm(board[:3, 0])
    y_hint = np.asarray(board[:3, 1], float) / np.linalg.norm(board[:3, 1])
    count = max(1, int(cfg.coverage_azimuths))
    base = n_up if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
    u = x_hint - base * float(x_hint @ base)
    if np.linalg.norm(u) < 1e-6:
        u = y_hint - base * float(y_hint @ base)
    u /= np.linalg.norm(u)
    v = np.cross(base, u)
    directions = [base]
    for tilt in [float(value) for value in cfg.coverage_tilts_deg]:
        for k in range(count):
            t, a = np.radians(tilt), 2.0 * np.pi * k / count
            directions.append(np.cos(t) * base + np.sin(t) * (np.cos(a) * u + np.sin(a) * v))
    distance = float(cfg.aim_distance_m)
    total = len(pixels) * len(directions)
    eyes, targets = [], []
    for index in range(total):
        # Pixels cycle fastest so every block of eight covers all image positions; the
        # viewpoint shifts per block, and every (viewpoint, pixel) pair appears once.
        pixel = pixels[index % len(pixels)]
        direction = directions[(index + index // len(pixels)) % len(directions)]
        eyes.append(centre + distance * direction)
        targets.append(pixel)
    return eyes, targets


def look_at_poses(robot, cfg, board, tcp_to_cam, heights=None, offsets=None, centre_xy=None,
                  eyes=None, pixels=None, intrinsics=None, limit=None, prefix='grid',
                  max_joint_delta_rad=None):
    """Stations that move the camera around the board while still looking at it.

    Rotating joints at random swings the viewing angle and pushes the board to the image
    edge; a zero-distortion model then biases the hand-eye range by about a centimetre.
    Here every station keeps the board centred, so the spread comes from real camera
    translation - exactly what the solve is short of. With ``aim_sphere`` the camera sits
    on spherical caps (distance, tilt, azimuth) instead of a translation grid.

    ``heights``/``offsets`` override the aim-grid defaults; the intrinsics sweep passes
    wider offsets so the board reaches the image corners. ``eyes`` gives camera positions
    directly; with ``pixels`` and ``intrinsics`` each camera is panned so the board centre
    lands on that pixel rather than the image centre. ``limit`` stops after that many
    reachable stations; ``max_joint_delta_rad`` drops solutions that move any joint
    further than that from the current pose.
    """
    n_up = np.asarray(board[:3, 2], float)
    if n_up[2] < 0:
        n_up = -n_up
    n_up /= np.linalg.norm(n_up)
    # The legacy default is the 7x10 / 26 mm sheet; callers pass the real layout.
    cx, cy = (0.078, 0.117) if centre_xy is None else (float(centre_xy[0]), float(centre_xy[1]))
    centre = np.asarray(board, float) @ np.array([cx, cy, 0.0, 1.0])
    centre = centre[:3]
    x_hint = np.asarray(board[:3, 0], float)
    y_hint = np.asarray(board[:3, 1], float)
    joints_now = np.asarray(robot.state().q, float)
    bounds = joint_bounds(robot)
    margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))
    home = np.asarray(getattr(getattr(robot, 'config', None), 'home_joints',
                              [0, 1.1, -1.1, 0, .7, 0]), dtype=float)
    rolls = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)
    # Cycling the camera roll about its optical axis gives the solve rotation about
    # that axis too; a look-at grid otherwise only pans and tilts, and two such runs
    # agreed with each other while both sat about 1 deg off.
    preferred = [float(value) for value in (getattr(cfg, 'aim_grid_rolls_deg', None) or [0.0])]
    stations, seen, seed = [], set(), joints_now
    if eyes is not None:
        eyes = [np.asarray(eye, float) for eye in eyes]
    elif getattr(cfg, 'aim_sphere', False) and heights is None and offsets is None:
        eyes = _sphere_eyes(cfg, centre, n_up, x_hint / np.linalg.norm(x_hint),
                            y_hint / np.linalg.norm(y_hint))
    else:
        eyes = [centre + n_up * float(height) + x_hint * float(dx) + y_hint * float(dy)
                for height in (cfg.aim_grid_heights if heights is None else heights)
                for dx in (cfg.aim_grid_offsets if offsets is None else offsets)
                for dy in (cfg.aim_grid_offsets if offsets is None else offsets)]
    for grid_index, eye in enumerate(eyes):
        if limit is not None and len(stations) >= int(limit):
            break
        start = preferred[grid_index % len(preferred)]
        z_axis = centre - eye
        z_axis /= np.linalg.norm(z_axis)
        x_base = x_hint - z_axis * np.dot(x_hint, z_axis)
        if np.linalg.norm(x_base) < 1e-6:
            continue
        x_base /= np.linalg.norm(x_base)
        y_base = np.cross(z_axis, x_base)
        joints = None
        # The wrist cannot twist arbitrarily: a straight look-at is often
        # unreachable while the same point rolled 30 deg is fine.
        for roll in rolls:
            angle = np.radians(start + roll)
            x_axis = np.cos(angle) * x_base + np.sin(angle) * y_base
            T_cam = np.eye(4)
            T_cam[:3, :3] = np.stack([x_axis, np.cross(z_axis, x_axis), z_axis], axis=1)
            if pixels is not None:
                T_cam[:3, :3] = _pan_to_pixel(T_cam[:3, :3], pixels[grid_index], intrinsics)
            T_cam[:3, 3] = eye
            target = T_cam @ np.linalg.inv(tcp_to_cam)
            for candidate_seed in (seed, joints_now, home):
                candidate = robot.inverse_kinematics(matrix_to_pose(target),
                                                     seed=candidate_seed)
                candidate = (None if candidate is None
                             else np.asarray(candidate, float).ravel())
                if candidate is None or candidate.size != 6:
                    continue
                if bounds is not None and not _within(candidate, bounds, margin):
                    continue
                if (max_joint_delta_rad is not None
                        and np.max(np.abs(candidate - joints_now)) > float(max_joint_delta_rad)):
                    continue
                error = np.linalg.norm(np.asarray(robot.forward_kinematics(candidate),
                                                 float)[:3] - target[:3, 3])
                # Rejects IK that did not converge, not small misses: the Piper's host IK
                # accepts 5 mm, and a station a few mm off still keeps the board centred.
                if error > 0.006:
                    continue
                workspace = getattr(robot, 'workspace', None)
                if workspace is not None:
                    try:
                        workspace.check_position(
                            np.asarray(robot.forward_kinematics(candidate), float))
                    except Exception:
                        continue
                joints = candidate
                break
            if joints is not None:
                break
        if joints is None:
            continue
        key = tuple(np.round(np.degrees(joints), 1))
        if key in seen:
            continue
        seen.add(key)
        seed = joints
        station = dict(id=f'{prefix}_{len(stations) + 1:03d}', q_rad=joints.tolist(),
                       eye_m=eye.tolist())
        if pixels is not None:
            station.update(coverage=True, target_px=[float(v) for v in pixels[grid_index]])
        stations.append(station)
    # Nearest-neighbour order keeps the moves short.
    ordered, previous = [], joints_now
    while stations:
        index = min(range(len(stations)),
                    key=lambda i: float(np.max(np.abs(np.asarray(stations[i]['q_rad']) - previous))))
        ordered.append(stations.pop(index))
        previous = np.asarray(ordered[-1]['q_rad'], float)
    return ordered


def aim_at_board(robot, camera, detector, cfg, hint=None):
    """Visual-servo the camera onto the board centre, inside the calibration process.

    A sweep that starts from whatever pose the arm happened to be in keeps the board near
    the image edge; with a zero-distortion model those peripheral corners bias the hand-
    eye range by about a centimetre. Aiming and sweeping must share one process, because
    closing the SDK drops the arm and loses the pose.

    Returns True when the board ended up centred, False when it could not be aimed.
    """
    if hint is None:
        return False
    tcp_to_cam = np.asarray(hint, dtype=float)
    intrinsics = np.asarray(camera.intrinsics, dtype=float)
    bounds = joint_bounds(robot)
    margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))

    def look():
        return _fresh_board(camera, detector, intrinsics)

    for _ in range(max(1, int(cfg.aim_iterations))):
        board = look()
        if board is None or board.T_cam_board is None:
            return False
        centre = np.asarray(board.image_points, dtype=float).mean(axis=0)
        depth = float(np.asarray(board.T_cam_board)[2, 3])
        step = np.array([(centre[0] - intrinsics[0, 2]) * depth / intrinsics[0, 0],
                         (centre[1] - intrinsics[1, 2]) * depth / intrinsics[1, 1],
                         depth - float(cfg.aim_distance_m)])
        if float(np.linalg.norm(step)) < 0.008:
            return True
        tcp = pose_to_matrix(np.asarray(robot.state().tcp, dtype=float))
        rotation = (tcp @ tcp_to_cam)[:3, :3]
        joints = None
        # Dead centre above the board needs j4 at 90 deg, which is past the Piper X
        # limit: offsetting the camera a few centimetres keeps the wrist legal while the
        # board still lands near the optical axis.
        for shift in (0.0, 0.05, -0.05, 0.08, -0.08, 0.11, -0.11):
            target = tcp.copy()
            target[:3, 3] = (tcp[:3, 3] + rotation @ step
                             + rotation[:, 0] * float(shift))
            candidate = robot.inverse_kinematics(
                matrix_to_pose(target), seed=np.asarray(robot.state().q, dtype=float))
            candidate = (None if candidate is None
                         else np.asarray(candidate, dtype=float).ravel())
            if candidate is None or candidate.size != 6:
                continue
            if bounds is not None and not _within(candidate, bounds, margin):
                continue
            joints = candidate
            break
        if joints is None:
            print('对准：没有既居中又不超关节限位的位姿，跳过对准', flush=True)
            return False
        for _ in range(60):
            current = np.asarray(robot.state().q, dtype=float)
            error = joints - current
            biggest = float(np.max(np.abs(error)))
            if biggest < 0.005:
                break
            chunk = joints if biggest <= 0.1 else current + error * (0.1 / biggest)
            if bounds is not None and not _within(chunk, bounds, margin):
                raise CalibrationError('aim chunk would exceed a joint limit')
            robot.move_j(chunk.tolist(), speed=float(cfg.speed_scale), wait=True,
                         use_native=cfg.use_native)
        time.sleep(.3)
    return True


def wait_settled(robot, cfg, minimum_s=None):
    """Block until the joints stop moving, not for a fixed time.

    ``move_j`` returns when the commanded chunk is dispatched, so the servo is still
    closing the last millimetres when a fixed sleep expires; capturing then smears the
    corners by 0.1-0.9 px and biases the solve. Returns True when the arm was quiet for
    three consecutive samples.
    """
    time.sleep(max(0.0, float(cfg.settle_s if minimum_s is None else minimum_s)))
    tolerance = float(getattr(cfg, 'settle_tol_rad', 2e-4))
    deadline = time.monotonic() + float(getattr(cfg, 'settle_timeout_s', 4.0))
    previous, stable = None, 0
    while time.monotonic() < deadline:
        state = robot.state()
        joints = None if state.q is None else np.asarray(state.q, dtype=float)
        if joints is not None and previous is not None:
            moved = float(np.max(np.abs(joints - previous)))
            stable = stable + 1 if moved <= tolerance else 0
            if stable >= 3:
                return True
        previous = joints
        time.sleep(.02)
    return False


def _holds_object(cfg) -> bool:
    """Whether a held object's height is screened (radius bound or explicit points)."""
    return cfg.held_object_radius_m > 0 or bool(getattr(cfg, 'held_object_points_tool_m', None))


def _held_object_clear(robot, cfg, reference_tcp, joints) -> bool:
    """Whether a held object stays above its reference height on the way to ``joints``.

    Checks the joint-linear path from the current joints, through the same-side approach
    pose when ``approach_rad`` is set, to ``joints``; the allowed drop is
    ``held_object_drop_m``.
    """
    target = np.asarray(joints, float)
    legs = [target]
    approach = float(getattr(cfg, 'approach_rad', 0.0) or 0.0)
    if approach > 0:
        legs.insert(0, target - approach)
    start = np.asarray(robot.state().q, float)
    for end in legs:
        slack = held_object_slack(robot.forward_kinematics, reference_tcp, start, end,
                                  cfg.held_object_radius_m,
                                  points_tool=cfg.held_object_points_tool_m or None)
        if slack < -cfg.held_object_drop_m - 1e-4:
            return False
        start = end
    return True


def _approach(robot, joints, cfg, native):
    """Stop at ``joints - approach_rad`` first, so backlash settles on one side.

    Without it each joint reaches a station from whichever side the previous one
    was, and gear play leaves the link on that side; the camera then sees a pose
    the encoder does not report. Joints already near their lower limit approach
    from as far below as the limit allows.
    """
    approach = float(getattr(cfg, 'approach_rad', 0.0) or 0.0)
    if approach <= 0:
        return True
    pre = np.asarray(joints, float) - approach
    bounds = joint_bounds(robot)
    if bounds is not None:
        margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))
        pre = np.maximum(pre, np.minimum(bounds[0] + margin, np.asarray(joints, float)))
    return _move_to(robot, pre, cfg, native)


def _move_to(robot, joints, cfg, native):
    """Drive to one station in bounded chunks, with a timeout scaled to the distance.

    Grid stations can be a radian apart; a single ``move_j`` then runs past its default
    timeout and reports *move did not settle* although the arm is still on its way.
    """
    target = np.asarray(joints, float)
    speed = max(0.02, float(cfg.speed_scale))
    for _ in range(60):
        current = np.asarray(robot.state().q, float)
        error = target - current
        biggest = float(np.max(np.abs(error)))
        chunk = target if biggest <= 0.6 else current + error * (0.6 / biggest)
        span = float(np.max(np.abs(chunk - current)))
        if not robot.move_j(chunk.tolist(), speed=speed, wait=True, use_native=native,
                            timeout=max(6.0, span / speed * 3.0)):
            return False
        if float(np.max(np.abs(target - np.asarray(robot.state().q, float)))) <= 0.02:
            return True
    return False


def _wait_board(camera, detector, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = camera.snapshot()
        if frame.rgb is not None and frame.age() < .5 and detector.detect(frame.rgb) is not None:
            return True
        time.sleep(.05)
    return False


def _legacy_capture(session, cfg):
    """Single-frame capture used when the quality protocol is off."""
    frame = session.camera.snapshot()
    if frame.rgb is None:
        return None
    try:
        if getattr(session, 'tag_cluster', False):
            return {} if session.capture(image=frame.rgb) is not None else None
        if cfg.kind == 'intrinsics':
            observation = session.detector.detect(frame.rgb)
            if observation is None:
                return None
            session.views.append(observation.view)
            session.images.append(frame.rgb)
            return {}
        return None if session.capture(image=frame.rgb) is None else {}
    except Exception as exc:
        print(f'单帧采集失败：{type(exc).__name__}: {exc}', flush=True)
        return None


class DragSource:
    """Stations taken where the operator holds a hand-dragged arm still.

    ``next()`` blocks, sampling the joints, until they have stayed within
    ``drag_still_tol_rad`` for ``drag_still_s`` at a pose that differs from every accepted
    one by at least ``drag_min_change_rad`` in some joint; it returns ``None`` after
    ``drag_timeout_s``. ``accept(q)`` records a captured pose so it is not taken twice.
    """

    def __init__(self, robot, cfg, clock=time.monotonic, sleep=time.sleep):
        self.robot, self.cfg, self.clock, self.sleep = robot, cfg, clock, sleep
        self.accepted = []
        self.index = 0
        self.deadline = clock() + float(cfg.drag_timeout_s)
        self.hinted = 0.0

    def novel(self, q):
        return all(float(np.max(np.abs(q - seen))) >= float(self.cfg.drag_min_change_rad)
                   for seen in self.accepted)

    def next(self):
        window = []
        while self.clock() < self.deadline:
            now = self.clock()
            q = np.asarray(self.robot.state().q, float)
            window.append((now, q))
            window = [(t, v) for t, v in window if now - t <= float(self.cfg.drag_still_s)]
            span = now - window[0][0]
            joints = np.array([v for _, v in window])
            # The window can only span still_s minus one sample interval.
            still = (span >= float(self.cfg.drag_still_s) * 0.75
                     and float(np.max(np.ptp(joints, axis=0))) <= float(self.cfg.drag_still_tol_rad))
            if still and self.novel(q):
                self.index += 1
                return dict(id=f'drag_{self.index:03d}', q_rad=joints.mean(axis=0).tolist(), drag=True)
            if still and now - self.hinted > 5.0:
                print('  已采过这个姿态，请拖到新的位置', flush=True)
                self.hinted = now
            self.sleep(0.05)
        return None

    def accept(self, q):
        self.accepted.append(np.asarray(q, float))

    def summary(self):
        return dict(attempts=self.index, accepted=len(self.accepted),
                    still_s=float(self.cfg.drag_still_s),
                    still_tol_rad=float(self.cfg.drag_still_tol_rad),
                    min_change_rad=float(self.cfg.drag_min_change_rad))


def _station_source(run):
    """Fixed stations first, then the adaptive walker; one station at a time."""
    if run.get('drag') is not None:
        return run['drag'].next
    stations, cursor = list(run['stations']), 0
    walker = run.get('walker')

    def take():
        nonlocal cursor
        if cursor < len(stations):
            cursor += 1
            return stations[cursor - 1]
        return None if walker is None else walker.next()
    return take


def run_stations(robot, camera, session, cfg, run, need):
    """Execute stations; returns (views, failure). Robot must already be connected.

    A sweep hands out stations until ``need`` useful views exist or its attempt budget
    runs out; only a capture that keeps the board in view re-anchors the walk.
    """
    views, failure = [], None
    walker = run.get('walker')
    drag = run.get('drag')
    take = _station_source(run)
    dragging = False
    try:
        if not camera.opened:
            camera.open()
        if (cfg.require_initial_board or run['abort_on_miss']) and not _wait_board(
                camera, session.detector):
            raise CalibrationError('calibration target not visible before motion; nothing was moved')
        target_name = '末端标签' if getattr(session, 'tag_cluster', False) else '标定板'
        print(f'预检通过：当前位姿已检测到{target_name}。', flush=True)
        if not robot.prepare_motion():
            raise CalibrationError('controller did not become ready for motion')
        if drag is not None:
            if cfg.clamp_force_n > 0:
                raise CalibrationError('drag capture releases the gripper; clamp_force_n must be 0')
            getattr(robot, 'inner', robot).freedrive(True)
            dragging = True
            print('拖动模式：手动拖到一个新姿态后停住约 1 秒，程序自动采集；'
                  'Ctrl-C 提前结束并用已采到的视角求解', flush=True)
        clamp_width = None
        if cfg.clamp_force_n > 0:
            robot.move_gripper(0.0, force=float(cfg.clamp_force_n))
            time.sleep(1.0)
            clamp_width = float(robot.gripper_width)
            print(f'夹爪夹紧：{cfg.clamp_force_n:g} N，开度 {clamp_width * 1000:.1f} mm', flush=True)
            if clamp_width < 0.002:
                raise CalibrationError('gripper closed fully; nothing is held')
        # Held-object screening assumes the host's joint-linear interpolation.
        native = False if _holds_object(cfg) else cfg.use_native
        held_reference = None
        if _holds_object(cfg):
            held_reference = (robot.forward_kinematics(cfg.held_object_reference_q)
                              if cfg.held_object_reference_q else robot.state().tcp)
        if run['start_q'] is not None and not robot.move_j(
                run['start_q'], speed=.1, wait=True, use_native=native):
            raise CalibrationError('anchor move did not settle')
        index = 0
        while len(views) < need:
            station = take()
            if station is None:
                if walker is not None:
                    print(f'扫描尝试用完（{walker.index}/{walker.budget}），'
                          f'已有 {len(views)}/{need} 组有效视角；'
                          f'其中 {walker.outside_envelope} 次超出安全包络被跳过', flush=True)
                break
            index += 1
            tag = f'[{len(views) + 1}/{need}] {station["id"]}'
            if getattr(robot, 'protective_stop', lambda: False)():
                raise CalibrationError('protective stop active')
            if station.get('drag'):
                pass
            elif held_reference is not None and not _held_object_clear(
                    robot, cfg, held_reference, station['q_rad']):
                # A held board may not swing below its starting height on the way there.
                if run['abort_on_miss']:
                    raise CalibrationError(f'{station["id"]}: held object would drop below '
                                           'its starting height')
                print(f'{tag} 夹持物会低于起始高度，跳过', flush=True)
                continue
            try:
                if station.get('drag'):
                    pass
                elif not _approach(robot, station['q_rad'], cfg, native):
                    raise CalibrationError(f'{station["id"]}: approach move did not settle')
                elif not _move_to(robot, station['q_rad'], cfg, native):
                    raise CalibrationError(f'{station["id"]}: move did not settle')
            except SafetyViolation as exc:
                # The guard refuses a move before sending it; a sweep or look-at plan can drop
                # that station, a fixed plan cannot.
                if run['abort_on_miss']:
                    raise
                print(f'{tag} 安全检查拒绝（{exc}），跳过', flush=True)
                continue
            if not station.get('drag') and not wait_settled(robot, cfg):
                print(f'{tag} 关节未在 {cfg.settle_timeout_s:g}s 内完全静止，仍继续采集', flush=True)
            if clamp_width is not None:
                slip = abs(float(robot.gripper_width) - clamp_width)
                if slip > cfg.clamp_slip_m:
                    raise CalibrationError(f'gripper width changed {slip * 1000:.1f} mm; '
                                           'held object may be slipping')
            if cfg.quality_protocol:
                try:
                    view = capture_station(session, frames=cfg.frames_per_pose,
                                           timeout=cfg.capture_timeout_s,
                                           max_jitter_px=cfg.board_jitter_px or None)
                except CalibrationError as exc:
                    if not station.get('drag'):
                        raise
                    print(f'{tag} 采集时手臂在动（{exc}），请停稳', flush=True)
                    continue
            else:
                view = _legacy_capture(session, cfg)
            if view is None:
                if run['abort_on_miss']:
                    raise CalibrationError(f'{station["id"]}: board not captured; '
                                           'fixed sequence aborted')
                print(f'{tag} 未采到（角点不足或板子不在视野）' +
                      ('，换个姿态' if station.get('drag') else '，退回上一个好位姿重试'), flush=True)
                continue
            if station.get('drag') and view.get('actual_q_rad') is not None:
                # A capture waits for the board to settle; meanwhile the operator may have
                # dragged on and stopped elsewhere. What counts is where it was captured.
                captured = np.asarray(view['actual_q_rad'], float)
                if not drag.novel(captured):
                    print(f'{tag} 采到的是已采过的姿态，丢弃，请拖到新的位置', flush=True)
                    continue
                station = dict(station, q_rad=captured.tolist())
            if cfg.board_center_tol_px > 0 and not station.get('coverage'):
                uv = np.asarray(view['image_points'], float).mean(axis=0)
                k = np.asarray(session.camera.intrinsics, float)
                offset = float(np.hypot(uv[0] - k[0, 2], uv[1] - k[1, 2]))
                if offset > cfg.board_center_tol_px:
                    print(f'{tag} 板心偏离画面中心 {offset:.0f} px（上限 '
                          f'{cfg.board_center_tol_px:.0f}），跳过', flush=True)
                    continue
            if cfg.quality_protocol:
                actual = view.get('actual_q_rad')
                error = (None if actual is None else
                         float(np.max(np.abs(np.asarray(actual) - station['q_rad']))))
                limit = run['max_joint_error_rad']
                if limit is not None and (error is None or error > limit):
                    raise CalibrationError(f'{station["id"]}: joint repeat error {error}')
                view.update({k: v for k, v in station.items() if k not in ('id', 'q_rad')},
                            view_id=station['id'], target_q_rad=station['q_rad'],
                            max_joint_error_rad=error)
                if 'role' not in station:
                    held = verify_indices(need, need - cfg.min_samples) if cfg.verify_after else set()
                    view['role'] = 'verify' if len(views) in held else 'train'
                print(f'{tag} 有效 {len(views) + 1}/{need}，'
                      f'板抖动 {view["board_jitter_px"]:.2f} px', flush=True)
            else:
                print(f'{tag} 有效 {len(views) + 1}/{need}', flush=True)
            views.append(view)
            if drag is not None:
                drag.accept(station['q_rad'])
            if walker is not None and cfg.sweep_reanchor:
                walker.accept(station['q_rad'])
            if len(views) >= need:
                break
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}' if str(exc) else type(exc).__name__
        if not dragging:
            try:
                robot.stop_motion()
            except Exception:
                pass
        print(f'自动标定停止：{failure}', flush=True)
    finally:
        if dragging:
            # Leave freedrive and hold the pose; a disabled Piper would let its wrist drop.
            try:
                getattr(robot, 'inner', robot).freedrive(False)
                robot.prepare_motion()
                print('已退出拖动模式，手臂保持当前姿态', flush=True)
            except Exception as exc:  # noqa: BLE001 - report, do not mask the run's outcome
                print(f'退出拖动模式失败：{type(exc).__name__}: {exc}', flush=True)
        try:
            camera.close()
        except Exception:
            pass
    return views, failure


def run_auto(robot, camera, session, cfg, path, need, envelope=None):
    """Plan or sweep, execute, then persist and solve. Returns a process exit code."""
    try:
        robot.connect()
        state = wait_for_feedback(robot)
        workspace = getattr(robot, 'workspace', None)
        if workspace is not None:
            workspace.check_feedback(state)
        drag_mode = bool(getattr(cfg, 'drag', False))
        tag_cluster = bool(getattr(session, 'tag_cluster', False))
        if drag_mode and cfg.pose_plan_path:
            raise CalibrationError('drag capture and a fixed pose plan are exclusive')
        if cfg.aim_at_board and not cfg.pose_plan_path and not drag_mode and not tag_cluster:
            try:
                if not camera.opened:
                    camera.open()
                hint = _extrinsic_hint(cfg, camera)
                if hint is not None and robot.prepare_motion():
                    aimed = aim_at_board(robot, camera, session.detector, cfg, hint)
                    print(f'对准标定板：{"完成" if aimed else "跳过（无外参提示或检不到板）"}',
                          flush=True)
                    state = wait_for_feedback(robot)
            except Exception as exc:  # noqa: BLE001 - aiming is best effort
                print(f'对准失败，继续扫描：{type(exc).__name__}: {exc}', flush=True)
        board = None
        coverage = None
        wants_coverage = int(getattr(cfg, 'coverage_count', 0) or 0) > 0
        if ((cfg.aim_grid or wants_coverage) and not cfg.pose_plan_path
                and not drag_mode and not tag_cluster):
            try:
                hint = _extrinsic_hint(cfg, camera)
                board = board_in_base(robot, camera, session.detector, hint)
                if board is not None:
                    print('板位姿（基座系）mm: '
                          f'{np.round(np.asarray(board)[:3, 3] * 1000, 1).tolist()}', flush=True)
                if board is not None and wants_coverage:
                    size = (int(getattr(camera, 'width', 0) or 2 * camera.intrinsics[0, 2]),
                            int(getattr(camera, 'height', 0) or 2 * camera.intrinsics[1, 2]))
                    centre_xy = board_centre_xy(session.detector)
                    centre = (np.asarray(board, float) @ np.array([*centre_xy, 0.0, 1.0]))[:3]
                    eye_now = (pose_to_matrix(np.asarray(robot.state().tcp, float))
                               @ np.asarray(hint, float))[:3, 3]
                    eyes, pixels = coverage_aims(cfg, board, camera.intrinsics, size,
                                                 centre_xy=centre_xy, axis=eye_now - centre)
                    coverage = look_at_poses(robot, cfg, board, hint, centre_xy=centre_xy,
                                             eyes=eyes, pixels=pixels,
                                             intrinsics=camera.intrinsics,
                                             limit=int(cfg.coverage_count), prefix='cover',
                                             max_joint_delta_rad=(
                                                 float(cfg.coverage_max_joint_delta_rad) or None))
                if not cfg.aim_grid:
                    board = None
            except Exception as exc:  # noqa: BLE001 - gridding is best effort
                print(f'板位姿获取失败，改用游走：{type(exc).__name__}: {exc}', flush=True)
        run = (dict(source='drag', stations=[], walker=None, drag=DragSource(robot, cfg),
                    start_q=None, abort_on_miss=False, max_joint_error_rad=None, rejected={},
                    need=need) if drag_mode
               else plan_stations(robot, camera, cfg, state) if cfg.pose_plan_path
               else sweep_stations(robot, cfg, state, need, envelope,
                                   board=board, hint=_extrinsic_hint(cfg, camera),
                                   centre_xy=board_centre_xy(session.detector),
                                   coverage=coverage))
    except Exception as exc:
        print(f'自动标定预检失败，未运动：{exc}')
        try:
            robot.disconnect()
        except Exception:
            pass
        return 2
    if run.get('drag') is not None:
        print(f'拖动标定：目标 ≥{need} 组，最长 {cfg.drag_timeout_s:g}s', flush=True)
    elif run.get('walker') is not None:
        print(f'自动标定（自适应扫描）：速度 {cfg.speed_scale:g}，步长 '
              f'{run["walker"].step:.2f} rad，最多 {run["walker"].budget} 次尝试，'
              f'每处停 {cfg.settle_s:g}s；目标 ≥{need} 组', flush=True)
    else:
        print(f'自动标定（{run["source"]}）：{len(run["stations"])} 个位姿，速度 '
              f'{cfg.speed_scale:g}，每处停 {cfg.settle_s:g}s；目标 ≥{need} 组', flush=True)
    try:
        views, failure = run_stations(robot, camera, session, cfg, run, need)
    finally:
        try:
            robot.disconnect()
        except Exception:
            pass
    if not cfg.quality_protocol:
        count = len(session.views) if cfg.kind == 'intrinsics' else len(session.base_tcp)
        if count < need:
            print(f'样本不足（{count}），没有保存')
            return 1
        summary = session.save(path, camera_name=camera.name, apply=bool(cfg.apply), cfg=cfg)
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return 0
    directory = Path(path).parent
    write_json(directory / 'execution.json', dict(
        source=run['source'], stations=len(run['stations']), captured=len(views),
        failure=failure, rejected=run.get('rejected'), frames_per_pose=cfg.frames_per_pose,
        settle_s=cfg.settle_s, board_jitter_px=cfg.board_jitter_px,
        sweep=run['walker'].summary() if run.get('walker') is not None else None,
        drag=run['drag'].summary() if run.get('drag') is not None else None,
        held_object_radius_m=cfg.held_object_radius_m,
        held_object_points_tool_m=cfg.held_object_points_tool_m,
        held_object_drop_m=cfg.held_object_drop_m, clamp_force_n=cfg.clamp_force_n,
        plan_id=run['plan']['plan_id'] if 'plan' in run else None,
        plan_path=str(Path(cfg.pose_plan_path).resolve()) if 'plan' in run else None))
    if 'plan' in run:
        write_json(directory / 'plan.json', run['plan'])
    if getattr(camera, 'intrinsics', None) is None and not (
            tag_cluster and getattr(cfg, 'intrinsics_path', '')):
        print('相机没有内参；请先标定内参或配置 calibrate.intrinsics_path', flush=True)
        return 1
    return finish(session, cfg, path, views)
