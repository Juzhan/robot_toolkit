"""Unattended intrinsics sweep: walk the board across the frame, then fit K.

Hand-eye capture deliberately keeps the board near the image centre, because a
board at the border biases a zero-distortion model. Intrinsics need the opposite:
distortion is only observable where corners reach the image edges. Offsetting the
camera inside the board plane while still looking at the board centre does both -
the sheet slides towards each corner and the view becomes oblique, about 20 deg
at the largest offset.

The walk reuses ``look_at_poses`` (IK with a roll search, joint bounds, nearest
neighbour ordering) and ``screen``, so it inherits the hand-eye sweep's safety
behaviour. Only the fit differs: Zhang, plus a cross-validated choice between the
five-parameter and the k1/k2 distortion model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.mathutils import invert_transform, matrix_to_pose, pose_to_matrix, rotvec_to_matrix
from ..errors import CalibrationError
from .auto import (_extrinsic_hint, _fresh_board, _move_to, _wait_board, board_centre_xy,
                   joint_bounds, screen, wait_for_feedback, wait_settled)
from .protocol import capture_station
from .quality import write_json


def _board_in_base(robot, camera, detector, tcp_cam):
    observation = _fresh_board(camera, detector, getattr(camera, 'intrinsics', None))
    if observation is None or observation.T_cam_board is None:
        return None
    return (pose_to_matrix(np.asarray(robot.state().tcp, float))
            @ np.asarray(tcp_cam, float) @ np.asarray(observation.T_cam_board, float))


def camera_side(board, point):
    """+1 when ``point`` lies on the board's +z side, else -1.

    OpenCV board frames put z = x cross y into the board, away from a viewer, so
    a camera looking at the sheet is normally on the -z side. Only the side is
    needed; rotating the frame instead would mirror y and move the aim point.
    """
    return 1.0 if float(np.dot(board[:3, 2], np.asarray(point, float) - board[:3, 3])) > 0 else -1.0


def sweep_poses(board, centre, offsets, distances, tilt=0.0, side=-1.0):
    """Camera poses (board frame) that swing the sheet across the frame.

    The camera stays above ``centre`` at each distance and aims beside it, so the
    wrist turns while the shoulder stays put and the sheet reaches the image
    borders. Aiming at the centre from translated positions (the hand-eye grid)
    would keep the sheet pinned to the same pixels instead.

    ``offsets`` is a list of scalars expanded into a square grid, or explicit
    ``[dx, dy]`` pairs; the frame is 4:3, so y usually needs less than x.
    ``side`` is the board side the camera is on, see :func:`camera_side`.
    """
    values = list(offsets)
    if all(np.isscalar(value) for value in values):
        pairs = [(float(dx), float(dy)) for dx in values for dy in values]
    else:
        pairs = [tuple(float(value) for value in pair) for pair in values]
    tilt_rotation = rotvec_to_matrix(np.array([tilt, tilt * 0.5, 0.0]))
    poses = []
    for distance in distances:
        for dx, dy in pairs:
            eye = np.array([centre[0], centre[1], side * float(distance)])
            aim = np.array([centre[0] + dx, centre[1] + dy, 0.0])
            z_axis = aim - eye
            z_axis /= np.linalg.norm(z_axis)
            x_axis = np.array([1.0, 0.0, 0.0]) - z_axis * z_axis[0]
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack([x_axis, y_axis, z_axis]) @ tilt_rotation
            pose[:3, 3] = eye
            poses.append((distance, pose))
    return poses


def _stations(robot, cfg, board, centre, tcp_cam, offsets, distances):
    """Reachable joint targets, ordered so distances alternate as the sweep runs."""
    bounds = joint_bounds(robot)
    margin = max(0.0, float(getattr(cfg, 'sweep_joint_margin_rad', 0.05)))
    home = np.asarray(getattr(getattr(robot, 'config', None), 'home_joints',
                              [0, 1.1, -1.1, 0, .7, 0]), dtype=float)
    state = robot.state()
    joints_now = np.asarray(state.q, float)
    camera_now = (pose_to_matrix(np.asarray(state.tcp, float))
                  @ np.asarray(tcp_cam, float))[:3, 3]
    side = camera_side(board, camera_now)
    groups = {}
    for distance, pose in sweep_poses(board, centre, offsets, distances,
                                      float(getattr(cfg, 'intrinsics_tilt_rad', 0.0)), side):
        target = (board @ pose) @ invert_transform(np.asarray(tcp_cam, float))
        options = []
        for roll in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0):
            candidate_target = target.copy()
            if roll:
                local = rotvec_to_matrix(np.array([0.0, 0.0, np.radians(roll)]))
                candidate_target[:3, :3] = target[:3, :3] @ local
            for seed in (joints_now, home):
                candidate = robot.inverse_kinematics(matrix_to_pose(candidate_target), seed=seed)
                if candidate is None:
                    continue
                candidate = np.asarray(candidate, float).ravel()
                if candidate.size != 6:
                    continue
                if bounds is not None:
                    lower, upper = bounds
                    if np.any(candidate < lower + margin) or np.any(candidate > upper - margin):
                        continue
                achieved = pose_to_matrix(np.asarray(robot.forward_kinematics(candidate), float))
                if np.linalg.norm(achieved[:3, 3] - candidate_target[:3, 3]) > 0.003:
                    continue
                # Position alone is not enough: the controller also returns the
                # mirrored branch, which reaches the same point from under the table.
                cos_angle = (np.trace(achieved[:3, :3].T @ candidate_target[:3, :3]) - 1.0) * 0.5
                if np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))) > 2.0:
                    continue
                options.append(candidate)
        joints = (None if not options else
                  min(options, key=lambda q: float(np.max(np.abs(q - joints_now)))))
        if joints is None:
            continue
        groups.setdefault(distance, []).append(dict(
            id=f'd{distance:.2f}_{len(groups.get(distance, [])) + 1:02d}',
            q_rad=joints.tolist(), eye_m=(board @ pose)[:3, 3].tolist()))
    ordered, seen = [], set()
    for group in groups.values():
        remaining, previous = list(group), joints_now
        while remaining:
            index = min(range(len(remaining)),
                        key=lambda i: float(np.max(np.abs(
                            np.asarray(remaining[i]['q_rad']) - previous))))
            station = remaining.pop(index)
            key = tuple(np.round(np.degrees(station['q_rad']), 1))
            if key not in seen:
                seen.add(key)
                ordered.append(station)
            previous = np.asarray(station['q_rad'], float)
    # Interleave the distance groups so a short sweep still samples both.
    buckets = {}
    for station in ordered:
        buckets.setdefault(station['id'][:5], []).append(station)
    interleaved, depth = [], 0
    while any(len(bucket) > depth for bucket in buckets.values()):
        for bucket in buckets.values():
            if len(bucket) > depth:
                interleaved.append(bucket[depth])
        depth += 1
    return interleaved


def _fit_intrinsics(views, image_size):
    """Fit K on every view, but let cross-validation pick the distortion model."""
    import cv2
    from .intrinsics import estimate_intrinsics

    obj = [np.asarray(v['object_points'], np.float32) for v in views]
    img = [np.asarray(v['image_points'], np.float32) for v in views]
    guess = np.asarray(estimate_intrinsics(views, image_size=image_size, refinement=0).K,
                       np.float64)
    guess[0, 1] = 0.0   # cv2 rejects a non-zero skew in an intrinsic guess
    models = {}
    for name, flags in (('full', 0), ('k2', cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)):
        scores = []
        for parity in (0, 1):
            train = [i for i in range(len(views)) if i % 2 == parity]
            test = [i for i in range(len(views)) if i % 2 != parity]
            if len(train) < 6 or not test:
                continue
            try:
                _, k, d, _, _ = cv2.calibrateCamera(
                    [obj[i] for i in train], [img[i] for i in train], image_size, guess.copy(),
                    np.zeros(5), flags=cv2.CALIB_USE_INTRINSIC_GUESS | flags)
            except cv2.error:
                scores = []
                break
            d = np.pad(np.asarray(d, float).reshape(-1), (0, 3))[:5]
            for i in test:
                ok, rv, tv = cv2.solvePnP(obj[i], img[i], k, d, flags=cv2.SOLVEPNP_ITERATIVE)
                if not ok:
                    continue
                uv, _ = cv2.projectPoints(obj[i], rv, tv, k, d)
                scores.extend(np.sum((uv.reshape(-1, 2) - img[i]) ** 2, axis=1).tolist())
        if scores:
            models[name] = float(np.sqrt(np.mean(scores)))
    if not models:
        raise CalibrationError('no intrinsics model converged')
    chosen = min(models, key=models.get)
    flags = 0 if chosen == 'full' else cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    rms, k, d, _, _ = cv2.calibrateCamera(obj, img, image_size, guess.copy(), np.zeros(5),
                                          flags=cv2.CALIB_USE_INTRINSIC_GUESS | flags)
    d = np.pad(np.asarray(d, float).reshape(-1), (0, 3))[:5]
    result = dict(model=chosen,
                  cv_rms_px={name: round(value, 4) for name, value in models.items()},
                  K=np.asarray(k, float).tolist(), dist=d.tolist(), rms_px=float(rms))
    halves = []
    for parity in (0, 1):
        train = [i for i in range(len(views)) if i % 2 == parity]
        try:
            _, kh, _, _, _ = cv2.calibrateCamera(
                [obj[i] for i in train], [img[i] for i in train], image_size, guess.copy(),
                np.zeros(5), flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3
                | cv2.CALIB_ZERO_TANGENT_DIST)
            halves.append(float(kh[0, 0]))
        except cv2.error:
            pass
    if len(halves) == 2:
        # Spread of the focal length between halves says how well the coverage
        # pins the model down, independently of the residual.
        result['fx_half_spread_pct'] = round(
            abs(halves[0] - halves[1]) / max(1e-9, np.mean(halves)) * 100, 2)
    return result


def run_intrinsics_auto(robot, camera, session, cfg, path, need):
    """Sweep, capture and fit; returns a process exit code.

    Every run writes into its own timestamped directory next to ``path``, so a
    failed retry never overwrites or sits beside the observations of a good run.
    """
    from datetime import datetime

    path = Path(path)
    directory = path.parent / datetime.now().strftime('%Y%m%d_%H%M%S')
    directory.mkdir(parents=True, exist_ok=True)
    tcp_cam = _extrinsic_hint(cfg, camera)
    if tcp_cam is None:
        raise CalibrationError('intrinsics sweep needs a hand-eye transform to plan motion; '
                               'set calibrate.aim_hint_path to an existing calibration file')
    session.robot = robot
    views, failure = [], None
    try:
        robot.connect()
        wait_for_feedback(robot)
        if not camera.opened:
            camera.open()
        if not _wait_board(camera, session.detector):
            raise CalibrationError('board not visible before motion; nothing was moved')
        if not robot.prepare_motion():
            raise CalibrationError('controller did not become ready for motion')
        board = _board_in_base(robot, camera, session.detector, tcp_cam)
        if board is None:
            raise CalibrationError('could not localise the board in the base frame')
        centre = board_centre_xy(session.detector)
        print('板位姿（基座系）mm: '
              f'{np.round(board[:3, 3] * 1000, 1).tolist()}，'
              f'板心 {np.round(np.asarray(centre) * 1000, 1).tolist()} mm', flush=True)
        stations = _stations(robot, cfg, board, np.asarray(centre, float), tcp_cam,
                             cfg.intrinsics_offsets, cfg.intrinsics_distances)
        print(f'内参扫描：{len(stations)} 个可达位姿（横向偏心 {cfg.intrinsics_offsets}，'
              f'高度 {cfg.intrinsics_distances}），目标 ≥{need} 组', flush=True)
        native = bool(cfg.use_native)
        for index, station in enumerate(stations, start=1):
            if len(views) >= need:
                break
            if getattr(robot, 'protective_stop', lambda: False)():
                raise CalibrationError('protective stop active')
            state = wait_for_feedback(robot)
            try:
                accepted, reasons = screen(robot, state, [np.asarray(station['q_rad'], float)], cfg)
            except Exception as exc:                                  # noqa: BLE001
                # One unreachable station must not end the sweep: the guard
                # rejects poses near the table, and the grid is saturated anyway.
                print(f'[{index}] {station["id"]} 安全检查异常：{exc}，跳过', flush=True)
                continue
            if not accepted:
                print(f'[{index}] {station["id"]} 安全检查未通过：{reasons[0]}，跳过', flush=True)
                continue
            tag = f'[{len(views) + 1}/{need}] {station["id"]}'
            try:
                moved = _move_to(robot, accepted[0], cfg, native)
            except Exception as exc:                                  # noqa: BLE001
                # The guard re-checks the segment with its own obstacle margin,
                # which is tighter than the planning clearance; skip, not abort.
                print(f'{tag} 运动被安全层拒绝：{exc}，跳过', flush=True)
                continue
            if not moved:
                raise CalibrationError(f'{station["id"]}: move did not settle')
            if not wait_settled(robot, cfg):
                print(f'{tag} 关节未在 {cfg.settle_timeout_s:g}s 内完全静止，仍继续采集', flush=True)
            view = capture_station(session, frames=cfg.frames_per_pose,
                                   timeout=cfg.capture_timeout_s,
                                   max_jitter_px=cfg.board_jitter_px or None)
            if view is None:
                print(f'{tag} 未采到，跳过', flush=True)
                continue
            points = np.asarray(view['image_points'], float)
            view['frame_spread_px'] = round(float(np.hypot(np.ptp(points[:, 0]),
                                                           np.ptp(points[:, 1]))), 1)
            views.append(view)
            centre = points.mean(axis=0)
            print(f'{tag} 有效 {len(views)}/{need}，角点 {len(points)}，'
                  f'板心 ({centre[0]:.0f},{centre[1]:.0f})，跨度 {view["frame_spread_px"]:.0f} px',
                  flush=True)
    except (Exception, KeyboardInterrupt) as exc:                     # noqa: BLE001
        failure = f'{type(exc).__name__}: {exc}' if str(exc) else type(exc).__name__
        try:
            robot.stop_motion()
        except Exception:
            pass
        print(f'内参扫描停止：{failure}', flush=True)
    finally:
        try:
            camera.close()
        except Exception:
            pass

    serializable = [{k: v for k, v in row.items() if k != '_rgb'} for row in views]
    write_json(directory / 'intrinsics_views.json',
               dict(schema='robot_toolkit.calibration.intrinsics.v1', camera=camera.name,
                    serial=getattr(camera, 'serial', ''),
                    image_size=[camera.width, camera.height], views=serializable))
    if len(views) < need:
        write_json(directory / 'incomplete.json',
                   dict(status='insufficient', views=len(views), required=need, failure=failure))
        print(f'样本不足 {len(views)}/{need}；已保留原始观测：{directory}', flush=True)
        return 1
    result = _fit_intrinsics(views, (camera.width, camera.height))
    corner = np.concatenate([np.asarray(v['image_points'], float) for v in views])
    result.update(views=len(views), failure=failure,
                  corner_bbox=[float(corner[:, 0].min()), float(corner[:, 1].min()),
                               float(corner[:, 0].max()), float(corner[:, 1].max())],
                  note='corner_bbox is where the corners actually reached; distortion is '
                       'only determined over that region.')
    write_json(directory / 'intrinsics.json', result)
    write_json(directory / 'report.json', result)
    print(f"内参：{result['model']} 模型，fx {result['K'][0][0]:.2f} fy {result['K'][1][1]:.2f} "
          f"cx {result['K'][0][2]:.1f} cy {result['K'][1][2]:.1f}", flush=True)
    print(f"dist {np.round(result['dist'], 4).tolist()}，交叉验证 {result['cv_rms_px']}"
          + (f"，两半 fx 差 {result['fx_half_spread_pct']}%"
             if 'fx_half_spread_pct' in result else ''), flush=True)
    print(f"角点覆盖面 x {result['corner_bbox'][0]:.0f}-{result['corner_bbox'][2]:.0f}, "
          f"y {result['corner_bbox'][1]:.0f}-{result['corner_bbox'][3]:.0f}", flush=True)
    if cfg.apply:
        from .store import CalibrationStore
        store = CalibrationStore(path)
        store.set_intrinsics(camera.name, result['K'], result['dist'],
                             (camera.width, camera.height),
                             meta=dict(distortion_model=result['model'],
                                       intrinsics_cv_rms_px=result['cv_rms_px']))
        store.save()
        print(f'已写入 {path}', flush=True)
    print(f'结果：{directory}', flush=True)
    return 0
