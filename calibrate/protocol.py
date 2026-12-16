"""Shared capture/report protocol; depends only on Camera and Robot contracts."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..core.mathutils import (average_transforms, matrix_to_pose, pose_to_matrix,
                              matrix_to_rotvec)
from ..errors import CalibrationError
from .quality import write_json, solve, verify, save_overlays
from .store import CalibrationStore
from .identity import calibration_identity


def board_jitter_px(observations):
    """Largest deviation of any repeatedly seen corner from its median (pixels)."""
    tracks = {}
    for obs in observations:
        groups = getattr(obs, 'groups', None)
        for position, (obj, pixel) in enumerate(zip(obs.object_points, obs.image_points)):
            group = None if groups is None else int(groups[position])
            tracks.setdefault((group, tuple(obj)), []).append(pixel)
    minimum = max(2, (len(observations) + 1) // 2)
    shared = [np.asarray(v, float) for v in tracks.values() if len(v) >= minimum]
    if not shared:
        return float('inf')
    return max(float(np.max(np.linalg.norm(v - np.median(v, axis=0), axis=1))) for v in shared)


def capture_station(session, frames=6, timeout=5.0, max_jitter_px=None):
    """Aggregate distinct, fresh frames at a stationary pose into one view.

    With ``max_jitter_px`` the window slides until the held/viewed board itself
    has stopped moving, not only the robot TCP.
    """
    camera, robot, detector = session.camera, session.robot, session.detector
    scene_detector = getattr(session, 'scene_detector', None)
    deadline = time.monotonic() + timeout
    started = time.perf_counter()
    last = None
    records = []
    joints = []
    jitter = None
    scene_points = {}
    scene_hits = 0
    while time.monotonic() < deadline:
        if len(records) >= frames:
            if not max_jitter_px:
                break
            jitter = board_jitter_px([r[1] for r in records])
            if jitter <= max_jitter_px:
                break
            records.pop(0)
            joints.pop(0)
        frame = camera.snapshot()
        if frame.rgb is None or frame.age() > .5 or frame.t <= started or frame.t == last:
            time.sleep(.02)
            continue
        last = frame.t
        obs = detector.detect(frame.rgb)
        if obs is None:
            time.sleep(.02)
            continue
        scene = None
        if scene_detector is not None:
            try:
                scene = scene_detector.detect(frame.rgb)
            except Exception:  # noqa: BLE001 - the fixed scene board is optional
                scene = None
        state = robot.state()
        tcp = state.tcp
        if tcp is None:
            raise CalibrationError('robot has no TCP feedback')
        records.append((frame, obs, np.asarray(tcp)))
        q = getattr(state, 'q', None)
        joints.append(None if q is None else np.asarray(q).copy())
        if scene is not None:
            scene_hits += 1
            scene_groups = getattr(scene, 'groups', None)
            for position, (obj, pixel) in enumerate(zip(scene.object_points, scene.image_points)):
                group = (0 if scene_groups is None else int(scene_groups[position]))
                key = (group, tuple(obj))
                scene_points.setdefault(key, []).append(np.asarray(pixel, float))
    if len(records) < frames or (max_jitter_px and (jitter is None or jitter > max_jitter_px)):
        return None
    joints = [q for q in joints if q is not None]
    points = {}
    group_of = {}
    for frame, obs, _ in records:
        groups = getattr(obs, 'groups', None)
        for position, (obj, pixel) in enumerate(zip(obs.object_points, obs.image_points)):
            group = None if groups is None else int(groups[position])
            key = (group, tuple(obj))
            depth = None
            if frame.depth is not None:
                x, y = np.round(pixel).astype(int)
                h, w = frame.depth.shape
                if 0 <= x < w and 0 <= y < h:
                    window = frame.depth[max(0, y-2):y+3, max(0, x-2):x+3]
                    valid = window[window > 0]
                    if valid.size:
                        depth = float(np.median(valid))
            points.setdefault(key, []).append((pixel, depth))
            if group is not None:
                group_of.setdefault(key, group)
    keys = [k for k, v in points.items() if len(v) >= max(3, frames//2)]
    if len(keys) < getattr(detector, 'min_corners', 6):
        return None
    poses = [r[2] for r in records]
    mean_pose = matrix_to_pose(average_transforms([pose_to_matrix(p) for p in poses]))
    spread = max(np.linalg.norm(p[:3]-mean_pose[:3]) for p in poses)*1000
    rotation = pose_to_matrix(mean_pose)[:3, :3]
    angular_spread = max(np.linalg.norm(matrix_to_rotvec(
        rotation.T @ pose_to_matrix(p)[:3, :3])) for p in poses)*180/np.pi
    if spread > 1.0 or angular_spread > .25:
        raise CalibrationError(f'arm moved during capture ({spread:.2f} mm, {angular_spread:.2f} deg)')
    depth = []
    for k in keys:
        valid = [d for _, d in points[k] if d is not None]
        depth.append(float(np.median(valid)) if valid else None)
    view = dict(object_points=[list(k[1]) for k in keys],
                image_points=[np.median([p for p, _ in points[k]], axis=0).tolist() for k in keys],
                base_tcp=mean_pose.tolist(), frames_used=len(records), pose_spread_mm=spread,
                pose_spread_deg=angular_spread,
                board_jitter_px=board_jitter_px([r[1] for r in records]),
                actual_q_rad=np.median(joints, axis=0).tolist() if joints else None,
                point_depth_mm=depth, _rgb=records[-1][0].rgb)
    if group_of:
        view['groups'] = [group_of[k] for k in keys]
    if scene_points:
        scene_keys = [k for k, values in scene_points.items() if len(values) >= 1]
        if len(scene_keys) >= 4:
            view['scene_board'] = dict(
                object_points=[list(k[1]) for k in scene_keys],
                image_points=[np.median(np.asarray(scene_points[k]), axis=0).tolist()
                              for k in scene_keys],
                groups=[k[0] for k in scene_keys],
                frames=scene_hits)
    return view


def baseline_intrinsics(camera, cfg):
    """Intrinsics the solve starts from and offers as its ``factory`` candidate.

    ``cfg.intrinsics_path`` names a verified calibration store; without it the
    camera driver's values are used. A RealSense reports zero distortion, and on
    a bent board refitting intrinsics is worse still (bend and distortion trade
    off), so the driver values once won the selection and a run reported 1.02 px
    where the verified intrinsics gave 0.81 px.
    """
    path = getattr(cfg, 'intrinsics_path', '')
    if path:
        from .auto import _resolve_config_path
        entry = CalibrationStore(_resolve_config_path(path)).load().cameras.get(camera.name)
        if entry is None or entry.intrinsics is None:
            raise CalibrationError(f'{path} has no intrinsics for camera {camera.name!r}')
        dist = np.zeros(5) if entry.distortion is None else np.asarray(entry.distortion, float)
        return np.asarray(entry.intrinsics, float), dist
    return np.asarray(camera.intrinsics, float), np.asarray(camera.distortion, float)


def document(session, cfg, views):
    K, dist = baseline_intrinsics(session.camera, cfg)
    doc = dict(schema='robot_toolkit.calibration.views.v1',
               **calibration_identity(session.camera, cfg),
               intrinsics=dict(K=K.tolist(), dist=dist.reshape(-1).tolist()),
               shape=dict(kind=getattr(cfg, 'shape', 'none')),
               views=views)
    if getattr(cfg, 'scene_board', ''):
        doc['scene_board_required'] = bool(getattr(cfg, 'require_scene_board', False))
        doc['scene_min_views'] = max(0, int(getattr(cfg, 'scene_min_views', 1) or 0))
    return doc


def verify_indices(total, verify):
    """Capture indices held out for verification, spread evenly over the run.

    Sweeps visit stations in nearest-neighbour order, so "the last N views" is one
    corner of the pose space and verifying on it measures extrapolation, not the
    calibration: three runs of the same cell scored 0.77, 0.84 and 1.24 px that way.
    """
    total, verify = int(total), max(0, int(verify))
    if verify <= 0 or total <= verify:
        return set()
    step = total / verify
    return {min(total - 1, int((j + 0.5) * step)) for j in range(verify)}


def split_roles(views, cfg):
    """(training, held-out) views; roles win when they leave enough training views."""
    if not cfg.verify_after:
        return list(views), []
    roles = [view.get('role') for view in views]
    if all(role in ('train', 'verify') for role in roles):
        training = [view for view in views if view['role'] == 'train']
        if len(training) >= cfg.min_samples:
            return training, [view for view in views if view['role'] == 'verify']
    return list(views[:cfg.min_samples]), list(views[cfg.min_samples:])


def finish(session, cfg, path, views):
    """Always persist observations; never promote insufficient data to a solution."""
    import json
    import cv2
    directory = Path(path).parent
    directory.mkdir(parents=True, exist_ok=True)
    doc = document(session, cfg, views)
    for i, view in enumerate(views):
        view['index'] = i
        if '_rgb' in view:
            image_path = directory / f'capture_{i:03d}.png'
            cv2.imwrite(str(image_path), cv2.cvtColor(view['_rgb'], cv2.COLOR_RGB2BGR))
            view['image'] = image_path.name
    serializable = dict(doc, views=[{k: v for k, v in row.items() if k != '_rgb'} for row in views])
    write_json(directory / 'views.json', serializable)
    required = cfg.verify_samples if cfg.action == 'verify' else cfg.min_samples
    if len(views) < required:
        write_json(directory / 'incomplete.json',
                   dict(status='insufficient', views=len(views), required=required))
        print(f'样本不足 {len(views)}/{required}；已保留原始观测：{directory}')
        return 1
    if cfg.action == 'verify':
        state = json.loads(Path(cfg.solution_path).read_text())
        report = verify(state, doc, min_views=cfg.verify_samples)
        write_json(directory / 'verify.json', report)
    else:
        train_views, heldout_views = split_roles(views, cfg)
        training = dict(doc, views=train_views)
        state, report = solve(training, source=cfg.intrinsics_mode, min_views=cfg.min_samples)
        write_json(directory / 'solution.json', state)
        write_json(directory / 'report.json', report)
        store = CalibrationStore(path)
        store.set_intrinsics(session.camera.name, state['K'], state['dist'], doc['image_size'])
        residual = report.get('pooled_rms_px') if 'tag_poses' in state else None
        entry = store.set_hand_eye(session.camera.name, cfg.eye, state['extrinsic'],
                                   residual=residual)
        entry.meta.update(quality_report='report.json', independent_verified=False,
                          serial=doc['serial'], board=doc['board'])
        if 'tag_poses' in state or 'scene_board_pose' in state:
            from .tag_cluster import to_plain
            if 'tag_poses' in state:
                entry.meta['tag_poses'] = to_plain(state['tag_poses'])
            if 'scene_board_pose' in state:
                entry.meta['scene_board_pose'] = to_plain(state['scene_board_pose'])
        if cfg.verify_after:
            heldout = dict(doc, views=heldout_views)
            if heldout['views']:
                validation = verify(state, heldout, min_views=cfg.verify_samples)
                save_overlays(state, heldout, directory / 'verify_overlays')
            else:
                validation = dict(status='insufficient', views=0, independent_verified=False)
            write_json(directory / 'verify.json', validation)
            report['verification'] = validation
            entry.meta['independent_verified'] = validation['independent_verified']
            write_json(directory / 'report.json', report)
        store.save()
    save_overlays(state, doc, directory / 'overlays')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'结果：{directory}')
    status = report.get('verification', report).get('status', 'pass')
    return 0 if status == 'pass' else 1
