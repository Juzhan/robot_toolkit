"""Predict how well an adaptive tag sweep from a start pose can calibrate an eye-to-hand camera.

Nothing moves. From the start joints the sweep can only reach poses within
``pose_delta_rad`` (weighted per joint, base yaw fixed), inside the joint limits, the safety
envelope and the TCP workspace. For each reachable pose a prior solution (camera extrinsic,
tag layout on the TCP, intrinsics) predicts which tags the camera would see: in the image with
a margin, facing the camera, and large enough to detect. The visible poses are what the sweep
can capture.

Their quality is the Fisher information of the corner reprojections: Jacobians of every
visible corner with respect to the camera extrinsic (6) and every tag pose (6 each, nuisance:
the layout is solved jointly), scaled to ``views`` captures with ``pixel_noise_px`` per corner.
The marginal extrinsic covariance (Schur complement over the tag poses) gives the predicted
1-sigma camera position (mm) and rotation (deg). Larger, more varied visible regions shrink it;
a start whose reachable views barely move or turn the tags leaves it large however small the
pixel residuals are. It is a relative score: the absolute numbers assume the prior is right and
the noise is white, and ignore slip, settling and detector bias.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.mathutils import invert_transform, pose_to_matrix, rotvec_to_matrix
from .intrinsics import project_points


@dataclass
class StartScore:
    start_q: list
    candidates: int
    reachable: int
    visible: int
    tag_visible: dict
    mean_tag_side_px: float | None
    mean_distance_m: float | None
    tcp_span_mm: list | None
    tool_angle_span_deg: float | None
    sigma_translation_mm: float
    sigma_rotation_deg: float
    rejected: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}


def _tag_corners(size: float) -> np.ndarray:
    half = size / 2.0
    return np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]])


def _perturb(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Left-perturb a transform by ``delta`` = (translation, rotation vector)."""
    out = T.copy()
    out[:3, :3] = rotvec_to_matrix(delta[3:]) @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + delta[:3]
    return out


def _visible(T_cam_tag, corners, K, dist, image_size, margin_px, min_side_px, max_incidence_deg):
    """Projected corners when the tag is detectable from this pose, else ``None``."""
    if T_cam_tag[2, 3] <= 0.05:
        return None
    normal = T_cam_tag[:3, 2]
    ray = T_cam_tag[:3, 3] / np.linalg.norm(T_cam_tag[:3, 3])
    if -float(normal @ ray) < np.cos(np.radians(max_incidence_deg)):
        return None                                  # facing away or too oblique
    points = corners @ T_cam_tag[:3, :3].T + T_cam_tag[:3, 3]
    if np.any(points[:, 2] <= 0.05):
        return None
    uv = project_points(points, K, dist)
    width, height = image_size
    if (np.any(uv[:, 0] < margin_px) or np.any(uv[:, 0] > width - margin_px)
            or np.any(uv[:, 1] < margin_px) or np.any(uv[:, 1] > height - margin_px)):
        return None
    side = float(np.mean(np.linalg.norm(uv - np.roll(uv, -1, axis=0), axis=1)))
    if side < min_side_px:
        return None
    return uv, side


def _project(extrinsic, T_base_tcp, tag_pose, corners, K, dist):
    T = invert_transform(extrinsic) @ T_base_tcp @ tag_pose
    return project_points(corners @ T[:3, :3].T + T[:3, 3], K, dist).reshape(-1)


def _information(rows, extrinsic, tag_poses, corners, K, dist, eps=1e-6):
    """Fisher information (per unit pixel variance) over [extrinsic, tags...]."""
    tag_ids = sorted({tag_id for _, tags in rows for tag_id in tags})
    index = {tag_id: 6 + 6 * i for i, tag_id in enumerate(tag_ids)}
    size = 6 + 6 * len(tag_ids)
    info = np.zeros((size, size))
    for T_base_tcp, tags in rows:
        for tag_id in tags:
            base = _project(extrinsic, T_base_tcp, tag_poses[tag_id], corners, K, dist)
            J = np.zeros((base.size, size))
            for k in range(6):
                delta = np.zeros(6)
                delta[k] = eps
                J[:, k] = (_project(_perturb(extrinsic, delta), T_base_tcp, tag_poses[tag_id],
                                    corners, K, dist) - base) / eps
                J[:, index[tag_id] + k] = (_project(extrinsic, T_base_tcp,
                                                    _perturb(tag_poses[tag_id], delta),
                                                    corners, K, dist) - base) / eps
            info += J.T @ J
    return info


def _marginal_sigma(info, scale):
    """1-sigma (mm, deg) of the extrinsic after marginalizing the tag poses."""
    if not np.all(np.isfinite(info)) or not np.any(info):
        return float('inf'), float('inf')
    A, B, C = info[:6, :6], info[:6, 6:], info[6:, 6:]
    try:
        schur = A - B @ np.linalg.pinv(C, rcond=1e-10) @ B.T if C.size else A
        cov = np.linalg.inv(schur * scale)
    except np.linalg.LinAlgError:
        return float('inf'), float('inf')
    eig_t = np.linalg.eigvalsh(cov[:3, :3])
    eig_r = np.linalg.eigvalsh(cov[3:, 3:])
    if np.any(eig_t < 0) or np.any(eig_r < 0):
        return float('inf'), float('inf')
    return float(np.sqrt(eig_t.max()) * 1000.0), float(np.degrees(np.sqrt(eig_r.max())))


def evaluate_start(fk, start_q, prior, *, tag_size, radius=0.5, weights=(0, .25, .25, 1, 1, 1),
                   bounds=None, envelope=None, workspace=None, samples=600, views=24,
                   pixel_noise_px=0.2, min_tags=1, margin_px=10.0, min_side_px=12.0,
                   max_incidence_deg=70.0, seed=0) -> StartScore:
    """Score one start pose; ``fk(q)`` returns the 6-value TCP pose, ``prior`` a tag solution.

    ``prior`` needs ``extrinsic`` (base->camera), ``tag_poses`` ({id: TCP->tag}), ``K`` and
    ``dist`` and ``image_size`` (a ``solution.json`` of an earlier run of the same setup).
    """
    rng = np.random.default_rng(int(seed))
    start = np.asarray(start_q, float)
    extrinsic = np.asarray(prior['extrinsic'], float)
    tag_poses = {int(key): np.asarray(value, float) for key, value in prior['tag_poses'].items()}
    K = np.asarray(prior['K'], float)
    dist = np.asarray(prior.get('dist', np.zeros(5)), float).reshape(-1)
    image_size = tuple(prior['image_size'])
    corners = _tag_corners(float(tag_size))
    reach = float(radius) * np.resize(np.asarray(weights, float), start.shape)
    reach[0] = 0.0
    rows, sides, distances, tcps, axes = [], [], [], [], []
    tag_counts = {tag_id: 0 for tag_id in tag_poses}
    rejected = {'joint_limits': 0, 'envelope': 0, 'workspace': 0, 'not_visible': 0}
    reachable = 0
    for i in range(int(samples)):
        q = start.copy() if i == 0 else start + rng.uniform(-1.0, 1.0, start.shape) * reach
        if bounds is not None and (np.any(q < bounds[0]) or np.any(q > bounds[1])):
            rejected['joint_limits'] += 1
            continue
        if envelope is not None and not envelope.contains_q(q):
            rejected['envelope'] += 1
            continue
        tcp = np.asarray(fk(q), float)
        if workspace is not None:
            try:
                workspace.check_position(tcp)
            except Exception:  # noqa: BLE001 - any guard refusal means the sweep cannot go there
                rejected['workspace'] += 1
                continue
        reachable += 1
        T_base_tcp = pose_to_matrix(tcp)
        seen = []
        for tag_id, tag_pose in tag_poses.items():
            hit = _visible(invert_transform(extrinsic) @ T_base_tcp @ tag_pose, corners, K, dist,
                           image_size, margin_px, min_side_px, max_incidence_deg)
            if hit is not None:
                seen.append(tag_id)
                sides.append(hit[1])
                distances.append(float(np.linalg.norm(
                    (invert_transform(extrinsic) @ T_base_tcp @ tag_pose)[:3, 3])))
        if len(seen) < int(min_tags):
            rejected['not_visible'] += 1
            continue
        for tag_id in seen:
            tag_counts[tag_id] += 1
        rows.append((T_base_tcp, seen))
        tcps.append(T_base_tcp[:3, 3])
        axes.append(T_base_tcp[:3, 2])
    if rows:
        info = _information(rows, extrinsic, tag_poses, corners, K, dist)
        # Mean information per visible pose, scaled to the captures a run takes.
        sigma_t, sigma_r = _marginal_sigma(info, views / len(rows) / pixel_noise_px ** 2)
        tcp_arr = np.asarray(tcps)
        axis_arr = np.asarray(axes)
        mean_axis = axis_arr.mean(axis=0)
        mean_axis /= max(np.linalg.norm(mean_axis), 1e-12)
        angle_span = float(np.degrees(2 * np.max(np.arccos(np.clip(axis_arr @ mean_axis, -1, 1)))))
        span = (np.ptp(tcp_arr, axis=0) * 1000.0).round(1).tolist()
    else:
        sigma_t = sigma_r = float('inf')
        span = None
        angle_span = None
    return StartScore(
        start_q=start.tolist(), candidates=int(samples), reachable=reachable, visible=len(rows),
        tag_visible={str(k): v for k, v in tag_counts.items()},
        mean_tag_side_px=float(np.mean(sides)) if sides else None,
        mean_distance_m=float(np.mean(distances)) if distances else None,
        tcp_span_mm=span, tool_angle_span_deg=angle_span,
        sigma_translation_mm=sigma_t, sigma_rotation_deg=sigma_r, rejected=rejected)


def improve_start(fk, start_q, prior, *, step_rad=0.15, rounds=3, joints=(1, 2, 3, 4, 5), **kwargs):
    """Greedy coordinate search for a nearby start with a smaller predicted sigma.

    Each round tries +-``step_rad`` on every joint in ``joints`` and keeps the best move; the
    start itself must stay visible and reachable (``evaluate_start`` filters apply to it too).
    Returns the list of accepted ``StartScore`` steps, beginning with the given start.
    """
    def score(result):
        return result.sigma_translation_mm + 10.0 * result.sigma_rotation_deg

    current = evaluate_start(fk, start_q, prior, **kwargs)
    path = [current]
    for _ in range(int(rounds)):
        best = None
        for joint in joints:
            for sign in (-1.0, 1.0):
                q = np.asarray(current.start_q, float)
                q[joint] += sign * step_rad
                trial = evaluate_start(fk, q, prior, **kwargs)
                if trial.visible == 0 or trial.reachable == 0:
                    continue
                if best is None or score(trial) < score(best):
                    best = trial
        if best is None or score(best) >= score(current) * 0.95:
            break
        current = best
        path.append(current)
    return path


def _load_prior(path):
    return json.loads(Path(path).read_text())


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('task', help='calibration task config (robot limits, safety_path, sweep)')
    parser.add_argument('--solution', required=True, help='solution.json of an earlier run of this setup')
    parser.add_argument('--q', nargs='+', type=float, action='append', default=[],
                        help='start joints (rad); repeat to compare several starts')
    parser.add_argument('--station', help='station URL: read the current joints as one start')
    parser.add_argument('--improve', action='store_true', help='search nearby starts (greedy)')
    parser.add_argument('--samples', type=int, default=600)
    args = parser.parse_args(argv)

    from ..core.collision import UrdfChain
    from ..core.mathutils import matrix_to_pose
    from ..core.workspace_guard import WorkspaceGuard
    from ..safety.envelope import SafetyEnvelope
    from ..tasks.config import load_task_config

    task = load_task_config(args.task)
    cfg = task.calibrate
    options = task.robot.get('options', {}) if isinstance(task.robot, dict) else {}
    urdf = options.get('ik_urdf') or str(Path(__file__).resolve().parents[1] / 'assets' / 'piperx_assets'
                                           / 'assets' / 'piper_x.urdf')
    chain = UrdfChain(urdf, base_link='base_link')
    link = options.get('ik_target_link', 'link6')

    def fk(q):
        return matrix_to_pose(np.asarray(chain.link_poses(np.asarray(q, float))[link], float))

    limits = task.robot.get('limits', {}) if isinstance(task.robot, dict) else {}
    box = limits.get('workspace')
    workspace = None
    if box:
        workspace = WorkspaceGuard(box['lower_m'], box['upper_m'], fk, margin_m=box.get('margin_m', 0.0),
                                   lower_enabled=box.get('lower_enabled', (True,) * 3),
                                   upper_enabled=box.get('upper_enabled', (True,) * 3))
    envelope = SafetyEnvelope.load(cfg.safety_path) if cfg.safety_path else None
    from ..robot.agx_piper import AgxPiperConfig
    piper = AgxPiperConfig()
    bounds = (np.asarray(piper.limits_lower, float) + 0.05, np.asarray(piper.limits_upper, float) - 0.05)
    prior = _load_prior(args.solution)
    starts = [list(q) for q in args.q]
    if args.station:
        from ..agent.station_client import StationClient
        starts.insert(0, list(np.asarray(StationClient(args.station).read()['q'], float)))
    if not starts:
        parser.error('give --q or --station')
    weights = getattr(cfg, 'sweep_joint_weights', None) or [0, .25, .25, 1, 1, 1]
    common = dict(tag_size=cfg.tag_size, radius=cfg.pose_delta_rad, weights=weights, bounds=bounds,
                  envelope=envelope, workspace=workspace, samples=args.samples,
                  views=int(cfg.min_samples), min_tags=int(cfg.min_tags or 1))
    for q in starts:
        results = (improve_start(fk, q, prior, **common) if args.improve
                   else [evaluate_start(fk, q, prior, **common)])
        for step, result in enumerate(results):
            print(json.dumps(dict(step=step, **result.as_dict()), ensure_ascii=False,
                             default=lambda value: round(float(value), 4)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
