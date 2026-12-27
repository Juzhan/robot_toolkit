"""Offline Piper X circle check. No station, CAN, gripper or motion commands.

Run from the parent directory with Drake installed:
    python -m robot_toolkit.examples.piper_circle_preview --height-mm 50

XY and height above the nominal desk are in mm. The pen offset is relative to
the finger-pad center. Only the circle is checked, not approach or retraction.
This assumes a horizontal sheet and a rigid grip. Obstacles are those in the
station profile plus an approximate box around the exposed part of the pen.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..agent.tool_frame import ToolFrame
from ..control.trajectory import TrajectoryLimits, retime
from ..core.drake_collision import DrakeCollisionGuard
from ..core.mathutils import invert_transform, matrix_to_pose, rotvec_to_matrix
from ..robot.drake_ik import DrakeIK
from ..robot.agx_piper import AgxPiperConfig

ROOT = Path(__file__).resolve().parents[1]


def circle(center, radius, segments=96):
    """Fixed tip orientation, tool +Z down, first and last points coincide."""
    if not np.isfinite(radius) or radius <= 0 or segments < 3:
        raise ValueError('expected a positive radius and at least three segments')
    poses = np.tile(np.diag([-1., 1., -1., 1.]), (segments + 1, 1, 1))
    a = np.linspace(0., 2 * np.pi, segments + 1)
    poses[:, :3, 3] = center
    poses[:, :2, 3] += radius * np.column_stack([np.cos(a), np.sin(a)])
    return poses


def fixed_wrist_knots(tip_xyz, start, points):
    """Solve tip positions in metres with J4–J6 held. Tool orientation may vary.

    The first point must match start. Check limits and collisions after retiming.
    """
    from scipy.optimize import root

    start = np.asarray(start, float)
    points = np.asarray(points, float)
    if (start.shape != (6,) or not np.isfinite(start).all() or points.ndim != 2
            or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all()):
        raise ValueError('expected six joints and at least two finite XYZ positions')
    if not np.allclose(tip_xyz(start), points[0], atol=.0001, rtol=0):
        raise ValueError('first point must match the starting tip position')
    knots = [start.copy()]
    for i, point in enumerate(points[1:], 1):
        def residual(arm):
            return tip_xyz(np.r_[arm, start[3:]]) - point

        solution = root(residual, knots[-1][:3])
        if (not solution.success or not np.isfinite(solution.x).all()
                or not np.allclose(residual(solution.x), 0, atol=1e-6)
                or np.max(np.abs(solution.x - knots[-1][:3])) > .05):
            raise ValueError(f'fixed wrist IK failed or jumped at waypoint {i}')
        knots.append(np.r_[solution.x, start[3:]])
    return np.array(knots)


def preview(center_mm, radius_mm, height_mm, offset_mm, tilt_deg=0., yaw_deg=90.,
            fixed_wrist=False):
    cfg = json.loads((ROOT / 'configs/tasks/piper_agent.json').read_text())
    agent = cfg['agent']
    obstacles = cfg['robot']['limits']['obstacles']
    table = next(o for o in obstacles['obstacles'] if o['name'] == 'table')
    center = np.array([*center_mm, height_mm]) / 1000
    center[2] += table['point'][2]
    pen = ToolFrame.from_offset(np.asarray(offset_mm) / 1000)
    flange_control = np.asarray(agent['T_tcp_control'])
    tip = pen.tool_pose(flange_control)[:3, 3]
    start = flange_control[:3, 3]
    if tip[2] <= start[2]:
        raise ValueError('expected a forward-pointing pen')
    obstacles['attached'].append(dict(link='link6', center=((start + tip) / 2).tolist(),
                                      size=(abs(tip - start) + [.020, .020, 0]).tolist()))
    guard = DrakeCollisionGuard.from_config(obstacles, base_dir=ROOT.parent)
    ik = DrakeIK(ROOT / 'assets/piperx_assets/assets/piper_x.urdf',
                 position_tolerance=.00001 if fixed_wrist else .0001,
                 rotation_tolerance=.0001 if fixed_wrist else .001)
    goals = circle(center, radius_mm / 1000)
    if fixed_wrist:
        goals[:, :2, 3] = 2 * center[:2] - goals[:, :2, 3]
    goals[:, :3, :3] = (rotvec_to_matrix([0, np.deg2rad(tilt_deg), 0])
                       @ rotvec_to_matrix([0, 0, np.deg2rad(yaw_deg)]) @ goals[0, :3, :3])
    seed = agent['home_joints_rad']
    knots = []
    plant, contexts, _ = guard.plant_contexts()
    _, context = contexts
    idx = guard.joint_index
    frame = plant.GetFrameByName('link6')
    full = guard.fixed_positions

    def flange(q):
        full[idx] = q
        plant.SetPositions(context, full)
        return plant.CalcRelativeTransform(context, plant.world_frame(), frame)

    def tip_xyz(q):
        pose = flange(q)
        return pose.translation() + pose.rotation().matrix() @ tip

    for i, target in enumerate(pen.control_path(goals[:1] if fixed_wrist else goals)):
        q = ik.solve(matrix_to_pose(target @ invert_transform(flange_control)), seed=seed)
        if not len(q) or (i and np.max(np.abs(q - seed)) > .3):
            raise ValueError(f'IK failed or changed branch at waypoint {i}')
        knots.append(q)
        seed = q
    if fixed_wrist:
        knots = fixed_wrist_knots(tip_xyz, knots[0], goals[:, :3, 3])
    lengths = np.linalg.norm(np.diff(goals[:, :3, 3], axis=0), axis=1)
    path = retime(knots, .01, TrajectoryLimits(velocity=.08, acceleration=.3, prefer_cruise=True),
                  segment_lengths=lengths)
    # The toolkit's Piper bounds can be tighter than the URDF (joint 4).
    piper = AgxPiperConfig()
    lower = np.maximum(plant.GetPositionLowerLimits()[idx], piper.limits_lower)
    upper = np.minimum(plant.GetPositionUpperLimits()[idx], piper.limits_upper)
    margin = min((path - lower).min(), (upper - path).min())
    if margin < agent['joint_margin_rad']:
        raise ValueError('insufficient joint margin')
    for q in path:
        guard.check_position(q)
    points = np.asarray([tip_xyz(q) for q in path]) * 1000
    axes = np.array([flange(q).rotation().matrix()[:, 2] for q in path])
    swing = np.rad2deg(np.arccos(np.clip(axes @ axes[0], -1., 1.)))
    radial = np.linalg.norm(points[:, :2] - center_mm, axis=1) - radius_mm
    return dict(duration_s=(len(path)-1) * .01, joint_margin_rad=float(margin),
                max_axis_change_deg=float(swing.max()),
                max_radial_mm=float(abs(radial).max()),
                z_span_mm=float(np.ptp(points[:, 2])),
                closure_mm=float(np.linalg.norm(points[0] - points[-1])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--center-mm', type=float, nargs=2, default=[350., -25.])
    parser.add_argument('--radius-mm', type=float, default=40.)
    parser.add_argument('--height-mm', type=float, default=50.)
    parser.add_argument('--fixed-wrist', action='store_true',
                        help='hold J4–J6 after initial IK, allowing the pen axis to tilt')
    parser.add_argument('--tilt-deg', type=float, default=0., help='fixed rotation about world Y')
    parser.add_argument('--yaw-deg', type=float, default=90., help='rotation about world Z before tilt')
    parser.add_argument('--offset-mm', type=float, nargs=3, default=[5., 3., 100.])
    print(json.dumps(preview(**vars(parser.parse_args())), indent=2))
