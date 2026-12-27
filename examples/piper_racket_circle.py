"""One vertical YZ circle at the measured Piper X paddle pose. Preview by default.

The paddle stays at its initial attitude. No active ball balancing. The modeled
envelope and scene boxes are specific to this station and grip.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..agent.station_client import StationClient
from ..control.trajectory import TrajectoryLimits, check_trajectory, retime
from ..core.drake_collision import DrakeCollisionGuard
from ..core.mathutils import matrix_to_pose
from ..robot.agx_piper import piper_axis_sync
from ..robot.drake_ik import DrakeIK

ROOT = Path(__file__).resolve().parents[1]
HOME = np.array([.161914, .616887, -.255150, -.323462, -.176575, .110322])
RADIUS = .025
COUNT = 96
PROFILES = {'slow': (.09, .25), 'fast': (3., 6.), 'scaled': (3., 6.)}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def poses(start):
    angle = np.linspace(0, 2 * np.pi, COUNT + 1)
    result = np.repeat(start[None], COUNT + 1, axis=0)
    result[:, 1, 3] += RADIUS * np.sin(angle)
    result[:, 2, 3] += RADIUS * (1. - np.cos(angle))
    result[-1] = start
    return result


def guard_for_scene():
    ob = json.loads((ROOT / 'configs/tasks/piper_agent.json').read_text())['robot']['limits']['obstacles']
    ob['attached'] += [
        dict(link='link6', center=[0, 0, .12], size=[.055, .055, .12]),
        dict(link='link6', center=[0, -.0175, .255], size=[.20, .115, .20])]
    # Two height ranges enclose the sloping calibration board.
    for name, center, size in [
            ('board_upper', [.47, .430, .30], [.48, .26, .24]),
            ('board_lower', [.47, .365, .08], [.48, .25, .20]),
            ('blocks', [.56, .08, .072], [.20, .22, .155]),
            ('bowl', [.345, .265, .055], [.27, .24, .135])]:
        ob['obstacles'].append(dict(type='box', name=name, center=center, size=size))
    return DrakeCollisionGuard.from_config(ob, base_dir=ROOT.parent)


def state(client):
    a = client.read()
    require(not a['fault'] and not a['protective_stop'] and a['extra']['motion_status'] == 0
            and not client.call('station.status')['blocked'], 'Station not ready')
    require(a['gripper_measured'] and abs(a['gripper_width'] - .0326) < .0007,
            'Paddle grip changed')
    require(np.max(abs(a['q'] - HOME)) < .012, 'Starting pose changed. Recheck the scene.')
    return a


def scene_check(client, start):
    frames = [client.capture() for _ in range(5)]
    for name in ('wrist_camera', 'external_camera'):
        f = frames[-1][name]
        depth = np.median(np.stack([frame[name]['depth_m'] for frame in frames]), axis=0)
        valid = np.isfinite(depth) & (depth > 0)
        require(valid.mean() > .70, 'Insufficient depth coverage')
        require(client.call('station.stereo_pair', name)['frame']['received_age_s'] < .25,
                'Stale camera')
        T = f['T_world_optical']
        uv = np.column_stack([*np.nonzero(valid)[::-1], np.ones(valid.sum())])
        world = (uv @ np.linalg.inv(f['K']).T * depth[valid, None]) @ T[:3, :3].T + T[:3, 3]
        local = (world - start[:3, 3]) @ start[:3, :3]
        # Check the exposed volume swept by the blade outside its initial box.
        half = np.array([.100, .0575, .10])
        offset = np.array([0, -.0175, .135])
        delta = (poses(start)[:, :3, 3] - start[:3, 3]) @ start[:3, :3]
        rel = local - offset
        swept = ((rel > delta.min(0) - half - .01) & (rel < delta.max(0) + half + .01)).all(1)
        outside = (np.abs(rel) > half + .01).any(1)
        # The handle and fingers occupy the rear of the blade envelope.
        handle = (np.abs(local - [0, 0, .005]) < [.055, .040, .041]).all(1)
        # Count coherent surfaces, excluding isolated mixed-depth edge pixels.
        from scipy.ndimage import convolve
        mask = np.zeros_like(valid)
        mask[valid] = swept & outside & ~handle
        neighbors = convolve(mask.astype(int), np.ones((3, 3), int), mode='constant')
        count = int(np.count_nonzero(mask & (neighbors >= 6)))
        print(name, 'new depth points in sweep', count)
        require(count == 0, 'Depth obstruction in paddle sweep')
        if name == 'wrist_camera':
            r, g, b = f['rgb'][valid].astype(float).T
            red = (r > 120) & (r > 1.6*g) & (r > 1.6*b)
            require(np.sum(red & ~outside) > 1500, 'Cannot confirm paddle in wrist view')


def plan(client, a, profile, original):
    guard = guard_for_scene()
    ik = DrakeIK(ROOT / 'assets/piperx_assets/assets/piper_x.urdf',
                 position_tolerance=.00001, rotation_tolerance=.0001)
    targets = poses(a['T_world_control'])
    qs = [a['q']]
    for target in targets[1:-1]:
        flange = target.copy()
        flange[:3, 3] -= .12 * target[:3, 2]
        q = ik.solve(matrix_to_pose(flange), seed=qs[-1])
        require(q is not None and len(q) == 6, 'IK failed')
        qs.append(np.asarray(q))
    qs = np.stack(qs + [a['q']])
    require(np.max(abs(np.diff(qs, axis=0))) < .05, 'IK branch jump')
    speed, accel = PROFILES[profile]
    limits = TrajectoryLimits(speed, accel, prefer_cruise=True)
    lengths = np.linalg.norm(np.diff(targets[:, :3, 3], axis=0), axis=1)
    dt = .01 if original else .007
    factor = 9 if profile == 'scaled' else 1
    raw = retime(qs, dt, limits, segment_lengths=lengths, slowdown=factor)
    speed, accel = speed / factor, accel / factor**2
    limits = TrajectoryLimits(speed, accel)
    path = raw if original else piper_axis_sync(raw, dt, speed, accel)
    peak = check_trajectory(path, dt, limits)['velocity'].max()
    require(peak <= 1.21, 'Outside calibrated speed range')
    for samples in ([raw] if original else [raw, path]):
        clearance = guard.clearances(samples).min()
        require(clearance > .020, f'Insufficient clearance {clearance:.4f} m')
        require(client.call('station.check_joint_path', samples, dense=True)['samples'] == len(samples),
                'Station path check failed')
    print(f'{profile}  {dt*1000:g} ms  {(len(path)-1)*dt:.2f} s  peak {peak:.3f} rad/s'
          f'  clearance {clearance*1000:.1f} mm')
    return qs[1:], lengths, len(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=PROFILES)
    parser.add_argument('--original', action='store_true', help='10 ms without axis sync')
    parser.add_argument('--go', action='store_true', help='execute one loop after checks')
    args = parser.parse_args()
    client = StationClient('http://127.0.0.1:8770')
    info = client.describe()
    require(info['robot_id'] == 'piper-x-lab', 'Unexpected station')
    if args.profile == 'scaled' and args.go:
        require(info.get('joint_path_slowdown_max', 1) >= 9, 'Station lacks scaled playback')
    a = state(client)
    goals, lengths, count = plan(client, a, args.profile, args.original)
    if args.go:
        print('3 秒后复查并执行一圈。请在活动区外看守急停，球可能滚落，勿伸手接球。', flush=True)
        time.sleep(3)
    scene_check(client, a['T_world_control'])
    require(np.max(abs(state(client)['q'] - a['q'])) < .0002, 'Arm moved during preview')
    if not args.go:
        print('Preview only')
        return
    speed, accel = PROFILES[args.profile]
    receipt = client.move_joints(goals, segment_lengths=lengths, speed=speed, accel=accel,
                                 axis_sync=not args.original, slowdown=9 if args.profile == 'scaled' else 1)
    log = ROOT / 'outputs/racket' / f'{args.profile}-{time.time_ns()}.json'
    log.parent.mkdir(exist_ok=True, parents=True)
    log.write_text(json.dumps(dict(profile=args.profile, original=args.original, receipt=receipt),
                              default=lambda v: v.tolist()))
    print(log)
    print(receipt['outcome'], receipt['reason'], receipt['diagnostics'].get('contact'))
    require(receipt['outcome'] == 'completed' and receipt['stop_confirmed'], 'Check station before retry')
    require(receipt['diagnostics']['execution']['samples'] == count, 'Unexpected planning period')
    state(client)


if __name__ == '__main__':
    main()
