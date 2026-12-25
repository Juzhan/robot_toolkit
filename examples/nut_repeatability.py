"""Read-only single-camera repeatability and IK check near a taught nut grasp."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.examples.nut_pick import RED, color_mask, nut_contour


CAMERA = 'external_camera'
RED_LIT = (((0, 70, 60), (7, 255, 255)), ((170, 70, 60), (179, 255, 255)))


def fresh_frame(station, last):
    # Each RPC starts its own freshness check; adjacent calls can see the same buffer.
    for _ in range(4):
        frame = station.capture([CAMERA], fresh=True)[CAMERA]
        stamp = frame['t']
        if not np.isfinite(stamp) or stamp < last:
            raise ValueError('invalid or reversed camera timestamp')
        if stamp > last:
            return frame
    raise ValueError('stale frame: external camera is not advancing')


def centroid(rgb, *, reference_uv=None, wrist=False):
    # At the lift endpoint the close-up nut spans about 34 px, unlike the external view.
    size = (20, 42) if wrist else (5, 32)
    try:
        contour = nut_contour(color_mask(rgb, RED, open_kernel_px=0), reference_uv=reference_uv,
                              size_px=size)
    except ValueError as exc:
        if 'found 0' not in str(exc):
            raise
        # Glancing light desaturates part of the block top (S ~80); wood stays outside red hue.
        contour = nut_contour(color_mask(rgb, RED_LIT, open_kernel_px=0), reference_uv=reference_uv,
                              size_px=size)
    m = cv2.moments(contour)
    return np.array([m['m10'], m['m01']]) / m['m00']


def plane_xy(uv, K, T, z):
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ T[:3, :3].T
    if not np.all(rays[:, 2] < -.5) or not T[2, 3] > z:
        raise ValueError('invalid camera or target plane')
    return T[:2, 3] + rays[:, :2] * ((z - T[2, 3]) / rays[:, 2:3])


def scene_centroid(scene, uv, z):
    K, T = scene['K'], scene['T_world_optical']
    old = plane_xy(np.array([uv]), K, T, z)[0]
    # Project the search square with a block-width margin so the red parent isn't clipped.
    corners = old + .16 * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    pixels = (np.c_[corners, np.full(4, z)] - T[:3, 3]) @ T[:3, :3] @ K.T
    if not np.all(pixels[:, 2] > 0):
        raise ValueError('invalid search region')
    polygon = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int32)
    mask = np.zeros(scene['rgb'].shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    return centroid(cv2.bitwise_and(scene['rgb'], scene['rgb'], mask=mask))


def scene_translation(scene, uv, z):
    K, T = scene['K'], scene['T_world_optical']
    old = plane_xy(np.array([uv]), K, T, z)[0]
    new = scene_centroid(scene, uv, z)
    return plane_xy(new[None], K, T, z)[0] - old


def hole_center(rgb, seed):
    """Dark bore in the 320x240 recording scale, returned in full-resolution pixels."""
    x, y = np.rint(seed).astype(int)
    if rgb.shape != (240, 320, 3) or not (5 <= x < 315 and 5 <= y < 235):
        raise ValueError('bore window outside recording')
    patch = rgb[y-5:y+6, x-5:x+6, 0].astype(float)
    # Anchor the dark core to local contrast rather than the exposure of one recording.
    dark, background = np.percentile(patch, [5, 60])
    if background - dark < 20:
        raise ValueError('insufficient bore contrast')
    weights = np.maximum((dark + background) / 2 - patch, 0)
    if not 10 <= np.count_nonzero(weights) <= 85:
        raise ValueError('ambiguous dark bore')
    offset = np.sum(np.indices(weights.shape)[::-1] * weights, axis=(1, 2)) / weights.sum() - 5
    if np.linalg.norm(offset) > 3:
        raise ValueError('bore outside nut center')
    return (np.array([x, y]) + offset) * 2 + .5


def recorded_bore(folder, taught, seed):
    states = {}
    for line in (folder / 'robot.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if (np.max(abs(np.array(row['q']) - taught['q_rad'])) < .001
                and abs(row['gripper_width_m'] - taught['gripper_width_m']) < .002):
            states[row['t_ms']] = row
    points = []
    for stamp in sorted(states):
        path = folder / 'wrist_camera' / f'{stamp}.jpg'
        if path.is_file():
            points.append(hole_center(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), seed))
        if len(points) == 19:
            break
    if len(points) != 19 or np.max(np.ptp(points, axis=0)) > 2:
        raise ValueError('missing or unstable open-gripper reference')
    return np.median(points, axis=0)


def relocation(station, taught, reference, z, *, bore=None):
    """Compare a translated taught pose with an independent wrist observation. No commands."""
    cal = reference['calibration']
    info = station.describe()
    if not (info['robot_id'] == taught['robot_id'] == cal['robot']
            and info['control_site'] == taught['control_site'] and cal['q'] == taught['q_rad']
            and cal['z'] == z):
        raise ValueError('station, taught pose or stack height differs from reference')
    state = station.read()
    if not station.call('station.stationary') or state['fault'] or state['protective_stop']:
        raise RuntimeError('requires stationary, fault-free arm')
    names = [CAMERA, 'wrist_camera']
    last = np.full(2, -np.inf)
    offsets, wrist_xy = [], []
    for _ in range(21):
        frames = station.call('station.capture_fresh', names, warmup=1)
        stamps = np.array([frames[n]['t'] for n in names])
        if not (np.all(stamps > last) and np.ptp(stamps) <= .1):
            raise ValueError('stale or unsynchronised relocation frames')
        last = stamps
        scene, wrist = (frames[n] for n in names)
        if not (np.array_equal(scene['K'], cal['K']) and np.array_equal(scene['T_world_optical'], cal['T'])):
            raise ValueError('external calibration changed')
        offsets.append(scene_translation(scene, reference['uv'], z))
        uv = centroid(wrist['rgb'], wrist=True)
        K, T = wrist['K'], wrist['T_world_optical']
        if bore is None:
            wrist_xy.append(plane_xy(uv[None], K, T, z)[0])
        else:
            small = cv2.resize(wrist['rgb'], (320, 240), interpolation=cv2.INTER_AREA)
            current = hole_center(small, (uv - .5) / 2)
            old_T = np.array(taught['T_world_control']) @ np.linalg.inv(state['T_world_control']) @ T
            wrist_xy.append(plane_xy(current[None], K, T, z)[0] - plane_xy(bore[None], K, old_T, z)[0])
    if not np.max(abs(station.read()['q'] - state['q'])) < .001:
        raise ValueError('arm moved during capture')
    offset = np.median(offsets, axis=0)
    observed = np.median(wrist_xy, axis=0)
    jitter = max(np.linalg.norm(offsets - offset, axis=1).max(),
                 np.linalg.norm(wrist_xy - observed, axis=1).max())
    target = np.array(taught['T_world_control'], dtype=float)
    target[:2, 3] += offset
    # Compare the target-plane intersection of the jaw axis, not the TCP above it.
    axis = target[:3, 2]
    if not axis[2] < -.98:
        raise ValueError('requires a downward taught pose')
    center = target[:2, 3] + axis[:2] * ((z - target[2, 3]) / axis[2])
    disagreement = np.linalg.norm((center if bore is None else offset) - observed)
    print('external translation mm', (offset*1000).round(2),
          'wrist XY mm' if bore is None else 'wrist translation mm', (observed*1000).round(2))
    print(f'max jitter {jitter*1000:.3f} mm, disagreement {disagreement*1000:.3f} mm')
    if not (np.linalg.norm(offset) <= .10 and jitter <= .001 and disagreement <= .002):
        raise ValueError('relocation outside measurement limits; no motion')
    hover = target.copy()
    hover[2, 3] += .080
    above = state['T_world_control'].copy()
    above[2, 3] = max(above[2, 3], hover[2, 3])
    lift = target.copy()
    lift[2, 3] += .010
    seed = state['q']
    for goal in (above, hover, target, lift):
        result, = station.reachable([goal], line=True, start=seed)
        if not result['ok']:
            raise ValueError(f"relocation path refused: {result['why']}")
        seed = result['joints']
    print('Geometric path check only; no motion or gripper commands.')


def benchmark(station, taught, reference, z):
    info = station.describe()
    if info['robot_id'] != taught['robot_id'] or info['control_site'] != taught['control_site']:
        raise ValueError('wrong station or TCP')
    q = np.asarray(taught['q_rad'])
    pose = np.asarray(taught['T_world_control'])
    last = -np.inf
    uv = []
    calibration = None
    for i in range(11 if reference is None else 10):
        state = station.read()
        if not (np.max(abs(state['q'] - q)) < .001 and state['gripper_measured']
                and abs(state['gripper_width'] - taught['gripper_width_m']) < .002):
            raise ValueError('arm or gripper differs from taught reference')
        batch = []
        for _ in range(7):
            frame = fresh_frame(station, last)
            last = frame['t']
            K, T = np.asarray(frame['K']), np.asarray(frame['T_world_optical'])
            current = dict(K=K.tolist(), T=T.tolist(), robot=info['robot_id'], q=q.tolist(), z=z)
            if calibration is None:
                calibration = current if reference is None else reference['calibration']
            if current != calibration:
                raise ValueError('reference calibration, pose or plane changed')
            batch.append(centroid(frame['rgb'], reference_uv=None if reference is None else reference['uv']))
        if i == 0 and reference is None:
            reference = dict(calibration=calibration, uv=np.median(batch, axis=0).tolist())
        else:
            uv.append(batch)

    pixels = np.asarray(uv)
    centers = np.median(pixels, axis=1)
    xy = plane_xy(np.vstack([reference['uv'], centers]), K, T, z)
    delta = xy[1:] - xy[0]
    error = np.linalg.norm(delta, axis=1) * 1000
    print('reference uv:', np.round(reference['uv'], 3))
    print('10 x 7 frames: median XY offset mm', np.round(np.median(delta, axis=0) * 1000, 3),
          'radial P50/P95/max mm', np.round(np.percentile(error, [50, 95, 100]), 3))
    if not np.max(error) <= 2:
        raise ValueError('outside 2 mm local comparison window')
    model = station.control_pose(q)
    print('FK minus taught TCP mm', np.round((model - pose)[:3, 3] * 1000, 3))
    residuals = []
    relative = []
    for offset in delta:
        target = pose.copy()
        target[:2, 3] += offset
        result, = station.reachable([target], start=q, line=True)
        if not result['ok']:
            raise ValueError(f"line refused: {result['why']}")
        predicted = station.control_pose(result['joints'])
        residuals.append(np.linalg.norm(predicted[:3, 3] - target[:3, 3]))
        relative.append(np.linalg.norm((predicted - model)[:3, 3] - (target - pose)[:3, 3]))
    print(f'10 lines checked, max IK/FK position residual {max(residuals)*1000:.3f} mm (no motion)')
    print(f'max predicted relative displacement error {max(relative)*1000:.3f} mm')
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('taught', type=Path)
    parser.add_argument('--url', default=os.getenv('ROBOT_STATION_URL', 'http://127.0.0.1:8770'))
    parser.add_argument('--token-file')
    parser.add_argument('--top-mm', required=True, type=float)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record', type=Path)
    mode.add_argument('--compare', type=Path)
    mode.add_argument('--relocate', type=Path, help='read-only dual-camera check after moving the block')
    parser.add_argument('--recording', type=Path, help='open-gripper taught minute for wrist comparison')
    parser.add_argument('--bore-uv', nargs=2, type=int, help='approximate hole center in 320x240 recording')
    args = parser.parse_args()
    if bool(args.recording) != bool(args.bore_uv) or (args.recording and not args.relocate):
        parser.error('--recording and --bore-uv require each other and --relocate')
    if not 30 <= args.top_mm <= 120:
        parser.error('expected estimated stack top world Z in mm (30-120)')
    taught = json.loads(args.taught.read_text(encoding='utf-8'))
    reference = json.loads(args.compare.read_text(encoding='utf-8')) if args.compare else None
    with StationClient(args.url, token_file=args.token_file) as station:
        if args.relocate:
            bore = recorded_bore(args.recording, taught, args.bore_uv) if args.recording else None
            relocation(station, taught, json.loads(args.relocate.read_text(encoding='utf-8')),
                       args.top_mm / 1000, bore=bore)
            return
        result = benchmark(station, taught, reference, args.top_mm / 1000)
    if args.record:
        with args.record.open('x', encoding='utf-8') as out:
            json.dump(result, out, indent=2)


if __name__ == '__main__':
    main()
