"""Read-only XY visual feedback replay on a planar wrist image, not a robot controller."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.examples.nut_repeatability import centroid, hole_center, plane_xy


def project(K, T, xy, z):
    p = K @ T[:3, :3].T @ (np.r_[xy, z] - T[:3, 3])
    if not p[2] > 0:
        raise ValueError('target behind camera')
    return p[:2] / p[2]


def replay(frame, target, z, rise, occluded, *, initial_xy=(0., 0.)):
    """Re-detect the bore after every virtual translation. Keep finger pixels camera-fixed."""
    K, initial = frame['K'], frame['T_world_optical']
    rgb = frame['rgb']
    T = initial.copy()
    T[2, 3] += rise
    goal = project(K, T, target, z)
    T[:2, 3] += initial_xy
    corners = np.array([[0., 0.], [639., 0.], [639., 479.], [0., 479.]])
    world = plane_xy(corners, K, initial, z)
    errors = []
    for _ in range(24):
        pixels = np.array([project(K, T, xy, z) for xy in world])
        transform = cv2.getPerspectiveTransform(corners.astype('float32'), pixels.astype('float32'))
        image = cv2.warpPerspective(rgb, transform, (640, 480))
        image[occluded] = rgb[occluded]
        try:
            center = centroid(image, wrist=True)
            small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
            uv = hole_center(small, (center - .5) / 2)
        except ValueError as exc:
            return goal, errors, str(exc)
        x, y = np.rint(uv).astype(int)
        if occluded[y-10:y+11, x-10:x+11].any():
            return goal, errors, 'finger overlap'
        error = np.linalg.norm(uv - goal)
        errors.append(float(error))
        if error <= 2:
            return goal, errors, 'within simulated tolerance'
        current, desired = plane_xy(np.array([uv, goal]), K, T, z)
        T[:2, 3] += .5 * (current - desired)
    return goal, errors, 'iteration limit'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('taught', type=Path)
    parser.add_argument('--reference-px', nargs=2, type=float, required=True,
                        help='measured full-resolution wrist bore center at the taught pose')
    parser.add_argument('--token-file', required=True)
    parser.add_argument('--open-view', action='store_true',
                        help='replay virtual XY offsets around the open-gripper reference')
    args = parser.parse_args()
    taught = json.loads(args.taught.read_text(encoding='utf-8'))
    bore = np.asarray(args.reference_px)
    if not (0 <= bore[0] < 640 and 0 <= bore[1] < 480):
        parser.error('reference outside 640x480 image')
    with StationClient('http://127.0.0.1:8770', token_file=args.token_file) as station:
        state = station.read()
        width = .084 if args.open_view else .014
        if not (station.call('station.stationary') and state['gripper_measured']
                and abs(state['gripper_width'] - width) < .001):
            raise ValueError('replay mask requires a stationary arm and matching gripper width')
        if args.open_view and not np.max(abs(state['q'] - taught['q_rad'])) < .001:
            raise ValueError('open-view replay requires the aligned reference pose')
        frame = station.capture(['wrist_camera'])['wrist_camera']
        end = station.read()
        if not (np.max(abs(end['q'] - state['q'])) < .001 and end['gripper_measured']
                and abs(end['gripper_width'] - width) < .001):
            raise ValueError('arm or gripper moved during capture')
    rgb = frame['rgb']
    if rgb.shape != (480, 640, 3):
        raise ValueError('expected 640x480 wrist view')
    # Conservative finger boxes for the two measured views of this fixture.
    mask = np.zeros(rgb.shape[:2], bool)
    if args.open_view:
        mask[442:, 218:272] = True
        mask[442:, 614:] = True
    else:
        mask[428:, 397:516] = True
    old = np.array(taught['T_world_control']) @ np.linalg.inv(state['T_world_control']) @ frame['T_world_optical']
    for z in (.062, .066, .070, .074):
        target = plane_xy(bore[None], frame['K'], old, z)[0]
        if args.open_view:
            for rise in (0., .04):
                for dx, dy in ((-10, 0), (10, 0), (0, -10), (0, 10)):
                    goal, errors, reason = replay(frame, target, z, rise, mask,
                                                  initial_xy=np.array([dx, dy]) / 1000)
                    print(f'plane {z*1000:.0f} rise {rise*1000:.0f} offset {dx},{dy} mm, '
                          f'goal {goal.round(1)}, errors px {np.round(errors, 2)}, {reason}')
            continue
        for rise, fixed in ((0., False), (0., True), (.04, True), (.08, True)):
            goal, errors, reason = replay(frame, target, z, rise, mask & fixed)
            print(f'virtual Z plane {z*1000:.0f} mm, rise {rise*1000:.0f} mm, '
                  f'fixed mask {fixed}, goal {goal.round(1)}, errors px {np.round(errors, 2)}, {reason}')


if __name__ == '__main__':
    main()
