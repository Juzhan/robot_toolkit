"""Wrist-only nut tracking. Image observations and virtual replay only, no robot commands."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.examples.nut_repeatability import centroid, hole_center
from robot_toolkit.examples.nut_scale_check import calibrate, projected_lines
from robot_toolkit.examples.nut_visual_replay import replay


def reference_pixel(reference, cal, z, frame):
    K, taught = cal['K'], cal['T']
    current = frame['T_world_optical']
    if not (np.array_equal(frame['K'], K) and np.linalg.norm(
            current[:3, :3] - taught[:3, :3]) < .005):
        raise ValueError('wrist intrinsics or orientation changed')
    b, s = projected_lines(reference['live_bore_uv'], taught[None, :3, 3],
                           K, taught[:3, :3], cal['dist'])
    # Follow the camera's XY translation, not the old world position of the nut.
    xy = (b + s*z)[0] + current[:2, 3] - taught[:2, 3]
    point = current[:3, :3].T @ (np.r_[xy, z] - current[:3, 3])
    if not point[2] > 0:
        raise ValueError('reference behind camera')
    pixels, _ = cv2.projectPoints(point, np.zeros(3), np.zeros(3), K, cal['dist'])
    goal = pixels.reshape(2)
    if not (15 <= goal[0] < 625 and 15 <= goal[1] < 465):
        raise ValueError('reference too close to image edge')
    return goal


class BoreTracker:
    def __init__(self):
        self.last = None
        self.hits = 0
        self.locked = False

    def observe(self, rgb, stamp, goal):
        if not np.isfinite(stamp) or (self.last is not None and stamp <= self.last):
            raise ValueError('stale wrist frame')
        if self.last is not None and stamp - self.last > .2:
            self.hits = 0
            self.locked = False
        self.last = stamp
        if rgb.shape != (480, 640, 3):
            raise ValueError('expected 640x480 wrist stream')
        try:
            seed = centroid(rgb, wrist=True)
            small = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
            center = hole_center(small, (seed - .5) / 2)
        except ValueError as exc:
            self.hits = 0
            self.locked = False
            return f'lost: {exc}', None
        error = np.linalg.norm(center - goal)
        self.hits = self.hits + 1 if error <= 2 else 0
        self.locked = error < 4 if self.locked else self.hits >= 3
        return 'aligned' if self.locked else 'tracking', center


def track(station, reference, cal, seconds, output):
    z, errors = calibrate(cal['samples'], cal['K'], cal['T'], cal['tcp'], cal['dist'])
    aligned = reference['aligned']
    info = station.describe()
    if not (max(errors) <= .001 and info['robot_id'] == aligned['robot_id']
            and info['control_site'] == aligned['control_site']
            and np.array_equal(cal['tcp'], aligned['T_world_control'])
            and np.array_equal(cal['T'], aligned['cameras']['wrist_camera']['T'])
            and np.array_equal(cal['dist'], station.camera_extrinsics('wrist_camera')['distortion'])):
        raise ValueError('incompatible reference or calibration')
    tracker = BoreTracker()
    start = report = time.perf_counter()
    count = lost = 0
    while True:
        frame = station.call('station.capture_fresh', ['wrist_camera'], warmup=1, timeout_s=1.)['wrist_camera']
        goal = reference_pixel(reference, cal, z, frame)
        status, center = tracker.observe(frame['rgb'], frame['t'], goal)
        count += 1
        lost += center is None
        now = time.perf_counter()
        if now >= report or now - start >= seconds:
            detail = '' if center is None else f' uv={center.round(1)} error_px={(center-goal).round(1)}'
            print(f'{status} goal={goal.round(1)}{detail}', flush=True)
            report = now + .5
        if now - start >= seconds:
            break
    print(f'{count} frames, {lost} lost, {count/(now-start):.1f} processed fps')
    if output:
        image = cv2.cvtColor(frame['rgb'], cv2.COLOR_RGB2BGR)
        dest = tuple(np.rint(goal).astype(int))
        cv2.drawMarker(image, dest, (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
        if center is not None:
            src = tuple(np.rint(center).astype(int))
            cv2.circle(image, src, 18, (0, 255, 0), 2)
            cv2.arrowedLine(image, src, dest, (0, 255, 255), 1)
        cv2.putText(image, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 2)
        if not cv2.imwrite(str(output), image):
            raise OSError(f'cannot save {output}')
    if center is None:
        raise RuntimeError(status)
    state = station.read()
    if state['gripper_measured'] and abs(state['gripper_width'] - .084) < .001:
        # Keep replay and goal in the same undistorted pinhole coordinates.
        K = cal['K']
        undistorted = cv2.undistort(frame['rgb'], K, cal['dist'])
        T = frame['T_world_optical']
        b, s = projected_lines(goal, T[None, :3, 3], K, T[:3, :3], cal['dist'])
        mask = np.zeros((480, 640), bool)
        mask[435:, :275] = mask[435:, 600:] = True
        _, residuals, reason = replay(dict(frame, rgb=undistorted), (b + s*z)[0], z, 0., mask)
        print('Virtual replay only:', np.round(residuals, 2), reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--token-file')
    parser.add_argument('--seconds', type=float, default=5.)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        parser.error('duration must be in (0, 300] seconds')
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    with np.load(args.calibration) as cal, StationClient(
            'http://127.0.0.1:8770', token_file=args.token_file, timeout_s=3) as station:
        track(station, reference, cal, args.seconds, args.output)


if __name__ == '__main__':
    main()
