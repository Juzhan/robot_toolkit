"""UR5e: measure a single small nut on a flat red block; optionally pinch and test-lift."""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from robot_toolkit.agent.blocks import jaw_heading, pose, tool_rotation
from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.perception.color_object import color_mask


CAMERAS = ('wrist_camera', 'external_camera')
RED = (((0, 115, 60), (7, 255, 255)), ((170, 115, 60), (179, 255, 255)))


def _compact(contour, size_px):
    _, _, w, h = cv2.boundingRect(contour)
    if not (size_px[0] <= min(w, h) and max(w, h) <= min(size_px[1], 1.6 * min(w, h))):
        return False
    _, radius = cv2.minEnclosingCircle(contour)
    return cv2.contourArea(contour) > 0.55 * np.pi * radius**2


def nut_contour(mask, *, reference_uv=None, size_px=(5, 32)):
    """Require a single compact hole surrounded by a sufficiently large red component.

    A nut close to the block edge can leak into the background through the bright edge
    highlight; then the non-red blobs inside the block's eroded convex hull are used instead.
    """
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    parents = []
    for i, contour in enumerate(contours):
        parent = tree[0, i, 3]
        if parent < 0:
            if cv2.contourArea(contour) >= 1000 and (reference_uv is None or cv2.pointPolygonTest(
                    contour, tuple(float(x) for x in reference_uv), False) >= 0):
                parents.append(contour)
            continue
        if cv2.contourArea(contours[parent]) < 1000:
            continue
        if reference_uv is not None:
            u, v = reference_uv
            if cv2.pointPolygonTest(contours[parent], (float(u), float(v)), False) < 0:
                continue
        if _compact(contour, size_px):
            candidates.append(contour)
    if not candidates:
        for parent in parents:
            hull = np.zeros_like(mask)
            cv2.fillConvexPoly(hull, cv2.convexHull(parent), 255)
            hull = cv2.erode(hull, np.ones((7, 7), np.uint8))
            inside = cv2.bitwise_and(hull, cv2.bitwise_not(mask))
            blobs, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates += [blob for blob in blobs if _compact(blob, size_px)]
    if len(candidates) != 1:
        raise ValueError(f'expected one nut candidate on red, found {len(candidates)}')
    return candidates[0]


def observe(frame):
    """Find an enclosed desaturated spot and measure the surrounding red surface, not metal."""
    mask = color_mask(frame['rgb'], RED, open_kernel_px=0)
    (x, y), radius = cv2.minEnclosingCircle(nut_contour(mask))
    v, u = np.ogrid[:mask.shape[0], :mask.shape[1]]
    distance = np.hypot(u - x, v - y)
    ring = (distance > radius + 1) & (distance <= radius + 7)
    depth = frame['depth_m']
    valid = ring & (mask > 0) & np.isfinite(depth) & (depth > 0)
    if valid.sum() < 0.8 * ring.sum():
        raise ValueError('insufficient red surface or depth around nut')
    T = np.asarray(frame['T_world_optical'], float)
    inv = np.linalg.inv(frame['K'])
    rays = T[:3, :3] @ inv
    rows, cols = np.nonzero(valid)
    heights = T[2, 3] + depth[valid] * (rays[2] @ np.stack((cols, rows, np.ones(len(rows)))))
    ray = rays @ [x, y, 1.]
    if not np.isfinite(T).all() or not np.isfinite(ray).all() or ray[2] >= -0.5:
        raise ValueError('invalid camera pose or grazing angle')
    return np.array([x, y, *T[:3, 3], *ray, np.median(heights),
                     np.ptp(np.percentile(heights, [10, 90]))])


def measure(station, top_m=None):
    samples = []
    last = np.full(2, -np.inf)
    for _ in range(7):
        frames = station.capture(list(CAMERAS), fresh=True)
        stamps = np.array([frames[name]['t'] for name in CAMERAS])
        if not np.all(stamps > last) or np.ptp(stamps) > 0.15:
            raise ValueError('stale or unsynchronised frames')
        last = stamps
        samples.append([observe(frames[name]) for name in CAMERAS])
    data = np.array(samples)
    origin, ray = data[:, :, 2:5], data[:, :, 5:8]
    z = data[:, :, 8] if top_m is None else top_m
    points = origin + ray * ((z - origin[:, :, 2]) / ray[:, :, 2])[:, :, None]
    points[:, :, 2] = data[:, :, 8]
    median = np.median(points, axis=0)
    jitter = np.linalg.norm(points - median, axis=2).max(axis=0)
    spread = data[:, :, 9].max(axis=0)
    for i, name in enumerate(CAMERAS):
        print(name, 'uv', np.median(data[:, i, :2], axis=0).round(1),
              'XY/support-Z mm', (median[i] * 1000).round(2),
              f'max deviation {jitter[i]*1000:.2f} mm, surface P90-P10 {spread[i]*1000:.2f} mm')
    delta = median[0] - median[1]
    print(f'camera disagreement: XY {np.linalg.norm(delta[:2])*1000:.2f} mm, Z {abs(delta[2])*1000:.2f} mm')
    if not (np.isfinite(data).all() and jitter.max() <= .0015 and spread.max() <= .004
            and np.linalg.norm(delta[:2]) <= .002 and abs(delta[2]) <= .002):
        raise ValueError('precision check failed; verify registration and support plane')
    return median


def checked(receipt):
    if not receipt['accepted'] or receipt['outcome'] != 'completed' or receipt['requires_operator']:
        diagnostics = receipt['diagnostics']
        detail = diagnostics.get('error') or diagnostics.get('gripper_error') or diagnostics.get('blocked_reason')
        raise RuntimeError(f"station did not complete command: {receipt['reason']}"
                           f" (outcome={receipt['outcome']}, stop_confirmed={receipt['stop_confirmed']}, "
                           f"requires_operator={receipt['requires_operator']})"
                           + (f': {detail}' if detail else ''))


def trial(station, dimensions, execute):
    info = station.describe()
    if (info['robot_id'] != 'ur5e-lab' or '2F-85' not in info['control_site']
            or '0.1488' not in info['control_site'] or info['gripper']['max_width_m'] != .085):
        raise ValueError('requires the calibrated UR5e lab station with Robotiq 2F-85')
    start = station.read()
    if dimensions is None:
        measure(station)
        return
    support, height, width = np.asarray(dimensions) / 1000
    if not (.03 <= support <= .10 and .005 <= height <= .012 and .006 <= width <= .016):
        raise ValueError('expected block top Z 30-100, nut height 5-12, across flats 6-16 mm')
    estimates = measure(station, support + height)
    if np.max(abs(estimates[:, 2] - support)) > .0015:
        raise ValueError('measured block top disagrees with supplied world Z')
    xy = estimates[:, :2].mean(axis=0)
    here = start['T_world_control']
    if np.linalg.norm(here[:2, 3] - xy) > .12 or not .18 <= here[2, 3] - support <= .4:
        raise ValueError('start high over the red block, within 120 mm horizontally')
    yaw = jaw_heading(here[:3, :3])
    rotation = tool_rotation([0, 0, -1], [np.cos(yaw), np.sin(yaw), 0])
    # Use the closed-finger guard envelope, not the shorter open-finger extension.
    pinch = pose([*xy, support + .030 + .001], rotation)
    hover = pose([*xy, support + .12], rotation)
    lift = pose([*xy, pinch[2, 3] + .010], rotation)
    seed = start['q']
    for target in (hover, pinch, lift):
        result, = station.reachable([target], line=True, start=seed)
        if not result['ok']:
            raise ValueError(f"line refused: {result['why']}")
        seed = result['joints']
    print('line checks passed; pinch TCP mm:', (pinch[:3, 3] * 1000).round(2))
    if not execute:
        return
    state = station.read()
    if not (info['execute'] and not state['protective_stop'] and not state['fault']
            and state['gripper_measured'] and state['gripper_width'] >= .075
            and np.max(abs(state['q'] - start['q'])) < .001):
        raise ValueError('requires stationary arm, open measured gripper and execution enabled')
    for target in (hover, pinch, lift):
        checked(station.move_line(target, speed=.08, accel=.16))
        state = station.read()
        actual = state['T_world_control']
        if not (np.linalg.norm(actual[:3, 3] - target[:3, 3]) <= .0008
                and np.linalg.norm(actual[:3, :3] - rotation) <= .01):
            raise RuntimeError('pose outside precision tolerance; inspect before continuing')
        if target is hover:
            opening = width + .012
            checked(station.gripper(opening / .085))
            state = station.read()
            if not (state['gripper_measured'] and abs(state['gripper_width'] - opening) <= .003):
                raise RuntimeError('pre-grasp opening not confirmed')
            # Reject a shifted or occluded target before committing to the final descent.
            spot = observe(station.capture(['external_camera'], fresh=True)['external_camera'])
            point = spot[2:5] + spot[5:8] * ((support + height - spot[4]) / spot[7])
            if not (np.linalg.norm(point[:2] - xy) <= .002 and abs(spot[8] - support) <= .0015
                    and spot[9] <= .004):
                raise RuntimeError('target no longer confirmed at hover')
            continue
        if target is pinch:
            checked(station.gripper(0.0))
            state = station.read()
        if not (state['gripper_measured'] and width - .002 <= state['gripper_width'] <= width * 1.16 + .001):
            raise RuntimeError('unexpected grasp width; stopped for operator inspection')
    print('10 mm lift completed; width consistent with nut. Inspect visually; gripper remains closed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=os.getenv('ROBOT_STATION_URL', 'http://127.0.0.1:8770'))
    parser.add_argument('--token-file')
    parser.add_argument('--mm', nargs=3, type=float, metavar=('BLOCK_TOP_Z', 'NUT_HEIGHT', 'ACROSS_FLATS'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute and not args.mm:
        parser.error('--execute requires measured --mm values')
    with StationClient(args.url, token_file=args.token_file) as station:
        try:
            trial(station, args.mm, args.execute)
        except (ValueError, RuntimeError) as exc:
            parser.exit(1, f'Stopped: {exc}\n')


if __name__ == '__main__':
    main()
