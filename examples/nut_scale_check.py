"""Read-only XY scale check using a stationary nut and parallel wrist translations."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from robot_toolkit.agent.station_client import StationClient
from robot_toolkit.examples.nut_repeatability import centroid, hole_center, plane_xy, scene_centroid


def projected_lines(uv, origins, K, rotation, distortion):
    pixels = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, distortion)[:, 0]
    rays = np.c_[pixels, np.ones(len(pixels))] @ rotation.T
    if not np.all(rays[:, 2] < -.5):
        raise ValueError('expected downward wrist rays')
    slope = rays[:, :2] / rays[:, 2:]
    return origins[:, :2] - slope * origins[:, 2:], slope


def fit_plane(intercept, slope):
    # For a fixed target, all XY = intercept + slope * z must intersect at one point.
    x = slope - slope.mean(axis=0)
    y = intercept - intercept.mean(axis=0)
    if not np.linalg.svd(x, compute_uv=False)[-1] > .02:
        raise ValueError('insufficient independent XY translations')
    z = -np.sum(x * y) / np.sum(x * x)
    if not .03 < z < .12:
        raise ValueError('implausible effective projection plane')
    return z, (intercept + slope * z).mean(axis=0)


def calibrate(samples, K, T, tcp, distortion):
    """One median [u,v,x,y,z] per settled pose. Leave out whole poses, not frames."""
    if (samples.ndim != 2 or samples.shape[1] != 5 or len(samples) < 5
            or not np.isfinite(samples).all() or np.ptp(samples[:, 4]) > .0005):
        raise ValueError('expected at least five settled, same-height views')
    origins = samples[:, 2:] + T[:3, 3] - tcp[:3, 3]
    b, s = projected_lines(samples[:, :2], origins, K, T[:3, :3], distortion)
    errors = []
    for i in range(len(samples)):
        keep = np.arange(len(samples)) != i
        z, predicted = fit_plane(b[keep], s[keep])
        errors.append(np.linalg.norm(b[i] + z * s[i] - predicted))
    z, _ = fit_plane(b, s)
    return z, np.array(errors)


def compare(cal, trial, reference):
    K, T = cal['K'], cal['T']
    cameras = reference['aligned']['cameras']
    wrist = cameras['wrist_camera']
    if not (np.array_equal(K, wrist['K']) and np.array_equal(T, wrist['T'])
            and np.array_equal(cal['tcp'], reference['aligned']['T_world_control'])):
        raise ValueError('reference and calibration differ')
    if not np.linalg.norm(trial['wrist'][:3, :3] - T[:3, :3]) < .001:
        raise ValueError('wrist orientation changed')
    z, errors = calibrate(cal['samples'], K, T, cal['tcp'], cal['dist'])
    print(f'Effective XY projection plane only: {z*1000:.2f} mm (not grasp height)')
    print('Held-out position errors mm:', (errors * 1000).round(3))
    if not max(errors) <= .001:
        raise ValueError('held-out error exceeds 1 mm')
    uv = trial['uv']
    ts = trial['ts']
    if not (uv.ndim == 2 and uv.shape[1] == 4 and len(uv) >= 21 and ts.shape == (len(uv), 2)
            and np.isfinite(uv).all() and np.all(np.diff(ts, axis=0) > 0)
            and np.max(np.ptp(ts, axis=1)) <= .1):
        raise ValueError('invalid paired observations')
    def wrist_xy(pixels, transform):
        b, s = projected_lines(pixels, transform[None, :3, 3], K, transform[:3, :3], cal['dist'])
        return b + s * z

    xy = wrist_xy(uv[:, 2:], trial['wrist']) - wrist_xy(reference['live_bore_uv'], T)
    ext = cameras['external_camera']
    scene = plane_xy(np.vstack([trial['external_uv'], uv[:, :2]]), np.array(ext['K']),
                     np.array(ext['T']), .066)
    wrist_delta = np.median(xy, axis=0)
    scene_delta = np.median(scene[1:] - scene[0], axis=0)
    if not (np.max(np.linalg.norm(xy - wrist_delta, axis=1)) <= .001
            and np.max(np.linalg.norm(scene[1:] - scene[0] - scene_delta, axis=1)) <= .001):
        raise ValueError('unstable or invalid observations')
    gap = np.linalg.norm(wrist_delta - scene_delta)
    print('Wrist / external displacement mm:', (wrist_delta*1000).round(2), (scene_delta*1000).round(2))
    print(f'Disagreement {gap*1000:.3f} mm; {"outside" if gap > .002 else "within"} 2 mm')
    return gap


def capture_trial(station, reference, external_uv):
    aligned = reference['aligned']
    cameras = aligned['cameras']
    info = station.describe()
    if info['robot_id'] != aligned['robot_id'] or info['control_site'] != aligned['control_site']:
        raise ValueError('wrong robot or control site')
    state = station.read()
    if not station.call('station.stationary'):
        raise ValueError('arm not stationary')
    points, stamps = [], []
    for _ in range(63):
        frames = station.call('station.capture_fresh', ['external_camera', 'wrist_camera'], warmup=1)
        scene, wrist = frames['external_camera'], frames['wrist_camera']
        if not (np.array_equal(scene['K'], cameras['external_camera']['K'])
                and np.array_equal(scene['T_world_optical'], cameras['external_camera']['T'])
                and np.array_equal(wrist['K'], cameras['wrist_camera']['K'])):
            raise ValueError('camera calibration changed')
        stamps.append([scene['t'], wrist['t']])
        image = wrist['rgb']
        uv = centroid(image, wrist=True)
        small = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
        bore = hole_center(small, (uv - .5) / 2)
        points.append([*scene_centroid(scene, external_uv, .066), *bore])
    if not (station.call('station.stationary') and np.max(abs(station.read()['q'] - state['q'])) < .001):
        raise ValueError('arm moved during measurement')
    return dict(uv=np.array(points), ts=np.array(stamps), wrist=wrist['T_world_optical'],
                external_uv=external_uv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('trial', type=Path, help='saved measurement (also supplies external reference for --live)')
    parser.add_argument('reference', type=Path)
    parser.add_argument('--live', action='store_true', help='measure again using the local Station, read-only')
    parser.add_argument('--token-file')
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    with np.load(args.calibration) as cal, np.load(args.trial) as saved:
        if args.live:
            with StationClient('http://127.0.0.1:8770', token_file=args.token_file) as station:
                trial = capture_trial(station, reference, saved['external_uv'])
        else:
            trial = saved
        gap = compare(cal, trial, reference)
        if gap > .002:
            raise SystemExit(2)


if __name__ == '__main__':
    main()
