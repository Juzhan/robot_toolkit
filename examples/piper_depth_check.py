"""Read-only depth check for a stationary pen, using calibrated station cameras.

python -m robot_toolkit.examples.piper_depth_check --url http://127.0.0.1:8770
python -m robot_toolkit.examples.piper_depth_check --replay outputs/dark_depth_20261219

The pen offset is an estimate relative to the finger pads. This describes what
was observed, not whether a motion is safe. No RGB, device commands or mode changes.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(depth, K, T, control, center_mm, radius_mm, offset_mm):
    """Measure each frame separately. No hole filling or extrapolation."""
    depth = np.asarray(depth, float)
    if depth.ndim != 3 or not len(depth) or not np.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError('expected depth frames and a positive radius')
    rays = np.stack([*np.indices(depth.shape[1:])[::-1], np.ones(depth.shape[1:])], axis=-1)
    rays = rays @ np.linalg.inv(K).T @ T[:3, :3].T
    tip = control[:3, 3] * 1000 + control[:3, :3] @ offset_mm
    frames = []
    for z in depth:
        valid = np.isfinite(z) & (z > 0)
        points = (rays[valid] * z[valid, None] + T[:3, 3]) * 1000
        x, y = (points[:, :2] - center_mm).T
        r = np.hypot(x, y)
        local = points[r < radius_mm + 20, 2]
        ring = abs(r - radius_mm) <= 3
        bins = np.floor(np.mod(np.arctan2(y[ring], x[ring]), 2*np.pi) * 72 / (2*np.pi))
        frames.append(dict(valid_fraction=float(valid.mean()), ring_bins_of_72=len(np.unique(bins)),
                           surface_z_mm_p05_p50_p95=np.percentile(local, [5, 50, 95]).tolist()
                           if len(local) else None,
                           nearest_to_estimated_tip_mm=float(np.linalg.norm(points - tip, axis=1).min())
                           if len(points) else None))
    return frames


def capture(station, count):
    before = station.read()
    frames = [station.capture() for _ in range(count)]
    if np.max(abs(station.read()['q'] - before['q'])) > .001:
        raise ValueError('robot moved during depth capture')
    for name, first in frames[0].items():
        if first['T_world_optical'] is None or first['K'] is None:
            raise ValueError(f'{name} lacks calibration')
        if len(set(f[name]['t'] for f in frames)) != count:
            raise ValueError(f'{name} repeated timestamps')
        yield name, dict(K=first['K'], T=first['T_world_optical'], control=before['T_world_control'],
                         q=before['q'], z=np.stack([f[name]['depth_m'] for f in frames]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--replay', type=Path)
    source.add_argument('--url')
    parser.add_argument('--center-mm', type=float, nargs=2, default=[350., -25.])
    parser.add_argument('--radius-mm', type=float, default=40.)
    parser.add_argument('--offset-mm', type=float, nargs=3, default=[5., 3., 100.])
    args = parser.parse_args()
    if args.replay:
        data = {path.stem: dict(np.load(path, allow_pickle=False))
                for path in args.replay.glob('*_camera.npz')}
    else:
        from ..agent.station_client import StationClient
        station = StationClient(args.url)
        try:
            data = dict(capture(station, 8))
        finally:
            station.close()
    if not data:
        parser.error('no cameras found')
    result = {name: measure(d['z'], d['K'], d['T'], d['control'], args.center_mm,
                            args.radius_mm, args.offset_mm) for name, d in data.items()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
