"""Measure a station_aruco_servo velocity-IBVS log: loop health, latency, jumps, overshoot.

    python analyze_servo_log.py outputs/run.jsonl [more.jsonl ...]

Everything is computed from the client log (status records carry the capture-time joints,
the commanded joint velocity, camera/marker world positions and the stream summary), so
it works for any arm served by a station. See TUNING.md for how to read the numbers.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

CYCLE = ('tracking', 'holding', 'lost')


def load(path):
    return [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]


def settings_of(records):
    return next((r.get('settings') for r in records if r.get('status') == 'runtime'), {}) or {}


def loop_health(records):
    rows = [r for r in records if r.get('status') in CYCLE + ('unready',)]
    good = [r for r in rows if r['status'] in ('tracking', 'holding')]
    span = rows[-1]['t'] - rows[0]['t'] if len(rows) > 1 else float('nan')
    stop = next((r.get('summary') or {} for r in records if r.get('status') == 'stopped'), {})
    stream = stop.get('stream') or {}
    out = {
        'client_hz': round(len(rows) / span, 1),
        'usable_hz': round(len(good) / span, 1),
        'statuses': dict(collections.Counter(r['status'] for r in rows)),
        'unready': dict(collections.Counter(r.get('reason') for r in rows if r['status'] == 'unready')),
        'station_send_hz': None if stream.get('actual_send_hz') is None else round(stream['actual_send_hz'], 1),
        'max_tracking_error_rad': stop.get('max_tracking_error_rad'),
        'stop_confirmed': stop.get('stop_confirmed'),
    }
    for key in ('observation_ms', 'image_age_s'):
        values = np.array([r[key] for r in good if isinstance(r.get(key), (int, float))])
        if len(values):
            scale = 1000. if key.endswith('_s') else 1.
            out[key.replace('_s', '_ms') if key.endswith('_s') else key] = \
                np.round(np.percentile(values * scale, [50, 95]), 1).tolist()
    return out


def latency_ms(records):
    """Command -> measured joint motion, and its split at the station's Ruckig reference."""
    settings = settings_of(records)
    rows = [r for r in records if r.get('status') in ('tracking', 'holding') and r.get('velocity') is not None]
    if len(rows) < 30:
        return {}
    t = np.array([r['t'] for r in rows])
    capture = np.array([r['frame_t'] for r in rows])
    command = np.array([r['velocity'] for r in rows])
    q = np.array([r['q'] for r in rows])
    dt = 1. / float(settings.get('servo_rate_hz') or 125.)
    grid = np.arange(t[0], t[-1], dt)
    inside = (grid > capture[0] + .05) & (grid < capture[-1] - .05)
    measured = np.gradient(np.stack([np.interp(grid, capture, q[:, j]) for j in range(q.shape[1])], 1),
                           grid, axis=0)
    issued = np.stack([np.interp(grid, t, command[:, j]) for j in range(q.shape[1])], 1)

    def lag(a, b):
        lags = np.arange(0., .25, .004)
        cost = [np.sum((np.stack([np.interp(grid[inside] - shift, grid, a[:, j])
                                  for j in range(a.shape[1])], 1) - b[inside]) ** 2) for shift in lags]
        return round(float(lags[int(np.argmin(cost))]) * 1000.)

    out = {'command_to_motion': lag(issued, measured)}
    try:
        from robot_toolkit.core.reference import VelocityReference

        speed = float(settings.get('max_joint_speed') or 1.)
        generator = VelocityReference(q[0], dt=dt, speed=speed,
                                      acceleration=float(settings.get('max_joint_accel') or 4.),
                                      jerk=float(settings.get('max_joint_jerk') or 30.),
                                      lower=-100., upper=100.)
        reference, index = [], 0
        for now in grid:
            while index + 1 < len(t) and t[index + 1] <= now:
                index += 1
            fresh = now - t[index] <= .2
            generator.step(np.clip(command[index], -speed, speed) if fresh else np.zeros(q.shape[1]))
            reference.append(generator.v.copy())
        reference = np.array(reference)
        out['command_to_reference'] = lag(issued, reference)
        out['reference_to_motion'] = lag(reference, measured)
    except Exception:  # noqa: BLE001 - the split is optional (needs ruckig)
        pass
    return out


def jumps(records):
    """Feedforward dropouts and commanded joint acceleration (what you hear as lurches)."""
    rows = [r for r in records if r.get('status') in ('tracking', 'holding')]
    if len(rows) < 3:
        return {}
    t = np.array([r['t'] for r in rows])
    velocity = np.array([r['velocity'] for r in rows])
    feedforward = np.array([np.linalg.norm(r.get('marker_ff_mps') or [0.]) for r in rows])
    accel = np.abs(np.diff(velocity, axis=0)).max(1) / np.maximum(np.diff(t), 1e-3)
    drops = sum(1 for i in range(1, len(rows) - 1)
                if feedforward[i] < .01 and feedforward[i - 1] > .1 and feedforward[i + 1] > .1)
    return {'feedforward_dropouts': drops, 'marker_speed_max_mps': round(float(feedforward.max()), 2),
            'command_accel_p99_max': np.round([np.percentile(accel, 99), accel.max()], 1).tolist()}


def reversals(records, swing_m=.03):
    """How far the camera passes the marker's turning points (+ = past it) and how late it turns."""
    rows = [r for r in records if r.get('marker_world') and r.get('camera_world')]
    if len(rows) < 30:
        return {}
    t = np.array([r['frame_t'] for r in rows])
    marker = np.array([r['marker_world'] for r in rows])
    camera = np.array([r['camera_world'] for r in rows])
    holding = np.array([r['status'] == 'holding' for r in rows])
    axis = np.linalg.svd(marker - marker.mean(axis=0), full_matrices=False)[2][0]
    offset = np.median(((camera - marker) @ axis)[holding]) if holding.any() else 0.
    m, c = marker @ axis, camera @ axis - offset
    passes, delays = [], []
    for i in range(len(t)):
        for sign in (1., -1.):
            near = (t > t[i] - .25) & (t < t[i] + .25)
            if sign * m[i] < (sign * m[near]).max():
                continue
            wide = (t > t[i] - .6) & (t < t[i] + .6)
            if sign * m[i] - (sign * m[wide]).min() < swing_m:
                continue
            after = np.where((t > t[i] - .1) & (t < t[i] + .6))[0]
            k = after[np.argmax(sign * c[after])]
            passes.append(sign * (c[k] - m[i]) * 1000.)
            delays.append(t[k] - t[i])
    if not passes:
        return {'reversals': 0, 'marker_range_mm': round(float(np.ptp(marker @ axis)) * 1000.)}
    return {'reversals': len(passes), 'marker_range_mm': round(float(np.ptp(marker @ axis)) * 1000.),
            'pass_turn_point_mm_median_max': [round(float(np.median(passes))), round(float(max(passes)))],
            'turn_lag_s_median': round(float(np.median(delays)), 2)}


def analyse(path):
    records = load(path)
    return {'loop': loop_health(records), 'latency_ms': latency_ms(records),
            'jumps': jumps(records), 'reversals': reversals(records)}


def main(argv=None):
    for path in (argv if argv is not None else sys.argv[1:]):
        print(f'== {Path(path).name}')
        for section, values in analyse(path).items():
            print(f'  {section:11s} ' + ', '.join(f'{k}={v}' for k, v in values.items()))


if __name__ == '__main__':
    main()
