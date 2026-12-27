"""Offline Piper X metrics for paired CAN captures. Never connects to hardware.

Input columns are kernel timestamp in seconds, hex ID, hex payload, flags.
Compare like-for-like motions with identical payload and controller mode.
Motor velocity ripple includes encoder noise and intended high frequencies.
"""
import csv
import struct
from pathlib import Path

import numpy as np


def path_distances(points, reference):
    """Shortest distance to the planned polyline, ignoring time lag."""
    points, reference = np.asarray(points, float), np.asarray(reference, float)
    if points.ndim != 2 or reference.ndim != 2 or len(reference) < 2:
        raise ValueError('expected a point array and at least two reference points')
    delta = np.diff(reference, axis=0)
    length_sq = np.maximum(1e-20, np.sum(delta**2, axis=1))
    result = []
    for start in range(0, len(points), 128):
        offset = points[start:start + 128, None] - reference[None, :-1]
        fraction = np.clip(np.sum(offset * delta, axis=2) / length_sq, 0, 1)
        result.extend(np.min(np.linalg.norm(offset - fraction[..., None] * delta, axis=2), axis=1))
    return np.asarray(result)


def decode_capture(filename, path, warmup=5, *, allow_post_hold=False):
    """Validate all six transmitted targets before attributing feedback to a plan."""
    frames = {}
    with Path(filename).open() as source:
        for stamp, identifier, payload, _ in csv.reader(source):
            key = int(identifier, 16)
            if 0x254 <= key <= 0x256:
                values = struct.unpack('>hhi', bytes.fromhex(payload))
            elif 0x155 <= key <= 0x157 or 0x2A5 <= key <= 0x2A7:
                values = struct.unpack('>ii', bytes.fromhex(payload))
            else:
                continue
            frames.setdefault(key, []).append((float(stamp), *values))
    frames = {key: np.asarray(rows) for key, rows in frames.items()}
    path = np.asarray(path, float)
    commands = [frames[key][warmup:] for key in range(0x155, 0x158)]
    # An explicit stationary hold after settling is outside the motion window.
    if allow_post_hold and all(len(a) == len(path) + 1 and a[-1, 0] - a[-2, 0] > .5 for a in commands):
        commands = [a[:-1] for a in commands]
    if any(len(a) != len(path) for a in commands):
        raise ValueError('unexpected number of CAN targets')
    targets = np.hstack([a[:, 1:] for a in commands]) * (np.pi / 180000)
    if not np.allclose(targets, path, rtol=0, atol=.000011):
        raise ValueError('CAN targets differ from the planned path')
    return commands[0][:, 0], frames


def wrist_ripple(frames, start, end):
    """8 Hz high-pass RMS of J4-J6 in mrad/s, with zero-phase filtering."""
    from scipy.signal import butter, sosfiltfilt

    result = []
    for key in range(0x254, 0x257):
        data = frames[key]
        data = data[(data[:, 0] >= start) & (data[:, 0] <= end)]
        gaps = np.diff(data[:, 0])
        if len(data) < 30 or np.min(gaps) <= 0 or np.max(gaps) >= .031:
            raise ValueError(f'incomplete wrist feedback on {key:#x}')
        sos = butter(3, 8, btype='high', fs=1 / np.median(gaps), output='sos')
        result.append(np.sqrt(np.mean(sosfiltfilt(sos, data[:, 1])**2)))
    return np.asarray(result)
