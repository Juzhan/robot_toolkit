import struct

import numpy as np
import pytest

from robot_toolkit.examples.piper_can_regression import decode_capture, path_distances, wrist_ripple


def test_segment_distance_includes_reversals_and_holds():
    ref = [[0, 0], [0, 0], [2, 0], [0, 0]]
    np.testing.assert_allclose(path_distances([[1, 1], [3, 0], [1, 0]], ref), [1, 1, 0])


def test_can_targets_checked_on_every_joint(tmp_path):
    log = tmp_path / 'bus.csv'
    log.write_text(''.join(f'{i},{key:x},{struct.pack(">ii", 0, -1000).hex()},0\n'
                           for i in range(7) for key in range(0x155, 0x158)))
    path = np.deg2rad(np.tile([0, -1], (2, 3)))
    stamps, _ = decode_capture(log, path)
    np.testing.assert_equal(stamps, [5, 6])
    path[1, 5] = 0
    with pytest.raises(ValueError, match='differ'):
        decode_capture(log, path)
    with pytest.raises(ValueError, match='number'):
        decode_capture(log, path[:1])


def test_wrist_band_and_missing_feedback():
    pytest.importorskip('scipy')
    t = np.arange(400) / 100
    frames = {0x254 + j: np.column_stack([t, 100 * np.sin(2 * np.pi * freq * t)])
              for j, freq in enumerate([1, 20, 30])}
    values = wrist_ripple(frames, 0, 4)
    assert values[0] < 1
    np.testing.assert_allclose(values[1:], 70.71, atol=2)
    frames[0x255] = np.delete(frames[0x255], [50, 51, 52], axis=0)
    with pytest.raises(ValueError, match='incomplete'):
        wrist_ripple(frames, 0, 4)
