"""Depth-only coverage diagnostics, no station or hardware required."""
import numpy as np
import pytest

from robot_toolkit.examples.piper_depth_check import measure


def test_missing_depth_is_not_clearance():
    K = np.array([[1000., 0, 60], [0, 1000., 60], [0, 0, 1.]])
    depth = np.ones((3, 121, 121))
    depth[1, :, 60:] = np.nan
    depth[2] = 0
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = 1.
    full, half, empty = measure(depth, K, camera, np.eye(4), [0., 0.], 40., [0., 0., 50.])
    assert full['ring_bins_of_72'] == 72
    assert full['nearest_to_estimated_tip_mm'] == pytest.approx(50.)
    assert full['surface_z_mm_p05_p50_p95'] == pytest.approx([0.] * 3)
    assert half['ring_bins_of_72'] == 36
    assert empty['ring_bins_of_72'] == 0
    assert empty['surface_z_mm_p05_p50_p95'] is None
    assert empty['nearest_to_estimated_tip_mm'] is None
