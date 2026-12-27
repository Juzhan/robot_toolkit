import numpy as np
import pytest

from robot_toolkit.examples.piper_circle_preview import circle, fixed_wrist_knots


def test_fixed_wrist_follows_closed_tip_path_without_mutating_start():
    pytest.importorskip('scipy')
    points = circle([.35, -.025, .0735], .04)[:, :3, 3]
    start = np.r_[points[0], [.1, -.2, .3]]
    before = start.copy()
    knots = fixed_wrist_knots(lambda q: q[:3], start, points)
    np.testing.assert_allclose(knots[:, :3], points, atol=1e-9)
    np.testing.assert_array_equal(knots[:, 3:], np.tile(start[3:], (len(points), 1)))
    np.testing.assert_array_equal(start, before)


@pytest.mark.parametrize('points', [
    [[0, 0, 0], [np.nan, 0, 0]],
    [[.1, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [.1, 0, 0]],
])
def test_fixed_wrist_rejects_invalid_start_points_and_jumps(points):
    pytest.importorskip('scipy')
    with pytest.raises(ValueError):
        fixed_wrist_knots(lambda q: q[:3], np.zeros(6), points)


def test_fixed_wrist_piper_preview():
    pytest.importorskip('pydrake')
    pytest.importorskip('scipy')
    from robot_toolkit.examples.piper_circle_preview import preview

    result = preview([350, -25], 40, 80, [4, 5, 90], tilt_deg=-8.59, fixed_wrist=True)
    assert result['max_radial_mm'] < .1
    assert result['z_span_mm'] < .1
    assert result['closure_mm'] < .1
    assert result['max_axis_change_deg'] < 2
