from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robot_toolkit.agent.tool_frame import ToolFrame
from robot_toolkit.core.mathutils import pose_to_matrix


def test_offset_is_in_control_axes_and_is_local():
    control = pose_to_matrix([.3, .1, .2, 0, np.pi / 2, 0])
    offset = np.eye(4)
    offset[2, 3] = .08
    pen = ToolFrame(offset)
    offset[2, 3] = .12
    other = ToolFrame(offset)
    for state in [dict(T_world_control=control), SimpleNamespace(T_world_control=control)]:
        station = Mock()
        station.read.return_value = state
        np.testing.assert_allclose(pen.read_pose(station)[:3, 3], [.38, .1, .2])
        np.testing.assert_allclose(other.read_pose(station)[:3, 3], [.42, .1, .2])
        station.move_path.assert_not_called()
    np.testing.assert_allclose(control[:3, 3], [.3, .1, .2])


def test_rotated_tool_path_preview_and_single_dispatch():
    tool = ToolFrame.from_offset([.01, 0, .08], [0, .5, 0])
    targets = [pose_to_matrix([.4, y, .2, 0, 0, y]) for y in [.01, .02]]
    preview = tool.control_path(targets)
    station = Mock()
    receipt = tool.move_path(station, iter(targets), speed=.2, accel=.3)
    assert receipt is station.move_path.return_value
    station.move_path.assert_called_once()
    args, kwargs = station.move_path.call_args
    assert kwargs == dict(speed=.2, accel=.3)
    np.testing.assert_allclose(args[0], preview)
    for pose, expected in zip(preview, targets):
        np.testing.assert_allclose(tool.tool_pose(pose), expected, atol=1e-12)


@pytest.mark.parametrize('bad', [np.eye(3), np.diag([-1, 1, 1, 1]), np.diag([1, 1, 1, 0]),
                                 np.diag([2, 1, 1, 1]), np.full((4, 4), np.nan)])
def test_bad_path_rejected_before_motion(bad):
    station = Mock()
    tool = ToolFrame.from_offset([0, 0, .08])
    for path in ([], [np.eye(4), bad]):
        with pytest.raises(ValueError):
            tool.move_path(station, path)
    station.move_path.assert_not_called()
