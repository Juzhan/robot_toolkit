"""Per-use rigid tools for Station, RemoteStation and StationClient. No device state."""

from __future__ import annotations

import numpy as np

from ..core.mathutils import invert_transform, pose_to_matrix


def _rigid(value):
    T = np.asarray(value, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError('expected a finite 4x4 transform')
    R = T[:3, :3]
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(R) < 0):
        raise ValueError('expected a rigid transform with a proper rotation')
    return T


class ToolFrame:
    """Fixed transform relative to the station control point, not the flange.

    Only waypoints are transformed. The station interpolates the control point,
    so sample rotations densely for an offset tip. Tool geometry and contact
    limits are not added to the station collision model by this adapter.
    """

    def __init__(self, T_control_tool):
        self._offset = _rigid(T_control_tool).copy()
        self._inverse = invert_transform(self._offset)

    @classmethod
    def from_offset(cls, xyz_m, rotvec_rad=(0., 0., 0.)):
        """Tool origin in control coordinates and orientation as a rotation vector."""
        pose = np.asarray([xyz_m, rotvec_rad], dtype=float)
        if pose.shape != (2, 3) or not np.isfinite(pose).all():
            raise ValueError('expected two finite 3-vectors')
        return cls(pose_to_matrix(pose))

    def tool_pose(self, T_world_control):
        return _rigid(T_world_control) @ self._offset

    def control_pose(self, T_world_tool):
        return _rigid(T_world_tool) @ self._inverse

    def read_pose(self, station):
        """Read the current tool pose without moving or registering a tool."""
        state = station.read()
        return self.tool_pose(state['T_world_control'] if isinstance(state, dict)
                              else state.T_world_control)

    def control_path(self, poses):
        """Convert world tool targets to world control targets offline."""
        targets = [self.control_pose(pose) for pose in poses]
        if not targets:
            raise ValueError('a tool path needs at least one pose')
        return targets

    def move_path(self, station, poses, *, speed=None, accel=None):
        """Execute one station path with optional joint limits (rad/s, rad/s²)."""
        return station.move_path(self.control_path(poses), speed=speed, accel=accel)
