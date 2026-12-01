"""TCP box, tool-point floor and sampled joint-path checks, independent of robot hardware."""
import numpy as np

from .mathutils import pose_to_matrix

from ..safety.limits import WorkspaceBox
from ..errors import SafetyViolation


class WorkspaceGuard:
    def __init__(self, lower, upper, fk, margin_m=0.0, step_rad=0.01,
                 lower_enabled=(True, True, True), upper_enabled=(True, True, True),
                 floor_z_m=None, floor_points_tool_m=None):
        """``floor_z_m`` with ``floor_points_tool_m`` (points in the TCP frame, e.g. the
        fingertips) keeps every such point at or above that world height whatever the tool
        orientation; a TCP-height bound only protects the tool when it points straight down."""
        lower, upper = np.asarray(lower, float), np.asarray(upper, float)
        if (lower.shape != (3,) or upper.shape != (3,) or
                not np.isfinite([lower, upper]).all() or
                not np.isfinite(margin_m) or margin_m < 0 or
                not np.isfinite(step_rad) or step_rad <= 0):
            raise ValueError('invalid workspace bounds, margin or sampling step')
        self.box = WorkspaceBox(lower + margin_m, upper - margin_m)
        if np.any(self.box.lower >= self.box.upper):
            raise ValueError('workspace margin leaves no usable volume')
        self.fk = fk
        self.step_rad = step_rad
        self.lower_enabled = np.asarray(lower_enabled, bool).reshape(3)
        self.upper_enabled = np.asarray(upper_enabled, bool).reshape(3)
        if (floor_z_m is None) != (floor_points_tool_m is None):
            raise ValueError('a tool-point floor needs both floor_z_m and floor_points_tool_m')
        self.floor_z = None if floor_z_m is None else float(floor_z_m)
        self.floor_points = (None if floor_points_tool_m is None
                             else np.asarray(floor_points_tool_m, float).reshape(-1, 3))
        if self.floor_z is not None and (not np.isfinite(self.floor_z) or not len(self.floor_points)
                                         or not np.isfinite(self.floor_points).all()):
            raise ValueError('invalid tool-point floor')

    def lowest_tool_point(self, tcp):
        """World height of the lowest configured tool point for a 6-value TCP pose."""
        value = np.asarray(tcp, float)
        if value.shape != (6,):
            raise SafetyViolation('a tool-point floor needs the full TCP pose')
        T = pose_to_matrix(value)
        return float(np.min(self.floor_points @ T[:3, :3].T[:, 2] + T[2, 3]))

    def check_position(self, tcp):
        if tcp is None:
            raise SafetyViolation('TCP feedback unavailable')
        value = np.asarray(tcp, float)
        if value.shape not in ((3,), (6,)) or not np.isfinite(value).all():
            raise SafetyViolation('invalid TCP position')
        if (np.any((value[:3] < self.box.lower) & self.lower_enabled) or
                np.any((value[:3] > self.box.upper) & self.upper_enabled)):
            raise SafetyViolation(f'TCP {value[:3].round(4).tolist()} outside workspace '
                                  f'{self.box.lower.round(4).tolist()} .. '
                                  f'{self.box.upper.round(4).tolist()}')
        if self.floor_z is not None:
            low = self.lowest_tool_point(value)
            if low < self.floor_z:
                raise SafetyViolation(f'gripper point at z {low:.4f} m below the floor '
                                      f'{self.floor_z:.4f} m')

    def check_path(self, start, target, clearance_m=0.0):
        if not np.isfinite(clearance_m) or clearance_m < 0:
            raise ValueError('invalid planning clearance')
        start, target = np.asarray(start, float), np.asarray(target, float)
        if (start.ndim != 1 or target.shape != start.shape or not start.size or
                not np.isfinite([start, target]).all()):
            raise SafetyViolation('invalid joint path')
        steps = max(1, int(np.ceil(np.max(np.abs(target-start))/self.step_rad)))
        if steps > 10000:
            raise SafetyViolation('joint path exceeds sampling budget')
        for i in range(steps+1):
            tcp = np.asarray(self.fk(start+(target-start)*i/steps), float)
            self.check_position(tcp)
            if (np.any((tcp[:3] < self.box.lower+clearance_m) & self.lower_enabled) or
                    np.any((tcp[:3] > self.box.upper-clearance_m) & self.upper_enabled)):
                raise SafetyViolation('path lacks reserved TCP tracking clearance')
            if self.floor_z is not None and self.lowest_tool_point(tcp) < self.floor_z + clearance_m:
                raise SafetyViolation('path lacks reserved floor clearance')

    def check_feedback(self, state, model_tolerance_m=0.01):
        if state.q is None or not state.connected or state.protective_stop:
            raise SafetyViolation('robot feedback unavailable or protective stop active')
        self.check_position(state.tcp)
        predicted = np.asarray(self.fk(state.q), float)
        self.check_position(predicted)
        if np.linalg.norm(predicted[:3]-state.tcp[:3]) > model_tolerance_m:
            raise SafetyViolation('FK / measured TCP mismatch exceeds 10 mm')


def held_object_slack(fk, start_tcp, start, target, radius_m, step_rad=0.01):
    """Worst height margin (m) of a rigidly held object along a joint-linear path.

    Every object point within ``radius_m`` of the TCP is covered: relative to the
    TCP it can drop at most ``radius_m * |R^T z - R0^T z|``. Negative means some
    point may end below its height at ``start_tcp``.
    """
    from .mathutils import pose_to_matrix
    up = np.array([0.0, 0.0, 1.0])
    t0 = pose_to_matrix(start_tcp)
    up0 = t0[:3, :3].T @ up
    start, target = np.asarray(start, float), np.asarray(target, float)
    steps = max(1, int(np.ceil(np.max(np.abs(target - start)) / step_rad)))
    worst = np.inf
    for s in np.linspace(0.0, 1.0, steps + 1):
        t = pose_to_matrix(fk(start + (target - start) * s))
        drop = radius_m * np.linalg.norm(t[:3, :3].T @ up - up0)
        worst = min(worst, float(t[2, 3] - t0[2, 3] - drop))
    return worst
