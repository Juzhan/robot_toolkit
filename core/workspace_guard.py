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

    # Measured feedback of an arm that settled on a target at a bound can sit just outside it
    # (Piper: 0.4 mm below a z bound under gravity, 2026-12-16). Without slack every later move
    # from there was refused, including ones heading back inside. Feedback and path starts may
    # be out by this much; a path from such a start may never go deeper than it started.
    START_TOLERANCE_M = 0.002

    def _tcp(self, tcp):
        if tcp is None:
            raise SafetyViolation('TCP feedback unavailable')
        value = np.asarray(tcp, float)
        if value.shape not in ((3,), (6,)) or not np.isfinite(value).all():
            raise SafetyViolation('invalid TCP position')
        return value

    def excess(self, tcp, clearance_m=0.0):
        """Metres outside the box and below the floor (each <= 0 inside), given extra clearance."""
        value = self._tcp(tcp)
        below = np.where(self.lower_enabled, self.box.lower + clearance_m - value[:3], -np.inf)
        above = np.where(self.upper_enabled, value[:3] - (self.box.upper - clearance_m), -np.inf)
        box = float(max(np.max(below), np.max(above)))
        floor = -np.inf
        if self.floor_z is not None:
            floor = self.floor_z + clearance_m - self.lowest_tool_point(value)
        return box, float(floor)

    def check_position(self, tcp, tolerance_m=0.0):
        value = self._tcp(tcp)
        box, floor = self.excess(value)
        if box > tolerance_m:
            raise SafetyViolation(f'TCP {value[:3].round(4).tolist()} outside workspace '
                                  f'{self.box.lower.round(4).tolist()} .. '
                                  f'{self.box.upper.round(4).tolist()}')
        if floor > tolerance_m:
            raise SafetyViolation(f'gripper point at z {self.floor_z - floor:.4f} m below the floor '
                                  f'{self.floor_z:.4f} m')

    def check_path(self, start, target, clearance_m=0.0):
        """Every sampled TCP stays inside the box and above the floor with ``clearance_m`` reserve.

        A start up to ``START_TOLERANCE_M`` outside (settled feedback) is accepted, and the
        path may then not go deeper outside, nor deeper into the clearance band, than it began.
        """
        if not np.isfinite(clearance_m) or clearance_m < 0:
            raise ValueError('invalid planning clearance')
        start, target = np.asarray(start, float), np.asarray(target, float)
        if (start.ndim != 1 or target.shape != start.shape or not start.size or
                not np.isfinite([start, target]).all()):
            raise SafetyViolation('invalid joint path')
        steps = max(1, int(np.ceil(np.max(np.abs(target-start))/self.step_rad)))
        if steps > 10000:
            raise SafetyViolation('joint path exceeds sampling budget')
        first = np.asarray(self.fk(start), float)
        self.check_position(first, tolerance_m=self.START_TOLERANCE_M)
        hard_box, hard_floor = (max(0.0, value) for value in self.excess(first))
        soft_box, soft_floor = ((hard_box, hard_floor) if clearance_m == 0 else
                                tuple(max(0.0, value) for value in self.excess(first, clearance_m)))
        eps = 1e-9
        # The start was checked above and defines both reference bounds.
        for i in range(1, steps+1):
            tcp = np.asarray(self.fk(start+(target-start)*i/steps), float)
            box, floor = self.excess(tcp)
            if box > hard_box + eps or floor > hard_floor + eps:
                self.check_position(tcp)
                raise SafetyViolation('path goes further outside the workspace than it started')
            if clearance_m == 0:
                continue
            box, floor = self.excess(tcp, clearance_m)
            if box > soft_box + eps:
                raise SafetyViolation('path lacks reserved TCP tracking clearance')
            if floor > soft_floor + eps:
                raise SafetyViolation('path lacks reserved floor clearance')

    # Joint and TCP feedback arrive in separate frames (Piper: separate CAN messages), so while the
    # arm moves the reported TCP can trail or lead the joints by up to this long.
    FEEDBACK_SKEW_S = 0.05

    def check_feedback(self, state, model_tolerance_m=0.01):
        """The reported TCP must match FK of the reported joints within ``model_tolerance_m`` plus
        how far the TCP travels in FEEDBACK_SKEW_S at the measured joint velocity: a fast servo
        moved the Piper's TCP >10 mm between its joint and pose frames and tripped a stationary
        tolerance (2026-12-10)."""
        if state.q is None or not state.connected or state.protective_stop:
            raise SafetyViolation('robot feedback unavailable or protective stop active')
        self.check_position(state.tcp, tolerance_m=self.START_TOLERANCE_M)
        q = np.asarray(state.q, float)
        predicted = np.asarray(self.fk(q), float)
        self.check_position(predicted, tolerance_m=self.START_TOLERANCE_M)
        tolerance = model_tolerance_m
        qd = getattr(state, 'qd', None)
        if qd is not None and np.shape(qd) == q.shape and np.all(np.isfinite(qd)):
            ahead = np.asarray(self.fk(q + np.asarray(qd, float) * self.FEEDBACK_SKEW_S), float)
            tolerance += float(np.linalg.norm(ahead[:3] - predicted[:3]))
        mismatch = float(np.linalg.norm(predicted[:3]-state.tcp[:3]))
        if mismatch > tolerance:
            raise SafetyViolation(f'FK / measured TCP mismatch {mismatch * 1000:.1f} mm exceeds '
                                  f'{tolerance * 1000:.1f} mm')


def held_object_slack(fk, start_tcp, start, target, radius_m, step_rad=0.01, points_tool=None):
    """Worst height margin (m) of a rigidly held object along a joint-linear path.

    Every object point within ``radius_m`` of the TCP is covered: relative to the
    TCP it can drop at most ``radius_m * |R^T z - R0^T z|``. Negative means some
    point may end below its height at ``start_tcp``.

    ``points_tool`` (N x 3, metres in the TCP frame) describes the object exactly instead,
    e.g. the corners of a held flat board: the margin is then the lowest of those points
    along the path minus the lowest of them at ``start_tcp``, and ``radius_m`` is unused.
    """
    from .mathutils import pose_to_matrix
    up = np.array([0.0, 0.0, 1.0])
    t0 = pose_to_matrix(start_tcp)
    up0 = t0[:3, :3].T @ up
    start, target = np.asarray(start, float), np.asarray(target, float)
    steps = max(1, int(np.ceil(np.max(np.abs(target - start)) / step_rad)))
    points = None if points_tool is None else np.asarray(points_tool, float).reshape(-1, 3)
    floor = None if points is None else float(np.min((t0[:3, :3] @ points.T)[2] + t0[2, 3]))
    worst = np.inf
    for s in np.linspace(0.0, 1.0, steps + 1):
        t = pose_to_matrix(fk(start + (target - start) * s))
        if points is not None:
            worst = min(worst, float(np.min((t[:3, :3] @ points.T)[2] + t[2, 3])) - floor)
            continue
        drop = radius_m * np.linalg.norm(t[:3, :3].T @ up - up0)
        worst = min(worst, float(t[2, 3] - t0[2, 3] - drop))
    return worst
