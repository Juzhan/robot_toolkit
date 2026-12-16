import unittest
import numpy as np

from robot_toolkit.core.workspace_guard import WorkspaceGuard
from robot_toolkit.safety.limits import SafetyGuard, JointLimits
from robot_toolkit.errors import SafetyViolation
from robot_toolkit.robot.safety import SafeRobot
from robot_toolkit.robot.base import RobotState
from robot_toolkit.robot.mock import MockRobot


class WorkspaceTests(unittest.TestCase):
    def test_y_walls_and_table_only(self):
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: q,
                               lower_enabled=[False, True, True],
                               upper_enabled=[False, True, False])
        guard.check_path([10, 0, 2], [20, .5, 3], clearance_m=.1)
        for target in ([0, 1.1, 0], [0, -1.1, 0], [0, 0, -1.1]):
            with self.assertRaises(SafetyViolation):
                guard.check_path([0, 0, 0], target)

    def test_feedback_mismatch_allows_skew_while_moving_only(self):
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: np.r_[q[:3], 0, 0, 0])
        q = np.array([0.1, 0.0, 0.2])
        lagging_tcp = np.r_[q + [0.015, 0, 0], 0, 0, 0]        # 15 mm behind the joints
        state = RobotState(q=q, qd=np.zeros(3), tcp=lagging_tcp, connected=True, protective_stop=False)
        with self.assertRaisesRegex(SafetyViolation, 'mismatch'):
            guard.check_feedback(state)                      # still: 10 mm is the limit
        state.qd = np.array([0.5, 0.0, 0.0])                 # 0.5 m/s: 25 mm in 50 ms of skew
        guard.check_feedback(state)
        state.tcp = np.r_[q + [0.05, 0, 0], 0, 0, 0]         # beyond the skew allowance
        with self.assertRaisesRegex(SafetyViolation, 'mismatch'):
            guard.check_feedback(state)

    def test_a_start_settled_just_outside_may_move_back_but_not_deeper(self):
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: q, margin_m=0.0)
        settled = [0.0, 0.0, -1.0004]                       # sagged 0.4 mm below the z bound
        guard.check_path(settled, [0.0, 0.0, -0.9])          # back inside
        guard.check_path(settled, [0.3, 0.0, -1.0004])       # along the bound, no deeper
        with self.assertRaisesRegex(SafetyViolation, 'outside workspace'):
            guard.check_path(settled, [0.0, 0.0, -1.001])    # deeper than it started
        with self.assertRaisesRegex(SafetyViolation, 'outside workspace'):
            guard.check_path([0.0, 0.0, -1.003], [0.0, 0.0, -0.9])   # beyond the start slack
        with self.assertRaisesRegex(SafetyViolation, 'clearance'):
            guard.check_path([0.0, 0.0, -0.95], [0.0, 0.0, -0.99], clearance_m=0.02)
        state = RobotState(q=np.array(settled), qd=np.zeros(3), tcp=np.array(settled),
                           connected=True, protective_stop=False)
        guard.check_feedback(state)
        with self.assertRaisesRegex(SafetyViolation, 'outside workspace'):
            guard.check_position(settled)                    # a commanded target gets no slack

    def test_tool_point_floor_holds_for_any_tool_tilt(self):
        tip = 0.1358
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: q, lower_enabled=[False, False, False],
                               floor_z_m=-0.005,
                               floor_points_tool_m=[[0.04, 0, tip], [-0.04, 0, tip], [0, 0, tip]])
        down = [0, np.pi, 0]                       # tool +z pointing straight down
        guard.check_position([0.3, 0, tip - 0.004, *down])
        with self.assertRaisesRegex(SafetyViolation, 'below the floor'):
            guard.check_position([0.3, 0, tip - 0.006, *down])
        # Tilted 43 degrees about y: a flange-height floor (0.1306) refused this pose although
        # every fingertip is still above the floor.
        tilt = np.radians(180 - 43)
        flange_z = 0.130 - 0.0306
        guard.check_position([0.3, 0, flange_z + 0.0306, 0, tilt, 0])
        # Tilted about y, one open finger dips below the tool axis point.
        low = guard.lowest_tool_point([0.3, 0, 0.2, 0, tilt, 0])
        self.assertAlmostEqual(low, 0.2 - tip * np.cos(np.radians(43)) - 0.04 * np.sin(np.radians(43)), 6)
        with self.assertRaisesRegex(SafetyViolation, 'full TCP pose'):
            guard.check_position([0.3, 0, 0.2])
        with self.assertRaises(SafetyViolation):
            guard.check_path([0.3, 0, 0.2, *down], [0.3, 0, 0.0, *down])

    def test_safe_endpoints_unsafe_middle(self):
        guard = WorkspaceGuard([-1, -1, -1], [1, 1, 1],
                               lambda q: [0, 2*np.sin(np.pi*q[0]), 0])
        with self.assertRaises(SafetyViolation):
            guard.check_path([0], [1])

    def test_margin_and_invalid_data(self):
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: q, margin_m=.1)
        guard.check_path([0]*3, [.8]*3)
        with self.assertRaises(SafetyViolation):
            guard.check_path([0]*3, [.95]*3)
        with self.assertRaises(SafetyViolation):
            guard.check_path([0]*3, [float('nan')]*3)

    def test_model_mismatch(self):
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: [0, 0, 0])
        with self.assertRaises(SafetyViolation):
            guard.check_feedback(RobotState(q=[0], tcp=[.02, 0, 0, 0, 0, 0]))

    def test_wrapper_rejects_before_command(self):
        inner = MockRobot()
        inner.connect()
        guard = WorkspaceGuard([-1]*3, [1]*3, lambda q: [0, 2*np.sin(np.pi*q[0]), 0])
        state = RobotState(q=np.zeros(6), tcp=np.zeros(6))
        inner.state = lambda: state
        calls = []
        inner.servo_j = lambda *args: calls.append(args)
        safe = SafeRobot(inner, SafetyGuard(JointLimits.symmetric(6)), workspace=guard)
        with self.assertRaises(SafetyViolation):
            safe.move_j([1, 0, 0, 0, 0, 0])
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
