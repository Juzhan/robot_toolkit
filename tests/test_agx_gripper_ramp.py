"""AgxGripper ramp behaviour under streamed commands."""
from __future__ import annotations

import time

from robot_toolkit.gripper.agx import AgxGripper


class _Arm:
    connected = True

    def __init__(self, width):
        self.gripper_width = width

    def move_gripper(self, width, force=None, wait=False, timeout=None):
        self.gripper_width = float(width)
        return True


def test_streamed_close_commands_do_not_restart_the_ramp():
    arm = _Arm(0.076)
    gripper = AgxGripper(arm, max_width=0.076, close_time_s=0.5, ramp_hz=100.0)
    deadline = time.monotonic() + 0.8
    k = 0
    while time.monotonic() < deadline:
        # A policy re-sends a slightly different "close" every tick.
        gripper.move(0.0005 + 0.0001 * (k % 3))
        k += 1
        time.sleep(0.02)
    assert arm.gripper_width < 0.002


def test_wait_reaches_target_and_open_is_immediate():
    arm = _Arm(0.076)
    gripper = AgxGripper(arm, max_width=0.076, close_time_s=0.2, ramp_hz=100.0)
    assert gripper.move(0.01, wait=True)
    assert abs(arm.gripper_width - 0.01) < 1e-9
    assert gripper.move(0.07)
    assert arm.gripper_width == 0.07
