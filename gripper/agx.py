"""AgxGripper adapter for the AgileX Piper / Piper X arm.

The gripper is created through ``robot.init_effector(...)`` by the arm backend;
this class only exposes the toolkit's normalized metre interface around it.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .base import GripperBackend, GripperState


class AgxGripper(GripperBackend):
    def __init__(self, robot, name: str = 'piper_gripper', max_width: float = 0.08,
                 min_width: float = 0.0, force: float = 1.0,
                 close_time_s: float = 0.0, open_time_s: float = 0.0,
                 ramp_hz: float = 50.0):
        super().__init__(name=name, max_width=max_width, min_width=min_width)
        self.robot = robot
        self.force = float(force)
        self.close_time_s = max(0.0, float(close_time_s))
        self.open_time_s = max(0.0, float(open_time_s))
        self.ramp_hz = max(1.0, float(ramp_hz))
        self._target = float(max_width)
        self._connected = bool(getattr(robot, 'connected', False))
        self._lock = threading.RLock()
        self._ramp_thread = None
        self._ramp_stop = threading.Event()
        self._ramp_errors: list[str] = []
        self._ramp_width = float(max_width)
        self._ramp_force = float(force)

    def connect(self):
        if not getattr(self.robot, 'connected', False):
            self.robot.connect()
        self._connected = True
        return self

    def disconnect(self):
        # The arm owns the CAN link; do not close it here.
        self._stop_ramp()
        self._connected = False

    def _stop_ramp(self):
        with self._lock:
            self._ramp_stop.set()
            thread, self._ramp_thread = self._ramp_thread, None
        if (thread is not None and thread.is_alive()
                and thread is not threading.current_thread()):
            thread.join(timeout=0.5)

    def _ramp(self):
        """Move the commanded width toward ``self._target`` at the configured stroke rate.

        ``move`` only updates the target while this runs, so a stream of nearby commands
        (a policy re-sending its gripper output every tick) keeps the ramp going instead of
        restarting it from the measured width each time. A full stroke takes
        ``close_time_s``/``open_time_s``; a zero time jumps to the target.
        """
        period = 1.0 / self.ramp_hz
        stroke = max(self.max_width - self.min_width, 1e-6)
        try:
            while True:
                with self._lock:
                    if self._ramp_stop.is_set():
                        self._ramp_thread = None
                        return
                    target, command = self._target, self._ramp_width
                    duration = self.close_time_s if target < command else self.open_time_s
                    step = abs(target - command) if duration <= 0.0 else stroke * period / duration
                    command = target if abs(target - command) <= step else command + np.sign(target - command) * step
                    self._ramp_width = command
                    done = command == target
                    if done:
                        self._ramp_thread = None
                    force = self._ramp_force
                self.robot.move_gripper(command, force=force, wait=False)
                if done:
                    return
                time.sleep(period)
        except Exception as exc:
            with self._lock:
                self._ramp_errors.append(f'{type(exc).__name__}: {exc}')
                self._ramp_stop.set()
                self._ramp_thread = None

    def move(self, width, force=None, speed=None, wait: bool = False,
             timeout: float | None = None) -> bool:
        target = self.clamp(width)
        force_value = self.force if force is None else float(force)
        with self._lock:
            self._target = target
            self._ramp_force = force_value
            thread = self._ramp_thread
            if thread is None:
                self._ramp_errors.clear()
                try:
                    start = float(self.width)
                except Exception:
                    start = float(target)
                duration = self.close_time_s if target < start else self.open_time_s
                if duration <= 0.0 or abs(target - start) < 1e-4:
                    return bool(self.robot.move_gripper(
                        target, force=force_value, wait=wait, timeout=timeout))
                self._ramp_width = start
                self._ramp_stop.clear()
                thread = threading.Thread(target=self._ramp, name='agx-gripper-ramp', daemon=True)
                self._ramp_thread = thread
                thread.start()
        if not wait:
            return True
        longest = max(self.close_time_s, self.open_time_s)
        thread.join(timeout=float(timeout if timeout is not None else longest + 2.0))
        if self._ramp_errors:
            return False
        try:
            return abs(float(self.width) - target) <= 0.005
        except Exception:
            return False

    def stop(self) -> bool:
        self._stop_ramp()
        return True

    @property
    def width(self) -> float:
        return self.clamp(self.robot.gripper_width)

    @property
    def commanded_width(self) -> float:
        return self._target

    def state(self) -> GripperState:
        width = self.width
        return GripperState(width=width, target=self._target,
                            moving=abs(width - self._target) > 0.002,
                            connected=self.connected)
