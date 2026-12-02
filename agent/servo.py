"""Station servo session: a fixed-rate joint stream that follows the latest client target.

A client sends targets at its own rate (``Station.servo_target``); a background thread
streams at ``rate_hz``, moving from where it was toward the newest target over the interval
measured between targets (so sparse targets give smooth constant-velocity segments instead of
dash-and-stop), at most ``max_speed_rad_s`` per joint, through
the robot's own per-command guards (joint limits, workspace, floor, obstacles). When targets
stop arriving for that interval plus ``hold_timeout_s`` the stream holds still, so a client
that dies leaves the arm still. Any stream fault stops the arm; an unconfirmed stop blocks
the station like any other unknown outcome.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from ..control.stream import ServoStream, StreamAbort
from ..errors import RobotUnavailable, SafetyViolation


class ServoSession:
    def __init__(self, robot, *, rate_hz: float, max_speed_rad_s: float, hold_timeout_s: float,
                 abort: threading.Event, stream_limits=None):
        if not 1.0 <= float(rate_hz) <= 500.0:
            raise ValueError('rate_hz must be in [1, 500]')
        if not 0.0 < float(max_speed_rad_s) <= 3.0:
            raise ValueError('max_speed_rad_s must be in (0, 3]')
        if not 0.02 <= float(hold_timeout_s) <= 5.0:
            raise ValueError('hold_timeout_s must be in [0.02, 5]')
        self.robot = robot
        self.dt = 1.0 / float(rate_hz)
        self.max_step = float(max_speed_rad_s) * self.dt
        self.hold_timeout_s = float(hold_timeout_s)
        self._abort = abort
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stream = ServoStream(robot, self.dt, limits=stream_limits)
        self._thread: threading.Thread | None = None
        self.commanded: np.ndarray | None = None
        self.target: np.ndarray | None = None
        self.target_at = 0.0
        # Interpolation segment: from ``segment_start`` to ``target`` over ``interval`` seconds.
        self.segment_start: np.ndarray | None = None
        self.interval = self.dt
        self.reference: np.ndarray | None = None
        self.targets = 0
        self.holding = False
        self.reason = ''
        self.error = ''

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        state = self._stream.preflight()
        q = np.asarray(state.q, float)
        self.commanded, self.target, self.target_at = q.copy(), q.copy(), time.monotonic()
        self.segment_start, self.reference = q.copy(), q.copy()
        self._stream.start()
        self._thread = threading.Thread(target=self._loop, name='station-servo', daemon=True)
        self._thread.start()

    def set_target(self, joints) -> None:
        now = time.monotonic()
        with self._lock:
            # The new segment starts where the stream is heading now and lasts as long as the
            # client took between its last two targets (bounded, so a long pause is not replayed).
            self.interval = float(np.clip(now - self.target_at, self.dt, 0.5)) if self.targets else self.dt
            self.segment_start = self.reference.copy()
            self.target = np.asarray(joints, float).copy()
            self.target_at = now
            self.targets += 1

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        stream = self._stream
        try:
            while not self._stop.is_set():
                if self._abort.is_set():
                    self.reason = 'aborted'
                    break
                stream.begin()
                stream.measure(self.commanded)
                now = time.monotonic()
                with self._lock:
                    target, at, start, interval = self.target, self.target_at, self.segment_start, self.interval
                    self.reference = start + (target - start) * min(1.0, (now - at) / interval)
                    reference = self.reference
                self.holding = now - at > interval + self.hold_timeout_s
                if self.holding:
                    # A stale client stops the arm where it is; the next target starts from there.
                    with self._lock:
                        self.reference = reference = self.commanded.copy()
                step = np.clip(reference - self.commanded, -self.max_step, self.max_step)
                command = self.commanded + step
                stream.send(command)
                self.commanded = command
                stream.wait()
            else:
                self.reason = 'stopped'
        except (StreamAbort, RobotUnavailable, SafetyViolation) as exc:
            self.reason = exc.reason if isinstance(exc, StreamAbort) else type(exc).__name__
            self.error = str(exc)
        except Exception as exc:  # noqa: BLE001 - reported to the client as the session outcome
            self.reason, self.error = 'error', f'{type(exc).__name__}: {exc}'
        finally:
            stream.finish()
            if self.reason != 'stopped':
                try:
                    self.robot.stop_motion()
                except Exception as exc:  # noqa: BLE001
                    self.error = (self.error + f'; stop failed: {exc}').strip('; ')

    def summary(self) -> dict:
        # The stream report reclaims garbage collection, so it is only taken once the stream ended.
        report = {} if self.active else self._stream.summary()
        return {'active': self.active, 'reason': self.reason, 'error': self.error, 'targets': self.targets,
                'ticks': self._stream.ticks, 'rate_hz': round(1.0 / self.dt, 3),
                'max_tracking_error_rad': round(float(self._stream.max_tracking_error), 5),
                'stream': report}
