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
import secrets
from collections import deque

import numpy as np

from ..control.stream import ServoStream, StreamAbort, stats, wait_until
from ..core.reference import VelocityReference
from ..errors import RobotUnavailable, SafetyViolation


class ServoSession:
    def __init__(self, robot, *, rate_hz: float, max_speed_rad_s: float, hold_timeout_s: float,
                 abort: threading.Event, stream_limits=None, response: str = 'planned',
                 max_accel_rad_s2: float | None = None):
        if not 1.0 <= float(rate_hz) <= 500.0:
            raise ValueError('rate_hz must be in [1, 500]')
        if not 0.0 < float(max_speed_rad_s) <= 3.0:
            raise ValueError('max_speed_rad_s must be in (0, 3]')
        if not 0.02 <= float(hold_timeout_s) <= 5.0:
            raise ValueError('hold_timeout_s must be in [0.02, 5]')
        if response not in ('planned', 'direct'):
            raise ValueError("response must be 'planned' or 'direct'")
        if max_accel_rad_s2 is not None and not 0.0 < float(max_accel_rad_s2) <= 200.0:
            raise ValueError('max_accel_rad_s2 must be in (0, 200]')
        if response == 'direct' and max_accel_rad_s2 is None:
            raise ValueError('a direct response needs max_accel_rad_s2: nothing else smooths the stream')
        self.robot = robot
        self.response = response
        self.dt = 1.0 / float(rate_hz)
        self.max_step = float(max_speed_rad_s) * self.dt
        # Per-tick change of the per-tick step, and the commanded velocity (rad per tick).
        self.max_step_change = None if max_accel_rad_s2 is None else float(max_accel_rad_s2) * self.dt ** 2
        self.step = None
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
        self.contact = None              # what a contact monitor saw when it set ``abort``
        self.contact_thresholds_nm = None  # active contact stop thresholds for this session, if watched

    @property
    def _abort_reason(self) -> str:
        return 'aborted' if self.contact is None else 'contact_detected'

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        state = self._stream.preflight()
        q = np.asarray(state.q, float)
        self.commanded, self.target, self.target_at = q.copy(), q.copy(), time.monotonic()
        self.segment_start, self.reference = q.copy(), q.copy()
        self.step = np.zeros_like(q)
        if self.response != 'planned':
            self.robot.set_servo_response(self.response)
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
                    self.reason = self._abort_reason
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
                step = self._next_step(reference - self.commanded)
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
            if self.response != 'planned':
                try:
                    self.robot.set_servo_response('planned')
                except Exception as exc:  # noqa: BLE001
                    self.error = (self.error + f'; response restore failed: {exc}').strip('; ')
            if self.reason != 'stopped':
                try:
                    self.robot.stop_motion()
                except Exception as exc:  # noqa: BLE001
                    self.error = (self.error + f'; stop failed: {exc}').strip('; ')

    def _next_step(self, error: np.ndarray) -> np.ndarray:
        """This tick's joint step toward ``error`` under the speed and acceleration caps.

        With an acceleration cap the step changes by at most ``c = a*dt^2`` per tick, and its size
        ``s`` is held to what can still stop within the remaining error: the steps s, s-c, ... add
        up to s*(s+c)/(2c) <= |error|. The stream then decelerates into a target, not past it.
        """
        if self.max_step_change is None:
            self.step = np.clip(error, -self.max_step, self.max_step)
            return self.step
        change = self.max_step_change
        stoppable = 0.5 * (np.sqrt(change * change + 8.0 * change * np.abs(error)) - change)
        desired = np.sign(error) * np.minimum(np.minimum(self.max_step, stoppable), np.abs(error))
        self.step = np.clip(desired, self.step - change, self.step + change)
        return self.step

    def summary(self) -> dict:
        # The stream report reclaims garbage collection, so it is only taken once the stream ended.
        report = {} if self.active else self._stream.summary()
        return {'active': self.active, 'reason': self.reason, 'error': self.error, 'targets': self.targets,
                'response': self.response,
                'ticks': self._stream.ticks, 'rate_hz': round(1.0 / self.dt, 3),
                'max_tracking_error_rad': round(float(self._stream.max_tracking_error), 5),
                'contact': self.contact, 'contact_thresholds_nm': self.contact_thresholds_nm,
                'stream': report}


class VelocityServoSession(ServoSession):
    """Station-owned velocity integration; observations use the station host clock."""

    def __init__(self, robot, *, max_jerk_rad_s3=30., lower=None, upper=None, **kwargs):
        super().__init__(robot, **kwargs)
        if self.max_step_change is None:
            raise ValueError('velocity mode requires max_accel_rad_s2')
        if not np.isfinite(max_jerk_rad_s3) or not 0 < max_jerk_rad_s3 <= 10000:
            raise ValueError('max_jerk_rad_s3 must be in (0, 10000]')
        self.max_jerk = float(max_jerk_rad_s3)
        self.lower, self.upper = lower, upper
        self.max_lead = self._stream.limits.max_tracking_error
        self.generator = None
        self.velocity = None
        self.history = deque(maxlen=max(32, int(2. / self.dt)))
        self._feedback_stamp = None
        self._last_observation = -float('inf')
        self._closing = False
        self._close_deadline = None
        self._block_low = self._block_high = None
        self._observations = {}
        self._issued_at = -float('inf')

    def start(self) -> None:
        state = self._stream.preflight()
        joints = np.asarray(state.q, float)
        self.generator = VelocityReference(
            joints, dt=self.dt, speed=self.max_step / self.dt,
            acceleration=self.max_step_change / self.dt ** 2, jerk=self.max_jerk,
            lower=self.lower, upper=self.upper)
        self.generator.validate(joints)
        self.commanded = self.reference = self.target = joints.copy()
        self.velocity = np.zeros_like(joints)
        self._block_low = np.zeros_like(joints, dtype=bool)
        self._block_high = np.zeros_like(joints, dtype=bool)
        self.target_at = time.perf_counter() - self.hold_timeout_s
        self._record_state(time.perf_counter(), state)
        if self.response != 'planned':
            self.robot.set_servo_response(self.response)
        self._stream.start()
        self._thread = threading.Thread(target=self._loop, name='station-velocity', daemon=True)
        self._thread.start()

    def set_target(self, joints) -> None:
        raise ValueError('velocity session accepts velocity commands, not position targets')

    def set_velocity(self, velocity, observed_at: float) -> None:
        now = time.perf_counter()
        velocity = np.asarray(velocity, float)
        if velocity.shape != self.commanded.shape or not np.isfinite(velocity).all():
            raise ValueError('velocity must be a finite joint vector')
        stamp = float(observed_at)
        if not np.isfinite(stamp) or not 0 <= now - stamp <= self.hold_timeout_s:
            raise ValueError('observation is stale or in the future')
        with self._lock:
            if self._closing:
                raise ValueError('velocity session is stopping')
            if stamp <= self._last_observation:
                raise ValueError('observation is duplicate or out of order')
            self._last_observation = stamp
            self.velocity = np.clip(velocity, -self.max_step / self.dt, self.max_step / self.dt)
            self.target_at = stamp
            self.targets += 1

    def _record_state(self, stamp, state) -> None:
        if state.t == self._feedback_stamp:
            return
        reset = self._feedback_stamp is not None and state.t < self._feedback_stamp
        self._feedback_stamp = state.t
        with self._lock:
            if reset:
                self.history.clear()
                self._observations.clear()
            self.history.append((float(stamp), np.asarray(state.q, float).copy()))

    def stopping_point(self):
        """``(joints, seconds)`` where the stream would come to rest if commanded zero now."""
        generator = self.generator
        joints = np.array(generator.q, float)
        offset, seconds = generator.stopping()
        return joints + offset, float(seconds)

    def observe(self, stamp):
        with self._lock:
            if stamp <= self._issued_at:
                return None
            self._issued_at = stamp
            observation = secrets.token_hex(16)
            self._observations[observation] = stamp
            while len(self._observations) > 16:
                self._observations.pop(next(iter(self._observations)))
            return observation

    def command(self, velocity, observation):
        with self._lock:
            stamp = self._observations.pop(observation, None)
        if stamp is None:
            raise ValueError('unknown, consumed or previous-session observation')
        self.set_velocity(velocity, stamp)

    def state_at(self, stamp: float, wait_s: float = 0.):
        """Joints interpolated at ``stamp``; waits up to ``wait_s`` for feedback newer than it.

        A frame is often published before the next servo tick records feedback after its
        capture time; waiting one or two ticks keeps that frame instead of dropping it.
        """
        deadline = time.perf_counter() + float(wait_s)
        while True:
            with self._lock:
                newest = self.history[-1][0] if self.history else None
            if newest is None or stamp <= newest or time.perf_counter() >= deadline:
                break
            time.sleep(5e-4)
        with self._lock:
            samples = list(self.history)
        if len(samples) < 2 or not samples[0][0] <= stamp <= samples[-1][0]:
            return None
        for (before, left), (after, right) in zip(samples, samples[1:]):
            if before <= stamp <= after:
                if after - before > max(.04, 3 * self.dt):
                    return None
                fraction = (stamp - before) / (after - before)
                return left + fraction * (right - left)
        return None

    def stop(self, timeout: float = 2.) -> None:
        with self._lock:
            self._closing = True
            self._close_deadline = time.perf_counter() + timeout
        if self._thread is not None:
            self._thread.join(timeout + .1)
            if self._thread.is_alive():
                self._abort.set()
                self.robot.stop_motion()
                self._thread.join(.2)

    def _tick(self, now, measured):
        generator = self.generator
        with self._lock:
            stale = now - self.target_at > self.hold_timeout_s
            velocity = np.zeros_like(self.velocity) if stale or self._closing else self.velocity.copy()
        lead = generator.q - measured
        if np.max(np.abs(lead)) > self.max_lead:
            raise StreamAbort('tracking_error: velocity reference exceeds tracking limit')
        room_low = np.minimum(generator.q, measured) - generator.lower
        room_high = generator.upper - np.maximum(generator.q, measured)
        margin_low, margin_high = generator.braking_margin(-1), generator.braking_margin(1)
        self._block_low = (room_low < margin_low) | (self._block_low & (room_low < margin_low + .01))
        self._block_high = (room_high < margin_high) | (self._block_high & (room_high < margin_high + .01))
        velocity[(self._block_low & (velocity < 0)) | (self._block_high & (velocity > 0))] = 0.
        command = generator.step(velocity)
        if np.max(np.abs(command - measured)) > self.max_lead:
            raise StreamAbort('tracking_error: next velocity reference exceeds tracking limit')
        self.holding = stale and generator.stopped
        self.reference = self.target = command.copy()
        return command

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                if self._abort.is_set():
                    raise StreamAbort(self._abort_reason)
                self._stream.begin()
                state, measured, _ = self._stream.measure(self.commanded)
                now = time.perf_counter()
                self._record_state(now, state)
                if self._closing and now > self._close_deadline:
                    raise StreamAbort('stop_timeout')
                command = self._tick(now, measured)
                self._stream.send(command)
                self.commanded = command
                self._stream.wait()
                if self._closing and self.generator.stopped:
                    self.reason = 'stopped'
                    break
        except Exception as exc:
            self.reason = exc.reason if isinstance(exc, StreamAbort) else type(exc).__name__
            self.error = str(exc)
        finally:
            self._stream.finish()
            try:
                if self.robot.stop_motion() is False:
                    self.error = (self.error + '; stop unconfirmed').strip('; ')
            except Exception as exc:
                self.error = (self.error + f'; stop failed: {exc}').strip('; ')
            if self.response != 'planned':
                try:
                    self.robot.set_servo_response('planned')
                except Exception as exc:
                    self.error = (self.error + f'; response restore failed: {exc}').strip('; ')

    def summary(self) -> dict:
        result = super().summary()
        return {**result, 'mode': 'velocity', 'max_jerk_rad_s3': self.max_jerk,
                'reference_velocity': None if self.generator is None else self.generator.v.tolist(),
                'reference_acceleration': None if self.generator is None else self.generator.a.tolist()}


class NativeVelocitySession(VelocityServoSession):
    """The controller integrates speedJ; the station refreshes, checks ahead and stops.

    speedJ keeps running at the last velocity until told otherwise, so the controller
    watchdog stops the script if this thread stalls, and the session ends with a script reload.
    """

    def __init__(self, robot, *, watchdog_hz: float = 5., **kwargs):
        super().__init__(robot, **kwargs)
        self.max_accel = self.max_step_change / self.dt ** 2
        self.watchdog_hz = float(watchdog_hz)
        self.sent = None
        self.ticks = 0
        self._sends, self._work = [], []
        self._fresh_at = 0.

    def start(self) -> None:
        inner = getattr(self.robot, 'inner', self.robot)
        if not all(callable(getattr(inner, name, None))
                   for name in ('speed_j', 'speed_stop', 'arm_watchdog', 'restart_control')):
            raise RobotUnavailable('this backend has no native joint velocity')
        if self.response != 'planned':
            raise ValueError('native velocity has no servo response setting')
        state = self._stream.preflight()
        # A position session ends without servoStop, leaving the controller's servoj thread
        # running; speedJ beside it aborts the script ("Another thread is already controlling").
        if not self.robot.stop_motion():
            raise RobotUnavailable('cannot end the previous controller motion thread')
        joints = np.asarray(state.q, float)
        self.commanded = self.reference = self.target = joints.copy()
        self.velocity = np.zeros_like(joints)
        self.sent = np.zeros_like(joints)
        # Only its velocity is used: speedJ has no jerk limit, so each new frame would step the acceleration.
        self.generator = VelocityReference(
            np.zeros_like(joints), dt=self.dt, speed=self.max_step / self.dt,
            acceleration=self.max_accel, jerk=self.max_jerk, lower=-1e5, upper=1e5)
        self._block_low = np.zeros_like(joints, dtype=bool)
        self._block_high = np.zeros_like(joints, dtype=bool)
        self.target_at = time.perf_counter() - self.hold_timeout_s
        self._fresh_at = time.perf_counter()
        self._record_state(self._fresh_at, state)
        if not self.robot.arm_watchdog(self.watchdog_hz):
            raise RobotUnavailable('cannot arm the controller watchdog')
        self._thread = threading.Thread(target=self._loop, name='station-native', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.) -> None:
        with self._lock:
            self._closing = True
            self._close_deadline = time.perf_counter() + timeout
        if self._thread is not None:
            self._thread.join(timeout + .1)
            if self._thread.is_alive():
                self._abort.set()
                self.robot.speed_stop(self.max_accel)
                self._thread.join(.2)

    def _tick(self, now, measured, measured_velocity):
        with self._lock:
            stale = now - self.target_at > self.hold_timeout_s
            velocity = np.zeros_like(self.velocity) if stale or self._closing else self.velocity.copy()
        if self.lower is not None and self.upper is not None:
            room_low, room_high = measured - self.lower, self.upper - measured
            margin_low, margin_high = self.generator.braking_margin(-1), self.generator.braking_margin(1)
            self._block_low = (room_low < margin_low) | (self._block_low & (room_low < margin_low + .01))
            self._block_high = (room_high < margin_high) | (self._block_high & (room_high < margin_high + .01))
            velocity[(self._block_low & (velocity < 0)) | (self._block_high & (velocity > 0))] = 0.
        self.generator.step(velocity)
        self.sent = self.generator.v.copy()
        self.holding = (stale and self.generator.stopped
                        and float(np.max(np.abs(measured_velocity))) < 1e-3)
        self.reference = self.target = measured
        return self.sent

    def _loop(self) -> None:
        limits = self._stream.limits
        try:
            deadline = time.perf_counter()
            while True:
                if self._abort.is_set():
                    raise StreamAbort(self._abort_reason)
                began = time.perf_counter()
                state = self.robot.state()
                if state.q is None or not np.all(np.isfinite(state.q)):
                    raise StreamAbort('invalid measured joints')
                if state.protective_stop:
                    raise StreamAbort('protective_stop')
                if state.t != self._feedback_stamp:
                    self._fresh_at = began
                elif began - self._fresh_at > limits.stale_state_s:
                    raise StreamAbort('stale_robot_state')
                self._record_state(began, state)
                measured = np.asarray(state.q, float)
                moving = np.zeros_like(measured) if state.qd is None else np.asarray(state.qd, float)
                if self._closing and began > self._close_deadline:
                    raise StreamAbort('stop_timeout')
                velocity = self._tick(began, measured, moving)
                horizon = self.hold_timeout_s + float(np.max(np.abs(velocity))) / self.max_accel
                if not self.robot.speed_j(velocity, self.max_accel, horizon):
                    raise StreamAbort('speed_error')
                self._sends.append(time.perf_counter())
                self._work.append(self._sends[-1] - began)
                self.commanded = measured
                self.ticks += 1
                if (self._closing and self.generator.stopped
                        and float(np.max(np.abs(moving))) < 1e-3):
                    self.reason = 'stopped'
                    break
                deadline = max(deadline + self.dt, time.perf_counter())
                wait_until(deadline)
        except Exception as exc:
            self.reason = exc.reason if isinstance(exc, StreamAbort) else type(exc).__name__
            self.error = str(exc)
        finally:
            # A blocking speedStop starves the armed watchdog (C207A0 protective stop), so a
            # clean stop, already at zero velocity, ends the script instead.
            if self.reason != 'stopped' and not self.robot.speed_stop(self.max_accel):
                self.error = (self.error + '; stop unconfirmed').strip('; ')
            try:
                if not self.robot.restart_control():
                    self.error = (self.error + '; control script reload failed').strip('; ')
            except Exception as exc:
                self.error = (self.error + f'; control script reload failed: {exc}').strip('; ')

    def summary(self) -> dict:
        gaps = np.diff(self._sends)
        return {'active': self.active, 'reason': self.reason, 'error': self.error,
                'targets': self.targets, 'response': 'native', 'ticks': self.ticks,
                'rate_hz': round(1.0 / self.dt, 3), 'mode': 'native',
                'stream': {'speed_commands': len(self._sends),
                           'actual_send_hz': float(1.0 / np.mean(gaps)) if len(gaps) else None,
                           'send_gap_ms_p50_p95_p99_max': stats(gaps, 1000.0),
                           'work_ms_p50_p95_p99_max': stats(self._work, 1000.0)},
                'final_velocity': None if self.sent is None else self.sent.tolist()}
