"""Continuous, jerk-limited joint reference generation.

Ruckig generates smooth references independently of the robot transport.
The module imports without the optional native dependency, but constructing
a reference requires it.  There is no substitute algorithm: the former
hand-written tracker could limit-cycle around a static target.

The class is deliberately independent of any robot, policy or camera code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # optional native dependency
    from ruckig import InputParameter, OutputParameter, Result, Ruckig
except Exception:  # pragma: no cover - depends on the local environment
    InputParameter = OutputParameter = Result = Ruckig = None


def _as_vector(value, dof: int, name: str) -> np.ndarray:
    values = np.asarray(value, dtype=float)
    if values.ndim == 0:
        values = np.full(dof, float(values))
    if values.shape != (dof,):
        raise ValueError(f'{name} must be a scalar or a {dof}-element vector')
    return values


def _finite_bounds(value, dof: int, default: float, name: str) -> np.ndarray:
    values = _as_vector(default if value is None else value, dof, name)
    if not np.all(np.isfinite(values)):
        # Keep an explicit infinite bound effectively free, but replace NaN
        # with the conservative default.
        values = np.where(np.isnan(values), default, values)
        values = np.where(np.isposinf(values), 1e6, values)
        values = np.where(np.isneginf(values), -1e6, values)
    return np.clip(values, -1e6, 1e6)


class ContinuousReference:
    """One online reference generator for a single joint stream.

    ``step(target)`` advances by exactly ``dt`` and returns the next joint
    position.  The target may jump; the reference itself is continuous in
    position, velocity, acceleration and jerk.
    """

    def __init__(self, q, dt: float = 0.008, speed: float = 0.8,
                 acceleration: float = 1.2, jerk: float = 8.0,
                 lower=None, upper=None, backend: str = 'auto'):
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.size == 0:
            raise ValueError('q must contain at least one joint')
        if not np.all(np.isfinite(q)):
            raise ValueError('q must contain finite joint angles')
        self.dt = float(dt)
        if self.dt <= 0:
            raise ValueError('dt must be positive')
        self.dof = int(q.size)

        self.max_velocity = _as_vector(speed, self.dof, 'speed')
        self.max_acceleration = _as_vector(acceleration, self.dof, 'acceleration')
        self.max_jerk = _as_vector(jerk, self.dof, 'jerk')
        if (np.any(self.max_velocity <= 0) or np.any(self.max_acceleration <= 0)
                or np.any(self.max_jerk <= 0)):
            raise ValueError('speed, acceleration and jerk must be positive')

        self.lower = _finite_bounds(lower, self.dof, -2.0 * np.pi, 'lower')
        self.upper = _finite_bounds(upper, self.dof, 2.0 * np.pi, 'upper')
        if np.any(self.lower >= self.upper):
            raise ValueError('lower bounds must be smaller than upper bounds')

        self.q = np.clip(q, self.lower, self.upper)
        self.v = np.zeros(self.dof, dtype=float)
        self.a = np.zeros(self.dof, dtype=float)

        requested = str(backend or 'auto').strip().lower()
        if requested not in ('auto', 'ruckig'):
            raise ValueError("backend must be 'auto' or 'ruckig'")
        if Ruckig is None:
            raise ImportError('Ruckig is required for continuous motion; install ruckig.')
        self.backend = 'ruckig'
        self._init_ruckig()

    # ---------------------------------------------------------------- helpers
    def _init_ruckig(self) -> None:
        self._otg = Ruckig(self.dof, self.dt)
        self._inp = InputParameter(self.dof)
        self._out = OutputParameter(self.dof)
        self._inp.current_position = self.q.tolist()
        self._inp.current_velocity = [0.0] * self.dof
        self._inp.current_acceleration = [0.0] * self.dof
        self._inp.target_velocity = [0.0] * self.dof
        self._inp.target_acceleration = [0.0] * self.dof
        self._inp.max_velocity = self.max_velocity.tolist()
        self._inp.max_acceleration = self.max_acceleration.tolist()
        self._inp.max_jerk = self.max_jerk.tolist()

    def validate(self, target) -> np.ndarray:
        """Validate a target position and return it as a float vector."""
        target = np.asarray(target, dtype=float).reshape(-1)
        if target.shape != (self.dof,):
            raise ValueError(f'expected {self.dof} joint angles, got {target.shape}')
        if not np.all(np.isfinite(target)):
            raise ValueError('target must contain finite joint angles')
        if np.any(target < self.lower - 1e-9) or np.any(target > self.upper + 1e-9):
            raise ValueError('joint target outside configured local limits')
        return target

    # ---------------------------------------------------------------- update
    def step(self, target) -> np.ndarray:
        target = self.validate(target)
        self._inp.target_position = target.tolist()
        result = self._otg.update(self._inp, self._out)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f'Ruckig trajectory error: {result}')
        self.q = np.asarray(self._out.new_position, dtype=float)
        self.v = np.asarray(self._out.new_velocity, dtype=float)
        self.a = np.asarray(self._out.new_acceleration, dtype=float)
        self.validate(self.q)
        self._out.pass_to_input(self._inp)
        return self.q.copy()


class VelocityReference(ContinuousReference):
    """Fixed-period velocity integration with bounded acceleration and jerk."""

    def _init_ruckig(self) -> None:
        from ruckig import ControlInterface

        super()._init_ruckig()
        self._inp.control_interface = ControlInterface.Velocity

    def step(self, velocity) -> np.ndarray:
        velocity = np.asarray(velocity, float)
        if velocity.shape != (self.dof,) or not np.isfinite(velocity).all():
            raise ValueError('velocity must be a finite joint vector')
        if np.any(np.abs(velocity) > self.max_velocity + 1e-9):
            raise ValueError('velocity exceeds configured speed limit')
        self._inp.target_velocity = velocity.tolist()
        result = self._otg.update(self._inp, self._out)
        if result not in (Result.Working, Result.Finished):
            raise RuntimeError(f'Ruckig velocity error: {result}')
        self.q = self.validate(self._out.new_position)
        self.v = np.asarray(self._out.new_velocity, float)
        self.a = np.asarray(self._out.new_acceleration, float)
        self._out.pass_to_input(self._inp)
        return self.q.copy()

    def braking_margin(self, direction) -> np.ndarray:
        speed = np.maximum(np.asarray(direction) * self.v, 0.)
        acceleration = np.maximum(np.asarray(direction) * self.a, 0.)
        speed = speed + acceleration ** 2 / (2 * self.max_jerk)
        return (speed ** 2 / (2 * self.max_acceleration)
                + speed * (self.max_acceleration + acceleration) / self.max_jerk
                + speed * self.dt + .02)

    def stopping(self):
        """``(offset, seconds)``: where the reference comes to rest if commanded zero now.

        Solved by Ruckig offline with the same limits and synchronisation as ``step``,
        so a controller can act on the motion already in flight.
        """
        from ruckig import ControlInterface, Trajectory

        q, v, a = (np.array(value, float) for value in (self.q, self.v, self.a))
        if not (np.any(np.abs(v) > 1e-9) or np.any(np.abs(a) > 1e-9)):
            return np.zeros(self.dof), 0.
        inp = InputParameter(self.dof)
        inp.control_interface = ControlInterface.Velocity
        inp.current_position, inp.current_velocity, inp.current_acceleration = \
            q.tolist(), v.tolist(), a.tolist()
        inp.target_velocity = inp.target_acceleration = [0.0] * self.dof
        inp.max_velocity = self.max_velocity.tolist()
        inp.max_acceleration = self.max_acceleration.tolist()
        inp.max_jerk = self.max_jerk.tolist()
        trajectory = Trajectory(self.dof)
        if Ruckig(self.dof).calculate(inp, trajectory) not in (Result.Working, Result.Finished):
            return np.zeros(self.dof), 0.
        duration = float(trajectory.duration)
        final = np.asarray(trajectory.at_time(duration)[0], float)
        return final - q, duration

    @property
    def stopped(self) -> bool:
        return bool(np.max(np.abs(self.v)) < 1e-8 and np.max(np.abs(self.a)) < 1e-8)


def progress_allowed(reference_gap: float, tracking_gap: float,
                     max_reference_gap: float, max_tracking_gap: float) -> bool:
    """Shared action clock gate: never advance actions ahead of the arm."""
    return float(reference_gap) <= float(max_reference_gap) and \
        float(tracking_gap) <= float(max_tracking_gap)


def gripper_allowed(reference_gap: float, tracking_gap: float,
                    reference_tolerance: float, tracking_tolerance: float) -> bool:
    """Gripper changes wait until the arm has reached the action target."""
    return (float(reference_gap) <= float(reference_tolerance)
            and float(tracking_gap) <= float(tracking_tolerance))


@dataclass
class ContinuousReferenceInfo:
    """Small diagnostic summary used by callers and tests."""

    backend: str
    dof: int
    dt: float

    def as_dict(self) -> dict:
        return {'backend': self.backend, 'dof': self.dof, 'dt': self.dt}
