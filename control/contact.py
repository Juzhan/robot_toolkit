"""Sensorless contact detection from joint torque estimated from motor current.

An arm that reports joint torque derived from motor current (Piper, UR CB3, most
arms without torque sensors) can tell when something pushes back. The default model is
quasi-static, for the slow motions station moves used to make: per joint ``j``::

    effort_j ~ k_j * gravity_j(q) + c_j * tanh(qd_j / 0.02) + v_j * qd_j + b_j

Optionally (``dynamics='rnea'``) the rigid-body term is the full inverse dynamics of
the URDF, for fast motions whose inertial and Coriolis torques are not negligible::

    effort_j ~ k_j * [M(q) qdd + C(q, qd) qd + g(q)]_j
               + c_j * tanh(qd_j / 0.02) + v_j * qd_j + b_j

where ``M(q) qdd + C qd + g`` is computed with Drake's recursive Newton-Euler algorithm
(``CalcInverseDynamics`` minus the gravity generalized force; evaluated with
``CalcGravityGeneralizedForces``). The monitor estimates ``qdd`` from its own stream of
joint positions with a short causal quadratic fit (:class:`AccelerationEstimator`),
keeping the acceleration estimate at the timestamp of the torque sample. ``gravity_j``
and the full rigid-body term both come from the URDF through Drake
(``pip install drake``); ``k`` absorbs mass errors such as an unmodelled tool or camera,
``c``/``v`` Coulomb and viscous friction, ``b`` an offset. ``ContactModel.fit``
estimates them by least squares from free (contact-free) motion. ``residual`` is then
the unexplained torque.

Optional additional payload bodies (for example a paddle clamped in the gripper, or a
wrist camera, when the URDF lacks them) are welded onto a link as point masses with an
optional central inertia::

    payload=[{'link': 'link6', 'mass_kg': 0.09, 'com_m': [0.0, -0.004, 0.22]}]

The bundled Piper X URDF already includes the gripper body and fingers; add only the
paddle, camera or other loads it does not model.

Contact is judged on the change of that residual since the motion started, not on its
absolute value: at rest, static friction and pose-dependent model error leave an
offset of up to about a newton metre that no smooth model removes, and an arm resting
where that offset is large would otherwise never be allowed to move again, not even
away from what it touches. Thresholds are therefore fitted to how much the residual
departs from its value at the start of each contact-free motion. ``check`` names the
joint whose unexplained torque grew by more than its threshold; a shrinking residual,
as when the arm leaves an object it rested on, never trips it.

The torque comes from one of two signals. ``effort`` (Piper) is the whole joint torque, so
gravity has to be modelled. ``external_effort`` (UR) is what the measured current exceeds the
controller's own dynamic model by, in ``RobotState.extra['external_effort_nm']``: gravity is
already removed, ``k`` is 0 and neither a URDF nor Drake is needed.

This detects contact; it does not measure force precisely. Model error and friction
set the smallest detectable push, which the calibration reports per joint.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

_FRICTION_SPEED = 0.02          # rad/s over which Coulomb friction turns on
SIGNALS = ('effort', 'external_effort')
DYNAMICS = ('gravity', 'rnea')
DEFAULT_ACCEL_WINDOW_S = 0.05   # causal quadratic-fit window of the qdd estimator
DEFAULT_ACCEL_CUTOFF_HZ = 0.0   # optional first-order low-pass on qdd (0 = off)
PAYLOAD_KEYS = frozenset({'link', 'mass_kg', 'com_m', 'inertia_kg_m2'})
ACCEL_FILTER_KEYS = frozenset({'window_s', 'cutoff_hz'})


def _normalize_payload(payload) -> list[dict]:
    """Validate payload entries: ``[{link, mass_kg, com_m?, inertia_kg_m2?}, ...]``.

    ``like``: ``com_m`` is in the link frame (m, default origin) and ``inertia_kg_m2``
    is the central inertia about the centre of mass in that frame, either the three
    diagonal moments ``[ixx, iyy, izz]`` or a symmetric 3x3 matrix (default zero: a
    point mass).
    """
    if payload is None:
        return []
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, (list, tuple)):
        raise ValueError('payload must be a body dict or a list of body dicts')
    entries = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f'payload[{index}] must be an object')
        unknown = set(item) - PAYLOAD_KEYS
        if unknown:
            raise ValueError(f'payload[{index}] does not accept {sorted(unknown)}')
        link = item.get('link')
        if not isinstance(link, str) or not link:
            raise ValueError(f'payload[{index}] needs a link name')
        mass = item.get('mass_kg')
        if isinstance(mass, bool) or not isinstance(mass, (int, float)):
            raise ValueError(f'payload[{index}].mass_kg must be a number')
        mass = float(mass)
        if not np.isfinite(mass) or mass < 0:
            raise ValueError(f'payload[{index}].mass_kg must be finite and >= 0')
        com = np.asarray(item.get('com_m', [0.0, 0.0, 0.0]), float).reshape(-1)
        if com.shape != (3,) or not np.isfinite(com).all():
            raise ValueError(f'payload[{index}].com_m must be three finite numbers (m)')
        inertia = np.asarray(item.get('inertia_kg_m2', np.zeros(3)), float)
        if inertia.shape == (3,):
            if not np.isfinite(inertia).all() or np.any(inertia < 0):
                raise ValueError(f'payload[{index}].inertia_kg_m2 must be >= 0')
            diag = inertia
            products = (0.0, 0.0, 0.0)
        elif inertia.shape == (3, 3):
            if not np.isfinite(inertia).all() or not np.allclose(inertia, inertia.T, atol=1e-12):
                raise ValueError(f'payload[{index}].inertia_kg_m2 matrix must be finite and symmetric')
            if np.any(np.linalg.eigvalsh(inertia) < -1e-12):
                raise ValueError(f'payload[{index}].inertia_kg_m2 matrix must be positive semidefinite')
            diag = np.diag(inertia)
            products = (inertia[0, 1], inertia[0, 2], inertia[1, 2])
        else:
            raise ValueError(f'payload[{index}].inertia_kg_m2 must be [ixx, iyy, izz] or a 3x3 matrix')
        entries.append({'link': link, 'mass_kg': mass, 'com_m': com.tolist(),
                        'inertia_kg_m2': inertia.tolist()})
    return entries


def accel_filter_settings(settings=None) -> dict:
    """Validated ``{'window_s', 'cutoff_hz'}`` from a contact/accel filter mapping."""
    settings = {} if settings is None else dict(settings)
    unknown = set(settings) - ACCEL_FILTER_KEYS
    if unknown:
        raise ValueError(f'accel_filter does not accept {sorted(unknown)}')
    window = settings.get('window_s', DEFAULT_ACCEL_WINDOW_S)
    cutoff = settings.get('cutoff_hz', DEFAULT_ACCEL_CUTOFF_HZ)
    if isinstance(window, bool) or not isinstance(window, (int, float)):
        raise ValueError('accel_filter.window_s must be a number (s)')
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise ValueError('accel_filter.cutoff_hz must be a number (Hz)')
    window, cutoff = float(window), float(cutoff)
    if not np.isfinite(window) or not 0.005 <= window <= 0.5:
        raise ValueError('accel_filter.window_s must be in [0.005, 0.5] s')
    if not np.isfinite(cutoff) or not 0.0 <= cutoff <= 100.0:
        raise ValueError('accel_filter.cutoff_hz must be in [0, 100] Hz')
    return {'window_s': window, 'cutoff_hz': cutoff}


class AccelerationEstimator:
    """Causal joint acceleration from a stream of ``(t, q)`` samples.

    Fits a quadratic to the positions of the last ``window_s`` seconds and evaluates its
    second derivative at the newest timestamp (a causal Savitzky-Golay endpoint estimate).
    The estimate therefore lags the true acceleration by roughly ``window_s / 2``
    (25 ms at 1-3 Hz for the default 0.05 s window; attenuation below 3 % up to 3 Hz)
    and is time-aligned with the torque sample read at the same instant. ``cutoff_hz``
    optionally applies a first-order low-pass to the acceleration (``0`` disables it;
    time constant ``1 / (2 pi f)``). Duplicate timestamps are ignored; a gap longer than
    ``reset_after_s`` restarts the history.
    """

    def __init__(self, window_s=DEFAULT_ACCEL_WINDOW_S, cutoff_hz=DEFAULT_ACCEL_CUTOFF_HZ,
                 reset_after_s=0.5):
        self.settings = accel_filter_settings({'window_s': window_s, 'cutoff_hz': cutoff_hz})
        self.window_s = self.settings['window_s']
        self.cutoff_hz = self.settings['cutoff_hz']
        self.reset_after_s = float(reset_after_s)
        self.reset()

    def reset(self) -> None:
        """Forget the sample history and the low-pass state."""
        self._times = deque()
        self._positions = deque()
        self._last_t = None
        self._value = None
        self._filtered = None

    @property
    def value(self):
        """Latest acceleration estimate (rad/s^2 per joint), or ``None`` before any sample."""
        return None if self._value is None else self._value.copy()

    def update(self, t, q) -> np.ndarray:
        """Add one sample and return the acceleration estimate at time ``t``."""
        t = float(t)
        q = np.asarray(q, float).reshape(-1)
        if not np.isfinite(t):
            return self._zeros(q)
        if self._value is not None and self._value.shape != q.shape:
            self.reset()
        if self._last_t is not None:
            dt = t - self._last_t
            if dt <= 1e-5:
                return self._value.copy() if self._value is not None else np.zeros_like(q)
            if dt > self.reset_after_s:
                self.reset()
        self._times.append(t)
        self._positions.append(q.copy())
        while self._times and self._times[0] < t - self.window_s:
            self._times.popleft()
            self._positions.popleft()
        span = (self._times[-1] - self._times[0]) if len(self._times) > 1 else 0.0
        if len(self._times) >= 3 and span > 1e-4:
            times = np.asarray(self._times, float) - t
            positions = np.asarray(self._positions, float)
            u = times / self.window_s
            basis = np.column_stack((np.ones_like(u), u, u * u))
            coeff, *_ = np.linalg.lstsq(basis, positions, rcond=None)
            raw = 2.0 * coeff[2] / (self.window_s ** 2)
        else:
            raw = np.zeros_like(q)
        if self.cutoff_hz > 0:
            if self._filtered is None:
                self._filtered = raw.copy()
            else:
                dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
                alpha = 1.0 - float(np.exp(-2.0 * np.pi * self.cutoff_hz * dt))
                self._filtered = self._filtered + alpha * (raw - self._filtered)
            value = self._filtered.copy()
        else:
            value = raw.copy()
        self._last_t = t
        self._value = value
        return value.copy()

    @staticmethod
    def _zeros(q):
        zero = np.zeros_like(q)
        return zero

    def lag_s(self) -> float:
        """Approximate delay of the estimate (half the regression window plus low-pass)."""
        return 0.5 * self.window_s + (1.0 / (2.0 * np.pi * self.cutoff_hz)
                                      if self.cutoff_hz > 0 else 0.0)


def offline_acceleration(t, q, window_s=DEFAULT_ACCEL_WINDOW_S) -> np.ndarray:
    """Centred quadratic-fit acceleration (rad/s^2) for offline calibration samples.

    Uses the same regression as :class:`AccelerationEstimator` but centred on each
    sample (non-causal), so free-motion calibration data gets a low-noise ``qdd``.
    """
    t = np.asarray(t, float).reshape(-1)
    q = np.asarray(q, float)
    if q.ndim != 2 or q.shape[0] != t.size:
        raise ValueError('t and q must have matching sample counts')
    count = t.size
    out = np.zeros_like(q)
    window_s = float(window_s)
    if window_s <= 0:
        raise ValueError('window_s must be positive')
    for index in range(count):
        mask = np.abs(t - t[index]) <= window_s
        if np.count_nonzero(mask) < 3 or np.ptp(t[mask]) < 1e-4:
            continue
        times = t[mask] - t[index]
        scale = max(np.max(np.abs(times)), 1e-9)
        u = times / scale
        basis = np.column_stack((np.ones_like(u), u, u * u))
        coeff, *_ = np.linalg.lstsq(basis, q[mask], rcond=None)
        out[index] = 2.0 * coeff[2] / (scale * scale)
    return out


def measured_torque(state, signal='effort'):
    """Joint torque (N·m) of a robot or station state for ``signal``, or ``None``."""
    if signal == 'effort':
        return getattr(state, 'effort', None)
    value = (getattr(state, 'extra', None) or {}).get('external_effort_nm')
    return None if value is None else np.asarray(value, float)


class ContactModel:
    def __init__(self, urdf, joint_names, parameters=None, thresholds=None, fixed_joints=None,
                 base_link='base_link', signal='effort', dynamics='gravity', payload=None):
        """``parameters``: (joints, 4) rows ``[k, c, v, b]``; ``thresholds``: N·m per joint.

        ``dynamics``: ``'gravity'`` (default, quasi-static) or ``'rnea'`` (full rigid-body
        inverse dynamics including ``M(q) qdd + C(q, qd) qd``). ``payload``: optional
        additional rigid bodies welded to URDF links, e.g. a paddle or wrist camera (see
        the module docstring).
        """
        if signal not in SIGNALS:
            raise ValueError(f'contact signal must be one of {SIGNALS}, not {signal!r}')
        if dynamics not in DYNAMICS:
            raise ValueError(f'contact dynamics must be one of {DYNAMICS}, not {dynamics!r}')
        if signal == 'effort' and urdf is None:
            raise ValueError('the effort signal needs a URDF for its gravity term')
        if dynamics == 'rnea' and (signal != 'effort' or urdf is None):
            raise ValueError('the rnea contact dynamics only applies to the effort signal with a URDF')
        self.signal = signal
        self.urdf = None if urdf is None else str(urdf)
        self.joint_names = list(joint_names)
        count = len(self.joint_names)
        self.parameters = (np.tile([1., 0., 0., 0.], (count, 1)) if parameters is None
                           else np.asarray(parameters, float).reshape(count, 4))
        self.thresholds = None if thresholds is None else np.asarray(thresholds, float).reshape(count)
        self.fixed_joints = dict(fixed_joints or {})
        self.base_link = base_link
        self.dynamics = dynamics
        self.payload = _normalize_payload(payload)
        self._plant = None
        self._context = None
        self._forces = None
        self._lock = threading.Lock()

    def configure(self, *, dynamics=None, payload=None) -> 'ContactModel':
        """Change the dynamics mode and/or payload, discarding any built plant.

        Switching to ``'rnea'`` or adding a payload validates the URDF, joints and
        payload links immediately by building the Drake plant, so a bad configuration
        is refused at startup instead of silently leaving the monitor unarmed.
        """
        if dynamics is not None:
            if dynamics not in DYNAMICS:
                raise ValueError(f'contact dynamics must be one of {DYNAMICS}, not {dynamics!r}')
            if dynamics == 'rnea' and (self.signal != 'effort' or self.urdf is None):
                raise ValueError('the rnea contact dynamics only applies to the effort signal with a URDF')
        entries = None if payload is None else _normalize_payload(payload)
        old_dynamics, old_payload = self.dynamics, self.payload
        changed = False
        with self._lock:
            if dynamics is not None and dynamics != self.dynamics:
                self.dynamics = dynamics
                changed = True
            if entries is not None and entries != self.payload:
                self.payload = entries
                changed = True
            if changed:
                self._plant, self._context, self._forces = None, None, None
        if changed and (self.dynamics == 'rnea' or self.payload):
            try:
                self._load()
            except Exception:
                with self._lock:
                    self.dynamics, self.payload = old_dynamics, old_payload
                    self._plant, self._context, self._forces = None, None, None
                raise
        return self

    # ---------------------------------------------------------- persistence
    @classmethod
    def load(cls, path, base_dir=None) -> 'ContactModel':
        path = Path(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        urdf = None if data.get('urdf') is None else Path(data['urdf'])
        if urdf is not None and not urdf.is_absolute():
            for root in (Path(base_dir or '.'), path.parent, Path(__file__).resolve().parents[2],
                         Path(__file__).resolve().parents[1]):
                if (root / urdf).exists():
                    urdf = root / urdf
                    break
        return cls(urdf, data['joint_names'], data['parameters'], data['thresholds_nm'],
                   data.get('fixed_joints'), data.get('base_link', 'base_link'),
                   data.get('signal', 'effort'), data.get('dynamics', 'gravity'),
                   data.get('payload'))

    def to_dict(self, urdf=None, **notes) -> dict:
        urdf = urdf or self.urdf
        model = ('k*(M(q)qdd + C(q,qd)qd + g(q)) + c*tanh(qd/0.02) + v*qd + b (rnea)'
                 if self.dynamics == 'rnea' else
                 'k*gravity + c*tanh(qd/0.02) + v*qd + b (quasi-static)')
        return {'version': 1, 'signal': self.signal, 'urdf': None if urdf is None else str(urdf),
                'joint_names': self.joint_names,
                'fixed_joints': self.fixed_joints, 'base_link': self.base_link,
                'dynamics': self.dynamics, 'payload': self.payload or None,
                'model': model,
                'thresholds': 'change of the residual since the motion started',
                'parameters': np.round(self.parameters, 6).tolist(),
                'thresholds_nm': None if self.thresholds is None else np.round(self.thresholds, 4).tolist(),
                **notes}

    # ---------------------------------------------------------------- model
    def _load(self):
        if self._plant is not None:
            return
        from pydrake.math import RigidTransform
        from pydrake.multibody.parsing import Parser
        from pydrake.multibody.plant import MultibodyPlant
        from pydrake.multibody.tree import MultibodyForces, RotationalInertia, SpatialInertia

        from ..core.drake_collision import drake_urdf

        plant = MultibodyPlant(0.0)
        model = Parser(plant).AddModels(str(drake_urdf(self.urdf)))[0]
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(self.base_link, model))
        for index, entry in enumerate(self.payload):
            if plant.HasBodyNamed(entry['link'], model):
                target = plant.GetFrameByName(entry['link'], model)
            else:
                raise ValueError(f'payload link {entry["link"]!r} is not a body of {self.urdf}')
            inertia = np.asarray(entry['inertia_kg_m2'], float)
            if inertia.ndim == 1:
                rotational = RotationalInertia(float(inertia[0]), float(inertia[1]), float(inertia[2]))
            else:
                rotational = RotationalInertia(float(inertia[0, 0]), float(inertia[1, 1]),
                                               float(inertia[2, 2]), float(inertia[0, 1]),
                                               float(inertia[0, 2]), float(inertia[1, 2]))
            spatial = SpatialInertia.MakeFromCentralInertia(
                float(entry['mass_kg']), np.asarray(entry['com_m'], float), rotational)
            body = plant.AddRigidBody(f'contact_payload_{index}_{entry["link"]}', model, spatial)
            plant.WeldFrames(target, body.body_frame(), RigidTransform())
        plant.Finalize()
        self._index = np.array([plant.GetJointByName(n, model).position_start() for n in self.joint_names])
        self._velocity_index = np.array([plant.GetJointByName(n, model).velocity_start()
                                         for n in self.joint_names])
        self._positions = np.zeros(plant.num_positions())
        for name, value in self.fixed_joints.items():
            self._positions[plant.GetJointByName(name, model).position_start()] = float(value)
        self._context = plant.CreateDefaultContext()
        self._forces = MultibodyForces(plant)
        self._plant = plant

    def gravity(self, q) -> np.ndarray:
        """Joint torques (N·m) that hold the arm still against gravity at ``q``."""
        if self.signal != 'effort':
            return np.zeros(len(self.joint_names))
        self._load()
        positions = self._positions.copy()
        positions[self._index] = np.asarray(q, float)
        with self._lock:
            self._plant.SetPositions(self._context, positions)
            return -self._plant.CalcGravityGeneralizedForces(self._context)[self._velocity_index]

    def dynamics_torque(self, q, qd=None, qdd=None) -> np.ndarray:
        """Rigid-body torque regressor: gravity (default) or full RNEA inverse dynamics.

        With ``dynamics='rnea'`` returns ``M(q) qdd + C(q, qd) qd + g(q)`` in N·m,
        computed with Drake's ``CalcInverseDynamics`` minus the gravity generalized
        force. Missing ``qd``/``qdd`` are treated as zero, so ``qdd=0`` reduces to the
        quasi-static gravity plus Coriolis torque. With ``dynamics='gravity'`` it is
        just :meth:`gravity` and ``qd``/``qdd`` are ignored.
        """
        if self.signal != 'effort':
            return np.zeros(len(self.joint_names))
        if self.dynamics == 'gravity':
            return self.gravity(q)
        self._load()
        q = np.asarray(q, float).reshape(-1)
        qd = np.zeros_like(q) if qd is None else np.asarray(qd, float).reshape(-1)
        qdd = np.zeros_like(q) if qdd is None else np.asarray(qdd, float).reshape(-1)
        count = len(self.joint_names)
        if q.shape != (count,) or qd.shape != (count,) or qdd.shape != (count,):
            raise ValueError(f'q, qd and qdd must each have {count} joints')
        positions = self._positions.copy()
        positions[self._index] = q
        velocities = np.zeros(self._plant.num_velocities())
        velocities[self._velocity_index] = qd
        accelerations = np.zeros(self._plant.num_velocities())
        accelerations[self._velocity_index] = qdd
        with self._lock:
            self._plant.SetPositions(self._context, positions)
            self._plant.SetVelocities(self._context, velocities)
            tau = (self._plant.CalcInverseDynamics(self._context, accelerations, self._forces)
                   - self._plant.CalcGravityGeneralizedForces(self._context))
        return tau[self._velocity_index]

    @staticmethod
    def _regressors(gravity, qd):
        qd = np.asarray(qd, float)
        return np.stack([gravity, np.tanh(qd / _FRICTION_SPEED), qd, np.ones_like(qd)], axis=-1)

    def predict(self, q, qd, qdd=None) -> np.ndarray:
        """Torque the model expects without contact.

        In ``'rnea'`` mode ``qdd`` is the joint acceleration (rad/s^2) aligned in time
        with ``q``, ``qd`` and the effort; omitted it is taken as zero.
        """
        torque = (self.gravity(q) if self.dynamics == 'gravity'
                  else self.dynamics_torque(q, qd, qdd))
        return np.einsum('jk,jk->j', self._regressors(torque, qd), self.parameters)

    def residual(self, q, qd, effort, qdd=None) -> np.ndarray:
        """Measured minus expected torque: an estimate of the external joint torque."""
        return np.asarray(effort, float) - self.predict(q, qd, qdd)

    def pressure(self, q, qd, effort, baseline=None, qdd=None) -> dict:
        """``{joint, residual_nm, threshold_nm, ratio}`` of the joint closest to its threshold.

        With a ``baseline`` (the residual when the motion started) ``ratio`` is how far the
        unexplained torque has grown towards the threshold (0 none, 1 at the stop line;
        a shrinking residual, as when leaving an object the motion started on, counts as
        0) and ``residual_nm`` is the change since the baseline; without one the residual
        itself is compared.
        """
        return self.pressure_of(self.residual(q, qd, effort, qdd), baseline)

    def pressure_of(self, residual, baseline=None, ceiling=None) -> dict:
        """``pressure`` for a residual already computed.

        ``ceiling`` (N·m per joint, from a motion already stopped on contact) caps the
        absolute unexplained torque: going beyond it by more than a quarter threshold
        counts as the stop line too, so repeated motions cannot push harder step by step.
        """
        if self.thresholds is None:
            raise ValueError('the contact model has no thresholds; fit it first')
        residual = np.asarray(residual, float)
        if baseline is None:
            growth = np.abs(residual)
            change = residual
        else:
            baseline = np.asarray(baseline, float)
            growth = np.abs(residual) - np.abs(baseline)
            change = residual - baseline
        ratio = np.maximum(growth, 0.) / self.thresholds
        if ceiling is not None:
            # Relative to the higher of the ceiling and this motion's start, so a motion
            # starting slightly past it (the last stop's overshoot) can still back off.
            cap = np.asarray(ceiling, float)
            if baseline is not None:
                cap = np.maximum(cap, np.abs(baseline))
            beyond = (np.abs(residual) - cap) / (0.25 * self.thresholds)
            ratio = np.maximum(ratio, np.where(np.isfinite(beyond), beyond, 0.))
        worst = int(np.argmax(ratio))
        return {'joint': self.joint_names[worst], 'residual_nm': round(float(change[worst]), 3),
                'threshold_nm': round(float(self.thresholds[worst]), 3),
                'ratio': round(float(max(ratio[worst], 0.)), 2)}

    def check(self, q, qd, effort, baseline=None, qdd=None):
        """``pressure`` when some joint is past its threshold, else ``None``."""
        pressure = self.pressure(q, qd, effort, baseline, qdd)
        return pressure if pressure['ratio'] > 1. else None

    # ------------------------------------------------------------- fitting
    def fit(self, q, qd, effort, *, qdd=None, margin=1.5, floor_nm=0.3, still_rad_s=0.02) -> dict:
        """Fit ``[k, c, v, b]`` per joint to contact-free samples and set the thresholds.

        ``q``, ``qd``, ``effort``: (N, joints) in time order, motions separated by rests
        (every joint slower than ``still_rad_s``); in ``'rnea'`` mode ``qdd`` (N, joints)
        is required and aligns with each sample. Each threshold is ``margin`` times the
        99.9th percentile of how far a moving sample's residual departs from the last
        rest before it, at least ``floor_nm``. Returns per-joint fit statistics.
        """
        q, qd, effort = (np.asarray(v, float) for v in (q, qd, effort))
        if q.ndim != 2 or q.shape[1] != len(self.joint_names) or not (q.shape == qd.shape == effort.shape):
            raise ValueError('q, qd and effort must be (samples, joints) arrays of the same shape')
        if len(q) < 50:
            raise ValueError('at least 50 samples are needed')
        if self.dynamics == 'rnea':
            if qdd is None:
                raise ValueError('fitting the rnea contact dynamics needs qdd (samples, joints)')
            qdd = np.asarray(qdd, float)
            if qdd.shape != q.shape:
                raise ValueError('qdd must have the same (samples, joints) shape as q')
            model_torque = np.array([self.dynamics_torque(a, b, c)
                                     for a, b, c in zip(q, qd, qdd)])
        else:
            model_torque = np.array([self.gravity(row) for row in q])
        # A joint the rigid-body model barely loads (a vertical axis under the quasi-static
        # model, a wrist roll) gets no model torque term; fitting k to near-zero values
        # would only amplify noise.
        model_torque[:, np.std(model_torque, axis=0) < 1e-3] = 0.
        regressors = self._regressors(model_torque, qd)
        report = {}
        residuals = np.empty_like(effort)
        for j, name in enumerate(self.joint_names):
            solution, *_ = np.linalg.lstsq(regressors[:, j], effort[:, j], rcond=None)
            self.parameters[j] = solution
            residuals[:, j] = effort[:, j] - regressors[:, j] @ solution
        moving = np.abs(qd).max(axis=1) >= still_rad_s
        changes, baseline = [], None
        for row, active in zip(residuals, moving):
            if not active:
                baseline = row
            elif baseline is not None:
                changes.append(row - baseline)
        if len(changes) < 20:
            raise ValueError('the samples need motions that start from rest')
        spread = np.percentile(np.abs(np.asarray(changes)), 99.9, axis=0)
        self.thresholds = np.maximum(margin * spread, floor_nm)
        for j, name in enumerate(self.joint_names):
            report[name] = {'k': round(float(self.parameters[j, 0]), 4),
                            'coulomb_nm': round(float(self.parameters[j, 1]), 4),
                            'viscous_nm_s': round(float(self.parameters[j, 2]), 4),
                            'bias_nm': round(float(self.parameters[j, 3]), 4),
                            'residual_rms_nm': round(float(np.sqrt(np.mean(residuals[:, j] ** 2))), 4),
                            'threshold_nm': round(float(self.thresholds[j]), 4)}
        return report


class ContactMonitor:
    """Polls ``robot.state()`` during a motion and calls ``on_contact`` once on contact.

    A contact must persist for ``consecutive`` samples (about ``consecutive / rate_hz``
    seconds) so one noisy reading does not stop the arm.
    """

    # The arm counts as resting once no joint left this band (rad) for this long (s).
    REST_BAND_RAD, REST_S = 0.001, 0.3

    def __init__(self, model: ContactModel, robot, on_contact, *, rate_hz=100., consecutive=3,
                 memory=None, follow_rests=False, accel_filter=None):
        """``memory``: ``{'free', 'ceiling'}`` left by an earlier motion stopped on contact.

        While the arm still presses (its residual at rest stays half a threshold or more
        above ``free``, the residual before that contact), this motion may not raise any
        joint's unexplained torque past ``ceiling``; ``memory`` afterwards holds what the
        next motion should inherit (``None`` once the contact is released).

        ``follow_rests`` is for a stream of many motions (a servo session): each rest becomes
        the zero of what follows, as the thresholds were fitted. A rest that already shows half
        a threshold of new load is not taken, and the zero never moves further than one
        threshold from the first, so pressing on in small steps still stops.

        ``accel_filter``: ``{'window_s', 'cutoff_hz'}`` for the causal acceleration
        estimator used when ``model.dynamics == 'rnea'`` (ignored otherwise).
        """
        self.model, self.robot, self.on_contact = model, robot, on_contact
        self.period, self.consecutive = 1. / float(rate_hz), int(consecutive)
        self.memory = memory
        self.detected = None
        self.peak = None                  # the highest pressure seen, over the threshold or not
        self.latest = None                # the pressure now
        self.follow_rests = bool(follow_rests)
        # Joints over the last half second: where a stopped motion came from.
        self.recent = deque(maxlen=max(2, int(0.5 * float(rate_hz))))
        self.accel_filter = accel_filter_settings(accel_filter)
        self._accel = (AccelerationEstimator(**self.accel_filter)
                       if getattr(model, 'dynamics', 'gravity') == 'rnea' else None)
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        state = self.robot.state()
        torque = measured_torque(state, self.model.signal)
        if torque is None or state.q is None:
            return None
        q = np.asarray(state.q, float)
        qd = np.zeros_like(q) if state.qd is None else np.asarray(state.qd, float)
        t = getattr(state, 't', None)
        try:
            t = float(t)
        except (TypeError, ValueError):
            t = None
        return t, q, qd, np.asarray(torque, float)

    def _residual(self, sample) -> np.ndarray:
        t, q, qd, torque = sample
        if self._accel is None:
            return self.model.residual(q, qd, torque)
        if t is None or not np.isfinite(t):
            t = time.monotonic()
        qdd = self._accel.update(t, q)
        return self.model.residual(q, qd, torque, qdd)

    def __enter__(self):
        # The arm is at rest before the stream starts: its residual is this motion's zero.
        try:
            if self._accel is not None:
                self._accel.reset()
            sample = self._sample()
            self.baseline = None if sample is None else self._residual(sample)
        except Exception:
            self.baseline = None          # no zero for this motion: it runs unmonitored
        self._origin = self.baseline
        self._rest_q, self._rest_since = None, 0.
        if self.memory is not None and self.baseline is not None:
            loaded = np.isfinite(self.memory['ceiling'])
            pressing = np.abs(self.baseline) - np.abs(self.memory['free']) >= 0.5 * self.model.thresholds
            if not np.any(pressing & loaded):
                self.memory = None        # the earlier contact has been released
        self._thread = threading.Thread(target=self._run, name='contact-monitor', daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1.)

    @property
    def active(self) -> bool:
        """Whether contact is being watched: the arm reported a torque to start from."""
        return self.baseline is not None and self._thread is not None and self._thread.is_alive()

    def _follow_rest(self, q, residual, now):
        if self._rest_q is None or np.max(np.abs(q - self._rest_q)) > self.REST_BAND_RAD:
            self._rest_q, self._rest_since = np.array(q, float), now
            return
        if now - self._rest_since < self.REST_S:
            return
        self._rest_since = now
        if np.any(np.abs(residual) - np.abs(self.baseline) >= 0.5 * self.model.thresholds):
            return
        reach = np.abs(self._origin) + self.model.thresholds
        self.baseline = np.clip(residual, -reach, reach)

    def _run(self):
        streak = 0
        while not self._stop.wait(self.period):
            if self.baseline is None:
                return
            try:
                sample = self._sample()
                if sample is None:
                    continue
                residual = self._residual(sample)
                pressure = self.model.pressure_of(
                    residual, self.baseline, None if self.memory is None else self.memory['ceiling'])
            except Exception:
                continue
            self.latest = pressure
            if self.detected is None:
                self.recent.append(np.array(sample[1], float))
                if self.follow_rests:
                    self._follow_rest(sample[1], residual, time.monotonic())
            if self.peak is None or pressure['ratio'] > self.peak['ratio']:
                self.peak = pressure
            hit = pressure if pressure['ratio'] > 1. else None
            streak = streak + 1 if hit is not None else 0
            if streak >= self.consecutive and self.detected is None:
                self.detected = hit
                if self.memory is None:
                    # Remember where pushing stopped; later motions may not push past it.
                    loaded = np.abs(residual) - np.abs(self.baseline) >= 0.5 * self.model.thresholds
                    self.memory = {'free': self.baseline,
                                   'ceiling': np.where(loaded, np.abs(residual), np.inf)}
                self.on_contact(hit)
