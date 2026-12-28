"""Sensorless contact detection from joint torque estimated from motor current.

An arm that reports joint torque derived from motor current (Piper, UR CB3, most
arms without torque sensors) can tell when something pushes back. Station motions
are slow, so a quasi-static model suffices: per joint ``j``::

    effort_j ~ k_j * gravity_j(q) + c_j * tanh(qd_j / 0.02) + v_j * qd_j + b_j

``gravity_j`` comes from the URDF through Drake (``pip install drake``); ``k`` absorbs
mass errors such as an unmodelled camera, ``c``/``v`` Coulomb and viscous friction,
``b`` an offset. ``ContactModel.fit`` estimates them by least squares from free
(contact-free) motion. ``residual`` is then the unexplained torque.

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


def measured_torque(state, signal='effort'):
    """Joint torque (N·m) of a robot or station state for ``signal``, or ``None``."""
    if signal == 'effort':
        return getattr(state, 'effort', None)
    value = (getattr(state, 'extra', None) or {}).get('external_effort_nm')
    return None if value is None else np.asarray(value, float)


class ContactModel:
    def __init__(self, urdf, joint_names, parameters=None, thresholds=None, fixed_joints=None,
                 base_link='base_link', signal='effort'):
        """``parameters``: (joints, 4) rows ``[k, c, v, b]``; ``thresholds``: N·m per joint."""
        if signal not in SIGNALS:
            raise ValueError(f'contact signal must be one of {SIGNALS}, not {signal!r}')
        if signal == 'effort' and urdf is None:
            raise ValueError('the effort signal needs a URDF for its gravity term')
        self.signal = signal
        self.urdf = None if urdf is None else str(urdf)
        self.joint_names = list(joint_names)
        count = len(self.joint_names)
        self.parameters = (np.tile([1., 0., 0., 0.], (count, 1)) if parameters is None
                           else np.asarray(parameters, float).reshape(count, 4))
        self.thresholds = None if thresholds is None else np.asarray(thresholds, float).reshape(count)
        self.fixed_joints = dict(fixed_joints or {})
        self.base_link = base_link
        self._plant = None
        self._lock = threading.Lock()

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
                   data.get('signal', 'effort'))

    def to_dict(self, urdf=None, **notes) -> dict:
        urdf = urdf or self.urdf
        return {'version': 1, 'signal': self.signal, 'urdf': None if urdf is None else str(urdf),
                'joint_names': self.joint_names,
                'fixed_joints': self.fixed_joints, 'base_link': self.base_link,
                'model': 'k*gravity + c*tanh(qd/0.02) + v*qd + b (quasi-static)',
                'thresholds': 'change of the residual since the motion started',
                'parameters': np.round(self.parameters, 6).tolist(),
                'thresholds_nm': None if self.thresholds is None else np.round(self.thresholds, 4).tolist(),
                **notes}

    # ---------------------------------------------------------------- model
    def _load(self):
        if self._plant is not None:
            return
        from pydrake.multibody.parsing import Parser
        from pydrake.multibody.plant import MultibodyPlant

        from ..core.drake_collision import drake_urdf

        plant = MultibodyPlant(0.0)
        model = Parser(plant).AddModels(str(drake_urdf(self.urdf)))[0]
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName(self.base_link, model))
        plant.Finalize()
        self._index = np.array([plant.GetJointByName(n, model).position_start() for n in self.joint_names])
        self._velocity_index = np.array([plant.GetJointByName(n, model).velocity_start()
                                         for n in self.joint_names])
        self._positions = np.zeros(plant.num_positions())
        for name, value in self.fixed_joints.items():
            self._positions[plant.GetJointByName(name, model).position_start()] = float(value)
        self._context = plant.CreateDefaultContext()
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

    @staticmethod
    def _regressors(gravity, qd):
        qd = np.asarray(qd, float)
        return np.stack([gravity, np.tanh(qd / _FRICTION_SPEED), qd, np.ones_like(qd)], axis=-1)

    def predict(self, q, qd) -> np.ndarray:
        """Torque the model expects without contact."""
        return np.einsum('jk,jk->j', self._regressors(self.gravity(q), qd), self.parameters)

    def residual(self, q, qd, effort) -> np.ndarray:
        """Measured minus expected torque: an estimate of the external joint torque."""
        return np.asarray(effort, float) - self.predict(q, qd)

    def pressure(self, q, qd, effort, baseline=None) -> dict:
        """``{joint, residual_nm, threshold_nm, ratio}`` of the joint closest to its threshold.

        With a ``baseline`` (the residual when the motion started) ``ratio`` is how far the
        unexplained torque has grown towards the threshold (0 none, 1 at the stop line;
        a shrinking residual, as when leaving an object the motion started on, counts as
        0) and ``residual_nm`` is the change since the baseline; without one the residual
        itself is compared.
        """
        return self.pressure_of(self.residual(q, qd, effort), baseline)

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

    def check(self, q, qd, effort, baseline=None):
        """``pressure`` when some joint is past its threshold, else ``None``."""
        pressure = self.pressure(q, qd, effort, baseline)
        return pressure if pressure['ratio'] > 1. else None

    # ------------------------------------------------------------- fitting
    def fit(self, q, qd, effort, *, margin=1.5, floor_nm=0.3, still_rad_s=0.02) -> dict:
        """Fit ``[k, c, v, b]`` per joint to contact-free samples and set the thresholds.

        ``q``, ``qd``, ``effort``: (N, joints) in time order, motions separated by rests
        (every joint slower than ``still_rad_s``). Each threshold is ``margin`` times the
        99.9th percentile of how far a moving sample's residual departs from the last
        rest before it, at least ``floor_nm``. Returns per-joint fit statistics.
        """
        q, qd, effort = (np.asarray(v, float) for v in (q, qd, effort))
        if q.ndim != 2 or q.shape[1] != len(self.joint_names) or not (q.shape == qd.shape == effort.shape):
            raise ValueError('q, qd and effort must be (samples, joints) arrays of the same shape')
        if len(q) < 50:
            raise ValueError('at least 50 samples are needed')
        gravity = np.array([self.gravity(row) for row in q])
        # A joint gravity barely loads (a vertical axis, a wrist roll) gets no gravity term;
        # fitting k to near-zero values would only amplify noise.
        gravity[:, np.std(gravity, axis=0) < 1e-3] = 0.
        regressors = self._regressors(gravity, qd)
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
                 memory=None, follow_rests=False):
        """``memory``: ``{'free', 'ceiling'}`` left by an earlier motion stopped on contact.

        While the arm still presses (its residual at rest stays half a threshold or more
        above ``free``, the residual before that contact), this motion may not raise any
        joint's unexplained torque past ``ceiling``; ``memory`` afterwards holds what the
        next motion should inherit (``None`` once the contact is released).

        ``follow_rests`` is for a stream of many motions (a servo session): each rest becomes
        the zero of what follows, as the thresholds were fitted. A rest that already shows half
        a threshold of new load is not taken, and the zero never moves further than one
        threshold from the first, so pressing on in small steps still stops.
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
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        state = self.robot.state()
        torque = measured_torque(state, self.model.signal)
        if torque is None or state.q is None:
            return None
        qd = np.zeros_like(state.q) if state.qd is None else state.qd
        return state.q, qd, torque

    def __enter__(self):
        # The arm is at rest before the stream starts: its residual is this motion's zero.
        try:
            sample = self._sample()
            self.baseline = None if sample is None else self.model.residual(*sample)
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
                residual = self.model.residual(*sample)
                pressure = self.model.pressure_of(
                    residual, self.baseline, None if self.memory is None else self.memory['ceiling'])
            except Exception:
                continue
            self.latest = pressure
            if self.detected is None:
                self.recent.append(np.array(sample[0], float))
                if self.follow_rests:
                    self._follow_rest(sample[0], residual, time.monotonic())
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
