"""Joint-delta policy controller: pure logic (no I/O, no torch).

Per tick the policy reads ``[ball position / blade_radius (2), filtered ball velocity (2),
(q - shift - home) / joint_scale (n), smoothed qd * joint_velocity_scale (n),
action history (H*n, in the manifest's ``history_order``: RLinf training stores oldest first,
the legacy so101-piper format newest first), leaky integral (2)]`` and outputs a joint step. The action is
clipped to [-1, 1], low-passed with the manifest EMA and added to the integrated target, which stays
within ``HOME +/- max_offset_rad`` and the station's limits. Ball glitches are dropped by the
constant-velocity gate, as missed frames (``filter_ball`` in "gate" mode).
"""

from __future__ import annotations

import numpy as np

from .bundle import PolicyBundle

BALL_GATE_M = 0.02     # a detection this far from the constant-velocity prediction is a glitch
BALL_GATE_FRAMES = 2   # ... dropped at most this many frames in a row
TRACK_LENGTH = 6       # on-blade samples kept for the velocity filter


class JointDeltaController:
    """Stateful controller around a ``PolicyBundle``; feed ``step(state, frame_t, detection)`` per tick."""

    def __init__(self, bundle: PolicyBundle, lower, upper, shift=None):
        self.bundle = bundle
        self.manifest = bundle.manifest
        self.obs = bundle.observation
        self.act = bundle.action
        self.n = bundle.joint_count
        self.home = bundle.home_rad
        self.dt = bundle.decision_dt_s
        self.blade_r = float(self.obs["blade_radius_m"])
        self.velocity_scale = float(self.obs["velocity_scale"])
        self.fd_alpha = float(self.obs.get("fd_alpha", 0.0))  # the EKF format has no FdVel
        self.joint_scale = float(self.obs.get("joint_scale", 1.0))
        self.joint_velocity_scale = float(self.obs.get("joint_velocity_scale", 1.0))
        self.qd_alpha = float(self.obs.get("joint_velocity_smoothing", 0.0))
        self.history = int(self.obs.get("action_history", 0))
        self.history_order = bundle.history_order
        self.integral_tau = float(self.obs["integral_tau_s"])
        self.action_mode = str(self.act.get("mode", "incremental"))
        self.step_rad = float(self.act.get("step_rad", 0.0))
        self.action_ema = float(self.act.get("ema", 1.0))
        self.max_offset = float(self.act.get("max_offset_rad", self.act.get("window_rad", 0.0)))
        self.action_window = float(self.act.get("window_rad", self.max_offset))
        self.action_alpha = float(self.act.get("alpha", self.action_ema))
        self.shift = np.zeros(self.n) if shift is None else np.asarray(shift, float)
        if self.shift.shape != (self.n,):
            raise ValueError(f"shift must have {self.n} values, got shape {self.shift.shape}")
        self.lower = np.asarray(lower, float)
        self.upper = np.asarray(upper, float)
        for name, value in (("lower", self.lower), ("upper", self.upper)):
            if value.shape != (self.n,):
                raise ValueError(f"{name} must have {self.n} values, got shape {value.shape}")
        if np.any(self.home < self.lower - self.shift) or np.any(self.home > self.upper - self.shift):
            raise ValueError("HOME (+ shift) lies outside the station's joint limits")
        self.contract = None
        contract = bundle.action_contract
        if contract is not None:
            from .contract import ActionContract

            self.contract = ActionContract(contract, self.n)
        self.reset()

    def reset(self) -> None:
        """Clear every filter, history and the integrated target (called when the ball is lost)."""
        self.track: list[tuple[float, np.ndarray]] = []
        self.last_frame_t = None
        self.hist = np.zeros((self.history, self.n), np.float32)
        self.filtered = np.zeros(self.n, np.float32)
        self.integ = np.zeros(2)
        self.fd_p: np.ndarray | None = None
        self.fd_v = np.zeros(2)
        self.qd = np.zeros(self.n)
        self.qd_raw = np.zeros(self.n)
        self.qd_from_station = False
        self.q_prev = None
        self.target: np.ndarray | None = None
        self.ball_state = None
        self.gated = 0

    def disarm(self) -> None:
        """Reset the action-dependent state while arming (the target restarts from the measured joints)."""
        self.target = None
        self.hist[:] = 0
        self.filtered[:] = 0
        self.integ[:] = 0

    def filter_ball(self, frame_t: float, measured: np.ndarray):
        """(position, gated) for a new detection.

        A detection farther than ``BALL_GATE_M`` from the constant-velocity prediction is dropped (as
        a missed frame), at most ``BALL_GATE_FRAMES`` in a row; then the filter restarts on it.
        Accepted detections pass through unsmoothed ("gate" mode: the policy filters the velocity).
        """
        measured = np.asarray(measured, float)
        if not self.track or self.ball_state is None:
            self.ball_state = (frame_t, measured[:2].copy(), np.zeros(2))
            self.gated = 0
            return measured, False
        t0, position, velocity = self.ball_state
        dt = max(frame_t - t0, 1e-3)
        predicted = position + velocity * dt
        residual = measured[:2] - predicted
        if np.linalg.norm(residual) > BALL_GATE_M and self.gated < BALL_GATE_FRAMES:
            self.gated += 1
            return measured, True
        if self.gated >= BALL_GATE_FRAMES and np.linalg.norm(residual) > BALL_GATE_M:
            self.ball_state = (frame_t, measured[:2].copy(), np.zeros(2))
            self.gated = 0
            self.track = []
            return measured, False
        self.gated = 0
        position, velocity = measured[:2].copy(), (measured[:2] - position) / dt
        self.ball_state = (frame_t, position, velocity)
        return np.concatenate([position, measured[2:3]]), False

    def update_joint_velocity(self, state: dict) -> np.ndarray:
        """Smoothed joint velocity used by the observation.

        By default this is a smoothed finite difference of consecutive ``state["q"]`` samples divided by
        the fixed decision period ``self.dt`` (training's ``DECISION_DT``, 1/30 s), matching the
        simulator's decision-rate ``(q_k - q_{k-1}) / DECISION_DT``; the state timestamp only gates a
        repeated sample. EMA weight ``joint_velocity_smoothing``.  ``state["qd"]`` (the station's
        driver joint velocity) is used only when ``prefer_station_qd`` is set: on the Piper it is far
        noisier than the finite difference.
        """
        q = np.asarray(state["q"], float)
        t = float(state["t"])
        driver = state.get("qd") if getattr(self, "prefer_station_qd", False) else None
        raw = None
        if driver is not None:
            driver = np.asarray(driver, float).ravel()
            if driver.shape[0] >= self.n and np.isfinite(driver[: self.n]).all():
                raw = driver[: self.n].copy()
        self.qd_from_station = raw is not None
        if raw is None:
            if self.q_prev is not None and t > self.q_prev[0]:
                raw = (q - self.q_prev[1]) / self.dt
            else:
                raw = np.zeros(self.n)
        self.qd_raw = raw.copy()
        if self.qd_alpha > 0:
            self.qd = (1.0 - self.qd_alpha) * self.qd + self.qd_alpha * raw
        else:
            self.qd = raw.copy()
        self.q_prev = (t, q)
        return q

    def step(self, state: dict, frame_t: float, detection: dict, **_) -> dict:
        """One control tick; returns the record (``would_command`` is None when blocked)."""
        q = self.update_joint_velocity(state)
        record = {"q": q.tolist(), "frame_t": frame_t, "ball": detection, "would_command": None}
        if detection["status"] != "seen":
            self.track, self.last_frame_t = [], None
            record["blocked"] = "ball_" + detection["status"]
            return record
        if frame_t != self.last_frame_t:
            self.last_frame_t = frame_t
            position, gated = self.filter_ball(frame_t, np.asarray(detection["on_blade_m"], float))
            record["ball_filtered_m"] = position.tolist()
            if gated:
                record["ball_gated"] = True
            else:
                self.track = (self.track + [(frame_t, position)])[-TRACK_LENGTH:]
                p = position[:2] / self.blade_r
                if self.fd_p is not None:
                    self.fd_v = (1.0 - self.fd_alpha) * self.fd_v + self.fd_alpha * (p - self.fd_p) * (
                        self.blade_r / self.dt / self.velocity_scale)
                self.fd_p = p
        if self.fd_p is None:
            record["blocked"] = "ball_gated"
            return record
        extra = []
        if self.integral_tau > 0:
            k = self.dt / self.integral_tau
            self.integ = (1.0 - k) * self.integ + k * self.fd_p
            extra = [self.integ]
        obs = np.concatenate([self.fd_p, self.fd_v, (q - self.shift - self.home) / self.joint_scale,
                              self.qd * self.joint_velocity_scale, self.history_block(), *extra]).astype(np.float32)
        return self.decide(obs, q, record)

    def history_block(self) -> np.ndarray:
        """The action history input in the manifest's order (``hist[0]`` is the newest action)."""
        return self.hist[::-1].ravel() if self.history_order == "oldest_first" else self.hist.ravel()

    def decide(self, obs: np.ndarray, q: np.ndarray, record: dict) -> dict:
        """Network + action filter + integrated target for one observation vector; fills ``record``."""
        if self.contract is not None:
            return self.contract.decide(self, obs, q, record)
        if self.target is None:
            self.target = q - self.shift
        raw_net = self.bundle.forward(obs).astype(np.float32)
        raw = np.clip(raw_net, -1.0, 1.0)
        self.filtered = self.action_ema * raw + (1.0 - self.action_ema) * self.filtered
        action = self.filtered.astype(np.float32)
        target = self.target + action * self.step_rad
        # Training's decode_action keeps the integrated target within HOME +/- max_offset_rad; the
        # station limits still apply on top of that.
        target = np.clip(target, self.home - self.max_offset, self.home + self.max_offset)
        self.target = np.clip(target, self.lower - self.shift, self.upper - self.shift)
        if self.history > 0:
            self.hist = np.roll(self.hist, 1, axis=0)
            self.hist[0] = action
        command = self.target + self.shift
        if not np.isfinite(command).all():
            raise ValueError("policy produced non-finite values")
        record.update({"features": obs.tolist(), "raw_action": raw_net.tolist(), "action": action.tolist(),
                       "would_command": command.tolist(),
                       "max_step_rad": float(np.max(np.abs(command - q)))})
        return record
