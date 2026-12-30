"""Joint-action and tool-delta tool-space EKF controllers (formats ``tool_space_ekf_v1`` and ``tool_space_ekf_tooldelta_v1``).

Both formats read the same 24-value tool-space observation built from the shared ball EKF and the
robot's measured joints/FK (training: ``my_scene_real_so101_tilt_c_jointact`` and
``paddle_float_balance``):

1. EKF ball on the modelled blade ``(u, w) / BLADE_RADIUS`` (2);
2. EKF ball velocity in the blade frame ``(u, w) / VELOCITY_SCALE`` (2);
3. measured blade pose offset from HOME in HOME blade axes, FK of measured joints: position /
   POSITION_SCALE (3), rotation vector / ROTATION_SCALE (3);
4. measured blade twist from ``J(q) qd`` at the blade in HOME axes: linear / LINEAR_VELOCITY_SCALE (3),
   angular / ANGULAR_VELOCITY_SCALE (3);
5. FK of the command target, relative to HOME in the same axes and scales (6):
   - joint action: the joint target reconstructed from the 300-frame filtered joint-increment action
     history with the same clamped integrator as ``decode_action`` (anchored at the reset joints);
   - tool-delta action: the tool-space target offset reconstructed from the 300-frame filtered
     6-DoF increment history (clamped to +/-BOUNDS);
6. leaky integral of the filtered ball position (u, w) / BLADE_RADIUS (2).

The opt-in ``observation.layout: "joint_only"`` (``my_scene_real_so101_tilt_c_jointact_q_fd_noblade``)
omits blocks 3-5 and emits 24 inputs in the order ``ekf_on_blade[uw] / blade_radius`` (2),
``ekf_velocity_blade[uw] / velocity_scale`` (2), ``joint_target_offset / joint_scale`` (6, carried
joint target from the state, no FK), ``leaky_integral`` (2), ``joint_offset / joint_scale`` (6) and
``qd * joint_velocity_scale`` (6); it requires the carried target state and FD+EMA joint velocity.
``observation.layout: "joint_only_ball3d"`` (``my_scene_real_so101_juggle_nb``, 26 inputs) replaces the
2-D ball blocks by the full 3-D EKF state: ``ekf_on_blade[u, w] / blade_radius`` and
``(h - ball_radius) / height_scale`` (3), ``ekf_velocity_blade[u, w] / velocity_scale`` and
``h / vertical_velocity_scale`` (3), then the same carried joint target, leaky integral, joint offset and
FD+EMA joint velocity blocks; it runs the shared hybrid EKF (flight, impact and contact).
With ``observation.target_source: "none"`` and ``action.mode: "absolute_ema"`` the carried target block is
dropped: the joint_only layout becomes 18 inputs (``my_scene_real_so101_tilt_c_jointact_q_fd_nb_white_edge_abs``)
and the joint_only_ball3d layout 20 inputs (``my_scene_real_so101_juggle_nb_abs``):
``ekf_on_blade[uw] / blade_radius`` (2), ``ekf_velocity_blade[uw] / velocity_scale`` (2) for joint_only or the
two 3-D ball blocks (6) for joint_only_ball3d, ``leaky_integral`` (2), ``joint_offset / joint_scale`` (6) and
``qd * joint_velocity_scale`` (6), with FD+EMA joint velocity.

The action decode:
- ``tool_space_ekf_v1``: 6 joint increments, identical to ``joint_delta_ekf_v1`` (ACTION_STEP,
  action EMA, HOME +/- MAX_OFFSET and joint limits);
- ``tool_space_ekf_v1`` with ``action.mode: "absolute_ema"``: raw in [-1, 1] -> absolute target
  HOME + window_rad * clip(raw), clamped to HOME +/- window_rad and the joint limits, then
  target = alpha * target + (1 - alpha) * previous target with the previous target initialised to
  the measured joints (minus shift) at reset/disarm (reBot ``EmaJointTargets`` semantics);
- ``tool_space_ekf_tooldelta_v1``: 6-DoF tool pose increment (STEP/BOUNDS) integrated into a target
  offset, then the exported L3 damped-least-squares IK (``ToolSpaceController.solve_offset`` from
  ``policy.kinematics``, numeric port of ``shared.tool_control``) seeded by the previous joint target,
  giving joint targets that then follow the same EMA/LPF/servo path.

Kinematics use the bundle's exported chain (manifest ``tool_space``); no station FK RPCs are needed.
The estimator and feature history follow ``EkfJointDeltaController``; torch is used for the same
float32 feature arithmetic as training.
"""

from __future__ import annotations

import math
import numpy as np

from .bundle import (ManifestError, PolicyBundle, is_tool_delta, is_tool_space, uses_ball3d_layout,
                     uses_joint_only_layout)
from .controller import JointDeltaController
from .estimator import EkfJointDeltaController, leaky_integral, quaternion_wxyz
from .kinematics import SerialChain, ToolSpaceController, quaternion_matrix, rotation_vector


def integrated_target(actions, elapsed, step, bounds, decision_dt: float):
    """Training ``paddle_float_balance.policy.integrated_target`` for one row (torch [1, T, 6]).

    Pairwise composition of the per-step clamped integrator ``x <- clamp(x + action * STEP, -BOUNDS,
    BOUNDS)``; frames older than ``elapsed`` are identity.  Returns the target offset [1, 6].
    """
    import torch

    if actions.ndim != 3 or actions.shape[-1] != 6:
        raise ValueError(f"action history must be [B, T, 6], got {tuple(actions.shape)}")
    batch, count, _ = actions.shape
    dtype, device = actions.dtype, actions.device
    since = torch.round(elapsed.to(dtype) / decision_dt)
    age = torch.arange(count - 1, -1, -1, device=device, dtype=dtype)
    valid = age[None, :] <= since
    step_t = torch.as_tensor(step, dtype=dtype, device=device)
    bounds_t = torch.as_tensor(bounds, dtype=dtype, device=device)
    shift = torch.where(valid[..., None], actions * step_t, torch.zeros_like(actions))
    low = torch.where(valid[..., None], -bounds_t.expand_as(actions), torch.full_like(actions, float("-inf")))
    high = torch.where(valid[..., None], bounds_t.expand_as(actions), torch.full_like(actions, float("inf")))
    while shift.shape[1] > 1:
        n = shift.shape[1]
        even = (n // 2) * 2
        s_a, s_b = shift[:, 0:even:2], shift[:, 1:even:2]
        l_a, l_b = low[:, 0:even:2], low[:, 1:even:2]
        h_a, h_b = high[:, 0:even:2], high[:, 1:even:2]
        s_new = s_a + s_b
        l_new = torch.minimum(torch.maximum(l_a + s_b, l_b), h_b)
        h_new = torch.minimum(torch.maximum(h_a + s_b, l_b), h_b)
        if n % 2:
            s_new = torch.cat((s_new, shift[:, -1:]), 1)
            l_new = torch.cat((l_new, low[:, -1:]), 1)
            h_new = torch.cat((h_new, high[:, -1:]), 1)
        shift, low, high = s_new, l_new, h_new
    return torch.minimum(torch.maximum(shift[:, 0], low[:, 0]), high[:, 0])


def integrated_joint_target(actions, elapsed, reset_joints, lower, upper, step_rad: float, decision_dt: float):
    """Training ``my_scene_real_so101_tilt_c_jointact.policy.integrated_joint_target`` for one row.

    ``actions``: [1, T, 6] oldest -> newest filtered joint increments; ``elapsed``: [1, 1] s since the
    reset; ``reset_joints``: [1, 6]; ``lower``/``upper``: [1, 6] joint-target bounds.  Returns [1, 6].
    """
    import torch

    if actions.ndim != 3 or actions.shape[-1] != 6:
        raise ValueError(f"action history must be [B, T, 6], got {tuple(actions.shape)}")
    dtype, device = actions.dtype, actions.device
    since = torch.round(elapsed.to(dtype) / decision_dt)
    age = torch.arange(actions.shape[1] - 1, -1, -1, device=device, dtype=dtype)
    valid = age[None, :] <= since
    steps = actions.clamp(-1.0, 1.0) * float(step_rad)
    shift = torch.where(valid[..., None], steps, torch.zeros_like(steps))
    low = torch.where(valid[..., None], lower[:, None, :].expand_as(actions), torch.full_like(actions, float("-inf")))
    high = torch.where(valid[..., None], upper[:, None, :].expand_as(actions), torch.full_like(actions, float("inf")))
    while shift.shape[1] > 1:
        n = shift.shape[1]
        even = (n // 2) * 2
        s_a, s_b = shift[:, 0:even:2], shift[:, 1:even:2]
        l_a, l_b = low[:, 0:even:2], low[:, 1:even:2]
        h_a, h_b = high[:, 0:even:2], high[:, 1:even:2]
        s_new = s_a + s_b
        l_new = torch.minimum(torch.maximum(l_a + s_b, l_b), h_b)
        h_new = torch.minimum(torch.maximum(h_a + s_b, l_b), h_b)
        if n % 2:
            s_new = torch.cat((s_new, shift[:, -1:]), 1)
            l_new = torch.cat((l_new, low[:, -1:]), 1)
            h_new = torch.cat((h_new, high[:, -1:]), 1)
        shift, low, high = s_new, l_new, h_new
    return torch.minimum(torch.maximum(reset_joints + shift[:, 0], low[:, 0]), high[:, 0])


class ToolSpaceEkfController(EkfJointDeltaController):
    """EKF controller with the 24-value tool-space observation for both tool-space bundle formats.

    ``T_control_blade`` is the blade pose in the bundle chain's last-link frame (``FK_link6(q) @
    T_control_blade``; the runner composes an external camera's control-frame ``T_tcp_blade`` with the
    station's ``T_tcp_control``).  The modelled blade pose for the EKF is computed from the bundle's
    exported chain FK at the measured joints (physical q; exact on Piper).  On a UR it comes from the
    station's measured control pose instead, and ``T_control_blade`` is relative to that: the exported
    chain is the simulated UR5e, whose ``wrist_3_link`` is neither oriented nor placed like the real
    flange (see ``station_blade_pose``).  ``qd_source`` selects
    ``"auto"`` (station ``qd`` when present, else EMA finite difference), ``"station"`` or
    ``"finite_difference"``; tests set ``finite_difference`` to mirror training's simulator velocity.
    """

    @staticmethod
    def uses_station_pose(bundle: PolicyBundle) -> bool:
        return str(bundle.manifest.get("robot", "")).lower().startswith("ur")

    def __init__(self, bundle: PolicyBundle, lower, upper, shift=None, *, T_control_blade,
                 max_blind_s: float = 0.1, qd_source: str = "auto", dtype=np.float32):
        if not is_tool_space(bundle.manifest) or bundle.estimator is None or bundle.estimation_dir is None:
            raise ValueError("ToolSpaceEkfController needs a tool-space bundle with estimator.json")
        if qd_source not in ("auto", "station", "finite_difference"):
            raise ValueError(f"qd_source must be auto, station or finite_difference, got {qd_source!r}")
        self.is_delta = is_tool_delta(bundle.manifest)
        # The exported chain's last link is not the real flange on a UR: it read a level blade as vertical.
        self.station_blade_pose = self.uses_station_pose(bundle)
        self.joint_velocity_source = str(bundle.observation.get("joint_velocity_source", "default"))
        self.require_finite_difference = self.joint_velocity_source == "finite_difference"
        if self.require_finite_difference and qd_source == "station":
            raise ValueError("bundle was trained with finite-difference EMA joint velocity; "
                             "qd_source 'station' is refused (use 'finite_difference' or 'auto')")
        self.qd_source = qd_source
        # "auto" keeps the finite-difference velocity every bundle was validated with; only an
        # explicit "station" reads the (noisier) driver qd.
        self.prefer_station_qd = qd_source == "station"
        self.dtype = np.dtype(dtype)
        tool_space = bundle.manifest["tool_space"]
        chain = tool_space["chain"]
        links = [((link[0]), (link[1]), (link[2])) for link in chain["links"]]
        tool_frame = chain["tool"]
        self.chain = SerialChain(links, (tool_frame[0], tool_frame[1]), dtype=self.dtype)
        self.chain64 = SerialChain(links, (tool_frame[0], tool_frame[1]), dtype=float)
        self.chain_link6 = SerialChain(links, None, dtype=float)
        self.chain_links = links
        self.chain_tool = (tool_frame[0], tool_frame[1])
        self.limits_lower = np.asarray([pair[0] for pair in tool_space["joint_limits"]], dtype=float)
        self.limits_upper = np.asarray([pair[1] for pair in tool_space["joint_limits"]], dtype=float)
        self.home_pose = (np.asarray(tool_space["home_position"], float).reshape(3),
                          np.asarray(tool_space["home_rotation"], float).reshape(3, 3))
        if self.is_delta:
            l3 = bundle.manifest["l3"]
            l3_params = {key: l3[key] for key in ("max_tilt", "max_joint_step", "damping", "iterations",
                                                   "iteration_max_step", "position_weight", "orientation_weight",
                                                   "null_gain")}
            l3_params.update({key: l3.get(key) for key in ("max_joint_offset", "joint_weights")})
            l3_params["home_gain"] = float(l3.get("home_gain", 0.0))
            l3_params["seed_measured_blend"] = float(l3.get("seed_measured_blend", 0.0))
        else:
            l3_params = {"max_tilt": math.radians(10.0), "max_joint_step": 0.18, "damping": 0.02,
                         "iterations": 1, "iteration_max_step": 0.35, "position_weight": 1.0,
                         "orientation_weight": 1.0, "null_gain": 0.0, "max_joint_offset": None,
                         "joint_weights": None, "home_gain": 0.0, "seed_measured_blend": 0.0}
        # Verify the exported chain reproduces the exported HOME blade pose (up to float32 rounding).
        position, rotation = self.chain.pose(np.asarray(bundle.home_rad, dtype=self.dtype)[None])
        if (np.abs(position[0] - self.home_pose[0]).max() > 2e-3
                or np.abs(rotation[0] - self.home_pose[1]).max() > 2e-3):
            raise ManifestError("tool_space.home_position/home_rotation do not match FK(home_rad) of the chain")
        if self.is_delta:
            # Feature FK uses the exported training HOME frame; L3 uses the ideal chain HOME frame
            # (the robot tilt-C project's ToolSpaceController).
            self.tool = ToolSpaceController(self.chain, bundle.home_rad, self.limits_lower, self.limits_upper,
                                            home_position=self.home_pose[0], home_rotation=self.home_pose[1],
                                            dtype=self.dtype, **l3_params)
            self.l3_tool = ToolSpaceController(self.chain, bundle.home_rad, self.limits_lower, self.limits_upper,
                                               dtype=self.dtype, **l3_params)
        else:
            self.tool = ToolSpaceController(self.chain, bundle.home_rad, self.limits_lower, self.limits_upper,
                                            dtype=self.dtype, **l3_params)
            self.l3_tool = self.tool
        self.joint_only = uses_joint_only_layout(bundle.manifest)
        self.ball3d = uses_ball3d_layout(bundle.manifest)
        if not (self.joint_only or self.ball3d):
            self.position_scale = float(bundle.observation["position_scale"])
            self.rotation_scale = float(bundle.observation["rotation_scale"])
            self.linear_velocity_scale = float(bundle.observation["linear_velocity_scale"])
            self.angular_velocity_scale = float(bundle.observation["angular_velocity_scale"])
        if self.is_delta:
            self.action_step = np.asarray(bundle.action["step"], dtype=np.float32)
            self.action_bounds = np.asarray(bundle.action["bounds"], dtype=np.float32)
        self.joint_features = bool(bundle.observation.get("joint_features", False))
        if self.joint_only and (self.is_delta or not self.joint_features):
            raise ManifestError("joint_only layout requires tool_space_ekf_v1 with joint_features")
        if self.joint_features and self.is_delta:
            raise ManifestError("joint_features is only supported for tool_space_ekf_v1")
        self.target_source = str(bundle.observation.get("target_source", "history"))
        if self.ball3d:
            if self.is_delta or not self.joint_features or self.target_source not in ("state", "none") \
                    or not self.require_finite_difference:
                raise ManifestError("observation.layout 'joint_only_ball3d' requires tool_space_ekf_v1 with "
                                    "joint_features, target_source 'state' or 'none' and finite-difference velocity")
            self.vertical_velocity_scale = float(bundle.observation["vertical_velocity_scale"])
            self.height_scale = float(bundle.observation["height_scale_m"])
            self.ball_radius = float(bundle.observation["ball_radius_m"])
        if str(bundle.action.get("mode", "incremental")) == "absolute_ema":
            if self.is_delta or not (self.joint_only or self.ball3d) or self.target_source != "none":
                raise ManifestError("action.mode 'absolute_ema' requires the tool_space_ekf_v1 joint_only or "
                                    "joint_only_ball3d layout with target_source 'none'")
            if float(bundle.action["window_rad"]) <= 0:
                raise ManifestError("action.window_rad must be > 0")
            if not 0.0 < float(bundle.action["alpha"]) <= 1.0:
                raise ManifestError("action.alpha must be in (0, 1]")
        self.action_history = int(bundle.observation.get("action_history", 0))
        np32 = np.float32
        self.tool_t32 = np.asarray(tool_frame[0], dtype=np32).reshape(3)
        self.home_pos_f32 = np.asarray(self.home_pose[0], dtype=np32).reshape(3)
        self.home_rot_f32 = np.asarray(self.home_pose[1], dtype=np32).reshape(3, 3)
        self.target_offset = np.zeros(6, dtype=np.float32)
        self.ik_seed = None
        self.reset_q = None
        super().__init__(bundle, lower, upper, shift, T_control_blade=T_control_blade, max_blind_s=max_blind_s)

    def reset(self) -> None:
        super().reset()
        self.target_offset = np.zeros(6, dtype=np.float32)
        self.ik_seed = None
        self.reset_q = None

    def disarm(self) -> None:
        super().disarm()
        self.target_offset = np.zeros(6, dtype=np.float32)
        self.ik_seed = None
        self.reset_q = None

    def blade_pose(self, state: dict) -> tuple[np.ndarray, np.ndarray]:
        """Physical blade pose in the station world frame: FK_link6(q) @ T_control_blade.

        ``T_control_blade`` is the deploy geometry's blade frame in the last-link (link6) frame: the wrist
        calibration ``tcp_camera @ T_camera_blade``, or for an external camera ``T_tcp_control @ T_tcp_blade``
        (``T_tcp_blade`` is expressed in the station control frame, ``T_tcp_control`` out of link6).
        On a UR: ``T_world_control @ T_control_blade`` of the same state read.
        """
        if self.station_blade_pose:
            return super().blade_pose(state)
        q = np.asarray(state["q"], float).reshape(-1)[: self.n]
        position, rotation, _, _ = self.chain_link6.forward(q[None])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation[0] @ self.T_control_blade[:3, :3]
        matrix[:3, 3] = position[0] + rotation[0] @ self.T_control_blade[:3, 3]
        return matrix[:3, 3].copy(), quaternion_wxyz(matrix[:3, :3])

    def home_blade_matrix(self) -> np.ndarray:
        """Physical blade pose at HOME: FK_link6(home + shift) @ T_control_blade."""
        q = np.asarray(self.home, float) + np.asarray(self.shift, float)
        position, rotation, _, _ = self.chain_link6.forward(q[None])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation[0] @ self.T_control_blade[:3, :3]
        matrix[:3, 3] = position[0] + rotation[0] @ self.T_control_blade[:3, 3]
        return matrix

    def update_joint_velocity(self, state: dict) -> np.ndarray:
        if self.require_finite_difference and self.qd_source == "station":
            raise ValueError("bundle was trained with finite-difference EMA joint velocity; "
                             "qd_source 'station' is refused (use 'finite_difference' or 'auto')")
        if self.qd_source == "finite_difference" or self.require_finite_difference:
            filtered_state = dict(state)
            filtered_state.pop("qd", None)
            q = JointDeltaController.update_joint_velocity(self, filtered_state)
            self.qd_from_station = False
            return q
        if self.qd_source == "station":
            driver = state.get("qd")
            if driver is None:
                raise ValueError("station state has no qd but qd_source is 'station'")
            return JointDeltaController.update_joint_velocity(self, state)
        return JointDeltaController.update_joint_velocity(self, state)

    def _history_tensor(self):
        import torch

        block = self.history_block().reshape(self.action_history, self.n)
        return torch.tensor(block[None], dtype=torch.float32)

    def _delta_pose_twist(self, q_policy: np.ndarray, qd: np.ndarray):
        """Training float kinematics measured_offset/twist: carrier (link6) pose read as a float32
        quaternion, tool frame = carrier @ BLADE_TOOL, offsets/twists in the exported HOME frame."""
        q32 = np.asarray(q_policy, dtype=np.float32)
        qd32 = np.asarray(qd, dtype=np.float32)
        position6, rotation6, _, _ = self.chain_link6.forward(q32[None])
        quaternion = quaternion_wxyz(np.asarray(rotation6[0], dtype=float)).astype(np.float32)
        carrier_r = quaternion_matrix(quaternion[None])[0].astype(np.float32)
        carrier_t = position6[0].astype(np.float32)
        tool_t = self.tool_t32
        tool_r = quaternion_matrix(np.asarray(self.chain_tool[1], dtype=np.float32)[None])[0].astype(np.float32)
        position = (carrier_t + carrier_r @ tool_t).astype(np.float32)
        rotation = (carrier_r @ tool_r).astype(np.float32)
        position_offset = ((position - self.home_pos_f32) @ self.home_rot_f32).astype(np.float32)
        relative = (self.home_rot_f32.T @ rotation).astype(np.float32)
        pose_offset = np.concatenate((position_offset, rotation_vector(relative[None])[0].astype(np.float32)))
        jacobian = self.chain_link6.jacobian(q32[None])[0]
        linear = (jacobian[:3] @ qd32).astype(np.float32)
        angular = (jacobian[3:] @ qd32).astype(np.float32)
        lever = (carrier_r @ tool_t).astype(np.float32)
        tool_linear = (linear + np.cross(angular, lever)).astype(np.float32)
        twist = np.concatenate(((tool_linear @ self.home_rot_f32).astype(np.float32),
                                (angular @ self.home_rot_f32).astype(np.float32)))
        return pose_offset, twist

    def features(self, estimate, q_policy: np.ndarray, steps: int) -> np.ndarray:
        torch = self.torch
        on_blade = self.window
        blade_radius = self.ball_radius_scale
        if self.ball3d:
            newest = on_blade[:, -1]
            ball_position = torch.stack((newest[:, 0] / blade_radius, newest[:, 1] / blade_radius,
                                         (newest[:, 2] - self.ball_radius) / self.height_scale), -1)
            velocity_blade = estimate.velocity_blade
            ball_velocity = torch.stack((velocity_blade[:, 0] / self.velocity_scale,
                                         velocity_blade[:, 1] / self.velocity_scale,
                                         velocity_blade[:, 2] / self.vertical_velocity_scale), -1)
        else:
            ball_position = on_blade[:, -1, :2] / blade_radius
            ball_velocity = estimate.velocity_blade[:, :2] / self.velocity_scale
        q_policy = np.asarray(q_policy, float).reshape(-1)[: self.n].astype(self.dtype)
        qd = np.asarray(self.qd, float).reshape(-1)[: self.n].astype(self.dtype)
        history = self._history_tensor()
        elapsed = torch.tensor([[steps * self.dt]], dtype=torch.float32)
        integral = leaky_integral(on_blade[:, :, :2] / blade_radius, elapsed, self.dt, self.integral_tau)
        q_policy_t = torch.tensor(q_policy[None], dtype=torch.float32)
        home_t = q_policy_t.new_tensor(self.home.tolist())
        joint_offset = (q_policy_t - home_t) / self.joint_scale
        joint_velocity = torch.tensor(self.qd[None], dtype=torch.float32) * self.joint_velocity_scale
        if self.ball3d or self.joint_only:
            parts = [ball_position, ball_velocity]
            if self.target_source != "none":
                target_arm = q_policy if self.target is None else np.asarray(self.target, float).reshape(-1)[: self.n]
                target_arm_t = torch.tensor(np.asarray(target_arm, dtype=np.float32)[None], dtype=torch.float32)
                parts.append((target_arm_t - home_t) / self.joint_scale)
            parts.extend([integral, joint_offset, joint_velocity])
            return torch.cat(parts, -1)[0].numpy().astype(np.float32)
        if self.is_delta:
            pose_offset, twist = self._delta_pose_twist(q_policy, qd)
        else:
            pose_offset = self.tool.measured_offset(q_policy[None])[0]
            twist = self.tool.measured_twist(q_policy[None], qd[None])[0]
        if self.is_delta:
            target_offset_t = integrated_target(history, elapsed, self.action_step, self.action_bounds, self.dt)
            target_offset = target_offset_t[0].numpy().astype(np.float32)
        elif self.target_source == "state":
            target_arm = q_policy if self.target is None else np.asarray(self.target, float).reshape(-1)[: self.n]
            target_offset = self.tool.measured_offset(
                np.asarray(target_arm, dtype=self.dtype).reshape(1, -1))[0]
        else:
            if self.reset_q is None:
                self.reset_q = q_policy.copy()
            lower = np.maximum(self.home - self.max_offset, self.limits_lower)
            upper = np.minimum(self.home + self.max_offset, self.limits_upper)
            target_arm = integrated_joint_target(
                history, elapsed,
                torch.tensor(self.reset_q.astype(np.float32)[None], dtype=torch.float32),
                torch.tensor(lower[None], dtype=torch.float32),
                torch.tensor(upper[None], dtype=torch.float32),
                self.step_rad, self.dt)
            target_offset = self.tool.measured_offset(target_arm[0].numpy().astype(self.dtype))[0]
        pose_offset = torch.tensor(pose_offset[None], dtype=torch.float32)
        twist = torch.tensor(twist[None], dtype=torch.float32)
        target_offset = torch.tensor(np.asarray(target_offset, np.float32)[None], dtype=torch.float32)
        pose = torch.cat((pose_offset[:, :3] / self.position_scale, pose_offset[:, 3:] / self.rotation_scale), -1)
        twist_scaled = torch.cat((twist[:, :3] / self.linear_velocity_scale,
                                  twist[:, 3:] / self.angular_velocity_scale), -1)
        target = torch.cat((target_offset[:, :3] / self.position_scale,
                            target_offset[:, 3:] / self.rotation_scale), -1)
        parts = [ball_position, ball_velocity, pose, twist_scaled, target, integral]
        if self.joint_features:
            parts.extend([joint_offset, joint_velocity])
        return torch.cat(parts, -1)[0].numpy().astype(np.float32)

    def _decide_target_state(self, obs: np.ndarray, q: np.ndarray, record: dict) -> dict:
        """Joint-increment decode with the target carried as state in the training float32 recurrence."""
        q_policy = (np.asarray(q, float).reshape(-1)[: self.n] - self.shift).astype(np.float32)
        raw_net = self.bundle.forward(obs).astype(np.float32)
        raw = np.clip(raw_net, -1.0, 1.0).astype(np.float32)
        self.filtered = (self.action_ema * raw + (1.0 - self.action_ema) * self.filtered).astype(np.float32)
        action = self.filtered
        base = q_policy if self.target is None else np.asarray(
            self.target, dtype=np.float32).reshape(-1)[: self.n]
        target = (base + np.float32(self.step_rad) * action).astype(np.float32)
        home = self.home.astype(np.float32)
        limit = np.float32(self.max_offset)
        target = np.minimum(np.maximum(target, home - limit), home + limit).astype(np.float32)
        lower = self.lower.astype(np.float32) - self.shift.astype(np.float32)
        upper = self.upper.astype(np.float32) - self.shift.astype(np.float32)
        target = np.minimum(np.maximum(target, lower), upper).astype(np.float32)
        self.target = target
        if self.history > 0:
            self.hist = np.roll(self.hist, 1, axis=0)
            self.hist[0] = action
        command = target.astype(self.dtype) + self.shift
        if not np.isfinite(command).all():
            raise ValueError("policy produced non-finite values")
        record.update({"features": obs.tolist(), "raw_action": raw_net.tolist(), "action": action.tolist(),
                       "would_command": command.tolist(),
                       "max_step_rad": float(np.max(np.abs(command - q)))})
        return record

    def _decide_absolute_ema(self, obs: np.ndarray, q: np.ndarray, record: dict) -> dict:
        """Absolute joint-target decode with the reBot EmaJointTargets EMA in the training float32 arithmetic.

        raw in [-1, 1] -> target = HOME + window * clip(raw), clamped to HOME +/- window and the joint limits;
        ema = alpha * target + (1 - alpha) * previous target, where the previous target is the measured joints
        (minus shift) after a reset/disarm (``self.target is None``) and the last commanded target otherwise.
        """
        q_policy = (np.asarray(q, float).reshape(-1)[: self.n] - self.shift).astype(np.float32)
        raw_net = self.bundle.forward(obs).astype(np.float32)
        raw = np.clip(raw_net, -1.0, 1.0).astype(np.float32)
        home = self.home.astype(np.float32)
        window = np.float32(self.action_window)
        lower = np.maximum(home - window, (self.lower - self.shift).astype(np.float32)).astype(np.float32)
        upper = np.minimum(home + window, (self.upper - self.shift).astype(np.float32)).astype(np.float32)
        previous = q_policy if self.target is None else np.asarray(
            self.target, dtype=np.float32).reshape(-1)[: self.n]
        previous = np.clip(previous, lower, upper).astype(np.float32)
        target = np.clip(home + window * raw, lower, upper).astype(np.float32)
        alpha = np.float32(self.action_alpha)
        ema = (alpha * target + (np.float32(1.0) - alpha) * previous).astype(np.float32)
        ema = np.clip(ema, lower, upper).astype(np.float32)
        self.target = ema
        command = ema.astype(self.dtype) + self.shift
        if not np.isfinite(command).all():
            raise ValueError("policy produced non-finite values")
        record.update({"features": obs.tolist(), "raw_action": raw_net.tolist(), "action": ema.tolist(),
                       "would_command": command.tolist(),
                       "max_step_rad": float(np.max(np.abs(command - q)))})
        return record

    def decide(self, obs: np.ndarray, q: np.ndarray, record: dict) -> dict:
        if self.contract is not None:
            if self.is_delta:
                raise ManifestError("action_contract is not supported for the tool-delta format yet")
            return self.contract.decide(self, obs, q, record)
        if not self.is_delta:
            if self.action_mode == "absolute_ema":
                return self._decide_absolute_ema(obs, q, record)
            if self.target_source == "state":
                return self._decide_target_state(obs, q, record)
            return super().decide(obs, q, record)
        q_policy = (np.asarray(q, float).reshape(-1)[: self.n] - self.shift).astype(self.dtype)
        raw_net = self.bundle.forward(obs).astype(np.float32)
        raw = np.clip(raw_net, -1.0, 1.0)
        self.filtered = (self.action_ema * raw + (1.0 - self.action_ema) * self.filtered).astype(np.float32)
        action = self.filtered
        target_offset = (self.target_offset + np.clip(action, -1.0, 1.0) * self.action_step).astype(np.float32)
        target_offset = np.clip(target_offset, -self.action_bounds, self.action_bounds).astype(np.float32)
        self.target_offset = target_offset
        seed = q_policy if self.ik_seed is None else self.ik_seed.astype(self.dtype)
        targets, info = self.l3_tool.solve_offset(seed[None], target_offset[None],
                                                  measured_joints=q_policy[None], return_info=True)
        targets = targets[0].astype(self.dtype)
        self.ik_seed = targets.copy()
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = action
        command = targets.astype(float) + self.shift
        if not np.isfinite(command).all():
            raise ValueError("policy produced non-finite values")
        l3 = {
            "position_error_m": float(info["position_error"][0]),
            "rotation_error_rad": float(info["rotation_error"][0]),
            "speed_limited": bool(info["speed_limited"][0]),
            "limit_clamped": bool(info["limit_clamped"][0]),
            "ik_position_error_m": float(info["ik_position_error"][0]),
            "ik_rotation_error_rad": float(info["ik_rotation_error"][0]),
        }
        record.update({
            "features": obs.tolist(), "raw_action": raw_net.tolist(), "action": action.tolist(),
            "tool_target_offset": target_offset.tolist(), "l3_joint_targets": targets.tolist(),
            "l3": l3, "would_command": command.tolist(),
            "max_step_rad": float(np.max(np.abs(command - q))),
        })
        return record


__all__ = ["ToolSpaceEkfController", "integrated_joint_target", "integrated_target"]
