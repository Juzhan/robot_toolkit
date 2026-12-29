"""Self-contained NumPy forward kinematics and tool-space control (port of shared.tool_control).

The training projects and their L3 controller use ``shared.tool_control`` (pure torch) for the Piper X /
UR5e serial chains, the blade tool mount and the damped-least-squares ``ToolSpaceController``.  A
deployed bundle carries the chain parameters in its manifest, so the robot runner needs neither the
training workspace nor per-tick ``station.control_pose``/``station.jacobian`` RPCs: this module
re-implements the same link transforms, geometric Jacobian, damped least squares and tool-space
controller with NumPy only.  Operations, branches (rotation-vector near zero/pi) and parameters follow
``shared/tool_control/{chain,controller,robots}.py`` exactly; ``tests/test_policy_toolspace.py``
checks numeric parity on random poses/targets.

Public API:
- ``quaternion_matrix``, ``axis_angle_matrix``, ``exp_rotation``, ``rotation_error``,
  ``rotation_vector``, ``compose_pose``: batched pose helpers (float arrays, leading batch axis).
- ``SerialChain``: fixed link transforms + revolute joint axes + optional tool mount; ``forward``,
  ``pose``, ``jacobian``, ``pose_jacobian``.
- ``damped_least_squares`` and ``ToolSpaceController``: batched IK / measured tool pose and twist.
"""

from __future__ import annotations

import copy
import math

import numpy as np

# Piper X / UR5e chain definitions from shared/tool_control/robots.py (assets used by the simulator).
# Each link is (translation m [3], quaternion wxyz [4], axis in the link frame [3]).
PIPER_X_LINKS = (
    ((0.0, 0.0, 0.123), (7.67949e-08, 0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.0), (0.705478, 0.705478, -0.0479709, 0.047971), (0.0, 0.0, 1.0)),
    ((0.28503, 0.0, 0.0), (0.151175, 0.0, 0.0, 0.988507), (0.0, 0.0, 1.0)),
    ((0.27364, 0.0, 0.0), (0.999187, 0.0, 0.0, 0.0403062), (0.0, 0.0, 1.0)),
    ((0.07466, 0.0, 0.0), (0.5, -0.5, 0.5, 0.5), (0.0, 0.0, 1.0)),
    ((0.0, -0.035, 0.0), (0.707107, 0.707107, 0.0, 0.0), (0.0, 0.0, 1.0)),
)
PIPER_X_JOINT_LIMITS = (
    (-2.61799, 2.61799), (0.0, 3.14159), (-2.96706, 0.0),
    (-1.5708, 1.5708), (-1.5708, 1.5708), (-2.0944, 2.0944),
)
UR5E_LINKS = (
    ((0.0, 0.0, 0.163), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.138, 0.0), (0.70710677, 0.0, 0.70710677, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, -0.131, 0.425), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 0.392), (0.70710677, 0.0, 0.70710677, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.127, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
)
UR5E_JOINT_LIMITS = (
    (-6.28319, 6.28319), (-6.28319, 6.28319), (-3.1415, 3.1415),
    (-6.28319, 6.28319), (-6.28319, 6.28319), (-6.28319, 6.28319),
)
ROBOT_CHAINS = {
    "piper_x": (PIPER_X_LINKS, PIPER_X_JOINT_LIMITS),
    "ur5": (UR5E_LINKS, UR5E_JOINT_LIMITS),
    "ur5e": (UR5E_LINKS, UR5E_JOINT_LIMITS),
}


def _as_batch(value):
    array = np.asarray(value)
    return array if array.ndim > 1 else array[None]


def quaternion_multiply(a, b):
    """[..., 4] wxyz quaternions (batched or single) -> element-wise Hamilton product."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), axis=-1)


def quaternion_matrix(quaternion) -> np.ndarray:
    """[B, 4] wxyz unit quaternion -> [B, 3, 3] rotation matrix."""
    q = _as_batch(quaternion)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rows = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


def axis_angle_matrix(axis, angle) -> np.ndarray:
    """[B, 3] unit axis and [B] angle -> [B, 3, 3] rotation matrices (Rodrigues)."""
    axis = np.asarray(axis)
    angle = np.asarray(angle)
    if axis.ndim == 1:
        axis = axis[None]
    if angle.ndim == 0:
        angle = angle[None]
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    return np.stack((
        np.stack((t * x * x + c, t * x * y - s * z, t * x * z + s * y), axis=-1),
        np.stack((t * x * y + s * z, t * y * y + c, t * y * z - s * x), axis=-1),
        np.stack((t * x * z - s * y, t * y * z + s * x, t * z * z + c), axis=-1),
    ), axis=-2)


def exp_rotation(rotvec) -> np.ndarray:
    """[..., 3] rotation vectors (rad, world axes) -> [..., 3, 3] rotation matrices."""
    rotvec = np.asarray(rotvec)
    single = rotvec.ndim == 1
    batch = rotvec[None] if single else rotvec
    angle = np.linalg.norm(batch, axis=-1)
    axis = batch / np.maximum(angle, 1e-12)[..., None]
    identity = np.broadcast_to(np.eye(3, dtype=batch.dtype), (*batch.shape[:-1], 3, 3))
    matrices = axis_angle_matrix(axis.reshape(-1, 3), angle.reshape(-1))
    matrices = matrices.reshape(*batch.shape[:-1], 3, 3)
    result = np.where((angle > 1e-9)[..., None, None], matrices, identity)
    return result[0] if single else result


def rotation_error(target, current) -> np.ndarray:
    """[B, 3, 3] x [B, 3, 3] -> [B, 3] world rotation vector (rad) taking ``current`` to ``target``."""
    target = _as_batch(target)
    current = _as_batch(current)
    relative = target @ np.swapaxes(current, 1, 2)
    trace = relative[:, 0, 0] + relative[:, 1, 1] + relative[:, 2, 2]
    angle = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    axis = np.stack((relative[:, 2, 1] - relative[:, 1, 2],
                     relative[:, 0, 2] - relative[:, 2, 0],
                     relative[:, 1, 0] - relative[:, 0, 1]), axis=-1)
    sine = np.sin(angle)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(np.abs(sine) > 1e-6, angle / (2.0 * sine), 0.5)
    return axis * scale[:, None]


def rotation_vector(matrix) -> np.ndarray:
    """[B, 3, 3] rotation matrices -> [B, 3] rotation vectors (rad), stable at zero and pi."""
    matrix = _as_batch(matrix)
    trace = matrix[:, 0, 0] + matrix[:, 1, 1] + matrix[:, 2, 2]
    cosine = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    angle = np.arccos(cosine)
    skew = np.stack((matrix[:, 2, 1] - matrix[:, 1, 2],
                     matrix[:, 0, 2] - matrix[:, 2, 0],
                     matrix[:, 1, 0] - matrix[:, 0, 1]), axis=-1)
    sine = np.sin(angle)
    with np.errstate(divide="ignore", invalid="ignore"):
        regular = skew * (angle / (2.0 * np.maximum(sine, 1e-9)))[:, None]
    near_zero = skew * 0.5
    unstable = np.abs(sine) <= 0.05
    diagonal = np.stack((matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 2, 2]), axis=-1)
    squares = np.maximum((diagonal - cosine[:, None]) / np.maximum(1.0 - cosine, 1e-9)[:, None], 0.0)
    magnitude = np.sqrt(squares)
    signed = magnitude * np.where(np.abs(skew) > 1e-6, np.sign(skew), 1.0)
    largest = np.argmax(squares, axis=-1)
    rows = np.take_along_axis(matrix, largest[:, None, None].repeat(3, axis=2), axis=1)[:, 0, :]
    row_sign = np.where(rows >= 0, 1.0, -1.0)
    mask = np.zeros_like(rows, dtype=bool)
    mask[np.arange(mask.shape[0]), largest] = True
    row_sign = np.where(mask, 1.0, row_sign)
    fallback = magnitude * row_sign
    skew_norm = np.linalg.norm(skew, axis=-1, keepdims=True)
    axis = np.where(skew_norm > 1e-6, signed, fallback)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)
    near_pi = axis * angle[:, None]
    near = np.where((angle > math.pi / 2)[:, None], near_pi, near_zero)
    return np.where(unstable[:, None], near, regular)


def compose_pose(first, second):
    """Compose two poses ``(position, wxyz quaternion)``: the second expressed in the first's frame."""
    (t1, q1), (t2, q2) = first, second
    t1 = np.asarray(t1, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    t2 = np.asarray(t2, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    rotation = quaternion_matrix(q1)[0]
    position = t1 + rotation @ t2
    quaternion = quaternion_multiply(q1, q2)
    return tuple(position.tolist()), tuple(quaternion.tolist())


class SerialChain:
    """Fixed link transforms and revolute joint axes plus a tool mount (NumPy port of shared chain).

    ``links``: sequence of ``(translation[3], quaternion wxyz[4], axis[3] or 'x'/'y'/'z')``.
    ``tool``: optional ``(translation[3], quaternion wxyz[4])`` from the last joint frame to the tool.
    """

    def __init__(self, links, tool=None, dtype=float):
        self.dtype = np.dtype(dtype)
        self.links = []
        for entry in links:
            if len(entry) != 3:
                raise ValueError("each chain link is (translation, quaternion, axis)")
            translation, quaternion, axis = entry
            if isinstance(axis, str):
                table = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
                if axis.lower() not in table:
                    raise ValueError(f"unknown joint axis {axis!r}")
                axis = table[axis.lower()]
            axis = np.asarray(axis, dtype=self.dtype)
            if axis.shape != (3,):
                raise ValueError("axis must be a 3-vector")
            translation = np.asarray(translation, dtype=self.dtype).reshape(3)
            rotation = quaternion_matrix(np.asarray(quaternion, dtype=self.dtype)[None])[0]
            norm = float(np.linalg.norm(axis))
            if norm <= 0:
                raise ValueError("joint axis must be nonzero")
            self.links.append((translation, rotation, axis / norm))
        tool = tool or ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        self.tool_translation = np.asarray(tool[0], dtype=self.dtype).reshape(3)
        self.tool_rotation = quaternion_matrix(np.asarray(tool[1], dtype=self.dtype)[None])[0]
        self.dof = len(self.links)

    def forward(self, joints):
        """``[B, J]`` joints -> (position [B, 3], rotation [B, 3, 3], origins [B, J, 3], axes [B, J, 3])."""
        joints = np.asarray(joints, dtype=self.dtype)
        if joints.ndim == 1:
            joints = joints[None]
        batch = joints.shape[0]
        rotation = np.broadcast_to(np.eye(3, dtype=self.dtype), (batch, 3, 3)).copy()
        position = np.zeros((batch, 3), dtype=self.dtype)
        origins, axes = [], []
        for index, (translation, link_rotation, axis) in enumerate(self.links):
            position = position + rotation @ translation
            rotation = rotation @ link_rotation
            origins.append(position)
            axes.append(rotation @ axis)
            joint_axis = np.broadcast_to(axis, (batch, 3))
            rotation = rotation @ axis_angle_matrix(joint_axis, joints[:, index])
        tool_position = position + rotation @ self.tool_translation
        tool_rotation = rotation @ self.tool_rotation
        return tool_position, tool_rotation, np.stack(origins, axis=1), np.stack(axes, axis=1)

    def pose(self, joints):
        position, rotation, _, _ = self.forward(joints)
        return position, rotation

    def jacobian(self, joints) -> np.ndarray:
        """``[B, 6, J]`` geometric Jacobian at the tool frame point, world axes."""
        position, _, origins, axes = self.forward(joints)
        arm = position[:, None, :] - origins
        linear = np.cross(axes, arm)
        return np.concatenate((np.swapaxes(linear, 1, 2), np.swapaxes(axes, 1, 2)), axis=1)

    def pose_jacobian(self, joints):
        position, rotation, origins, axes = self.forward(joints)
        arm = position[:, None, :] - origins
        linear = np.cross(axes, arm)
        return position, rotation, np.concatenate((np.swapaxes(linear, 1, 2), np.swapaxes(axes, 1, 2)), axis=1)


def damped_least_squares(kinematics, joints, target_position, target_rotation, *, home_joints=None,
                         damping=0.05, null_gain=0.0, position_weight=1.0, orientation_weight=1.0,
                         max_step=0.35, iterations=1, lower=None, upper=None, joint_weight=None,
                         home_gain=0.0, return_info=False):
    """Batched DLS IK of the tool pose (same algorithm as shared.tool_control.damped_least_squares).

    Returns ``(joints [B, J], position_error [B], rotation_error_rad [B])`` and, with
    ``return_info=True``, a dict with ``limit_clamped`` [B].
    """
    joints = np.array(joints, dtype=float, copy=True)
    lower = None if lower is None else np.asarray(lower, dtype=joints.dtype)
    upper = None if upper is None else np.asarray(upper, dtype=joints.dtype)
    if lower is not None:
        joints = np.maximum(joints, lower)
    if upper is not None:
        joints = np.minimum(joints, upper)
    target_position = np.asarray(target_position, dtype=joints.dtype)
    target_rotation = np.asarray(target_rotation, dtype=joints.dtype)
    if target_position.ndim == 1:
        target_position = np.broadcast_to(target_position, (joints.shape[0], 3))
    if target_rotation.ndim == 2:
        target_rotation = np.broadcast_to(target_rotation, (joints.shape[0], 3, 3))
    home = None if home_joints is None else np.asarray(home_joints, dtype=joints.dtype)
    eye = np.eye(6, dtype=joints.dtype)
    identity = np.eye(joints.shape[1], dtype=joints.dtype)
    inverse_weight = None
    if joint_weight is not None:
        weight = np.asarray(joint_weight, dtype=joints.dtype)
        if weight.ndim == 1:
            weight = np.broadcast_to(weight[None], (joints.shape[0], weight.shape[0]))
        inverse_weight = 1.0 / np.maximum(weight, 1e-6)
    limit_clamped = np.zeros(joints.shape[0], dtype=bool)
    for _ in range(max(1, int(iterations))):
        position, rotation, jacobian = kinematics.pose_jacobian(joints)
        position_error = target_position - position
        rotation_error_value = rotation_error(target_rotation, rotation)
        weighted = jacobian.copy()
        weighted[:, :3] *= position_weight
        weighted[:, 3:] *= orientation_weight
        error = np.concatenate((position_weight * position_error, orientation_weight * rotation_error_value),
                               axis=-1)
        if inverse_weight is None:
            system = weighted @ np.swapaxes(weighted, 1, 2) + (damping ** 2) * eye
            pseudoinverse = np.swapaxes(weighted, 1, 2) @ np.linalg.inv(system)
        else:
            weighted_t = np.swapaxes(weighted, 1, 2)
            scaled_columns = weighted * inverse_weight[:, None, :]
            system = scaled_columns @ weighted_t + (damping ** 2) * eye
            pseudoinverse = inverse_weight[:, :, None] * (weighted_t @ np.linalg.inv(system))
        step = (pseudoinverse @ error[..., None])[..., 0]
        if home is not None and null_gain:
            null_projector = identity - pseudoinverse @ weighted
            step = step + (null_projector @ (null_gain * (home - joints))[..., None])[..., 0]
        if home is not None and home_gain:
            step = step + home_gain * (home - joints)
        largest = np.max(np.abs(step), axis=-1, keepdims=True)
        step = step * np.minimum(max_step / np.maximum(largest, 1e-12), 1.0)
        wanted = joints + step
        clamped = wanted
        hit = np.zeros(joints.shape[0], dtype=bool)
        if lower is not None:
            clamped = np.maximum(clamped, lower)
            hit |= np.any(clamped != wanted, axis=-1)
        if upper is not None:
            clamped = np.minimum(clamped, upper)
            hit |= np.any(clamped != wanted, axis=-1)
        joints = clamped
        limit_clamped |= hit
    position, rotation, _ = kinematics.pose_jacobian(joints)
    position_error = np.linalg.norm(target_position - position, axis=-1)
    rotation_error_value = np.linalg.norm(rotation_error(target_rotation, rotation), axis=-1)
    if return_info:
        return joints, position_error, rotation_error_value, {"limit_clamped": limit_clamped}
    return joints, position_error, rotation_error_value


def _double_chain(chain):
    """Copy of a ``SerialChain`` with float64 link parameters for float64 IK math."""
    if np.dtype(chain.dtype) == np.float64:
        return chain
    if not (hasattr(chain, "links") and hasattr(chain, "tool_translation") and hasattr(chain, "tool_rotation")):
        return chain
    result = copy.copy(chain)
    result.dtype = np.dtype(np.float64)
    result.links = [tuple(np.asarray(value, dtype=np.float64) for value in link) for link in chain.links]
    result.tool_translation = np.asarray(chain.tool_translation, dtype=np.float64)
    result.tool_rotation = np.asarray(chain.tool_rotation, dtype=np.float64)
    return result


class ToolSpaceController:
    """Tool-space controller: measured pose/twist and DLS IK toward a pose offset in HOME axes.

    Numeric port of ``shared.tool_control.ToolSpaceController`` (same constructor parameters, HOME
    frame, joint-limit proximity weights, joint-speed cap and info dictionary).
    """

    def __init__(self, chain, home_joints, lower, upper, *, home_position=None, home_rotation=None,
                 max_tilt=math.radians(10.0), max_joint_step=0.06, damping=0.02, iterations=16,
                 iteration_max_step=0.35, position_weight=1.0, orientation_weight=1.0, null_gain=0.1,
                 max_joint_offset=None, joint_weights=None, home_gain=0.0, seed_measured_blend=0.0,
                 dtype=float):
        self.chain = chain
        self.dtype = np.dtype(dtype)
        self.home_joints = np.asarray(home_joints, dtype=self.dtype).reshape(-1)
        self.lower = np.asarray(lower, dtype=self.dtype).reshape(-1)
        self.upper = np.asarray(upper, dtype=self.dtype).reshape(-1)
        if home_position is None or home_rotation is None:
            position, rotation = chain.pose(self.home_joints[None])
            home_position = position[0] if home_position is None else home_position
            home_rotation = rotation[0] if home_rotation is None else home_rotation
        self.home_position = np.asarray(home_position, dtype=self.dtype).reshape(3)
        self.home_rotation = np.asarray(home_rotation, dtype=self.dtype).reshape(3, 3)
        self.max_tilt = float(max_tilt)
        self.max_joint_step = float(max_joint_step)
        self.damping = float(damping)
        self.iterations = int(iterations)
        self.iteration_max_step = float(iteration_max_step)
        self.position_weight = float(position_weight)
        self.orientation_weight = float(orientation_weight)
        self.null_gain = float(null_gain)
        self.home_gain = float(home_gain)
        self.seed_measured_blend = float(seed_measured_blend)
        if not 0.0 <= self.seed_measured_blend <= 1.0:
            raise ValueError(f"seed_measured_blend must be in [0, 1], got {self.seed_measured_blend}")
        if not self.home_gain >= 0.0:
            raise ValueError(f"home_gain must be >= 0, got {self.home_gain}")
        if max_joint_offset is None:
            self.max_joint_offset = None
            self.lower_bound, self.upper_bound = self.lower, self.upper
        else:
            offset = np.asarray(max_joint_offset, dtype=self.dtype)
            joints_count = self.home_joints.shape[0]
            if offset.ndim == 0:
                low = high = np.full(joints_count, float(offset), dtype=self.dtype)
            elif offset.ndim == 1 and offset.shape[0] == joints_count:
                low, high = -offset, offset
            elif offset.ndim == 2 and offset.shape == (joints_count, 2):
                low, high = offset[:, 0], offset[:, 1]
            else:
                raise ValueError("max_joint_offset must be a scalar, one value per joint, or [low, high] per joint")
            if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high):
                raise ValueError("max_joint_offset bounds must be finite with low <= high")
            self.max_joint_offset = np.stack((low, high), axis=-1)
            self.lower_bound = np.maximum(self.lower, self.home_joints + low)
            self.upper_bound = np.minimum(self.upper, self.home_joints + high)
            if np.any(self.lower_bound > self.upper_bound):
                raise ValueError("max_joint_offset leaves an empty joint range")
        if joint_weights is None:
            self.joint_weights = np.ones_like(self.home_joints)
        else:
            weights = np.asarray(joint_weights, dtype=self.dtype).reshape(-1)
            if weights.shape != self.home_joints.shape or not np.isfinite(weights).all() or np.any(weights <= 0):
                raise ValueError("joint_weights must be positive values, one per joint")
            self.joint_weights = weights
        # Solve the IK in float64 so the NumPy and torch implementations agree to float32 rounding.
        self.math_chain = _double_chain(chain)
        self.math_home_joints = self.home_joints.astype(np.float64)
        self.math_lower = self.lower.astype(np.float64)
        self.math_upper = self.upper.astype(np.float64)
        self.math_lower_bound = self.lower_bound.astype(np.float64)
        self.math_upper_bound = self.upper_bound.astype(np.float64)
        self.math_joint_weights = self.joint_weights.astype(np.float64)
        self.math_home_position = self.home_position.astype(np.float64)
        self.math_home_rotation = self.home_rotation.astype(np.float64)

    def _math_target_pose(self, offset):
        offset = np.asarray(offset, dtype=np.float64)
        position = self.math_home_position[None] + offset[:, :3] @ self.math_home_rotation.T
        rotation = self.math_home_rotation[None] @ exp_rotation(offset[:, 3:6])
        return position, rotation

    def _math_limit_weight(self, joints, margin=0.05, penalty=9.0):
        span = np.maximum(self.math_upper - self.math_lower, 1e-9)
        ratio = (joints - self.math_lower) / span
        distance = np.minimum(ratio, 1.0 - ratio)
        return (1.0 + penalty * np.clip(1.0 - distance / margin, 0.0, 1.0)) * self.math_joint_weights

    def target_rotation(self, tilt):
        tilt = np.asarray(tilt, dtype=self.dtype)
        if tilt.ndim == 1:
            tilt = tilt[None]
        tilt = np.clip(tilt, -self.max_tilt, self.max_tilt)
        rotvec = np.concatenate((tilt, np.zeros_like(tilt[:, :1])), axis=-1)
        return self.home_rotation[None] @ exp_rotation(rotvec)

    def measured_tilt(self, joints):
        joints = np.asarray(joints, dtype=self.dtype)
        _, rotation = self.chain.pose(joints)
        relative = self.home_rotation.T[None] @ rotation
        return rotation_vector(relative)[:, :2]

    def measured_tilt_rate(self, joints, joint_velocity):
        joints = _as_batch(joints).astype(self.dtype)
        joint_velocity = _as_batch(joint_velocity).astype(self.dtype)
        _, _, _, axes = self.chain.forward(joints)
        angular = (axes * joint_velocity[:, :, None]).sum(axis=1)
        return (angular @ self.home_rotation)[:, :2]

    def measured_offset(self, joints):
        """[B, J] joints -> [B, 6] tool pose offset from HOME in HOME axes (position m, rotation vec rad)."""
        joints = np.asarray(joints, dtype=self.dtype)
        position, rotation = self.chain.pose(joints)
        position_offset = (position - self.home_position[None]) @ self.home_rotation
        relative = self.home_rotation.T[None] @ rotation
        return np.concatenate((position_offset, rotation_vector(relative)), axis=-1)

    def measured_twist(self, joints, joint_velocity):
        """[B, J] joints and joint velocities -> [B, 6] tool twist in HOME axes (linear, angular)."""
        joints = np.asarray(joints, dtype=self.dtype)
        joint_velocity = np.asarray(joint_velocity, dtype=self.dtype)
        jacobian = self.chain.jacobian(joints)
        linear = (jacobian[:, :3, :] @ joint_velocity[:, :, None])[..., 0]
        angular = (jacobian[:, 3:, :] @ joint_velocity[:, :, None])[..., 0]
        return np.concatenate((linear @ self.home_rotation, angular @ self.home_rotation), axis=-1)

    def target_pose(self, offset):
        offset = np.asarray(offset, dtype=self.dtype)
        if offset.ndim == 1:
            offset = offset[None]
        position = self.home_position[None] + offset[:, :3] @ self.home_rotation.T
        rotation = self.home_rotation[None] @ exp_rotation(offset[:, 3:6])
        return position, rotation

    def limit_weight(self, joints, margin=0.05, penalty=9.0):
        joints = np.asarray(joints, dtype=self.dtype)
        span = np.maximum(self.upper - self.lower, 1e-9)
        ratio = (joints - self.lower) / span
        distance = np.minimum(ratio, 1.0 - ratio)
        return (1.0 + penalty * np.clip(1.0 - distance / margin, 0.0, 1.0)) * self.joint_weights

    def _seed(self, joints, measured_joints):
        seed = joints
        if measured_joints is not None and self.seed_measured_blend > 0.0:
            measured = np.asarray(measured_joints, dtype=self.dtype)
            seed = joints + self.seed_measured_blend * (measured - joints)
        return seed

    def solve_offset(self, joints, offset, *, measured_joints=None, return_info=False):
        joints = np.asarray(joints, dtype=self.dtype)
        if joints.ndim == 1:
            joints = joints[None]
        offset = np.asarray(offset, dtype=self.dtype)
        if offset.ndim == 1:
            offset = offset[None]
        base = np.clip(joints, self.lower_bound, self.upper_bound).astype(np.float64)
        seed = np.clip(self._seed(joints, measured_joints), self.lower_bound, self.upper_bound).astype(np.float64)
        target_position, target_rotation = self._math_target_pose(offset.astype(np.float64))
        weight = self._math_limit_weight(seed)
        solution, ik_position_error, ik_rotation_error, solver_info = damped_least_squares(
            self.math_chain, seed, target_position, target_rotation, home_joints=self.math_home_joints,
            damping=self.damping, null_gain=self.null_gain, home_gain=self.home_gain,
            position_weight=self.position_weight, orientation_weight=self.orientation_weight,
            max_step=self.iteration_max_step, iterations=self.iterations,
            lower=self.math_lower_bound, upper=self.math_upper_bound, joint_weight=weight, return_info=True)
        delta = solution - base
        largest = np.max(np.abs(delta), axis=-1, keepdims=True)
        scale = np.minimum(self.max_joint_step / np.maximum(largest, 1e-12), 1.0)
        targets = np.clip(base + delta * scale, self.math_lower_bound, self.math_upper_bound).astype(self.dtype)
        if not return_info:
            return targets
        final_position, final_rotation = self.math_chain.pose(targets.astype(np.float64))
        info = {
            "position_error": np.linalg.norm(target_position - final_position, axis=-1).astype(self.dtype),
            "rotation_error": np.linalg.norm(rotation_error(target_rotation, final_rotation), axis=-1).astype(self.dtype),
            "speed_limited": scale[:, 0] < 1.0,
            "limit_clamped": solver_info["limit_clamped"],
            "ik_position_error": ik_position_error.astype(self.dtype),
            "ik_rotation_error": ik_rotation_error.astype(self.dtype),
        }
        return targets, info

    def solve(self, joints, tilt, *, measured_joints=None, return_info=False):
        joints = np.asarray(joints, dtype=self.dtype)
        if joints.ndim == 1:
            joints = joints[None]
        base = np.clip(joints, self.lower_bound, self.upper_bound).astype(np.float64)
        seed = np.clip(self._seed(joints, measured_joints), self.lower_bound, self.upper_bound).astype(np.float64)
        tilt = np.asarray(tilt, dtype=self.dtype)
        if tilt.ndim == 1:
            tilt = tilt[None]
        tilt_clamped = np.clip(tilt.astype(np.float64), -self.max_tilt, self.max_tilt)
        target_rotation = self.math_home_rotation[None] @ exp_rotation(
            np.concatenate((tilt_clamped, np.zeros_like(tilt_clamped[:, :1])), axis=-1))
        target_position = np.broadcast_to(self.math_home_position, (seed.shape[0], 3))
        solution, ik_position_error, ik_rotation_error, solver_info = damped_least_squares(
            self.math_chain, seed, target_position, target_rotation, home_joints=self.math_home_joints,
            damping=self.damping, null_gain=self.null_gain, home_gain=self.home_gain,
            position_weight=self.position_weight, orientation_weight=self.orientation_weight,
            max_step=self.iteration_max_step, iterations=self.iterations,
            lower=self.math_lower_bound, upper=self.math_upper_bound,
            joint_weight=self._math_limit_weight(seed), return_info=True)
        delta = solution - base
        largest = np.max(np.abs(delta), axis=-1, keepdims=True)
        scale = np.minimum(self.max_joint_step / np.maximum(largest, 1e-12), 1.0)
        targets = np.clip(base + delta * scale, self.math_lower_bound, self.math_upper_bound).astype(self.dtype)
        if not return_info:
            return targets
        final_position, final_rotation = self.math_chain.pose(targets.astype(np.float64))
        info = {
            "position_error": np.linalg.norm(self.math_home_position[None] - final_position, axis=-1).astype(self.dtype),
            "rotation_error": np.linalg.norm(rotation_error(target_rotation, final_rotation), axis=-1).astype(self.dtype),
            "speed_limited": scale[:, 0] < 1.0,
            "limit_clamped": solver_info["limit_clamped"],
            "ik_position_error": ik_position_error.astype(self.dtype),
            "ik_rotation_error": ik_rotation_error.astype(self.dtype),
        }
        return targets, info


__all__ = ["SerialChain", "ToolSpaceController", "axis_angle_matrix", "compose_pose", "damped_least_squares",
           "exp_rotation", "quaternion_matrix", "quaternion_multiply", "rotation_error", "rotation_vector"]
