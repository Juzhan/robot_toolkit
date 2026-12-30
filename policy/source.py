"""Deployment sources: an RLinf training checkpoint (primary), a legacy controller, or a bundle cache.

The deployment code adapts to what training produced: the RLinf checkpoint's ``model.net.*`` Linear
weights are used as-is (no key renaming, no column flipping) and the deployment spec is derived by
reading the run's frozen training snapshot (``snapshot/source/_experiment_*/``) with ``ast`` and a
small YAML reader, without importing the training framework. Torch is imported lazily and only when
a checkpoint/controller file is loaded; loading a bundle cache is pure NumPy.

A snapshot whose ``features()`` reads the shared ball estimator (``policy.py`` ``ESTIMATE_HISTORY``, inputs
``position, velocity, std, age, joints, joint_velocity, policy.output, integral``) derives a
``joint_delta_ekf_v1`` spec plus the estimator spec from ``scene.yaml`` ``estimators.<entity>`` (PyYAML);
the estimator source is the training workspace's ``shared/estimation`` (see ``policy.estimator``).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .bundle import (FORMAT, FORMAT_EKF, FORMAT_TOOL_DELTA, FORMAT_TOOL_JOINT, PolicyBundle, is_ekf,
                     observation_dim, validate_manifest)
from .contract import ContractError, discover_action, validate_action_contract

PADDLE_CONSTANTS = ("HOME", "BLADE_RADIUS", "BALL_RADIUS", "DECISION_DT")
POLICY_CONSTANTS = ("ACTION_STEP", "MAX_OFFSET", "ACTION_HISTORY", "FD_ALPHA", "INTEGRAL_TAU",
                    "INTEGRAL_FROM_START")
POLICY_CONSTANTS_EKF = ("ACTION_STEP", "MAX_OFFSET", "ACTION_HISTORY", "ESTIMATE_HISTORY", "INTEGRAL_TAU",
                        "INTEGRAL_FROM_START", "VELOCITY_SCALE", "STD_SCALE", "AGE_SCALE", "AGE_MAX")
TOOL_SCALE_CONSTANTS = ("ACTION_DIM", "ESTIMATE_HISTORY", "ACTION_HISTORY", "INTEGRAL_TAU", "VELOCITY_SCALE",
                        "POSITION_SCALE", "ROTATION_SCALE", "LINEAR_VELOCITY_SCALE", "ANGULAR_VELOCITY_SCALE")
POLICY_CONSTANTS_TOOL_JOINT = ("ACTION_STEP", "MAX_OFFSET") + TOOL_SCALE_CONSTANTS
TOOL_JOINT_STATE_CONSTANTS = ("JOINT_POSITION_SCALE", "JOINT_VELOCITY_SCALE")
POLICY_CONSTANTS_TOOL_TARGET_STATE = tuple(key for key in POLICY_CONSTANTS_TOOL_JOINT
                                           if key != "ACTION_HISTORY") + TOOL_JOINT_STATE_CONSTANTS
POLICY_CONSTANTS_TOOL_TARGET_STATE_FD = POLICY_CONSTANTS_TOOL_TARGET_STATE + ("JOINT_HISTORY", "QD_ALPHA")
POLICY_CONSTANTS_TOOL_JOINT_ONLY_FD = (("ACTION_STEP", "MAX_OFFSET", "ACTION_DIM", "ESTIMATE_HISTORY",
                                        "INTEGRAL_TAU", "VELOCITY_SCALE") + TOOL_JOINT_STATE_CONSTANTS
                                       + ("JOINT_HISTORY", "QD_ALPHA"))
# 18-feature absolute-EMA joint-only layout: no carried target, no ACTION_STEP/ACTION_HISTORY.
POLICY_CONSTANTS_TOOL_JOINT_ONLY_ABS = (("ACTION_MODE", "MAX_OFFSET", "EMA_ALPHA", "ACTION_DIM", "ESTIMATE_HISTORY",
                                         "INTEGRAL_TAU", "VELOCITY_SCALE") + TOOL_JOINT_STATE_CONSTANTS
                                        + ("JOINT_HISTORY", "QD_ALPHA"))
# 26-feature joint-only + 3-D ball layout (juggle_nb): EKF ball (u, w, h) and blade-frame velocity (u, w, h).
POLICY_CONSTANTS_TOOL_JOINT_ONLY_BALL3D_FD = (("ACTION_STEP", "MAX_OFFSET", "ACTION_DIM", "ESTIMATE_HISTORY",
                                               "INTEGRAL_TAU", "HORIZONTAL_VELOCITY_SCALE",
                                               "VERTICAL_VELOCITY_SCALE", "HEIGHT_SCALE")
                                              + TOOL_JOINT_STATE_CONSTANTS + ("JOINT_HISTORY", "QD_ALPHA"))
# 20-feature absolute-EMA joint-only + 3-D ball layout (juggle_nb_abs): no carried target, no ACTION_STEP.
POLICY_CONSTANTS_TOOL_JOINT_ONLY_BALL3D_ABS = (("ACTION_MODE", "MAX_OFFSET", "EMA_ALPHA", "ACTION_DIM",
                                                "ESTIMATE_HISTORY", "INTEGRAL_TAU", "HORIZONTAL_VELOCITY_SCALE",
                                                "VERTICAL_VELOCITY_SCALE", "HEIGHT_SCALE")
                                               + TOOL_JOINT_STATE_CONSTANTS + ("JOINT_HISTORY", "QD_ALPHA"))
POLICY_CONSTANTS_TOOL_DELTA = ("STEP", "BOUNDS") + TOOL_SCALE_CONSTANTS
TOOL_FEATURES = ["ball_position", "ball_velocity", "pose", "twist_scaled", "target", "integral"]
TOOL_FEATURES_JOINT_STATE = TOOL_FEATURES + ["joint_offset", "joint_velocity"]
TOOL_FEATURES_JOINT_ONLY = ["ball_position", "ball_velocity", "target_joint", "integral", "joint_offset",
                            "joint_velocity"]
TOOL_FEATURES_JOINT_ONLY_ABS = ["ball_position", "ball_velocity", "integral", "joint_offset", "joint_velocity"]
TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD = {
    "on_blade": "ball.estimated_on_blade",
    "ball_position": "on_blade[:, -1, :2] / BLADE_RADIUS",
    "ball_velocity": "ball.estimated_velocity_blade[:, :2] / VELOCITY_SCALE",
    "joint_history": "arm.joint_position",
    "joints": "joint_history[:, -1, :6]",
    "velocity": "filtered_joint_velocity(joint_history[..., :6])",
    "reset": "obs.simulation.time[:, 0] <= DECISION_DT / 2",
    "target_arm": "torch.where(reset[:, None], joints, obs.executor.output[:, :6])",
    "target_joint": "(target_arm - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "integral": "leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "velocity * JOINT_VELOCITY_SCALE",
}
TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_ABS_FD = {
    "on_blade": "ball.estimated_on_blade",
    "ball_position": "on_blade[:, -1, :2] / BLADE_RADIUS",
    "ball_velocity": "ball.estimated_velocity_blade[:, :2] / VELOCITY_SCALE",
    "joint_history": "arm.joint_position",
    "joints": "joint_history[:, -1, :6]",
    "velocity": "filtered_joint_velocity(joint_history[..., :6])",
    "integral": "leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "velocity * JOINT_VELOCITY_SCALE",
}
TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_FD = {
    "on_blade": "ball.estimated_on_blade",
    "newest": "on_blade[:, -1]",
    "ball_position": "torch.stack((newest[:, 0] / BLADE_RADIUS, newest[:, 1] / BLADE_RADIUS, "
                     "(newest[:, 2] - BALL_RADIUS) / HEIGHT_SCALE), -1)",
    "velocity": "ball.estimated_velocity_blade",
    "ball_velocity": "torch.stack((velocity[:, 0] / HORIZONTAL_VELOCITY_SCALE, "
                     "velocity[:, 1] / HORIZONTAL_VELOCITY_SCALE, velocity[:, 2] / VERTICAL_VELOCITY_SCALE), -1)",
    "joint_history": "arm.joint_position",
    "joints": "joint_history[:, -1, :6]",
    "reset": "obs.simulation.time[:, 0] <= DECISION_DT / 2",
    "target_arm": "torch.where(reset[:, None], joints, obs.executor.output[:, :6])",
    "target_joint": "(target_arm - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "integral": "leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "velocity * JOINT_VELOCITY_SCALE",
}
TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_ABS_FD = {
    "on_blade": "ball.estimated_on_blade",
    "newest": "on_blade[:, -1]",
    "ball_position": "torch.stack((newest[:, 0] / BLADE_RADIUS, newest[:, 1] / BLADE_RADIUS, "
                     "(newest[:, 2] - BALL_RADIUS) / HEIGHT_SCALE), -1)",
    "velocity": "ball.estimated_velocity_blade",
    "ball_velocity": "torch.stack((velocity[:, 0] / HORIZONTAL_VELOCITY_SCALE, "
                     "velocity[:, 1] / HORIZONTAL_VELOCITY_SCALE, velocity[:, 2] / VERTICAL_VELOCITY_SCALE), -1)",
    "joint_history": "arm.joint_position",
    "joints": "joint_history[:, -1, :6]",
    "integral": "leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "velocity * JOINT_VELOCITY_SCALE",
}
TOOL_FEATURE_ASSIGNMENTS_COMMON = {
    "on_blade": "ball.estimated_on_blade",
    "ball_position": "on_blade[:, -1, :2] / BLADE_RADIUS",
    "ball_velocity": "ball.estimated_velocity_blade[:, :2] / VELOCITY_SCALE",
    "pose": "torch.cat((pose_offset[:, :3] / POSITION_SCALE, pose_offset[:, 3:] / ROTATION_SCALE), -1)",
    "twist_scaled": "torch.cat((twist[:, :3] / LINEAR_VELOCITY_SCALE, twist[:, 3:] / ANGULAR_VELOCITY_SCALE), -1)",
    "target": "torch.cat((target_offset[:, :3] / POSITION_SCALE, target_offset[:, 3:] / ROTATION_SCALE), -1)",
    "integral": "leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
}
TOOL_FEATURE_ASSIGNMENTS_JOINT = {
    "joints": "joint_history[:, -1, :6]",
    "reset_joints": "joint_history[:, 0, :6]",
    "tool": "kinematics.controller(joints.dtype, joints.device)",
    "pose_offset": "tool.measured_offset(joints)",
    "twist": "tool.measured_twist(joints, arm.joint_velocity[:, :6])",
    "home": "joints.new_tensor(HOME)",
    "lower": "torch.maximum(home - MAX_OFFSET, limits[..., 0])",
    "upper": "torch.minimum(home + MAX_OFFSET, limits[..., 1])",
    "target_arm": "integrated_joint_target(history, obs.simulation.time, reset_joints, lower, upper)",
    "target_offset": "tool.measured_offset(target_arm)",
}
TOOL_FEATURE_ASSIGNMENTS_JOINT_STATE = {
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "arm.joint_velocity[:, :6] * JOINT_VELOCITY_SCALE",
}
TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE = {
    "joints": "arm.joint_position[:, :6]",
    "velocity": "arm.joint_velocity[:, :6]",
    "tool": "kinematics.controller(joints.dtype, joints.device)",
    "pose_offset": "tool.measured_offset(joints)",
    "twist": "tool.measured_twist(joints, velocity)",
    "reset": "obs.simulation.time[:, 0] <= DECISION_DT / 2",
    "target_arm": "torch.where(reset[:, None], joints, obs.executor.output[:, :6])",
    "target_offset": "tool.measured_offset(target_arm)",
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "velocity * JOINT_VELOCITY_SCALE",
}
TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE_FD = {
    "joint_history": "arm.joint_position",
    "joints": "joint_history[:, -1, :6]",
    "velocity": "filtered_joint_velocity(joint_history[..., :6])",
    "tool": "kinematics.controller(joints.dtype, joints.device)",
    "pose_offset": "tool.measured_offset(joints)",
    "twist": "tool.measured_twist(joints, velocity)",
    "reset": "obs.simulation.time[:, 0] <= DECISION_DT / 2",
    "target_arm": "torch.where(reset[:, None], joints, obs.executor.output[:, :6])",
    "target_offset": "tool.measured_offset(target_arm)",
    "joint_offset": "(joints - joints.new_tensor(HOME)) / JOINT_POSITION_SCALE",
    "joint_velocity": "velocity * JOINT_VELOCITY_SCALE",
}
FD_JOINT_VELOCITY_STATEMENTS = (
    "steps = (history[:, 1:] - history[:, :-1]) / DECISION_DT",
    "count = steps.shape[1]",
    "weights = QD_ALPHA * (1 - QD_ALPHA) ** torch.arange(count - 1, -1, -1, device=steps.device, dtype=steps.dtype)",
    "return (steps * weights[None, :, None]).sum(1)",
)
TARGET_INTEGRATOR_STATEMENTS = (
    "joints = arm.joint_position",
    "limits = arm.joint_limits[:, :6]",
    "time = obs.simulation.time[:, 0]",
    "action = obs.policy.output.clamp(-1.0, 1.0)",
    "self.targets = torch.zeros(joints.shape[0], 6, device=joints.device, dtype=joints.dtype)",
    "self.last_time = torch.full_like(time, float('inf'))",
    "fresh = time <= self.last_time + 1e-6",
    "self.last_time = time.clone()",
    "home = joints.new_tensor(HOME)",
    "base = torch.where(fresh[:, None], joints[:, :6], self.targets)",
    "target = base + ACTION_STEP * action",
    "target = torch.minimum(torch.maximum(target, home - MAX_OFFSET), home + MAX_OFFSET)",
    "target = torch.minimum(torch.maximum(target, limits[..., 0]), limits[..., 1])",
    "self.targets = target",
)
# Piper returns [joint targets, gripper]; UR5 has no gripper joint and returns the 6 joint targets directly.
TARGET_INTEGRATOR_GRIP_STATEMENTS = (
    "grip = joints.new_tensor(GRIP).expand(joints.shape[0], -1)",
    "return torch.cat([target, grip], -1)",
)
TARGET_INTEGRATOR_RETURN_STATEMENTS = ("return target",)
EMA_TARGET_INTEGRATOR_STATEMENTS = (
    "arm = obs.piper_x",
    "joints = arm.joint_position",
    "limits = arm.joint_limits[:, :6]",
    "time = obs.simulation.time[:, 0]",
    "action = obs.policy.output.clamp(-1.0, 1.0)",
    "self.targets = torch.zeros(joints.shape[0], 6, device=joints.device, dtype=joints.dtype)",
    "self.last_time = torch.full_like(time, float('inf'))",
    "fresh = time <= self.last_time + 1e-6",
    "self.last_time = time.clone()",
    "home = joints.new_tensor(HOME)",
    "lower = torch.maximum(home - MAX_OFFSET, limits[..., 0])",
    "upper = torch.minimum(home + MAX_OFFSET, limits[..., 1])",
    "previous = torch.where(fresh[:, None], joints[:, :6], self.targets)",
    "previous = torch.minimum(torch.maximum(previous, lower), upper)",
    "target = home + MAX_OFFSET * action",
    "target = torch.minimum(torch.maximum(target, lower), upper)",
    "ema = EMA_ALPHA * target + (1.0 - EMA_ALPHA) * previous",
    "ema = torch.minimum(torch.maximum(ema, lower), upper)",
    "self.targets = ema",
    "grip = joints.new_tensor(GRIP).expand(joints.shape[0], -1)",
    "return torch.cat([ema, grip], -1)",
)
TOOL_FEATURE_ASSIGNMENTS_DELTA = {
    "pose_offset": "kinematics.measured_offset(carrier.position, carrier.orientation)",
    "twist": "kinematics.measured_twist(carrier.position, carrier.orientation, carrier.linear_velocity, "
             "carrier.angular_velocity)",
    "target_offset": "integrated_target(history, obs.simulation.time)",
}
TOOL_JOINT_DECODE_STATEMENTS = (
    "home = action.new_tensor(HOME)",
    "arm = previous[robot][:, :6] + ACTION_STEP * action.clamp(-1.0, 1.0)",
    "arm = torch.minimum(torch.maximum(arm, home - MAX_OFFSET), home + MAX_OFFSET)",
    "arm = torch.minimum(torch.maximum(arm, limits[..., 0]), limits[..., 1])",
)
TOOL_DELTA_DECODE_STATEMENTS = (
    "previous_offset = previous[name] if previous and name in previous else torch.zeros_like(action)",
    "fresh = obs.simulation.time[:, 0] <= 0.5 * DECISION_DT",
    "previous_offset = torch.where(fresh[:, None], torch.zeros_like(previous_offset), previous_offset)",
    "step = action.new_tensor(STEP)",
    "bounds = action.new_tensor(BOUNDS)",
    "target_offset = (previous_offset + action.clamp(-1.0, 1.0) * step).clamp(-bounds, bounds)",
)
TOOL_INTEGRATED_JOINT_STATEMENTS = (
    "steps = actions.clamp(-1.0, 1.0) * ACTION_STEP",
    "return torch.minimum(torch.maximum(reset_joints + shift[:, 0], low[:, 0]), high[:, 0])",
)
TOOL_INTEGRATED_DELTA_STATEMENTS = (
    "step = actions.new_tensor(STEP)",
    "bounds = actions.new_tensor(BOUNDS)",
    "return torch.minimum(torch.maximum(shift[:, 0], low[:, 0]), high[:, 0])",
)
L3_DEFAULTS = {"max_tilt": math.radians(10.0), "max_joint_step": 0.18, "damping": 0.02, "iterations": 16,
               "null_gain": 0.0, "iteration_max_step": 0.35, "position_weight": 1.0,
               "orientation_weight": 1.0, "max_joint_offset": None, "joint_weights": None,
               "home_gain": 0.0, "seed_measured_blend": 0.0}
EKF_FEATURES = ["position", "velocity", "std", "age", "joints", "joint_velocity", "policy.output", "integral"]
# features() statements the EKF controller implements (ast.unparse of each assignment's value).
EKF_ASSIGNMENTS = {
    "on_blade": "ball.estimated_on_blade",
    "position": "on_blade[:, -1, :2] / BLADE_RADIUS",
    "velocity": "ball.estimated_velocity_blade[:, :2] / VELOCITY_SCALE",
    "std": "ball.estimated_std[:, :2] / STD_SCALE",
    "age": "ball.estimated_age.clamp(max=AGE_MAX) / AGE_SCALE",
    "integral": "leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
}
EKF_INTEGRAL_STATEMENTS = ("k = DECISION_DT / INTEGRAL_TAU",
                           "since = torch.round(elapsed.to(position.dtype) / DECISION_DT)",
                           "weights = k * (1 - k) ** age[None] * (age[None] <= since)",
                           "return (position * weights[:, :, None]).sum(1)")
ESTIMATOR_SPEC_FIELDS = ("frame", "process", "measurement", "noise", "measurement_source", "ekf",
                         "camera_in_blade", "seed", "measurement_height")
VELOCITY_SCALE = 0.5
JOINT_SCALE = 0.2
JOINT_VELOCITY_SCALE = 0.1
JOINT_VELOCITY_SMOOTHING = 0.3


class SnapshotError(ValueError):
    """A training snapshot is missing a file, a constant, or a feature layout the controller implements."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- snapshot parsing
def _const(node: ast.AST, where: str):
    """Evaluate a literal constant expression (numbers, strings, booleans, tuples/lists, arithmetic)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _const(node.operand, where)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SnapshotError(f"{where}: unary operator on a non-number")
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_const(element, where) for element in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "radians" \
            and len(node.args) == 1 and not node.keywords:
        return math.radians(float(_const(node.args[0], where)))
    if isinstance(node, ast.BinOp):
        left, right = _const(node.left, where), _const(node.right, where)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Pow):
            return left ** right
    raise SnapshotError(f"{where}: not a literal constant expression")


def _module_constants(path: Path, names: tuple[str, ...]) -> dict:
    if not path.is_file():
        raise SnapshotError(f"training snapshot is missing {path}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as error:
        raise SnapshotError(f"{path}: cannot parse: {error}") from error
    found = {}
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = [target for target in node.targets if isinstance(target, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets, value = [node.target], node.value
        for target in targets:
            if target.id in names:
                found[target.id] = _const(value, f"{path}:{node.lineno} {target.id}")
    missing = [name for name in names if name not in found]
    if missing:
        raise SnapshotError(f"{path}: missing module constant(s) {missing}")
    return found


def _scalar(text: str):
    raw = text.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    if raw in ("null", "~", "Null", "NULL"):
        return None
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def _parse_mapping(lines: list[str], index: int, indent: int) -> tuple[dict, int]:
    """Parse the indentation-based mapping subset used by scene.yaml (lists are skipped)."""
    out: dict = {}
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        current = len(line) - len(line.lstrip(" "))
        if current < indent:
            break
        if current > indent:
            index += 1
            continue
        if stripped.startswith("-") and (len(stripped) == 1 or stripped[1] == " "):
            index += 1
            continue
        key, separator, value = stripped.partition(":")
        if not separator:
            index += 1
            continue
        key, value = key.strip(), value.strip()
        if value:
            out[key] = _scalar(value)
            index += 1
            continue
        # Empty value: either a deeper mapping or a list at the same indentation.
        look = index + 1
        while look < len(lines) and (not lines[look].strip() or lines[look].strip().startswith("#")):
            look += 1
        if look >= len(lines):
            out[key] = None
            index = look
            break
        next_line = lines[look]
        next_indent = len(next_line) - len(next_line.lstrip(" "))
        next_stripped = next_line.strip()
        if next_indent > indent:
            child, index = _parse_mapping(lines, look, next_indent)
            out[key] = child
        elif next_indent == indent and next_stripped.startswith("- "):
            while look < len(lines):
                item = lines[look]
                item_stripped = item.strip()
                if not item_stripped or item_stripped.startswith("#"):
                    look += 1
                    continue
                item_indent = len(item) - len(item.lstrip(" "))
                if item_indent < indent:
                    break
                if item_indent == indent and not item_stripped.startswith(("-", "[")):
                    break
                look += 1
            out[key] = None
            index = look
        else:
            out[key] = None
            index = look
    return out, index


def _parse_scene_entities(lines: list[str]) -> list[dict]:
    entities: list[dict] = []
    in_entities = False
    current = None
    base = None
    for line in lines:
        if line and not line[0].isspace() and not line.startswith("-"):
            in_entities = line.split(":", 1)[0].strip() == "entities"
            current = None
            continue
        if not in_entities:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if stripped.startswith("- name:") and (base is None or indent == base):
            base = indent  # list items at column 0 or indented under ``entities:``
            current = {"name": _scalar(stripped.split(":", 1)[1])}
            entities.append(current)
        elif current is not None and indent == base + 2 and stripped.startswith("kind:"):
            current["kind"] = _scalar(stripped.split(":", 1)[1])
    return entities


def _parse_scene(path: Path) -> tuple[dict, list[dict]]:
    if not path.is_file():
        raise SnapshotError(f"training snapshot is missing {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    root, _ = _parse_mapping(lines, 0, 0)
    return root, _parse_scene_entities(lines)


# --------------------------------------------------------------------------- training code checks
def _numeric(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _numeric(node.operand)
        if value is not None:
            return value if isinstance(node.op, ast.UAdd) else -value
    return None


def _assignment(function: ast.FunctionDef, name: str):
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == name:
                return node.value
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
    return None


def _assignments(function: ast.FunctionDef, name: str) -> list[str]:
    """Every expression assigned to local ``name`` (unparsed), in ast.walk order."""
    values = []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == name:
                values.append(ast.unparse(node.value))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name \
                and node.value is not None:
            values.append(ast.unparse(node.value))
    return values


def _divisor(expr: ast.AST):
    for node in ast.walk(expr):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            value = _numeric(node.right)
            if value is not None:
                return value
    return None


def _multiplier(expr: ast.AST):
    for node in ast.walk(expr):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for side in (node.left, node.right):
                value = _numeric(side)
                if value is not None:
                    return value
    return None


def _obs_attr(node: ast.AST):
    chain = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name) and node.id == "obs" and chain:
        return chain[-1]
    return None


def _is_policy_output(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "output"
            and isinstance(node.value, ast.Attribute) and node.value.attr == "policy"
            and isinstance(node.value.value, ast.Name) and node.value.value.id == "obs")


def _identify_arg(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        if node.id in ("position", "velocity", "std", "age", "joints", "integral"):
            return node.id
    if _is_policy_output(node):
        return "policy.output"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and isinstance(node.left, ast.Name) \
            and node.left.id == "velocity":
        return "velocity"
    if any(isinstance(child, ast.Attribute) and child.attr == "joint_velocity" for child in ast.walk(node)):
        return "joint_velocity"
    try:
        return "unknown(" + ast.unparse(node) + ")"
    except Exception:  # noqa: BLE001 - diagnostics only
        return "unknown"


def _policy_functions(policy_path: Path) -> tuple[dict, ast.Call]:
    """``({name: FunctionDef}, flat(...) call of features())`` of a snapshot's ``policy.py``."""
    if not policy_path.is_file():
        raise SnapshotError(f"training snapshot is missing {policy_path}")
    try:
        tree = ast.parse(policy_path.read_text(encoding="utf-8"), filename=str(policy_path))
    except SyntaxError as error:
        raise SnapshotError(f"{policy_path}: cannot parse: {error}") from error
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    features = functions.get("features")
    if features is None:
        raise SnapshotError(f"{policy_path}: no features() function")
    for node in ast.walk(features):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "flat":
            return functions, node
    raise SnapshotError(f"{policy_path}: features() has no flat(...) call")


def _obs_attributes(functions: dict) -> set[str]:
    obs_attrs = set()
    for name in ("features", "decode_action"):
        function = functions.get(name)
        if function is None:
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Attribute):
                attr = _obs_attr(node)
                if attr:
                    obs_attrs.add(attr)
    return obs_attrs


def reads_estimator(policy_path: Path) -> bool:
    """True when features() flat(...) has the shared-estimator layout (std and age inputs)."""
    _, flat_call = _policy_functions(policy_path)
    return [_identify_arg(argument) for argument in flat_call.args] == EKF_FEATURES


def _check_features_ekf(policy_path: Path) -> set[str]:
    """Verify the estimator features() statement by statement; returns the ``obs.<name>`` attributes."""
    functions, flat_call = _policy_functions(policy_path)
    features = functions["features"]
    for name, expected in EKF_ASSIGNMENTS.items():
        value = _assignment(features, name)
        actual = None if value is None else ast.unparse(value)
        if actual != expected:
            raise SnapshotError(f"{policy_path}: features() {name} = {actual!r}, expected {expected!r} "
                                "(the EKF controller implements exactly that)")
    joints_expr = _assignment(features, "joints")
    if joints_expr is None or _divisor(joints_expr) != JOINT_SCALE:
        raise SnapshotError(f"{policy_path}: features() joint scale is not {JOINT_SCALE}")
    if _multiplier(flat_call.args[5]) != JOINT_VELOCITY_SCALE:
        raise SnapshotError(f"{policy_path}: features() joint-velocity scale is not {JOINT_VELOCITY_SCALE}")
    integral = functions.get("leaky_integral")
    if integral is None:
        raise SnapshotError(f"{policy_path}: no leaky_integral() function")
    statements = {ast.unparse(node) for node in integral.body}
    missing = [line for line in EKF_INTEGRAL_STATEMENTS if line not in statements]
    if missing:
        raise SnapshotError(f"{policy_path}: leaky_integral() differs from the implemented IIR: missing {missing}")
    return _obs_attributes(functions)


def _check_features(policy_path: Path) -> set[str]:
    """Verify features()'s flat(...) order and scales; returns the ``obs.<name>`` attributes it reads."""
    functions, flat_call = _policy_functions(policy_path)
    features = functions["features"]
    expected = ["position", "velocity", "joints", "joint_velocity", "policy.output", "integral"]
    actual = [_identify_arg(argument) for argument in flat_call.args]
    if actual != expected:
        raise SnapshotError(f"{policy_path}: features() flat(...) order is {actual}, expected {expected}")

    velocity_expr = flat_call.args[1]
    if isinstance(velocity_expr, ast.BinOp) and isinstance(velocity_expr.op, ast.Div):
        scale = _numeric(velocity_expr.right)
        if scale != VELOCITY_SCALE:
            raise SnapshotError(f"{policy_path}: features() velocity scale is {scale}, expected {VELOCITY_SCALE}")
    else:
        assigned = _assignment(features, "velocity")
        scale = _divisor(assigned) if assigned is not None else None
        if scale != VELOCITY_SCALE:
            raise SnapshotError(f"{policy_path}: features() velocity scale is {scale}, expected {VELOCITY_SCALE}")

    joints_expr = _assignment(features, "joints")
    scale = _divisor(joints_expr) if joints_expr is not None else None
    if scale != JOINT_SCALE:
        raise SnapshotError(f"{policy_path}: features() joint scale is {scale}, expected {JOINT_SCALE}")

    scale = _multiplier(flat_call.args[3])
    if scale != JOINT_VELOCITY_SCALE:
        raise SnapshotError(f"{policy_path}: features() joint-velocity scale is {scale}, "
                            f"expected {JOINT_VELOCITY_SCALE}")

    return _obs_attributes(functions)


# --------------------------------------------------------------------------- spec derivation
def find_snapshot(checkpoint: str | Path) -> tuple[Path, Path]:
    """Return ``(run_dir, experiment_dir)`` for a checkpoint inside an RLinf run directory."""
    path = Path(checkpoint).expanduser().resolve()
    start = path if path.is_dir() else path.parent
    for ancestor in (start, *start.parents):
        source = ancestor / "snapshot" / "source"
        if not source.is_dir():
            continue
        experiments = sorted(item for item in source.glob("_experiment_*") if item.is_dir())
        if not experiments:
            raise SnapshotError(f"{source} has no _experiment_* directory")
        if len(experiments) > 1:
            raise SnapshotError(f"{source} has several _experiment_* directories: "
                                f"{[item.name for item in experiments]}")
        return ancestor, experiments[0]
    raise SnapshotError(f"no training snapshot (snapshot/source/_experiment_*) found above {path}; "
                        "pass an RLinf checkpoint inside its run directory")


def resolve_weights(checkpoint: str | Path) -> Path:
    path = Path(checkpoint).expanduser().resolve()
    if path.is_dir():
        weights = path / "actor" / "model_state_dict" / "full_weights.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"checkpoint directory {path} has no actor/model_state_dict/full_weights.pt")
        return weights
    if path.is_file():
        if path.name != "full_weights.pt":
            raise ValueError(f"{path}: expected an RLinf checkpoint directory or a full_weights.pt file")
        return path
    raise FileNotFoundError(f"checkpoint {path} does not exist")


# --------------------------------------------------------------------------- tool-space layouts
def _module_assignments(path: Path) -> dict:
    if not path.is_file():
        raise SnapshotError(f"training snapshot is missing {path}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as error:
        raise SnapshotError(f"{path}: cannot parse: {error}") from error
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}


class _Resolver:
    """Evaluate the literal/pose-expression constants of a snapshot module without importing it."""

    def __init__(self, assignments: dict, where: Path):
        self.assignments = assignments
        self.where = where
        self.cache: dict = {}

    def value(self, name: str):
        if name in self.cache:
            return self.cache[name]
        if name not in self.assignments:
            raise SnapshotError(f"{self.where}: missing constant {name}")
        node = self.assignments[name]
        self.cache[name] = node  # break cycles with a clear error on re-entry
        try:
            result = self._eval(node)
        except SnapshotError:
            raise
        except Exception as error:  # noqa: BLE001 - report the expression
            raise SnapshotError(f"{self.where}: cannot evaluate {name}: {error}") from error
        self.cache[name] = result
        return result

    def has(self, name: str) -> bool:
        return name in self.assignments

    def _eval(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.value(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = self._eval(node.operand)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SnapshotError(f"{self.where}: unary operator on a non-number")
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self._eval(element) for element in node.elts)
        if isinstance(node, ast.BinOp):
            left, right = self._eval(node.left), self._eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "compose_pose" and len(node.args) == 2 and not node.keywords:
                from .kinematics import compose_pose

                return compose_pose(self._eval(node.args[0]), self._eval(node.args[1]))
            if isinstance(func, ast.Attribute) and func.attr == "radians" and len(node.args) == 1:
                return math.radians(float(self._eval(node.args[0])))
        raise SnapshotError(f"{self.where}: unsupported constant expression {ast.unparse(node)!r}")


def _framework_action(policy_path: Path) -> dict | None:
    """The policy.py ``ACTION = JointAction(...)`` declaration, or None for legacy projects."""
    try:
        return discover_action(policy_path)
    except ValueError as error:
        raise SnapshotError(str(error)) from error


def _features_fd_velocity(policy_path: Path) -> bool:
    try:
        functions, _ = _policy_functions(policy_path)
    except SnapshotError:
        return False
    features = functions.get("features")
    if features is None:
        return False
    return TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD["velocity"] in _assignments(features, "velocity")


def reads_joint_only_ball3d(policy_path: Path) -> bool:
    """True for the 26-feature joint-only + 3-D ball layout (EKF ball (u, w, h) and velocity (u, w, h))."""
    if not policy_path.is_file():
        return False
    try:
        functions, flat_call = _policy_functions(policy_path)
        assignments = _module_assignments(policy_path)
    except SnapshotError:
        return False
    if [ast.unparse(argument) for argument in flat_call.args] != TOOL_FEATURES_JOINT_ONLY:
        return False
    if not all(name in assignments for name in ("HORIZONTAL_VELOCITY_SCALE", "VERTICAL_VELOCITY_SCALE",
                                                "HEIGHT_SCALE")):
        return False
    features = functions.get("features")
    value = None if features is None else _assignment(features, "ball_position")
    return value is not None and ast.unparse(value) == \
        TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_FD["ball_position"]


def reads_joint_only_ball3d_abs(policy_path: Path) -> bool:
    """True for the 20-feature joint-only + 3-D ball layout without the carried target (action absolute)."""
    if not policy_path.is_file():
        return False
    try:
        functions, flat_call = _policy_functions(policy_path)
        assignments = _module_assignments(policy_path)
    except SnapshotError:
        return False
    if [ast.unparse(argument) for argument in flat_call.args] != TOOL_FEATURES_JOINT_ONLY_ABS:
        return False
    if not all(name in assignments for name in ("HORIZONTAL_VELOCITY_SCALE", "VERTICAL_VELOCITY_SCALE",
                                                "HEIGHT_SCALE")):
        return False
    features = functions.get("features")
    value = None if features is None else _assignment(features, "ball_position")
    return value is not None and ast.unparse(value) == \
        TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_FD["ball_position"]


def reads_joint_only(policy_path: Path) -> bool:
    """True when the snapshot's tool-space features use the 24-value joint-only layout (no blade-space blocks)."""
    if not policy_path.is_file():
        return False
    try:
        functions, flat_call = _policy_functions(policy_path)
    except SnapshotError:
        return False
    if [ast.unparse(argument) for argument in flat_call.args] != TOOL_FEATURES_JOINT_ONLY:
        return False
    features = functions.get("features")
    value = None if features is None else _assignment(features, "ball_position")
    return value is not None and ast.unparse(value) == TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD["ball_position"]


def reads_joint_features(policy_path: Path) -> bool:
    """True when the snapshot's tool-space features include the joint_offset/joint_velocity blocks."""
    if not policy_path.is_file():
        return False
    try:
        _, flat_call = _policy_functions(policy_path)
    except SnapshotError:
        return False
    return [ast.unparse(argument) for argument in flat_call.args] in (TOOL_FEATURES_JOINT_STATE,
                                                                     TOOL_FEATURES_JOINT_ONLY,
                                                                     TOOL_FEATURES_JOINT_ONLY_ABS)


def reads_joint_only_abs(policy_path: Path) -> bool:
    """True for the 18-feature joint-only layout without the carried target and ACTION_MODE 'absolute_ema'."""
    if not policy_path.is_file():
        return False
    try:
        _, flat_call = _policy_functions(policy_path)
        mode = _module_constants(policy_path, ("ACTION_MODE",))["ACTION_MODE"]
    except SnapshotError:
        return False
    return ([ast.unparse(argument) for argument in flat_call.args] == TOOL_FEATURES_JOINT_ONLY_ABS
            and mode == "absolute_ema")


def reads_fd_joint_velocity(policy_path: Path) -> bool:
    """True when a target-state or absolute-EMA snapshot computes joint velocity with the FD+EMA feature function."""
    if _framework_action(policy_path) is not None:
        return _features_fd_velocity(policy_path)
    if not (reads_target_state(policy_path) or reads_joint_only_abs(policy_path)
            or reads_joint_only_ball3d(policy_path)):
        return False
    try:
        functions, _ = _policy_functions(policy_path)
    except SnapshotError:
        return False
    features = functions.get("features")
    if features is None:
        return False
    return TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE_FD["velocity"] in _assignments(features, "velocity")


def reads_target_state(policy_path: Path) -> bool:
    """True when the 36-feature tool-space snapshot reads its target from the stateful executor layer."""
    if not reads_joint_features(policy_path):
        return False
    try:
        functions, _ = _policy_functions(policy_path)
    except SnapshotError:
        return False
    features = functions.get("features")
    value = None if features is None else _assignment(features, "target_arm")
    return value is not None and ast.unparse(value) == TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE["target_arm"]


def reads_tool_space(policy_path: Path) -> str | None:
    """Detect a 24/36-feature tool-space policy snapshot; returns its format or None."""
    if not policy_path.is_file():
        return None
    try:
        _, flat_call = _policy_functions(policy_path)
    except SnapshotError:
        return None
    args = [ast.unparse(argument) for argument in flat_call.args]
    if args not in (TOOL_FEATURES, TOOL_FEATURES_JOINT_STATE, TOOL_FEATURES_JOINT_ONLY, TOOL_FEATURES_JOINT_ONLY_ABS):
        return None
    assignments = _module_assignments(policy_path)
    if "STEP" in assignments and "BOUNDS" in assignments:
        if args in (TOOL_FEATURES_JOINT_STATE, TOOL_FEATURES_JOINT_ONLY, TOOL_FEATURES_JOINT_ONLY_ABS):
            raise SnapshotError(f"{policy_path}: the joint feature layout is only implemented for "
                                "tool_space_ekf_v1 (joint action), not tool-delta")
        return FORMAT_TOOL_DELTA
    if args == TOOL_FEATURES_JOINT_ONLY_ABS:
        if "MAX_OFFSET" in assignments and "ACTION_MODE" in assignments and "EMA_ALPHA" in assignments:
            return FORMAT_TOOL_JOINT
        if _framework_action(policy_path) is not None:
            return FORMAT_TOOL_JOINT
        raise SnapshotError(f"{policy_path}: the absolute-EMA joint-only layout needs MAX_OFFSET, ACTION_MODE "
                            "and EMA_ALPHA")
    if "ACTION_STEP" in assignments and "MAX_OFFSET" in assignments:
        return FORMAT_TOOL_JOINT
    if _framework_action(policy_path) is not None:
        return FORMAT_TOOL_JOINT
    raise SnapshotError(f"{policy_path}: tool-space feature layout but neither joint (ACTION_STEP/MAX_OFFSET) "
                        "nor tool-delta (STEP/BOUNDS) action constants were found")


def _check_target_integrator(policy_path: Path, robot: str = "piper_x") -> None:
    """Verify the stateful executor layer TargetIntegrator's reset, step and MAX_OFFSET semantics.

    ``robot`` is the scene robot entity name the integrator reads (``obs.<robot>``); the return is the
    joint targets alone (UR5) or followed by the gripper target (Piper).
    """
    try:
        tree = ast.parse(policy_path.read_text(encoding="utf-8"), filename=str(policy_path))
    except SyntaxError as error:
        raise SnapshotError(f"{policy_path}: cannot parse: {error}") from error
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    integrator = classes.get("TargetIntegrator")
    if integrator is None:
        raise SnapshotError(f"{policy_path}: no TargetIntegrator class")
    methods = {node.name: node for node in integrator.body if isinstance(node, ast.FunctionDef)}
    forward = methods.get("forward")
    init = methods.get("__init__")
    if forward is None or init is None:
        raise SnapshotError(f"{policy_path}: TargetIntegrator must define __init__ and forward")
    init_statements = {ast.unparse(node) for node in init.body}
    for line in ("self.targets = None", "self.last_time = None"):
        if line not in init_statements:
            raise SnapshotError(f"{policy_path}: TargetIntegrator.__init__ missing {line!r}")
    statements = {ast.unparse(node).replace("1e-06", "1e-6") for node in ast.walk(forward)}
    missing = []
    arm_line = f"arm = obs.{robot}"
    if arm_line not in statements:
        missing.append(arm_line)
    missing += [line for line in TARGET_INTEGRATOR_STATEMENTS if line not in statements]
    tail = TARGET_INTEGRATOR_GRIP_STATEMENTS if any(
        line.startswith("grip = ") for line in statements) else TARGET_INTEGRATOR_RETURN_STATEMENTS
    missing += [line for line in tail if line not in statements]
    forward_text = ast.unparse(forward).replace("1e-06", "1e-6")
    for fragment in ("self.targets is None", "self.last_time is None",
                     "self.targets.shape[0] != joints.shape[0]", "self.targets.device != joints.device",
                     "self.targets.dtype != joints.dtype"):
        if fragment not in forward_text:
            missing.append(fragment)
    if missing:
        raise SnapshotError(f"{policy_path}: TargetIntegrator differs from the implemented reset/step/max-offset "
                            f"semantics: missing {missing}")


def _check_ema_target_integrator(policy_path: Path) -> None:
    """Verify the absolute-EMA executor layer EmaTargetIntegrator's reset, window and EMA semantics."""
    try:
        tree = ast.parse(policy_path.read_text(encoding="utf-8"), filename=str(policy_path))
    except SyntaxError as error:
        raise SnapshotError(f"{policy_path}: cannot parse: {error}") from error
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    integrator = classes.get("EmaTargetIntegrator")
    if integrator is None:
        raise SnapshotError(f"{policy_path}: no EmaTargetIntegrator class")
    methods = {node.name: node for node in integrator.body if isinstance(node, ast.FunctionDef)}
    forward = methods.get("forward")
    init = methods.get("__init__")
    if forward is None or init is None:
        raise SnapshotError(f"{policy_path}: EmaTargetIntegrator must define __init__ and forward")
    init_statements = {ast.unparse(node) for node in init.body}
    for line in ("self.targets = None", "self.last_time = None"):
        if line not in init_statements:
            raise SnapshotError(f"{policy_path}: EmaTargetIntegrator.__init__ missing {line!r}")
    statements = {ast.unparse(node).replace("1e-06", "1e-6") for node in ast.walk(forward)}
    missing = [line for line in EMA_TARGET_INTEGRATOR_STATEMENTS if line not in statements]
    forward_text = ast.unparse(forward).replace("1e-06", "1e-6")
    for fragment in ("self.targets is None", "self.last_time is None",
                     "self.targets.shape[0] != joints.shape[0]", "self.targets.device != joints.device",
                     "self.targets.dtype != joints.dtype"):
        if fragment not in forward_text:
            missing.append(fragment)
    if missing:
        raise SnapshotError(f"{policy_path}: EmaTargetIntegrator differs from the implemented absolute-EMA "
                            f"semantics: missing {missing}")

def _check_fd_joint_velocity(policy_path: Path) -> None:
    """Verify the FD+EMA joint-velocity feature function matches the runner's finite-difference EMA."""
    functions, _ = _policy_functions(policy_path)
    function = functions.get("filtered_joint_velocity")
    if function is None:
        raise SnapshotError(f"{policy_path}: no filtered_joint_velocity() function")
    statements = {ast.unparse(node) for node in function.body}
    missing = [line for line in FD_JOINT_VELOCITY_STATEMENTS if line not in statements]
    if missing:
        raise SnapshotError(f"{policy_path}: filtered_joint_velocity() differs from the finite-difference EMA "
                            f"feature: missing {missing}")


def _check_features_tool_framework(policy_path: Path, fmt: str, action_spec: dict,
                                   joint_features: bool = False, fd_velocity: bool = False,
                                   joint_only: bool = False, joint_only_abs: bool = False,
                                   ball3d: bool = False) -> None:
    """Validate a policy.py that declares the framework ``ACTION`` (no project executor/decode layer)."""
    functions, flat_call = _policy_functions(policy_path)
    args = [ast.unparse(argument) for argument in flat_call.args]
    if ball3d and joint_only_abs:
        expected_args = TOOL_FEATURES_JOINT_ONLY_ABS
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_ABS_FD)
    elif ball3d:
        expected_args = TOOL_FEATURES_JOINT_ONLY
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_FD)
    elif joint_only_abs:
        expected_args = TOOL_FEATURES_JOINT_ONLY_ABS
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_ABS_FD)
    elif joint_only:
        expected_args = TOOL_FEATURES_JOINT_ONLY
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD)
    else:
        expected_args = TOOL_FEATURES_JOINT_STATE if joint_features else TOOL_FEATURES
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_COMMON)
        if fd_velocity:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE_FD)
        elif joint_features:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_JOINT_STATE)
        else:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_JOINT)
    if args != expected_args:
        raise SnapshotError(f"{policy_path}: features() flat(...) order is {args}, expected {expected_args}")
    features = functions["features"]
    for name, expression in expected.items():
        value = _assignment(features, name)
        actual = None if value is None else ast.unparse(value)
        if name == "target_arm":
            if action_spec["form"] == "incremental":
                if actual is None or ("action.target" not in actual and actual != expression):
                    raise SnapshotError(f"{policy_path}: features() target_arm must read obs.action.target, "
                                        f"got {actual!r}")
            elif actual is not None:
                raise SnapshotError(f"{policy_path}: absolute ACTION has no carried target; features() must not "
                                    f"assign target_arm (got {actual!r})")
            continue
        if name in ("target_joint",) and action_spec["form"] == "absolute":
            if actual is not None:
                raise SnapshotError(f"{policy_path}: absolute ACTION has no carried target; features() must not "
                                    f"assign target_joint")
            continue
        if name == "reset" and action_spec is not None:
            continue  # framework action.target already returns the measured joints on the reset decision
        if actual != expression:
            raise SnapshotError(f"{policy_path}: features() {name} = {actual!r}, expected {expression!r}")
    if action_spec["form"] == "incremental" and not any(
            isinstance(node, ast.Attribute) and node.attr == "target" for node in ast.walk(features)):
        raise SnapshotError(f"{policy_path}: incremental ACTION requires features() to read obs.action.target")
    if action_spec["form"] == "absolute":
        if any(isinstance(node, ast.Attribute) and node.attr in ("executor", "target")
               for node in ast.walk(features)):
            # only reject obs.action.target / obs.executor; ordinary attribute names like target_joint are Name
            for node in ast.walk(features):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) \
                        and node.value.attr in ("action", "executor") and node.attr == "target":
                    raise SnapshotError(f"{policy_path}: absolute ACTION has no carried target feature")
    if fd_velocity and TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD["velocity"] not in _assignments(features, "velocity"):
        raise SnapshotError(f"{policy_path}: features() velocity must use filtered_joint_velocity(joint_history[..., :6])")
    integral = functions.get("leaky_integral")
    if integral is None:
        raise SnapshotError(f"{policy_path}: no leaky_integral() function")
    statements = {ast.unparse(node) for node in integral.body}
    missing = [line for line in EKF_INTEGRAL_STATEMENTS if line not in statements]
    if missing:
        raise SnapshotError(f"{policy_path}: leaky_integral() differs from the implemented IIR: missing {missing}")


def _check_features_tool(policy_path: Path, fmt: str, joint_features: bool = False,
                         target_state: bool = False, fd_velocity: bool = False,
                         joint_only: bool = False, joint_only_abs: bool = False,
                         robot: str = "piper_x", ball3d: bool = False) -> None:
    functions, flat_call = _policy_functions(policy_path)
    args = [ast.unparse(argument) for argument in flat_call.args]
    if joint_only_abs:
        expected_args = TOOL_FEATURES_JOINT_ONLY_ABS
    elif ball3d or joint_only:
        expected_args = TOOL_FEATURES_JOINT_ONLY
    else:
        expected_args = TOOL_FEATURES_JOINT_STATE if joint_features else TOOL_FEATURES
    if args != expected_args:
        raise SnapshotError(f"{policy_path}: features() flat(...) order is {args}, expected {expected_args}")
    if joint_only_abs:
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_ABS_FD)
    elif ball3d:
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_BALL3D_FD)
    elif joint_only:
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD)
    else:
        expected = dict(TOOL_FEATURE_ASSIGNMENTS_COMMON)
        if fmt == FORMAT_TOOL_DELTA:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_DELTA)
        elif fd_velocity:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE_FD)
        elif target_state:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_TARGET_STATE)
        else:
            expected.update(TOOL_FEATURE_ASSIGNMENTS_JOINT)
            if joint_features:
                expected.update(TOOL_FEATURE_ASSIGNMENTS_JOINT_STATE)
    features = functions["features"]
    for name, expression in expected.items():
        value = _assignment(features, name)
        actual = None if value is None else ast.unparse(value)
        if actual != expression:
            raise SnapshotError(f"{policy_path}: features() {name} = {actual!r}, expected {expression!r}")
    if ball3d and TOOL_FEATURE_ASSIGNMENTS_JOINT_ONLY_FD["velocity"] not in _assignments(features, "velocity"):
        raise SnapshotError(f"{policy_path}: features() velocity must use filtered_joint_velocity(joint_history[..., :6])")
    decode = functions.get("decode_action")
    if decode is None:
        raise SnapshotError(f"{policy_path}: no decode_action() function")
    if target_state or joint_only_abs:
        decode_statements = [ast.unparse(node) for node in decode.body
                             if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                                     and isinstance(node.value.value, str))]
        if decode_statements != ["return {kinematics.ROBOT: action}"]:
            label = "absolute-EMA" if joint_only_abs else "target-state"
            raise SnapshotError(f"{policy_path}: {label} decode_action must forward the executor output "
                                f"unchanged, got {decode_statements}")
        if joint_only_abs:
            if any(isinstance(node, ast.Attribute) and node.attr == "executor" for node in ast.walk(features)):
                raise SnapshotError(f"{policy_path}: the absolute-EMA layout has no carried target feature; "
                                    "features() must not read executor")
            _check_ema_target_integrator(policy_path)
        else:
            _check_target_integrator(policy_path, robot)
        if fd_velocity:
            _check_fd_joint_velocity(policy_path)
    else:
        if fmt == FORMAT_TOOL_JOINT:
            if not any(isinstance(node, ast.Attribute) and node.attr == "joint_limits"
                       for node in ast.walk(features)):
                raise SnapshotError(f"{policy_path}: features() does not read the arm joint_limits")
        decode_statements = {ast.unparse(node) for node in decode.body}
        required = TOOL_DELTA_DECODE_STATEMENTS if fmt == FORMAT_TOOL_DELTA else TOOL_JOINT_DECODE_STATEMENTS
        missing = [line for line in required if line not in decode_statements]
        if fmt == FORMAT_TOOL_JOINT:
            if not any("joint_limits" in node for node in decode_statements):
                missing.append("joint_limits clamp")
        if missing:
            raise SnapshotError(f"{policy_path}: decode_action() differs from the implemented decode: "
                                f"missing {missing}")
        if fmt == FORMAT_TOOL_JOINT:
            integrated = functions.get("integrated_joint_target")
            required_statements = TOOL_INTEGRATED_JOINT_STATEMENTS
        else:
            integrated = functions.get("integrated_target")
            required_statements = TOOL_INTEGRATED_DELTA_STATEMENTS
        if integrated is None:
            raise SnapshotError(f"{policy_path}: missing the action-history integrator function")
        integrated_text = ast.unparse(integrated)
        missing = [line for line in required_statements if line not in integrated_text]
        if fmt == FORMAT_TOOL_JOINT and "actions.clamp(-1.0, 1.0) * ACTION_STEP" not in integrated_text:
            missing.append("step scaling")
        if missing:
            raise SnapshotError(f"{policy_path}: action-history integrator differs from the implemented one: "
                                f"missing {missing}")
    integral = functions.get("leaky_integral")
    if integral is None:
        raise SnapshotError(f"{policy_path}: no leaky_integral() function")
    statements = {ast.unparse(node) for node in integral.body}
    missing = [line for line in EKF_INTEGRAL_STATEMENTS if line not in statements]
    if missing:
        raise SnapshotError(f"{policy_path}: leaky_integral() differs from the implemented IIR: missing {missing}")


def _workspace_roots(run_dir: Path, experiment_dir: Path) -> list[Path]:
    roots: list[Path] = []

    def add(path: Path):
        if path not in roots:
            roots.append(path)

    ancestors = []
    for base in (run_dir, experiment_dir):
        ancestors.extend((base, *base.parents))
    manifest_path = run_dir / "snapshot" / "manifest.json"
    if manifest_path.is_file():
        original = json.loads(manifest_path.read_text(encoding="utf-8")).get("original_project")
        if original:
            ancestors.extend(Path(original).parents)
    for ancestor in ancestors:
        if (ancestor / "shared" / "tool_control").is_dir() or (ancestor / "shared" / "estimation").is_dir():
            add(ancestor.resolve())
    return roots


def _normalise_links(links) -> list:
    table = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    normalised = []
    for translation, quaternion, axis in links:
        if isinstance(axis, str):
            if axis.lower() not in table:
                raise SnapshotError(f"unknown joint axis {axis!r}")
            axis = table[axis.lower()]
        if len(translation) != 3 or len(quaternion) != 4 or len(axis) != 3:
            raise SnapshotError("chain links must be (translation[3], quaternion[4], axis[3])")
        normalised.append((tuple(float(v) for v in translation), tuple(float(v) for v in quaternion),
                           tuple(float(v) for v in axis)))
    return normalised


def _load_chain(roots: list[Path], chain_key: str):
    """Chain links and joint limits from the training workspace's shared/tool_control/robots.py (fallback embedded)."""
    names = {"piper_x": ("PIPER_X_LINKS", "PIPER_X_JOINT_LIMITS"),
             "ur5": ("UR5E_LINKS", "UR5E_JOINT_LIMITS")}[chain_key]
    for root in roots:
        robots = root / "shared" / "tool_control" / "robots.py"
        if not robots.is_file():
            continue
        assignments = _module_assignments(robots)
        if all(name in assignments for name in names):
            resolver = _Resolver(assignments, robots)
            links = resolver.value(names[0])
            limits = resolver.value(names[1])
            return _normalise_links(links), [[float(lo), float(hi)] for lo, hi in limits]
    from .kinematics import ROBOT_CHAINS

    links, limits = ROBOT_CHAINS[chain_key]
    return _normalise_links(links), [[float(lo), float(hi)] for lo, hi in limits]


def _detect_chain(experiment_dir: Path) -> str:
    text = ""
    for name in ("kinematics.py", "paddle.py"):
        path = experiment_dir / name
        if path.is_file():
            text += path.read_text(encoding="utf-8")
    found = []
    if "piper_x_chain" in text:
        found.append("piper_x")
    if "ur5e_chain" in text:
        found.append("ur5")
    if len(found) != 1:
        raise SnapshotError(f"{experiment_dir}: cannot determine the kinematic chain "
                            f"(piper_x_chain / ur5e_chain found in {found})")
    return found[0]


def _robot_entity(entities: list, experiment_dir: Path) -> str:
    """The scene's single robot entity name (the policy's ``obs.<robot>``), else the chain's conventional name."""
    robots = [entity["name"] for entity in entities if entity.get("kind") == "robot"]
    if len(robots) == 1:
        return str(robots[0])
    return "ur5" if _detect_chain(experiment_dir) == "ur5" else "piper_x"


def _derive_l3(roots: list[Path], chain_key: str, blade_tool, home) -> dict:
    """L3 ToolSpaceController parameters from the matching robot tilt-C project in the workspace."""
    from .kinematics import SerialChain

    candidates = []
    for root in roots:
        projects_dir = root / "projects"
        if not projects_dir.is_dir():
            continue
        found = sorted(projects_dir.rglob("kinematics.py"),
                       key=lambda path: ("experiments" in path.parts, str(path)))
        for path in found:
            try:
                assignments = _module_assignments(path)
                resolver = _Resolver(assignments, path)
                if not resolver.has("BLADE_TOOL"):
                    continue
                candidate_tool = resolver.value("BLADE_TOOL")
                if not np.allclose(np.asarray(candidate_tool[0], float), np.asarray(blade_tool[0], float), atol=1e-6) \
                        or not np.allclose(np.asarray(candidate_tool[1], float), np.asarray(blade_tool[1], float),
                                           atol=1e-6):
                    continue
                if not all(resolver.has(name) for name in ("MAX_JOINT_STEP", "IK_DAMPING", "IK_ITERATIONS",
                                                           "NULL_GAIN")):
                    continue
                text = path.read_text(encoding="utf-8")
                expected_call = f"{chain_key}_chain" if chain_key == "piper_x" else "ur5e_chain"
                if expected_call not in text:
                    continue
                paddle = path.parent / "paddle.py"
                if paddle.is_file():
                    paddle_assign = _module_assignments(paddle)
                    if "HOME" in paddle_assign:
                        candidate_home = _Resolver(paddle_assign, paddle).value("HOME")
                        if len(candidate_home) != len(home) or not np.allclose(
                                np.asarray(candidate_home, float), np.asarray(home, float), atol=1e-3):
                            continue
                tree = ast.parse(text, filename=str(path))
                call = None
                for node in ast.walk(tree):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id == "ToolSpaceController"):
                        call = node
                        break
                if call is None:
                    raise SnapshotError(f"{path}: no ToolSpaceController(...) call")
                keywords = {}
                for kw in call.keywords:
                    if kw.arg not in ("max_tilt", "max_joint_step", "damping", "iterations", "null_gain",
                                      "iteration_max_step", "position_weight", "orientation_weight",
                                      "max_joint_offset", "joint_weights", "home_gain", "seed_measured_blend"):
                        continue
                    keywords[kw.arg] = resolver._eval(kw.value)
                l3 = dict(L3_DEFAULTS)
                l3["max_joint_step"] = float(keywords.get("max_joint_step", resolver.value("MAX_JOINT_STEP")))
                l3["damping"] = float(keywords.get("damping", resolver.value("IK_DAMPING")))
                l3["iterations"] = int(keywords.get("iterations", resolver.value("IK_ITERATIONS")))
                l3["null_gain"] = float(keywords.get("null_gain", resolver.value("NULL_GAIN")))
                for key in ("max_tilt", "iteration_max_step", "position_weight", "orientation_weight",
                            "home_gain", "seed_measured_blend"):
                    if key in keywords:
                        l3[key] = float(keywords[key])
                for key, constant in (("max_joint_offset", "MAX_JOINT_OFFSET"),
                                      ("joint_weights", "JOINT_WEIGHTS"),
                                      ("home_gain", "HOME_GAIN"),
                                      ("seed_measured_blend", "SEED_MEASURED_BLEND")):
                    if key in keywords:
                        value = keywords[key]
                    elif resolver.has(constant):
                        value = resolver.value(constant)
                    else:
                        value = l3[key]
                    if key in ("max_joint_offset", "joint_weights"):
                        if value is None:
                            l3[key] = None
                        elif isinstance(value, (int, float)) and key == "max_joint_offset":
                            l3[key] = float(value)
                        elif (key == "max_joint_offset" and value and
                              all(isinstance(item, (list, tuple)) for item in value)):
                            l3[key] = [[float(pair[0]), float(pair[1])] for pair in value]
                        else:
                            l3[key] = [float(item) for item in value]
                    else:
                        l3[key] = float(value)
                candidates.append((path.parent.name, l3))
            except (SnapshotError, KeyError, TypeError, ValueError):
                continue
    if not candidates:
        raise SnapshotError(f"no robot tilt-C project kinematics.py with matching BLADE_TOOL/HOME and "
                            f"ToolSpaceController parameters for chain {chain_key} under {[str(r) for r in roots]}")
    preference = {"piper_x": ("my_scene_real_so101_tilt_c", "my_scene_real_so101_tilt_c_jointact"),
                  "ur5": ("my_scene_ur5_tilt_c",)}[chain_key]
    for name in preference:
        for project, l3 in candidates:
            if project == name:
                return l3
    if len({json.dumps(l3, sort_keys=True) for _, l3 in candidates}) == 1:
        return candidates[0][1]
    raise SnapshotError(f"ambiguous L3 parameters from {[project for project, _ in candidates]}")


def _derive_tool_space(experiment_dir: Path, run_dir: Path, fmt: str, home: list[float]):
    """Exported chain/tool/home pose (and L3 parameters for tool-delta) from the snapshot sources."""
    from .kinematics import SerialChain

    kin_path = experiment_dir / "kinematics.py"
    if not kin_path.is_file():
        raise SnapshotError(f"training snapshot is missing {kin_path}")
    assignments = _module_assignments(kin_path)
    paddle_path = experiment_dir / "paddle.py"
    if "BLADE_TOOL" not in assignments and paddle_path.is_file():
        # Arm-free projects keep the blade mount constants in paddle.py and import BLADE_TOOL in kinematics.py.
        for key, value in _module_assignments(paddle_path).items():
            if key in ("_ATTACHMENT", "_BAT_ATTACHMENT", "_BLADE_LOCAL", "BLADE_TOOL"):
                assignments.setdefault(key, value)
    resolver = _Resolver(assignments, kin_path)
    if not resolver.has("BLADE_TOOL"):
        if (resolver.has("_ATTACHMENT") or resolver.has("_BAT_ATTACHMENT")) and resolver.has("_BLADE_LOCAL"):
            from .kinematics import compose_pose

            attachment = resolver.value("_ATTACHMENT") if resolver.has("_ATTACHMENT") \
                else resolver.value("_BAT_ATTACHMENT")
            blade_tool = compose_pose(attachment, resolver.value("_BLADE_LOCAL"))
        else:
            raise SnapshotError(f"{kin_path}: no BLADE_TOOL / _ATTACHMENT+_BLADE_LOCAL")
    else:
        blade_tool = resolver.value("BLADE_TOOL")
    blade_tool = (tuple(float(v) for v in blade_tool[0]), tuple(float(v) for v in blade_tool[1]))
    chain_key = _detect_chain(experiment_dir)
    roots = _workspace_roots(run_dir, experiment_dir)
    links, limits = _load_chain(roots, chain_key)
    chain = SerialChain(links, blade_tool)
    position, rotation = chain.pose(np.asarray(home, dtype=float)[None])
    home_position = [float(v) for v in position[0]]
    home_rotation = [[float(v) for v in row] for row in rotation[0]]
    kin_text = kin_path.read_text(encoding="utf-8")
    if fmt == FORMAT_TOOL_DELTA and "CARRIER_HOME_ORIENTATION" in kin_text:
        # Arm-free kinematics computes HOME from the carrier (link6) pose stored as a wxyz quaternion
        # converted back to a matrix in float32; reproduce that exact feature HOME frame.
        carrier_position, carrier_rotation = SerialChain(links, None).pose(np.asarray(home, dtype=float)[None])
        matrix = carrier_rotation[0]
        trace = float(matrix[0, 0] + matrix[1, 1] + matrix[2, 2])
        w = 0.5 * math.sqrt(max(1.0 + trace, 1e-12))
        safe = max(w, 1e-6)
        quaternion = np.asarray([w, (matrix[2, 1] - matrix[1, 2]) / (4.0 * safe),
                                 (matrix[0, 2] - matrix[2, 0]) / (4.0 * safe),
                                 (matrix[1, 0] - matrix[0, 1]) / (4.0 * safe)], dtype=np.float32)
        from .kinematics import quaternion_matrix

        dt = np.float32
        carrier_t = np.asarray(carrier_position[0], dtype=dt)
        carrier_r = quaternion_matrix(quaternion[None])[0].astype(dt)
        tool_t = np.asarray(blade_tool[0], dtype=dt)
        tool_r = quaternion_matrix(np.asarray(blade_tool[1], dtype=dt)[None])[0].astype(dt)
        home_position = [float(v) for v in (carrier_t + carrier_r @ tool_t)]
        home_rotation = [[float(v) for v in row] for row in (carrier_r @ tool_r)]
    tool_space = {
        "chain": {
            "links": [[list(translation), list(quaternion), list(axis)] for translation, quaternion, axis in links],
            "tool": [list(blade_tool[0]), list(blade_tool[1])],
        },
        "joint_limits": limits,
        "home_position": home_position,
        "home_rotation": home_rotation,
    }
    robot = resolver.value("ROBOT") if resolver.has("ROBOT") else ("piper_x" if chain_key == "piper_x" else "ur5")
    l3 = _derive_l3(roots, chain_key, blade_tool, home) if fmt == FORMAT_TOOL_DELTA else None
    return tool_space, l3, str(robot)


def derive_spec(checkpoint: str | Path) -> tuple[dict, Path, Path]:
    """Derive the deployment manifest (without ``network``/``source``) from the run's training snapshot.

    Returns ``(spec, weights_path, experiment_dir)``. Training constants are read from ``paddle.py`` and
    ``policy.py`` with ``ast``; ``action_ema`` and the robot entity from ``scene.yaml``. Nothing is
    imported from the snapshot.  Tool-space policies additionally export their kinematic chain and
    HOME blade pose (``tool_space``) and, for tool-delta actions, the L3 controller parameters (``l3``).
    """
    weights_path = resolve_weights(checkpoint)
    run_dir, experiment_dir = find_snapshot(weights_path)
    paddle = _module_constants(experiment_dir / "paddle.py", PADDLE_CONSTANTS)
    policy_path = experiment_dir / "policy.py"
    action_spec = _framework_action(policy_path)
    tool_format = reads_tool_space(policy_path)
    joint_features = tool_format == FORMAT_TOOL_JOINT and reads_joint_features(policy_path)
    if action_spec is not None:
        framework_form = action_spec.get("form")
        if framework_form not in ("incremental", "absolute"):
            raise SnapshotError(f"{policy_path}: ACTION.form must be incremental or absolute, got {framework_form!r}")
        if framework_form == "absolute":
            ball3d = tool_format == FORMAT_TOOL_JOINT and reads_joint_only_ball3d_abs(policy_path)
            joint_only_abs = tool_format == FORMAT_TOOL_JOINT
            joint_only = False
            target_state = False
        else:
            joint_only_abs = False
            ball3d = tool_format == FORMAT_TOOL_JOINT and reads_joint_only_ball3d(policy_path)
            joint_only = tool_format == FORMAT_TOOL_JOINT and not ball3d and reads_joint_only(policy_path)
            target_state = False
            if tool_format == FORMAT_TOOL_JOINT:
                functions, _ = _policy_functions(policy_path)
                features = functions.get("features")
                target_state = features is not None and any(
                    isinstance(node, ast.Attribute) and node.attr == "target"
                    and isinstance(node.value, ast.Attribute) and node.value.attr == "action"
                    for node in ast.walk(features))
            if target_state:
                joint_only = not ball3d
        fd_velocity = (target_state or joint_only_abs or joint_only or ball3d) \
            and reads_fd_joint_velocity(policy_path)
    else:
        joint_only_abs = tool_format == FORMAT_TOOL_JOINT and reads_joint_only_abs(policy_path)
        ball3d = (tool_format == FORMAT_TOOL_JOINT and not joint_only_abs and reads_joint_only_ball3d(policy_path))
        joint_only = (tool_format == FORMAT_TOOL_JOINT and not joint_only_abs and not ball3d
                      and reads_joint_only(policy_path))
        target_state = (tool_format == FORMAT_TOOL_JOINT and not joint_only_abs
                        and reads_target_state(policy_path))
        fd_velocity = (target_state or joint_only_abs or ball3d) and reads_fd_joint_velocity(policy_path)
    if target_state and not joint_features:
        raise SnapshotError(f"{policy_path}: target-state tool-space layout must include joint features")
    if joint_only and not (joint_features and target_state and fd_velocity):
        raise SnapshotError(f"{policy_path}: the joint-only layout requires the carried target state and the "
                            "finite-difference EMA joint velocity")
    if joint_only_abs and not (joint_features and fd_velocity):
        raise SnapshotError(f"{policy_path}: the 18-feature absolute-EMA joint-only layout requires the "
                            "finite-difference EMA joint velocity")
    if ball3d and not (joint_features and fd_velocity and (target_state or joint_only_abs)):
        raise SnapshotError(f"{policy_path}: the joint-only + 3-D ball layout requires joint features, the "
                            "finite-difference EMA joint velocity and either the carried target state "
                            "(incremental) or no carried target (absolute)")
    ekf = reads_estimator(policy_path)
    if tool_format is not None:
        if tool_format == FORMAT_TOOL_DELTA:
            constants = POLICY_CONSTANTS_TOOL_DELTA
        elif ball3d and joint_only_abs:
            constants = POLICY_CONSTANTS_TOOL_JOINT_ONLY_BALL3D_ABS
        elif joint_only_abs:
            constants = POLICY_CONSTANTS_TOOL_JOINT_ONLY_ABS
        elif ball3d:
            constants = POLICY_CONSTANTS_TOOL_JOINT_ONLY_BALL3D_FD
        elif joint_only:
            constants = POLICY_CONSTANTS_TOOL_JOINT_ONLY_FD
        elif fd_velocity:
            constants = POLICY_CONSTANTS_TOOL_TARGET_STATE_FD
        elif target_state:
            constants = POLICY_CONSTANTS_TOOL_TARGET_STATE
        else:
            constants = POLICY_CONSTANTS_TOOL_JOINT
            if joint_features:
                constants = constants + TOOL_JOINT_STATE_CONSTANTS
        if action_spec is not None:
            action_keys = {"ACTION_STEP", "MAX_OFFSET", "ACTION_MODE", "EMA_ALPHA", "ACTION_DIM"}
            policy_constants = tuple(key for key in constants if key not in action_keys)
            policy = _module_constants(policy_path, policy_constants)
            policy.setdefault("ACTION_DIM", 6)
            policy["ACTION_STEP"] = float(action_spec.get("step_rad") if action_spec.get("step_rad") is not None else 0.04)
            policy["MAX_OFFSET"] = float(action_spec.get("window_rad") if action_spec.get("window_rad") is not None else 0.35)
            policy["ACTION_MODE"] = "absolute_ema" if action_spec["form"] == "absolute" else "incremental"
            policy["EMA_ALPHA"] = float(action_spec.get("ema") if action_spec.get("ema") is not None else 0.5)
        else:
            policy = _module_constants(policy_path, constants)
    else:
        if action_spec is not None:
            base_constants = POLICY_CONSTANTS_EKF if ekf else POLICY_CONSTANTS
            action_keys = {"ACTION_STEP", "MAX_OFFSET"}
            policy = _module_constants(policy_path, tuple(key for key in base_constants if key not in action_keys))
            policy["ACTION_STEP"] = float(action_spec.get("step_rad") if action_spec.get("step_rad") is not None else 0.04)
            policy["MAX_OFFSET"] = float(action_spec.get("window_rad") if action_spec.get("window_rad") is not None else 0.35)
        else:
            policy = _module_constants(policy_path, POLICY_CONSTANTS_EKF if ekf else POLICY_CONSTANTS)
    scene, entities = _parse_scene(experiment_dir / "scene.yaml")

    robot_name = _robot_entity(entities, experiment_dir) if tool_format is not None else None

    home = paddle["HOME"]
    if not isinstance(home, (tuple, list)) or not home:
        raise SnapshotError(f"{experiment_dir / 'paddle.py'}: HOME must be a non-empty tuple of joint angles")
    home = [float(value) for value in home]
    for key in ("BLADE_RADIUS", "BALL_RADIUS", "DECISION_DT"):
        value = paddle[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                or float(value) <= 0:
            raise SnapshotError(f"{experiment_dir / 'paddle.py'}: {key} must be a positive number, got {value!r}")
    if tool_format is not None:
        if policy["ACTION_DIM"] != 6:
            raise SnapshotError(f"{policy_path}: ACTION_DIM must be 6, got {policy['ACTION_DIM']!r}")
        if ball3d:
            scale_keys = ["HORIZONTAL_VELOCITY_SCALE", "VERTICAL_VELOCITY_SCALE", "HEIGHT_SCALE"] \
                + list(TOOL_JOINT_STATE_CONSTANTS)
        elif joint_only or joint_only_abs:
            scale_keys = ["VELOCITY_SCALE"] + list(TOOL_JOINT_STATE_CONSTANTS)
        else:
            scale_keys = ["VELOCITY_SCALE", "POSITION_SCALE", "ROTATION_SCALE", "LINEAR_VELOCITY_SCALE",
                          "ANGULAR_VELOCITY_SCALE"]
            if joint_features:
                scale_keys += list(TOOL_JOINT_STATE_CONSTANTS)
        for key in scale_keys:
            value = policy[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                    or float(value) <= 0:
                raise SnapshotError(f"{policy_path}: {key} must be a positive number, got {value!r}")
        if fd_velocity:
            alpha = policy["QD_ALPHA"]
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) \
                    or abs(float(alpha) - JOINT_VELOCITY_SMOOTHING) > 1e-12:
                raise SnapshotError(f"{policy_path}: QD_ALPHA must equal the runner's joint_velocity_smoothing "
                                    f"{JOINT_VELOCITY_SMOOTHING}, got {alpha!r}")
            joint_history = policy["JOINT_HISTORY"]
            if isinstance(joint_history, bool) or not isinstance(joint_history, int) or joint_history < 2:
                raise SnapshotError(f"{policy_path}: JOINT_HISTORY must be an integer >= 2, got {joint_history!r}")
        if isinstance(policy["INTEGRAL_TAU"], bool) or not isinstance(policy["INTEGRAL_TAU"], (int, float)) \
                or float(policy["INTEGRAL_TAU"]) <= 0:
            raise SnapshotError(f"{policy_path}: INTEGRAL_TAU must be > 0 because features() includes the "
                                "leaky integral")
        if tool_format == FORMAT_TOOL_DELTA:
            for key in ("STEP", "BOUNDS"):
                values = policy[key]
                if not isinstance(values, (tuple, list)) or len(values) != 6 or any(
                        isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value)) or float(value) <= 0 for value in values):
                    raise SnapshotError(f"{policy_path}: {key} must be six positive numbers, got {values!r}")
            if any(float(step) > float(bound) for step, bound in zip(policy["STEP"], policy["BOUNDS"])):
                raise SnapshotError(f"{policy_path}: STEP must not exceed BOUNDS on any axis")
        elif joint_only_abs:
            if policy["ACTION_MODE"] != "absolute_ema":
                raise SnapshotError(f"{policy_path}: ACTION_MODE must be 'absolute_ema', got {policy['ACTION_MODE']!r}")
            value = policy["MAX_OFFSET"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                    or float(value) <= 0:
                raise SnapshotError(f"{policy_path}: MAX_OFFSET must be a positive number, got {value!r}")
            alpha = policy["EMA_ALPHA"]
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) \
                    or not 0.0 < float(alpha) <= 1.0:
                raise SnapshotError(f"{policy_path}: EMA_ALPHA must be in (0, 1], got {alpha!r}")
        else:
            for key in ("ACTION_STEP", "MAX_OFFSET"):
                value = policy[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                        or float(value) <= 0:
                    raise SnapshotError(f"{policy_path}: {key} must be a positive number, got {value!r}")
        estimate_history = policy["ESTIMATE_HISTORY"]
        if isinstance(estimate_history, bool) or not isinstance(estimate_history, int) or estimate_history < 1:
            raise SnapshotError(f"{policy_path}: ESTIMATE_HISTORY must be a positive integer")
    else:
        for key in ("ACTION_STEP", "MAX_OFFSET"):
            value = policy[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                    or float(value) <= 0:
                raise SnapshotError(f"{experiment_dir / 'policy.py'}: {key} must be a positive number, got {value!r}")
        for key in (("VELOCITY_SCALE", "STD_SCALE", "AGE_SCALE", "AGE_MAX") if ekf else ()):
            value = policy[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
                    or float(value) <= 0:
                raise SnapshotError(f"{experiment_dir / 'policy.py'}: {key} must be a positive number, got {value!r}")
        if not ekf:
            value = policy["FD_ALPHA"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                raise SnapshotError(f"{experiment_dir / 'policy.py'}: FD_ALPHA must be in [0, 1], got {value!r}")
        if isinstance(policy["INTEGRAL_TAU"], bool) or not isinstance(policy["INTEGRAL_TAU"], (int, float)) \
                or float(policy["INTEGRAL_TAU"]) <= 0:
            raise SnapshotError(f"{experiment_dir / 'policy.py'}: INTEGRAL_TAU must be > 0 because features() "
                                "includes the leaky integral")
        if policy["INTEGRAL_FROM_START"] is not True:
            raise SnapshotError(f"{experiment_dir / 'policy.py'}: INTEGRAL_FROM_START={policy['INTEGRAL_FROM_START']!r} "
                                "is not supported (the controller integrates from the reset)")
    if target_state or joint_only_abs:
        history = 0
    else:
        history = policy["ACTION_HISTORY"]
        if isinstance(history, bool) or not isinstance(history, int) or history < 1:
            raise SnapshotError(f"{experiment_dir / 'policy.py'}: ACTION_HISTORY must be a positive integer, "
                                f"got {history!r}")

    policy_scene = scene.get("policy") or {}
    layers = policy_scene.get("layers") or {} if isinstance(policy_scene, dict) else {}
    if not isinstance(layers, dict) or not layers:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: missing policy.layers")
    if "policy" in layers:
        layer = layers["policy"]
    elif len(layers) == 1:
        layer = next(iter(layers.values()))
    else:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: cannot choose the policy layer among {sorted(layers)}")
    if not isinstance(layer, dict):
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy layer must be a mapping")
    action_ema = layer.get("action_ema", 1.0)
    if isinstance(action_ema, bool) or not isinstance(action_ema, (int, float)) \
            or not 0.0 < float(action_ema) <= 1.0:
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy.layers.<layer>.action_ema must be in (0, 1], "
                            f"got {action_ema!r}")
    scene_history = layer.get("history")
    if isinstance(scene_history, dict) and "policy" in scene_history:
        if int(scene_history["policy"]) != int(history):
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy history {scene_history['policy']} != "
                                f"policy.py ACTION_HISTORY {history}")
    if ekf:
        estimate_history = policy["ESTIMATE_HISTORY"]
        if isinstance(estimate_history, bool) or not isinstance(estimate_history, int) or estimate_history < 1:
            raise SnapshotError(f"{experiment_dir / 'policy.py'}: ESTIMATE_HISTORY must be a positive integer")
        declared = scene_history.get("ball.estimated_on_blade") if isinstance(scene_history, dict) else None
        if declared is None or int(declared) != int(estimate_history):
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy history of ball.estimated_on_blade is "
                                f"{declared!r}, policy.py ESTIMATE_HISTORY is {estimate_history}")
    period = layer.get("period")
    if isinstance(period, (int, float)) and not math.isclose(float(period), float(paddle["DECISION_DT"]),
                                                             rel_tol=1e-9, abs_tol=1e-12):
        raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: policy period {period} != "
                            f"paddle.py DECISION_DT {paddle['DECISION_DT']}")
    if action_spec is not None:
        pass
    elif target_state or joint_only_abs:
        label = "absolute-EMA" if joint_only_abs else "target-state"
        integrator_name = ".policy:EmaTargetIntegrator" if joint_only_abs else ".policy:TargetIntegrator"
        if policy_scene.get("decode") != ".policy:decode_action":
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: {label} policy.decode must be "
                                f".policy:decode_action, got {policy_scene.get('decode')!r}")
        executor_layer = layers.get("executor")
        if not isinstance(executor_layer, dict) or executor_layer.get("model") != integrator_name:
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: {label} policy.layers.executor must "
                                f"use {integrator_name}")
        if joint_only_abs:
            if "executor" in (layer.get("inputs") or []):
                raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: the absolute-EMA layout has no carried "
                                    "target feature; policy.layers.policy.inputs must not include 'executor'")
            if abs(float(action_ema) - 1.0) > 1e-12:
                raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: the absolute-EMA decode carries the EMA; "
                                    "policy.layers.policy.action_ema must be 1 (absent)")
        executor_period = executor_layer.get("period")
        if not isinstance(executor_period, (int, float)) or not math.isclose(
                float(executor_period), float(paddle["DECISION_DT"]), rel_tol=1e-9, abs_tol=1e-12):
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: executor period {executor_period!r} != "
                                f"paddle.py DECISION_DT {paddle['DECISION_DT']}")
        joint_history_key = f"{robot_name}.joint_position"
        allowed_history = {"ball.estimated_on_blade"}
        if fd_velocity:
            allowed_history.add(joint_history_key)
        if not isinstance(scene_history, dict) or set(scene_history) != allowed_history:
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: {label} policy history must be "
                                f"{sorted(allowed_history)}, got {scene_history!r}")
        if fd_velocity:
            declared_joint = scene_history.get(joint_history_key)
            if int(declared_joint) != int(policy["JOINT_HISTORY"]):
                raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: {joint_history_key} history "
                                    f"{declared_joint!r} != policy.py JOINT_HISTORY {policy['JOINT_HISTORY']!r}")

    if tool_format is not None:
        if action_spec is not None:
            if action_spec["form"] == "absolute" and not joint_only_abs:
                raise SnapshotError(f"{policy_path}: ACTION.form 'absolute' requires the joint_only layout")
            _check_features_tool_framework(policy_path, tool_format, action_spec, joint_features, fd_velocity,
                                           joint_only, joint_only_abs, ball3d)
        else:
            _check_features_tool(policy_path, tool_format, joint_features, target_state, fd_velocity, joint_only,
                                 joint_only_abs, robot_name, ball3d)
        tool_space, l3, robot = _derive_tool_space(experiment_dir, run_dir, tool_format, home)
    else:
        obs_attrs = (_check_features_ekf if ekf else _check_features)(policy_path)
        robots = [entity["name"] for entity in entities if entity.get("kind") == "robot"]
        if len(robots) != 1:
            raise SnapshotError(f"{experiment_dir / 'scene.yaml'}: expected one robot entity, found {robots}")
        robot = robots[0]
        if robot not in obs_attrs:
            raise SnapshotError(f"{experiment_dir / 'policy.py'}: expected obs.{robot} (the scene.yaml robot entity), "
                                f"found obs attributes {sorted(obs_attrs)}")

    n = len(home)
    if tool_format is not None:
        observation = {
            "blade_radius_m": float(paddle["BLADE_RADIUS"]),
            "ball_radius_m": float(paddle["BALL_RADIUS"]),
            "velocity_scale": float(policy["HORIZONTAL_VELOCITY_SCALE"] if ball3d else policy["VELOCITY_SCALE"]),
            "joint_velocity_smoothing": JOINT_VELOCITY_SMOOTHING,
            "action_history": int(history),
            "integral_tau_s": float(policy["INTEGRAL_TAU"]),
            "estimate_history": int(policy["ESTIMATE_HISTORY"]),
        }
        if ball3d:
            observation["layout"] = "joint_only_ball3d"
            observation["vertical_velocity_scale"] = float(policy["VERTICAL_VELOCITY_SCALE"])
            observation["height_scale_m"] = float(policy["HEIGHT_SCALE"])
        elif joint_only or joint_only_abs:
            observation["layout"] = "joint_only"
        else:
            observation["position_scale"] = float(policy["POSITION_SCALE"])
            observation["rotation_scale"] = float(policy["ROTATION_SCALE"])
            observation["linear_velocity_scale"] = float(policy["LINEAR_VELOCITY_SCALE"])
            observation["angular_velocity_scale"] = float(policy["ANGULAR_VELOCITY_SCALE"])
        if joint_features:
            observation["joint_features"] = True
            observation["joint_scale"] = float(policy["JOINT_POSITION_SCALE"])
            observation["joint_velocity_scale"] = float(policy["JOINT_VELOCITY_SCALE"])
        if joint_only_abs:
            observation["target_source"] = "none"
        elif target_state:
            observation["target_source"] = "state"
        if fd_velocity:
            observation["joint_velocity_source"] = "finite_difference"
            observation["joint_history"] = int(policy["JOINT_HISTORY"])
        if tool_format == FORMAT_TOOL_DELTA:
            action = {"step": [float(v) for v in policy["STEP"]], "bounds": [float(v) for v in policy["BOUNDS"]],
                      "ema": float(action_ema)}
        elif joint_only_abs:
            action = {"mode": "absolute_ema", "window_rad": float(policy["MAX_OFFSET"]),
                      "alpha": float(policy["EMA_ALPHA"])}
        else:
            action = {"step_rad": float(policy["ACTION_STEP"]), "ema": float(policy["EMA_ALPHA"] if action_spec is not None else action_ema),
                      "max_offset_rad": float(policy["MAX_OFFSET"])}
    elif ekf:
        observation = {
            "blade_radius_m": float(paddle["BLADE_RADIUS"]),
            "ball_radius_m": float(paddle["BALL_RADIUS"]),
            "velocity_scale": float(policy["VELOCITY_SCALE"]),
            "std_scale_m": float(policy["STD_SCALE"]),
            "age_scale_s": float(policy["AGE_SCALE"]),
            "age_max_s": float(policy["AGE_MAX"]),
            "joint_scale": JOINT_SCALE,
            "joint_velocity_scale": JOINT_VELOCITY_SCALE,
            "joint_velocity_smoothing": JOINT_VELOCITY_SMOOTHING,
            "action_history": int(history),
            "integral_tau_s": float(policy["INTEGRAL_TAU"]),
            "estimate_history": int(policy["ESTIMATE_HISTORY"]),
        }
        action = {
            "step_rad": float(policy["ACTION_STEP"]),
            "ema": float(action_spec.get("ema", 0.5) if action_spec is not None else action_ema),
            "max_offset_rad": float(policy["MAX_OFFSET"]),
        }
    else:
        observation = {
            "blade_radius_m": float(paddle["BLADE_RADIUS"]),
            "ball_radius_m": float(paddle["BALL_RADIUS"]),
            "velocity_scale": VELOCITY_SCALE,
            "fd_alpha": float(policy["FD_ALPHA"]),
            "joint_scale": JOINT_SCALE,
            "joint_velocity_scale": JOINT_VELOCITY_SCALE,
            "joint_velocity_smoothing": JOINT_VELOCITY_SMOOTHING,
            "action_history": int(history),
            "integral_tau_s": float(policy["INTEGRAL_TAU"]),
        }
        action = {
            "step_rad": float(policy["ACTION_STEP"]),
            "ema": float(action_spec.get("ema", 0.5) if action_spec is not None else action_ema),
            "max_offset_rad": float(policy["MAX_OFFSET"]),
        }
    spec = {
        "format": tool_format if tool_format is not None else (FORMAT_EKF if ekf else FORMAT),
        "robot": robot,
        "joint_count": n,
        "home_rad": home,
        "decision_dt_s": float(paddle["DECISION_DT"]),
        "history_order": "oldest_first",
        "observation": observation,
        "action": action,
    }
    if tool_format is not None:
        spec["tool_space"] = tool_space
        if l3 is not None:
            spec["l3"] = l3
    if action_spec is not None:
        contract = _derive_action_contract(action_spec, spec, experiment_dir, run_dir, robot)
        if contract is not None:
            validate_action_contract(contract, n)
            spec["action_contract"] = contract
    return spec, weights_path, experiment_dir


def _find_training_lpf(config: dict, robot: str):
    """Recursively find ``randomization.<robot>.latency.time_constant_s`` and return it (number or [lo, hi])."""
    def search(node):
        if isinstance(node, dict):
            randomization = node.get("randomization")
            if isinstance(randomization, dict):
                candidates = []
                if robot in randomization:
                    candidates.append(randomization[robot])
                candidates.extend(value for key, value in randomization.items() if key != robot)
                for candidate in candidates:
                    if isinstance(candidate, dict) and isinstance(candidate.get("latency"), dict):
                        value = candidate["latency"].get("time_constant_s")
                        if value is not None:
                            return value
            for value in node.values():
                found = search(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = search(item)
                if found is not None:
                    return found
        return None
    return search(config)


def _lpf_range(raw, where: str):
    def values(item):
        if isinstance(item, (list, tuple)):
            return [float(value) for value in item]
        return [float(item)]
    numbers = values(raw)
    if not numbers or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numbers):
        raise SnapshotError(f"{where}: time_constant_s must be a number or a range of numbers, got {raw!r}")
    if len(numbers) == 1:
        low = high = numbers[0]
    elif len(numbers) == 2:
        low, high = numbers
    else:
        raise SnapshotError(f"{where}: time_constant_s must be a number or a [low, high] range, got {raw!r}")
    if low < 0 or high < low:
        raise SnapshotError(f"{where}: invalid target low-pass range {numbers!r}")
    return low, high


def _robot_profile_joint_names(experiment_dir: Path, robot: str, n: int):
    """Robot joint names in profile order from scene.yaml ``initial_state.joint_positions`` (first n)."""
    try:
        scene = _load_yaml(experiment_dir / "scene.yaml")
    except (SnapshotError, OSError):
        return None
    entities = scene.get("entities") or []
    for entry in entities:
        if not isinstance(entry, dict):
            continue
        if entry.get("name") != robot and entry.get("kind") != "robot":
            continue
        initial = entry.get("initial_state") or {}
        positions = initial.get("joint_positions") if isinstance(initial, dict) else None
        if isinstance(positions, dict) and len(positions) >= n:
            return list(positions.keys())[:n]
    return None


def _derive_action_contract(action_spec: dict, spec: dict, experiment_dir: Path, run_dir: Path, robot: str):
    """Build the generic deploy contract from ACTION, the robot profile and the training randomization."""
    n = int(spec["joint_count"])
    form = action_spec["form"]
    if n != spec.get("joint_count"):
        return None
    names = action_spec.get("joint_names")
    if names is not None:
        joint_names = list(names)
    else:
        joint_names = _robot_profile_joint_names(experiment_dir, robot, n) or [f"joint{index + 1}" for index in range(n)]
    if len(joint_names) != n or len(set(joint_names)) != n:
        raise SnapshotError(f"ACTION.joint_names must list {n} unique joint names, got {names!r}")
    if spec.get("format") == FORMAT_TOOL_JOINT:
        pairs = spec["tool_space"]["joint_limits"]
        lower = [float(pair[0]) for pair in pairs]
        upper = [float(pair[1]) for pair in pairs]
    else:
        # Non-tool formats: read the robot entity's joint limits from scene.yaml when present.
        scene = _load_yaml(experiment_dir / "scene.yaml")
        entities = scene.get("entities") or []
        robot_entry = next((entry for entry in entities if isinstance(entry, dict)
                            and entry.get("name") == robot or (isinstance(entry, dict)
                            and entry.get("kind") == "robot")), None)
        profile = None
        if isinstance(robot_entry, dict):
            profile = robot_entry.get("joint_limits") or robot_entry.get("joint_position_limits")
            if isinstance(profile, dict):
                profile = profile.get("limits") or profile
        if not isinstance(profile, (list, tuple)) or len(profile) != n:
            return None
        lower = [float(pair[0]) for pair in profile]
        upper = [float(pair[1]) for pair in profile]
    center = action_spec.get("center", "home")
    if center is None or center == "home":
        center_rad = [float(value) for value in spec["home_rad"]]
    elif isinstance(center, (list, tuple)) and len(center) == n:
        center_rad = [float(value) for value in center]
    else:
        raise SnapshotError(f"ACTION.center must be 'home' or {n} joint angles, got {center!r}")
    window_rad = action_spec.get("window_rad", 0.35)
    if window_rad is not None:
        window_rad = float(window_rad)
        if window_rad <= 0:
            raise SnapshotError(f"ACTION.window_rad must be > 0, got {window_rad!r}")
    if form == "absolute" and window_rad is None:
        raise SnapshotError("ACTION.window_rad is required for form 'absolute'")
    ema = float(action_spec.get("ema", 0.5))
    if not 0.0 < ema <= 1.0:
        raise SnapshotError(f"ACTION.ema must be in (0, 1], got {ema!r}")
    step = action_spec.get("step_rad", 0.04) if form == "incremental" else action_spec.get("step_rad")
    if step is not None:
        step = float(step)
        if step <= 0:
            raise SnapshotError(f"ACTION.step_rad must be > 0, got {step!r}")
    rate_limit = action_spec.get("rate_limit_rad")
    if rate_limit is not None:
        rate_limit = float(rate_limit)
        if rate_limit <= 0:
            raise SnapshotError(f"ACTION.rate_limit_rad must be > 0, got {rate_limit!r}")
    hold = action_spec.get("hold") or {}
    if not isinstance(hold, dict):
        raise SnapshotError(f"ACTION.hold must be a mapping, got {hold!r}")
    target_lpf_range = None
    for candidate in (experiment_dir / "train.yaml", run_dir / "snapshot" / "train.yaml",
                      experiment_dir.parent.parent / "train.yaml"):
        if candidate.is_file():
            try:
                config = _load_yaml(candidate)
            except SnapshotError:
                config = None
            if isinstance(config, dict):
                raw = _find_training_lpf(config, robot)
                if raw is not None:
                    low, high = _lpf_range(raw, f"{candidate}: randomization.{robot}.latency.time_constant_s")
                    target_lpf_range = [low, high]
                    break
    if target_lpf_range is None:
        target_lpf_s = 0.0
    else:
        target_lpf_s = 0.5 * (target_lpf_range[0] + target_lpf_range[1])
    contract = {
        "version": 1,
        "space": "joint",
        "form": form,
        "robot": robot,
        "joint_names": joint_names,
        "hold": {str(key): float(value) for key, value in hold.items()},
        "window": None if window_rad is None else {"center_rad": center_rad, "half_range_rad": window_rad},
        "step_rad": step,
        "ema": ema,
        "rate_limit_rad": rate_limit,
        "limits": {"lower_rad": lower, "upper_rad": upper},
        "decision_dt_s": float(spec["decision_dt_s"]),
        "target_lpf_s": target_lpf_s,
        "target_lpf_range_s": target_lpf_range,
        "reset": {"previous_target": "measured_joints",
                  "action_ema_previous": 0.0 if form == "incremental" else None},
    }
    return contract

# --------------------------------------------------------------------------- estimator (EKF policies)
def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise SnapshotError("reading a ball-estimator snapshot needs PyYAML (pip install pyyaml)") from error
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SnapshotError(f"{path}: expected a mapping")
    return data


def derive_estimator(experiment_dir: Path, spec: dict, entity: str = "ball") -> dict:
    """The estimator.json content (without ``code``) from the snapshot's ``scene.yaml`` ``estimators``.

    The same fields ``shared.assembly.estimators.estimator_declarations`` passes to ``BallEstimatorConfig``;
    ``mount`` records the modelled-frame entity of the scene for reference (the robot uses the deploy mount).
    """
    path = experiment_dir / "scene.yaml"
    scene = _load_yaml(path)
    declarations = scene.get("estimators") or {}
    if entity not in declarations or not isinstance(declarations[entity], dict):
        raise SnapshotError(f"{path}: the policy reads the ball estimator but there is no estimators.{entity}")
    raw = declarations[entity]
    unknown = sorted(set(raw) - set(ESTIMATOR_SPEC_FIELDS))
    if unknown:
        raise SnapshotError(f"{path}: estimators.{entity} has keys this runner does not know: {unknown}")
    frame = raw.get("frame")
    entities = {item.get("name"): item for item in scene.get("entities") or () if isinstance(item, dict)}
    if frame not in entities:
        raise SnapshotError(f"{path}: estimators.{entity}.frame {frame!r} is not a scene entity")
    process = raw.get("process", "contact")
    measurement_source = raw.get("measurement_source", "generator")
    measurement_height = raw.get("measurement_height", "free")
    if process == "hybrid":
        if measurement_height != "free":
            raise SnapshotError(f"{path}: estimators.{entity}.process 'hybrid' needs measurement_height 'free' "
                                f"(the flight/impact model fuses the full 3-D ball height), got "
                                f"{measurement_height!r}")
        if measurement_source != "observation_noise":
            raise SnapshotError(f"{path}: estimators.{entity}.process 'hybrid' needs measurement_source "
                                f"'observation_noise' (the runner supplies the robot's blade-frame detections "
                                f"with the noise layer covariance), got {measurement_source!r}")
    elif process != "contact":
        raise SnapshotError(f"{path}: estimators.{entity}.process {process!r}: the runner feeds the contact-plane "
                            "or hybrid estimator only (a free-flight model has no paddle)")
    estimator = {
        "format": "ball_estimator_v1",
        "entity": entity,
        "frame": frame,
        "process": process,
        "measurement_source": measurement_source,
        "measurement_height": measurement_height,
        "noise": raw.get("noise"),
        "measurement": raw.get("measurement"),
        "ekf": dict(raw.get("ekf") or {}),
        "camera_in_blade": raw.get("camera_in_blade"),
        "seed": raw.get("seed"),
        "estimate_history": int(spec["observation"]["estimate_history"]),
        "decision_dt_s": float(spec["decision_dt_s"]),
        "mount": {"frame_entity": entities[frame]},
    }
    return estimator


def locate_estimation(run_dir: Path, experiment_dir: Path) -> Path:
    """The training workspace's ``shared/estimation`` above the run directory (or the snapshot's project)."""
    candidates = [ancestor / "shared" / "estimation" for ancestor in (run_dir, *run_dir.parents)]
    manifest_path = run_dir / "snapshot" / "manifest.json"
    if manifest_path.is_file():
        original = json.loads(manifest_path.read_text(encoding="utf-8")).get("original_project")
        if original:
            candidates += [ancestor / "shared" / "estimation" for ancestor in Path(original).parents]
    for candidate in candidates:
        if (candidate / "ball_adapter.py").is_file():
            return candidate.resolve()
    raise SnapshotError(f"cannot find the training workspace's shared/estimation above {run_dir}; "
                        "pass --estimation-source")


def estimator_code(directory: Path, run_dir: Path) -> dict:
    """``code`` entry of estimator.json: file hashes plus the files modified after the run started."""
    from datetime import datetime

    from .estimator import code_hashes

    files = code_hashes(directory)
    modified = []
    manifest_path = run_dir / "snapshot" / "manifest.json"
    if manifest_path.is_file():
        created = json.loads(manifest_path.read_text(encoding="utf-8")).get("created_at")
        if created:
            started = datetime.fromisoformat(created).timestamp()
            modified = sorted(name for name in files if (directory / name).stat().st_mtime > started)
    return {"directory": "estimation", "files": files, "source": str(directory),
            "modified_after_training_start": modified}


# --------------------------------------------------------------------------- model loading
def _load_state_dict(path: Path):
    import torch  # lazy: only checkpoint/controller loading needs torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - report the path with the failure
        raise ValueError(f"{path}: cannot load with torch: {error}") from error


def _linear_layers(state: dict, prefix: str, source: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Collect ``{prefix}<n>.weight/bias`` in index order (no renaming, no transforms)."""
    indices = []
    for key in state:
        if key.startswith(prefix) and key.endswith(".weight"):
            middle = key[len(prefix):-len(".weight")]
            if not middle.isdigit():
                raise ValueError(f"{source}: unexpected key {key!r} (expected {prefix}<index>.weight)")
            indices.append(int(middle))
    if not indices:
        raise ValueError(f"{source}: no {prefix}<index>.weight keys found")
    indices = sorted(indices)
    expected = list(range(0, 2 * len(indices), 2))
    if indices != expected:
        raise ValueError(f"{source}: {prefix} Linear indices are {indices}, expected {expected} "
                         "(a Sequential Linear/Tanh stack)")
    layers = []
    in_size = None
    for index in indices:
        weight_key, bias_key = f"{prefix}{index}.weight", f"{prefix}{index}.bias"
        if bias_key not in state:
            raise ValueError(f"{source}: {weight_key} has no matching {bias_key}")
        weight = state[weight_key].detach().cpu().numpy().astype(np.float32)
        bias = state[bias_key].detach().cpu().numpy().astype(np.float32)
        if weight.ndim != 2 or bias.shape != (weight.shape[0],):
            raise ValueError(f"{source}: {weight_key} shape {weight.shape}, bias {bias.shape} is not a Linear layer")
        if in_size is not None and weight.shape[1] != in_size:
            raise ValueError(f"{source}: {weight_key} input {weight.shape[1]} != previous output {in_size}")
        if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
            raise ValueError(f"{source}: {weight_key}/{bias_key} contain non-finite values")
        in_size = weight.shape[0]
        layers.append((weight, bias))
    return layers


def _network(layers: list[tuple[np.ndarray, np.ndarray]], spec: dict, source: str) -> list[int]:
    shapes = [int(layers[0][0].shape[1])] + [int(weight.shape[0]) for weight, _ in layers]
    expected = observation_dim(spec)
    if shapes[0] != expected:
        raise ValueError(f"{source}: network input is {shapes[0]} but the derived observation layout has {expected} "
                         "values; the snapshot and the weights do not belong together")
    if shapes[-1] != spec["joint_count"]:
        raise ValueError(f"{source}: network output is {shapes[-1]} but joint_count is {spec['joint_count']}")
    return shapes


def _experiment_provenance(run_dir: Path) -> dict | None:
    """The resolved experiment block a run's snapshot manifest recorded, or None for legacy projects."""
    manifest_path = Path(run_dir) / "snapshot" / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    provenance = manifest.get("experiment")
    return provenance if isinstance(provenance, dict) else None


def policy_from_checkpoint(checkpoint: str | Path, estimation_source: str | Path | None = None,
                           allow_estimation_change: bool = False) -> PolicyBundle:
    """Load an RLinf checkpoint directly: weights unchanged, spec derived from the run's snapshot.

    An estimator policy also gets its estimator spec and the workspace's ``shared/estimation`` (or
    ``estimation_source``); estimation files modified after the run started are refused unless
    ``allow_estimation_change`` (the snapshot does not freeze them).
    """
    spec, weights_path, experiment_dir = derive_spec(checkpoint)
    run_dir, _ = find_snapshot(weights_path)
    state = _load_state_dict(weights_path)
    if not isinstance(state, dict):
        raise ValueError(f"{weights_path}: expected an RLinf state dict")
    layers = _linear_layers(state, "model.net.", str(weights_path))
    spec = dict(spec)
    spec["network"] = {"activation": "tanh", "layers": _network(layers, spec, str(weights_path))}
    source = {
        "kind": "rlinf_checkpoint",
        "checkpoint": str(Path(checkpoint).expanduser().resolve()),
        "weights": str(weights_path),
        "weights_sha256": _sha256(weights_path),
        "experiment": experiment_dir.name,
        "snapshot": str(experiment_dir),
    }
    provenance = _experiment_provenance(run_dir)
    if provenance:
        source["scene"] = provenance.get("scene")
        source["experiment_name"] = provenance.get("name")
        source["parent_chain"] = provenance.get("parent_chain")
        source["source_project"] = provenance.get("source_project")
    spec["source"] = source
    validate_manifest(spec)
    if not is_ekf(spec):
        return PolicyBundle(spec, layers)
    from .estimator import validate_estimator_spec

    directory = (Path(estimation_source).expanduser().resolve() if estimation_source
                 else locate_estimation(run_dir, experiment_dir))
    estimator = derive_estimator(experiment_dir, spec)
    estimator["code"] = estimator_code(directory, run_dir)
    if estimator["code"]["modified_after_training_start"] and not allow_estimation_change:
        raise SnapshotError(f"{directory}: {estimator['code']['modified_after_training_start']} changed after the "
                            "training run started, so the robot would not run the trained estimator; restore them "
                            "or pass --allow-estimation-change if the change is known to be behaviour-neutral")
    validate_estimator_spec(estimator)
    return PolicyBundle(spec, layers, estimator=estimator, estimation_dir=directory)


def policy_from_bundle(directory: str | Path) -> PolicyBundle:
    """Load a cached bundle directory (``policy.json`` + ``actor.npz``) without torch."""
    return PolicyBundle.load(directory)


def policy_from_legacy(controller: str | Path, template: str | Path) -> PolicyBundle:
    """Load a legacy so101-piper controller (``actor.*`` keys, newest-first history) with a template."""
    from .export import load_template

    path = Path(controller)
    if not path.is_file():
        raise FileNotFoundError(f"controller {path} does not exist")
    template_manifest = load_template(template)
    if template_manifest["history_order"] != "newest_first":
        raise ValueError(f"legacy controller needs a template with history_order 'newest_first', got "
                         f"{template_manifest['history_order']!r}")
    checkpoint = _load_state_dict(path)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"{path}: expected a so101-piper controller checkpoint with a 'model' state dict")
    state = checkpoint["model"]
    layers = _linear_layers(state, "actor.", str(path))
    n = int(template_manifest["joint_count"])
    if "log_std" in state:
        act_dim = int(state["log_std"].reshape(-1).shape[0])
        if act_dim != n:
            raise ValueError(f"{path}: log_std has {act_dim} values but the template joint_count is {n}")
    args = checkpoint.get("args", {}) or {}
    tau = float(template_manifest["observation"]["integral_tau_s"])
    if "integral_tau" in args and (float(args["integral_tau"] or 0.0) > 0) != (tau > 0):
        raise ValueError(f"{path}: trained with integral_tau={args['integral_tau']} but the template has "
                         f"observation.integral_tau_s={tau}")
    history = int(template_manifest["observation"]["action_history"])
    if "act_hist" in args and int(args["act_hist"]) != history:
        raise ValueError(f"{path}: trained with act_hist={args['act_hist']} but the template has "
                         f"observation.action_history={history}")
    manifest = dict(template_manifest)
    manifest["network"] = {"activation": "tanh", "layers": _network(layers, template_manifest, str(path))}
    try:
        plain_args = json.loads(json.dumps(args, default=str))
    except (TypeError, ValueError):
        plain_args = str(args)
    manifest["source"] = {
        "kind": "so101_controller",
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "template": str(template),
        "args": plain_args,
    }
    validate_manifest(manifest)
    return PolicyBundle(manifest, layers)


def load_policy(*, checkpoint=None, bundle=None, legacy_controller=None, template=None,
                estimation_source=None, allow_estimation_change: bool = False) -> PolicyBundle:
    """Load the policy from exactly one source: checkpoint, bundle cache, or legacy controller + template."""
    chosen = [name for name, value in (("--checkpoint", checkpoint), ("--bundle", bundle),
                                       ("--legacy-controller", legacy_controller)) if value]
    if len(chosen) != 1:
        raise ValueError("choose exactly one of --checkpoint, --bundle or --legacy-controller")
    if checkpoint:
        if template:
            raise ValueError("--template only applies to --legacy-controller")
        return policy_from_checkpoint(checkpoint, estimation_source, allow_estimation_change)
    if estimation_source:
        raise ValueError("--estimation-source only applies to --checkpoint")
    if bundle:
        if template:
            raise ValueError("--template only applies to --legacy-controller")
        return policy_from_bundle(bundle)
    if not template:
        raise ValueError("--legacy-controller requires --template (configs/policy/templates/, e.g. "
                         "piper_joint_delta)")
    return policy_from_legacy(legacy_controller, template)
