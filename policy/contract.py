"""Generic action contract: one manifest block describing how a policy's actions become joint targets.

A bundle may carry ``manifest["action_contract"]`` (derived from the training project's
``ACTION = JointAction(...)`` declaration, the robot profile and the training actuator chain).
When present the controllers decode actions purely from this contract; bundles without one keep
the legacy per-format behaviour. Fields are JSON: space, form ('incremental' | 'absolute'), robot,
joint_names, hold, window {center_rad, half_range_rad}, step_rad, ema, rate_limit_rad,
limits {lower_rad, upper_rad}, decision_dt_s, target_lpf_s (training target low-pass time constant,
0 when training had none) and reset rules. All angles are radians; step/rate limits are per decision.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

CONTRACT_FIELDS = ("version", "space", "form", "robot", "joint_names", "hold", "window", "step_rad", "ema",
                   "rate_limit_rad", "limits", "decision_dt_s", "target_lpf_s", "target_lpf_range_s", "reset")
REQUIRED_FIELDS = ("version", "space", "form", "robot", "joint_names", "hold", "window", "step_rad", "ema",
                   "rate_limit_rad", "limits", "decision_dt_s", "target_lpf_s")
RESET_KEYS = ("previous_target", "action_ema_previous")
DECISION_FIELDS = ("form", "space", "joints", "joint_names", "window_rad", "center", "step_rad", "ema",
                   "rate_limit_rad", "hold", "groups")


class ContractError(ValueError):
    """An invalid action contract or a deploy config that contradicts it."""


def _number(value, where, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ContractError(f"{where} must be a finite number, got {value!r}")
    number = float(value)
    if positive and number <= 0:
        raise ContractError(f"{where} must be > 0, got {value!r}")
    if nonnegative and number < 0:
        raise ContractError(f"{where} must be >= 0, got {value!r}")
    return number


def _numbers(value, where, length=None, *, positive=None):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ContractError(f"{where} must be a list of numbers")
    if length is not None and len(value) != length:
        raise ContractError(f"{where} must have {length} values, got {len(value)}")
    return [_number(item, f"{where}[{index}]", positive=positive is True) for index, item in enumerate(value)]


def validate_action_contract(contract, joint_count):
    """Validate ``manifest.action_contract``; returns the mapping unchanged."""
    if not isinstance(contract, dict):
        raise ContractError("manifest.action_contract must be an object")
    unknown = sorted(set(contract) - set(CONTRACT_FIELDS))
    if unknown:
        raise ContractError(f"manifest.action_contract: unknown fields {unknown}")
    missing = sorted(set(REQUIRED_FIELDS) - set(contract))
    if missing:
        raise ContractError(f"manifest.action_contract: missing fields {missing}")
    if contract["version"] != 1:
        raise ContractError(f"manifest.action_contract.version must be 1, got {contract['version']!r}")
    if contract["space"] != "joint":
        raise ContractError("manifest.action_contract.space must be 'joint' (tool is reserved)")
    if contract["form"] not in ("incremental", "absolute"):
        raise ContractError(f"manifest.action_contract.form must be incremental or absolute, got {contract['form']!r}")
    if not isinstance(contract["robot"], str) or not contract["robot"]:
        raise ContractError("manifest.action_contract.robot must be a non-empty string")
    n = int(joint_count)
    names = contract["joint_names"]
    if (not isinstance(names, list) or len(names) != n
            or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != n):
        raise ContractError(f"manifest.action_contract.joint_names must list {n} unique joint names")
    hold = contract["hold"]
    if not isinstance(hold, dict):
        raise ContractError("manifest.action_contract.hold must be an object")
    for joint, value in hold.items():
        if not isinstance(joint, str) or not joint:
            raise ContractError("manifest.action_contract.hold keys must be joint names")
        _number(value, f"manifest.action_contract.hold.{joint}")
    window = contract["window"]
    if window is None:
        if contract["form"] == "absolute":
            raise ContractError("manifest.action_contract.window is required for absolute form")
    else:
        if not isinstance(window, dict) or set(window) != {"center_rad", "half_range_rad"}:
            raise ContractError("manifest.action_contract.window must have center_rad and half_range_rad")
        _numbers(window["center_rad"], "manifest.action_contract.window.center_rad", n)
        _number(window["half_range_rad"], "manifest.action_contract.window.half_range_rad", positive=True)
    if contract["form"] == "incremental":
        _number(contract["step_rad"], "manifest.action_contract.step_rad", positive=True)
    elif contract["step_rad"] is not None:
        _number(contract["step_rad"], "manifest.action_contract.step_rad", positive=True)
    ema = _number(contract["ema"], "manifest.action_contract.ema")
    if not 0.0 < ema <= 1.0:
        raise ContractError(f"manifest.action_contract.ema must be in (0, 1], got {ema}")
    if contract["rate_limit_rad"] is not None:
        _number(contract["rate_limit_rad"], "manifest.action_contract.rate_limit_rad", positive=True)
    limits = contract["limits"]
    if not isinstance(limits, dict) or set(limits) != {"lower_rad", "upper_rad"}:
        raise ContractError("manifest.action_contract.limits must have lower_rad and upper_rad")
    lower = _numbers(limits["lower_rad"], "manifest.action_contract.limits.lower_rad", n)
    upper = _numbers(limits["upper_rad"], "manifest.action_contract.limits.upper_rad", n)
    if any(lo > hi for lo, hi in zip(lower, upper)):
        raise ContractError("manifest.action_contract.limits need lower_rad <= upper_rad")
    _number(contract["decision_dt_s"], "manifest.action_contract.decision_dt_s", positive=True)
    _number(contract["target_lpf_s"], "manifest.action_contract.target_lpf_s", nonnegative=True)
    if contract.get("target_lpf_range_s") is not None:
        low, high = _numbers(contract["target_lpf_range_s"], "manifest.action_contract.target_lpf_range_s", 2)
        if low < 0 or high < low:
            raise ContractError("manifest.action_contract.target_lpf_range_s must be [low, high] >= 0")
    if contract.get("reset") is not None:
        reset = contract["reset"]
        if not isinstance(reset, dict) or set(reset) - set(RESET_KEYS):
            raise ContractError("manifest.action_contract.reset has unknown fields")
        if reset.get("previous_target") != "measured_joints":
            raise ContractError("manifest.action_contract.reset.previous_target must be 'measured_joints'")
        previous_ema = reset.get("action_ema_previous")
        if previous_ema is not None and (isinstance(previous_ema, bool)
                                         or not isinstance(previous_ema, (int, float))
                                         or float(previous_ema) != 0.0):
            raise ContractError("manifest.action_contract.reset.action_ema_previous must be 0 or null")
    return contract


class ActionContract:
    """Decode one policy action from a validated action contract in the controller's float32 recurrence."""

    def __init__(self, contract, joint_count):
        self.raw = validate_action_contract(contract, joint_count)
        self.n = int(joint_count)
        self.form = self.raw["form"]
        self.joint_names = list(self.raw["joint_names"])
        self.hold = dict(self.raw["hold"])
        window = self.raw["window"]
        self.center = None if window is None else np.asarray(window["center_rad"], dtype=np.float64)
        self.window_rad = None if window is None else float(window["half_range_rad"])
        self.step_rad = None if self.raw["step_rad"] is None else float(self.raw["step_rad"])
        self.ema = float(self.raw["ema"])
        self.rate_limit = (None if self.raw["rate_limit_rad"] is None
                           else float(self.raw["rate_limit_rad"]))
        self.lower = np.asarray(self.raw["limits"]["lower_rad"], dtype=np.float64)
        self.upper = np.asarray(self.raw["limits"]["upper_rad"], dtype=np.float64)
        self.target_lpf_s = float(self.raw["target_lpf_s"])

    @property
    def max_offset_rad(self):
        return self.window_rad

    def decide(self, controller, obs, q, record):
        """Update ``controller.target`` and ``record`` from the contract (same arithmetic as training)."""
        q_policy = (np.asarray(q, float).reshape(-1)[: self.n] - controller.shift).astype(np.float32)
        raw_net = controller.bundle.forward(obs).astype(np.float32)
        raw = np.clip(raw_net, -1.0, 1.0).astype(np.float32)
        shift32 = controller.shift.astype(np.float32)
        lower_limit = (self.lower.astype(np.float32) - shift32).astype(np.float32)
        upper_limit = (self.upper.astype(np.float32) - shift32).astype(np.float32)
        if self.form == "incremental":
            weight = np.float32(self.ema)
            controller.filtered = (weight * raw + (np.float32(1.0) - weight) * controller.filtered).astype(np.float32)
            action = controller.filtered
            base = q_policy if controller.target is None else np.asarray(
                controller.target, dtype=np.float32).reshape(-1)[: self.n]
            target = (base + np.float32(self.step_rad) * action).astype(np.float32)
            if self.window_rad is not None:
                center = self.center.astype(np.float32)
                limit = np.float32(self.window_rad)
                target = np.minimum(np.maximum(target, center - limit), center + limit).astype(np.float32)
            target = np.minimum(np.maximum(target, lower_limit), upper_limit).astype(np.float32)
            if self.rate_limit is not None:
                rate = np.float32(self.rate_limit)
                target = np.minimum(np.maximum(target, base - rate), base + rate).astype(np.float32)
                if self.window_rad is not None:
                    target = np.minimum(np.maximum(target, center - limit), center + limit).astype(np.float32)
                target = np.minimum(np.maximum(target, lower_limit), upper_limit).astype(np.float32)
            controller.target = target
            if controller.history > 0:
                controller.hist = np.roll(controller.hist, 1, axis=0)
                controller.hist[0] = action
            record_action = action
        else:
            if self.window_rad is None:
                raise ContractError("absolute action contract needs window")
            center = self.center.astype(np.float32)
            window = np.float32(self.window_rad)
            lower = np.maximum(center - window, lower_limit).astype(np.float32)
            upper = np.minimum(center + window, upper_limit).astype(np.float32)
            previous = q_policy if controller.target is None else np.asarray(
                controller.target, dtype=np.float32).reshape(-1)[: self.n]
            previous = np.clip(previous, lower, upper).astype(np.float32)
            target = np.clip(center + window * raw, lower, upper).astype(np.float32)
            weight = np.float32(self.ema)
            ema = (weight * target + (np.float32(1.0) - weight) * previous).astype(np.float32)
            ema = np.clip(ema, lower, upper).astype(np.float32)
            if self.rate_limit is not None:
                rate = np.float32(self.rate_limit)
                ema = np.clip(ema, previous - rate, previous + rate).astype(np.float32)
                ema = np.clip(ema, lower, upper).astype(np.float32)
            controller.target = ema
            record_action = ema
        command = controller.target.astype(controller.dtype) + controller.shift
        if not np.isfinite(command).all():
            raise ValueError("policy produced non-finite values")
        record.update({"features": obs.tolist(), "raw_action": raw_net.tolist(), "action": record_action.tolist(),
                       "would_command": command.tolist(),
                       "max_step_rad": float(np.max(np.abs(command - q)))})
        return record


def smoothing_from_contract(contract, configured, configured_explicit, *, allow_override=False):
    """Deploy target low-pass: bundle contract by default; a contradicting explicit value is refused.

    Returns ``(target_lpf_s, override_used, message)``. Bundles without a contract keep the deploy value.
    """
    if contract is None:
        return float(configured), False, None
    expected = float(contract.get("target_lpf_s", 0.0))
    configured = float(configured)
    if not configured_explicit:
        return expected, False, None
    if abs(configured - expected) > 1e-9:
        message = (f"deploy target_lpf_s={configured:g} contradicts the bundle action_contract "
                   f"target_lpf_s={expected:g}")
        if not allow_override:
            raise ContractError(message + "; pass --allow-smoothing-override to use the deploy value")
        return configured, True, message + " (override enabled)"
    return configured, False, None


def discover_action(policy_file):
    """Read ``ACTION = JointAction(...)`` from a snapshot policy.py without importing it."""
    path = Path(policy_file)
    if not path.is_file():
        return None
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return None
    constructors = {"JointAction"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "shared.assembly.action":
            for alias in node.names:
                if alias.name == "JointAction":
                    constructors.add(alias.asname or alias.name)
    assignments, env = {}, {}

    def literal(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = literal(node.operand)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("non-number")
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = literal(node.left), literal(node.right)
            if isinstance(left, (str, bool)) or isinstance(right, (str, bool)):
                raise ValueError("arithmetic")
            return {ast.Add: left + right, ast.Sub: left - right, ast.Mult: left * right,
                    ast.Div: left / right}[type(node.op)]
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(literal(item) for item in node.elts)
        if isinstance(node, ast.Dict):
            result = {}
            for key, value in zip(node.keys, node.values):
                name = literal(key)
                if not isinstance(name, str):
                    raise ValueError("dict key")
                result[name] = literal(value)
            return result
        raise ValueError("unsupported")

    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            value = node.value
            for target in targets:
                assignments[target] = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
            value = node.value
            assignments[node.target.id] = value
        else:
            targets = []
        if value is not None:
            for target in targets:
                try:
                    env[target] = literal(value)
                except (ValueError, TypeError, ZeroDivisionError):
                    pass
    node = assignments.get("ACTION")
    if node is None or (isinstance(node, ast.Constant) and node.value is None):
        return None
    if not isinstance(node, ast.Call):
        raise ValueError(f"{path}: ACTION must be a JointAction(...) declaration")
    func = node.func
    if not ((isinstance(func, ast.Name) and func.id in constructors)
            or (isinstance(func, ast.Attribute) and func.attr == "JointAction")):
        raise ValueError(f"{path}: ACTION must be built with JointAction(...) from shared.assembly.action")
    kwargs = {}
    try:
        for index, argument in enumerate(node.args):
            if index >= len(DECISION_FIELDS):
                raise ValueError("too many positional arguments")
            kwargs[DECISION_FIELDS[index]] = literal(argument)
        for keyword in node.keywords:
            if keyword.arg is None or keyword.arg in kwargs:
                raise ValueError(f"unsupported keyword {keyword.arg!r}")
            kwargs[keyword.arg] = literal(keyword.value)
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise ValueError(f"{path}: ACTION must use literal arguments ({error})") from error
    if kwargs.get("groups") is not None:
        raise ValueError(f"{path}: ACTION.groups: additional action groups are not implemented yet")
    kwargs.pop("groups", None)
    if not isinstance(kwargs.get("form"), str):
        raise ValueError(f"{path}: ACTION.form is required")
    if kwargs.get("space", "joint") != "joint":
        raise ValueError(f"{path}: ACTION.space must be 'joint' (tool is reserved)")
    if kwargs["form"] not in ("incremental", "absolute"):
        raise ValueError(f"{path}: ACTION.form must be incremental or absolute")
    return kwargs
