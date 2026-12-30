"""Policy bundle: a directory with ``policy.json`` (manifest) and ``actor.npz`` (tanh MLP weights).

Pure NumPy inference so a lightweight machine can run a trained joint-delta policy without torch.
The manifest describes the observation layout the network was trained on. A bundle directory is
either the optional cache written by ``rtk policy export`` on a machine without torch, or a legacy
so101-format export; the primary source is the training checkpoint itself (see ``policy.source``).

Four observation formats exist: ``joint_delta_v1`` (ball position + finite-difference velocity),
``joint_delta_ekf_v1`` (the shared ball EKF's position, velocity, standard deviation and age),
``tool_space_ekf_v1`` (24 tool-space features, joint-increment action; opt-in ``layout: "joint_only"``
24 or 18 features, ``layout: "joint_only_ball3d"`` 26 or 20 features, and ``action.mode: "absolute_ema"``
absolute joint-target EMA decode) and
``tool_space_ekf_tooldelta_v1`` (24 tool-space features, 6-DoF tool pose increment decoded through
the L3 tool-space IK). All EKF formats share ``estimator.json`` (the training scene's estimator
settings), ``estimation/`` (the training estimator source, hash-checked, see ``policy.estimator``)
and, for the tool-space formats, the exported kinematic chain and tool-space/L3 parameters in the
manifest (``tool_space`` / ``l3``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

FORMAT = "joint_delta_v1"
FORMAT_EKF = "joint_delta_ekf_v1"
FORMAT_TOOL_JOINT = "tool_space_ekf_v1"
FORMAT_TOOL_DELTA = "tool_space_ekf_tooldelta_v1"
FORMATS = (FORMAT, FORMAT_EKF, FORMAT_TOOL_JOINT, FORMAT_TOOL_DELTA)
TOOL_FORMATS = (FORMAT_TOOL_JOINT, FORMAT_TOOL_DELTA)
ESTIMATOR_FORMATS = (FORMAT_EKF, FORMAT_TOOL_JOINT, FORMAT_TOOL_DELTA)
ESTIMATOR_FILE = "estimator.json"
HISTORY_ORDERS = ("oldest_first", "newest_first")
REPO_ROOT = Path(__file__).resolve().parents[1]

TOP_KEYS = ("format", "robot", "joint_count", "home_rad", "decision_dt_s", "history_order",
            "observation", "action", "network", "source")
TEMPLATE_KEYS = ("format", "robot", "joint_count", "home_rad", "decision_dt_s", "history_order",
                 "observation", "action")
OBSERVATION_KEYS = ("blade_radius_m", "ball_radius_m", "velocity_scale", "fd_alpha", "joint_scale",
                    "joint_velocity_scale", "joint_velocity_smoothing", "action_history", "integral_tau_s")
# EKF layout: no FdVel (fd_alpha); the estimator's std/age inputs and the estimated-position history.
OBSERVATION_KEYS_EKF = ("blade_radius_m", "ball_radius_m", "velocity_scale", "std_scale_m", "age_scale_s",
                        "age_max_s", "joint_scale", "joint_velocity_scale", "joint_velocity_smoothing",
                        "action_history", "integral_tau_s", "estimate_history")
OBSERVATION_KEYS_TOOL = ("blade_radius_m", "ball_radius_m", "velocity_scale", "position_scale",
                         "rotation_scale", "linear_velocity_scale", "angular_velocity_scale",
                         "joint_velocity_smoothing", "action_history", "integral_tau_s", "estimate_history")
OBSERVATION_KEYS_TOOL_OPTIONAL = ("layout", "joint_features", "joint_scale", "joint_velocity_scale",
                                   "target_source", "joint_velocity_source", "joint_history")
# Opt-in ``layout: "joint_only"``: no measured blade pose/twist or tool-space target blocks; the target is the
# carried joint target offset and the joint blocks are mandatory. Requires carried target state + FD velocity.
OBSERVATION_KEYS_TOOL_JOINT_ONLY = ("blade_radius_m", "ball_radius_m", "velocity_scale", "joint_scale",
                                    "joint_velocity_scale", "joint_velocity_smoothing", "action_history",
                                    "integral_tau_s", "estimate_history", "layout", "joint_features",
                                    "target_source", "joint_velocity_source", "joint_history")
# Opt-in ``layout: "joint_only_ball3d"`` (juggle_nb): joint_only plus the full 3-D EKF ball position (u, w, h)
# and blade-frame velocity (u, w, h) with separate height/vertical-velocity scales. With target_source 'none'
# and action.mode 'absolute_ema' (the 20-feature absolute-EMA juggle layout) the carried target block is dropped.
OBSERVATION_KEYS_TOOL_JOINT_ONLY_BALL3D = OBSERVATION_KEYS_TOOL_JOINT_ONLY + ("height_scale_m",
                                                                              "vertical_velocity_scale")
ACTION_KEYS = ("step_rad", "ema", "max_offset_rad")
ACTION_KEYS_TOOL_DELTA = ("step", "bounds", "ema")
# Opt-in absolute EMA action (reBot EmaJointTargets style): raw [-1, 1] -> HOME + window * clip(raw) clamped to the
# joint limits, then target = alpha * target + (1 - alpha) * previous target (previous = measured joints at reset).
ACTION_KEYS_ABSOLUTE = ("mode", "window_rad", "alpha")
ACTION_MODES = ("incremental", "absolute_ema")
TOOL_SPACE_KEYS = ("chain", "joint_limits", "home_position", "home_rotation")
CHAIN_KEYS = ("links", "tool")
L3_KEYS = ("max_joint_step", "damping", "iterations", "null_gain", "max_tilt", "iteration_max_step",
           "position_weight", "orientation_weight")
L3_OPTIONAL_KEYS = ("max_joint_offset", "joint_weights", "home_gain", "seed_measured_blend")
TOOL_OBS_DIM = 24
NETWORK_KEYS = ("activation", "layers")


class ManifestError(ValueError):
    """A bundle manifest or weight file does not match the schema."""


def _require_mapping(value, where: str) -> dict:
    if not isinstance(value, dict):
        raise ManifestError(f"{where} must be a JSON object, got {type(value).__name__}")
    return value


def _require_keys(mapping: dict, keys: Iterable[str], where: str, optional: Iterable[str] = ()) -> None:
    keys = set(keys)
    optional = set(optional)
    present = set(mapping)
    missing = sorted(keys - present)
    extra = sorted(present - keys - optional)
    if missing:
        raise ManifestError(f"{where}: missing keys {missing}")
    if extra:
        raise ManifestError(f"{where}: unknown keys {extra}")


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{where} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ManifestError(f"{where} must be finite, got {value!r}")
    return number


def _integer(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{where} must be an integer, got {value!r}")
    return int(value)


def is_ekf(manifest: dict) -> bool:
    """True for every format that reads the shared ball estimator (needs estimator.json)."""
    return manifest.get("format") in ESTIMATOR_FORMATS


def is_tool_space(manifest: dict) -> bool:
    return manifest.get("format") in TOOL_FORMATS


def is_tool_delta(manifest: dict) -> bool:
    return manifest.get("format") == FORMAT_TOOL_DELTA


def has_joint_features(manifest: dict) -> bool:
    """True when the tool-space observation appends (q - HOME) / joint_scale and qd * joint_velocity_scale."""
    return bool(manifest.get("observation", {}).get("joint_features", False))


def observation_layout_name(manifest: dict) -> str:
    """The tool-space feature layout: 'tool_space' (default), 'joint_only' or 'joint_only_ball3d'."""
    return str(manifest.get("observation", {}).get("layout", "tool_space"))


def uses_joint_only_layout(manifest: dict) -> bool:
    """True for the opt-in joint-only layout: ball, carried joint target, integral and joint offset/velocity."""
    return observation_layout_name(manifest) == "joint_only"


def uses_ball3d_layout(manifest: dict) -> bool:
    """True for the opt-in 26-feature joint-only + 3-D ball layout (juggle_nb)."""
    return observation_layout_name(manifest) == "joint_only_ball3d"


def target_source(manifest: dict) -> str:
    """Where the tool target feature comes from: 'history' (default), 'state' (controller target) or 'none'
    (the 18-feature absolute-EMA joint_only or 20-feature joint_only_ball3d layout, no carried target)."""
    return str(manifest.get("observation", {}).get("target_source", "history"))


def action_mode(manifest: dict) -> str:
    """Action decode mode: 'incremental' (default) or 'absolute_ema' (HOME +/- window, EMA target)."""
    return str(manifest.get("action", {}).get("mode", "incremental"))


def uses_absolute_ema_action(manifest: dict) -> bool:
    """True for the opt-in reBot EmaJointTargets-style absolute joint-target action."""
    return action_mode(manifest) == "absolute_ema"


def observation_dim(manifest: dict) -> int:
    """Length of the observation vector implied by ``format``, ``joint_count`` and ``observation``."""
    if is_tool_space(manifest):
        n = int(manifest.get("joint_count", 6))
        if uses_ball3d_layout(manifest):
            return 8 + 2 * n if target_source(manifest) == "none" else 8 + 3 * n
        if uses_joint_only_layout(manifest):
            return 6 + 2 * n if target_source(manifest) == "none" else 6 + 3 * n
        if has_joint_features(manifest):
            return TOOL_OBS_DIM + 2 * n
        return TOOL_OBS_DIM
    n = manifest["joint_count"]
    obs = manifest["observation"]
    history = obs["action_history"]
    dim = (7 if is_ekf(manifest) else 4) + 2 * n + history * n
    if float(obs["integral_tau_s"]) > 0:
        dim += 2
    return dim


def observation_layout(manifest: dict) -> list[tuple[str, int]]:
    """Ordered ``(name, size)`` blocks of the observation vector."""
    if is_tool_space(manifest):
        n = int(manifest.get("joint_count", 6))
        if uses_ball3d_layout(manifest):
            blocks = [("ekf_on_blade[uw]/blade_radius", 2), ("ekf_on_blade[h-r]/height_scale", 1),
                      ("ekf_velocity_blade[uw]/velocity_scale", 2),
                      ("ekf_velocity_blade[h]/vertical_velocity_scale", 1)]
            if target_source(manifest) != "none":
                blocks.append(("joint_target_offset/joint_scale", n))
            return blocks + [("leaky_integral", 2), ("joint_offset/joint_scale", n),
                             ("qd*joint_velocity_scale", n)]
        if uses_joint_only_layout(manifest):
            if target_source(manifest) == "none":
                return [("ekf_on_blade[uw]/blade_radius", 2), ("ekf_velocity_blade[uw]/velocity_scale", 2),
                        ("leaky_integral", 2), ("joint_offset/joint_scale", n),
                        ("qd*joint_velocity_scale", n)]
            return [("ekf_on_blade[uw]/blade_radius", 2), ("ekf_velocity_blade[uw]/velocity_scale", 2),
                    ("joint_target_offset/joint_scale", n), ("leaky_integral", 2),
                    ("joint_offset/joint_scale", n), ("qd*joint_velocity_scale", n)]
        blocks = [("ekf_on_blade[uw]/blade_radius", 2), ("ekf_velocity_blade[uw]/velocity_scale", 2),
                  ("tool_pose_offset[pos]/position_scale", 3), ("tool_pose_offset[rot]/rotation_scale", 3),
                  ("tool_twist[lin]/linear_velocity_scale", 3), ("tool_twist[ang]/angular_velocity_scale", 3),
                  ("tool_target_offset[pos]/position_scale", 3), ("tool_target_offset[rot]/rotation_scale", 3),
                  ("leaky_integral", 2)]
        if has_joint_features(manifest):
            blocks += [("joint_offset/joint_scale", n), ("qd*joint_velocity_scale", n)]
        return blocks
    n = manifest["joint_count"]
    obs = manifest["observation"]
    if is_ekf(manifest):
        blocks = [("ekf_on_blade[uw]/blade_radius", 2), ("ekf_velocity_blade[uw]/velocity_scale", 2),
                  ("ekf_std[uw]/std_scale", 2), ("min(ekf_age,age_max)/age_scale", 1)]
    else:
        blocks = [("ball_position/ball_radius", 2), ("ball_velocity/velocity_scale", 2)]
    blocks += [("(q-shift-home)/joint_scale", n), ("qd*joint_velocity_scale", n),
              (f"action_history[{manifest['history_order'].replace('_', ' ')}]x{obs['action_history']}",
               obs["action_history"] * n)]
    if float(obs["integral_tau_s"]) > 0:
        blocks.append(("leaky_integral", 2))
    return blocks


def _validate_tool_space(spec, n: int, where: str) -> None:
    tool = _require_mapping(spec, where)
    _require_keys(tool, TOOL_SPACE_KEYS, where)
    chain = _require_mapping(tool["chain"], f"{where}.chain")
    _require_keys(chain, CHAIN_KEYS, f"{where}.chain")
    links = chain["links"]
    if not isinstance(links, list) or len(links) != n:
        raise ManifestError(f"{where}.chain.links must be a list of {n} links, got {links!r}")
    for index, link in enumerate(links):
        if not isinstance(link, list) or len(link) != 3:
            raise ManifestError(f"{where}.chain.links[{index}] must be [translation[3], quaternion[4], axis[3]]")
        translation, quaternion, axis = link
        for name, values, size in (("translation", translation, 3), ("quaternion", quaternion, 4),
                                   ("axis", axis, 3)):
            if not isinstance(values, list) or len(values) != size:
                raise ManifestError(f"{where}.chain.links[{index}].{name} must be {size} numbers")
            for value_index, value in enumerate(values):
                _number(value, f"{where}.chain.links[{index}].{name}[{value_index}]")
        if not any(abs(float(value)) > 1e-12 for value in axis):
            raise ManifestError(f"{where}.chain.links[{index}].axis must be nonzero")
    tool_frame = chain["tool"]
    if not isinstance(tool_frame, list) or len(tool_frame) != 2:
        raise ManifestError(f"{where}.chain.tool must be [translation[3], quaternion[4]]")
    for name, values, size in (("translation", tool_frame[0], 3), ("quaternion", tool_frame[1], 4)):
        if not isinstance(values, list) or len(values) != size:
            raise ManifestError(f"{where}.chain.tool.{name} must be {size} numbers")
        for value_index, value in enumerate(values):
            _number(value, f"{where}.chain.tool.{name}[{value_index}]")
    limits = tool["joint_limits"]
    if not isinstance(limits, list) or len(limits) != n:
        raise ManifestError(f"{where}.joint_limits must be a list of {n} [lower, upper] pairs")
    for index, pair in enumerate(limits):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ManifestError(f"{where}.joint_limits[{index}] must be [lower, upper]")
        lower = _number(pair[0], f"{where}.joint_limits[{index}][0]")
        upper = _number(pair[1], f"{where}.joint_limits[{index}][1]")
        if not lower < upper:
            raise ManifestError(f"{where}.joint_limits[{index}] must have lower < upper, got {pair}")
    position = tool["home_position"]
    if not isinstance(position, list) or len(position) != 3:
        raise ManifestError(f"{where}.home_position must be 3 numbers")
    for index, value in enumerate(position):
        _number(value, f"{where}.home_position[{index}]")
    rotation = tool["home_rotation"]
    if not isinstance(rotation, list) or len(rotation) != 3 or any(
            not isinstance(row, list) or len(row) != 3 for row in rotation):
        raise ManifestError(f"{where}.home_rotation must be a 3x3 matrix")
    for row_index, row in enumerate(rotation):
        for column_index, value in enumerate(row):
            _number(value, f"{where}.home_rotation[{row_index}][{column_index}]")
    matrix = np.asarray(rotation, float)
    if np.abs(matrix @ matrix.T - np.eye(3)).max() > 1e-3 or np.linalg.det(matrix) < 0:
        raise ManifestError(f"{where}.home_rotation must be an orthonormal rotation matrix")


def _validate_l3(spec, where: str, joints: int | None = None) -> None:
    l3 = _require_mapping(spec, where)
    _require_keys(l3, L3_KEYS, where, optional=L3_OPTIONAL_KEYS)
    for key in ("max_joint_step", "damping", "max_tilt", "iteration_max_step", "position_weight",
                "orientation_weight"):
        if _number(l3[key], f"{where}.{key}") <= 0:
            raise ManifestError(f"{where}.{key} must be > 0, got {l3[key]!r}")
    if _number(l3["null_gain"], f"{where}.null_gain") < 0:
        raise ManifestError(f"{where}.null_gain must be >= 0, got {l3['null_gain']!r}")
    iterations = _integer(l3["iterations"], f"{where}.iterations")
    if iterations < 1:
        raise ManifestError(f"{where}.iterations must be >= 1, got {iterations}")
    if "home_gain" in l3 and _number(l3["home_gain"], f"{where}.home_gain") < 0:
        raise ManifestError(f"{where}.home_gain must be >= 0, got {l3['home_gain']!r}")
    if "seed_measured_blend" in l3:
        blend = _number(l3["seed_measured_blend"], f"{where}.seed_measured_blend")
        if not 0.0 <= blend <= 1.0:
            raise ManifestError(f"{where}.seed_measured_blend must be in [0, 1], got {blend!r}")
    if l3.get("max_joint_offset") is not None:
        value = l3["max_joint_offset"]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if _number(value, f"{where}.max_joint_offset") < 0:
                raise ManifestError(f"{where}.max_joint_offset must be >= 0")
        elif isinstance(value, (list, tuple)) and value and all(
                isinstance(item, (list, tuple)) and len(item) == 2 for item in value):
            for index, pair in enumerate(value):
                low = _number(pair[0], f"{where}.max_joint_offset[{index}][0]")
                high = _number(pair[1], f"{where}.max_joint_offset[{index}][1]")
                if low > high:
                    raise ManifestError(f"{where}.max_joint_offset[{index}] must have low <= high")
            if joints is not None and len(value) != joints:
                raise ManifestError(f"{where}.max_joint_offset must have {joints} pairs, got {len(value)}")
            if joints is None and len(value) != 1:
                raise ManifestError(f"{where}.max_joint_offset pair list must have one entry per joint")
        else:
            if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
                raise ManifestError(f"{where}.max_joint_offset must be null, a number, a per-joint list or [low, high] pairs")
            numbers = [_number(item, f"{where}.max_joint_offset[{index}]") for index, item in enumerate(value)]
            if any(number < 0 for number in numbers):
                raise ManifestError(f"{where}.max_joint_offset values must be >= 0")
            if len(numbers) not in ((1,) if joints is None else (1, joints)):
                raise ManifestError(f"{where}.max_joint_offset must have 1 or {joints} values")
    if l3.get("joint_weights") is not None:
        value = l3["joint_weights"]
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ManifestError(f"{where}.joint_weights must be null or a per-joint list")
        numbers = [_number(item, f"{where}.joint_weights[{index}]") for index, item in enumerate(value)]
        if any(number <= 0 for number in numbers):
            raise ManifestError(f"{where}.joint_weights values must be > 0")
        if joints is not None and len(numbers) != joints:
            raise ManifestError(f"{where}.joint_weights must have {joints} values, got {len(numbers)}")


def validate_manifest(manifest, *, require_network: bool = True, require_source: bool = True) -> dict:
    """Validate a manifest strictly; raises ``ManifestError`` with the offending path."""
    manifest = _require_mapping(manifest, "manifest")
    fmt = manifest.get("format")
    tool = fmt in TOOL_FORMATS
    delta = fmt == FORMAT_TOOL_DELTA
    required = list(TOP_KEYS if require_network else TEMPLATE_KEYS)
    if tool:
        required += ["tool_space"]
    if delta:
        required += ["l3"]
    optional = ["action_contract"]
    if not require_network:
        optional += ["network", "source"]
    if not require_source:
        required = [key for key in required if key != "source"]
        optional = [key for key in optional if key != "source"]
    _require_keys(manifest, required, "manifest", optional=optional)
    if fmt not in FORMATS:
        raise ManifestError(f"manifest.format must be one of {list(FORMATS)}, got {manifest['format']!r}")
    ekf = is_ekf(manifest)
    if not isinstance(manifest["robot"], str) or not manifest["robot"]:
        raise ManifestError("manifest.robot must be a non-empty string")
    n = _integer(manifest["joint_count"], "manifest.joint_count")
    if n < 1:
        raise ManifestError(f"manifest.joint_count must be >= 1, got {n}")
    if tool and n != 6:
        raise ManifestError(f"manifest.joint_count must be 6 for tool-space formats, got {n}")
    home = manifest["home_rad"]
    if not isinstance(home, list) or len(home) != n:
        raise ManifestError(f"manifest.home_rad must be a list of {n} numbers")
    for index, value in enumerate(home):
        _number(value, f"manifest.home_rad[{index}]")
    dt = _number(manifest["decision_dt_s"], "manifest.decision_dt_s")
    if dt <= 0:
        raise ManifestError(f"manifest.decision_dt_s must be > 0, got {dt}")
    if manifest["history_order"] not in HISTORY_ORDERS:
        raise ManifestError(f"manifest.history_order must be one of {list(HISTORY_ORDERS)}, "
                            f"got {manifest['history_order']!r}")
    if tool and manifest["history_order"] != "oldest_first":
        raise ManifestError("tool-space bundles require history_order 'oldest_first'")

    obs = _require_mapping(manifest["observation"], "manifest.observation")
    if tool:
        layout = obs.get("layout", "tool_space")
        if layout not in ("tool_space", "joint_only", "joint_only_ball3d"):
            raise ManifestError("manifest.observation.layout must be 'tool_space', 'joint_only' or "
                                f"'joint_only_ball3d', got {layout!r}")
        joint_only = layout == "joint_only"
        ball3d = layout == "joint_only_ball3d"
        if (joint_only or ball3d) and delta:
            raise ManifestError(f"manifest.observation.layout {layout!r} is only supported for tool_space_ekf_v1")
        if ball3d:
            _require_keys(obs, OBSERVATION_KEYS_TOOL_JOINT_ONLY_BALL3D, "manifest.observation")
            positive = ["blade_radius_m", "ball_radius_m", "velocity_scale", "vertical_velocity_scale",
                        "height_scale_m", "joint_scale", "joint_velocity_scale"]
        elif joint_only:
            _require_keys(obs, OBSERVATION_KEYS_TOOL_JOINT_ONLY, "manifest.observation")
            positive = ["blade_radius_m", "ball_radius_m", "velocity_scale", "joint_scale", "joint_velocity_scale"]
        else:
            _require_keys(obs, OBSERVATION_KEYS_TOOL, "manifest.observation", optional=OBSERVATION_KEYS_TOOL_OPTIONAL)
            positive = ["blade_radius_m", "ball_radius_m", "velocity_scale", "position_scale", "rotation_scale",
                        "linear_velocity_scale", "angular_velocity_scale"]
        joint_features = obs.get("joint_features", False)
        if not isinstance(joint_features, bool):
            raise ManifestError(f"manifest.observation.joint_features must be a boolean, got {joint_features!r}")
        source = obs.get("target_source", "history")
        if source not in ("history", "state", "none"):
            raise ManifestError(f"manifest.observation.target_source must be 'history', 'state' or 'none', "
                                f"got {source!r}")
        if source == "state":
            if delta:
                raise ManifestError("manifest.observation.target_source 'state' is only supported for tool_space_ekf_v1")
            if not joint_features:
                raise ManifestError("manifest.observation.target_source 'state' requires joint_features")
        if source == "none" and (delta or not (joint_only or ball3d)):
            raise ManifestError("manifest.observation.target_source 'none' is only supported for the joint_only "
                                "and joint_only_ball3d layouts of tool_space_ekf_v1")
        if joint_only:
            if not joint_features:
                raise ManifestError("manifest.observation.layout 'joint_only' requires joint_features true")
            if source not in ("state", "none"):
                raise ManifestError("manifest.observation.layout 'joint_only' requires target_source 'state' or 'none'")
        if ball3d:
            if not joint_features:
                raise ManifestError("manifest.observation.layout 'joint_only_ball3d' requires joint_features true")
            if source not in ("state", "none"):
                raise ManifestError("manifest.observation.layout 'joint_only_ball3d' requires target_source "
                                    "'state' or 'none'")
        if joint_features:
            if delta:
                raise ManifestError("manifest.observation.joint_features is only supported for tool_space_ekf_v1")
            for key in ("joint_scale", "joint_velocity_scale"):
                if key not in obs:
                    raise ManifestError(f"manifest.observation: missing key {key!r} for joint_features")
                if _number(obs[key], f"manifest.observation.{key}") <= 0:
                    raise ManifestError(f"manifest.observation.{key} must be > 0, got {obs[key]!r}")
        else:
            for key in ("joint_scale", "joint_velocity_scale"):
                if key in obs and _number(obs[key], f"manifest.observation.{key}") <= 0:
                    raise ManifestError(f"manifest.observation.{key} must be > 0, got {obs[key]!r}")
        velocity_source = obs.get("joint_velocity_source", "default")
        if velocity_source not in ("default", "finite_difference"):
            raise ManifestError("manifest.observation.joint_velocity_source must be 'default' or "
                                f"'finite_difference', got {velocity_source!r}")
        if (joint_only or ball3d) and velocity_source != "finite_difference":
            raise ManifestError(f"manifest.observation.layout {layout!r} requires joint_velocity_source "
                                "'finite_difference'")
        if velocity_source == "finite_difference":
            if delta or not joint_features:
                raise ManifestError("manifest.observation.joint_velocity_source 'finite_difference' requires "
                                    "a tool_space_ekf_v1 joint-feature bundle")
            if "joint_history" not in obs:
                raise ManifestError("manifest.observation: missing key 'joint_history' for finite-difference velocity")
            if _integer(obs["joint_history"], "manifest.observation.joint_history") < 2:
                raise ManifestError("manifest.observation.joint_history must be >= 2")
            if _number(obs["joint_velocity_smoothing"], "manifest.observation.joint_velocity_smoothing") <= 0:
                raise ManifestError("manifest.observation.joint_velocity_smoothing must be > 0 for "
                                    "finite-difference velocity")
        elif "joint_history" in obs:
            if _integer(obs["joint_history"], "manifest.observation.joint_history") < 2:
                raise ManifestError("manifest.observation.joint_history must be >= 2")
        smoothing_keys = ("joint_velocity_smoothing",)
        for key in positive:
            if _number(obs[key], f"manifest.observation.{key}") <= 0:
                raise ManifestError(f"manifest.observation.{key} must be > 0, got {obs[key]!r}")
        estimate_history = _integer(obs["estimate_history"], "manifest.observation.estimate_history")
        if estimate_history < 1:
            raise ManifestError(f"manifest.observation.estimate_history must be >= 1, got {estimate_history}")
        integral_tau = _number(obs["integral_tau_s"], "manifest.observation.integral_tau_s")
        if integral_tau <= 0:
            raise ManifestError("manifest.observation.integral_tau_s must be > 0 for tool-space formats")
    else:
        _require_keys(obs, OBSERVATION_KEYS_EKF if ekf else OBSERVATION_KEYS, "manifest.observation")
        positive = ["blade_radius_m", "ball_radius_m", "velocity_scale", "joint_scale", "joint_velocity_scale"]
        if ekf:
            positive += ["std_scale_m", "age_scale_s", "age_max_s"]
            estimate_history = _integer(obs["estimate_history"], "manifest.observation.estimate_history")
            if estimate_history < 1:
                raise ManifestError(f"manifest.observation.estimate_history must be >= 1, got {estimate_history}")
        smoothing_keys = ("joint_velocity_smoothing",) if ekf else ("fd_alpha", "joint_velocity_smoothing")
        for key in positive:
            if _number(obs[key], f"manifest.observation.{key}") <= 0:
                raise ManifestError(f"manifest.observation.{key} must be > 0, got {obs[key]!r}")
        if _number(obs["integral_tau_s"], "manifest.observation.integral_tau_s") < 0:
            raise ManifestError("manifest.observation.integral_tau_s must be >= 0 (0 disables the integral input)")
    for key in smoothing_keys:
        value = _number(obs[key], f"manifest.observation.{key}")
        if not 0.0 <= value <= 1.0:
            raise ManifestError(f"manifest.observation.{key} must be in [0, 1], got {value}")
    history = _integer(obs["action_history"], "manifest.observation.action_history")
    if tool and obs.get("target_source", "history") in ("state", "none"):
        if history != 0:
            raise ManifestError(f"manifest.observation.action_history must be 0 for target_source "
                                f"'{obs.get('target_source')}', got {history}")
    elif history < 1:
        raise ManifestError(f"manifest.observation.action_history must be >= 1, got {history}")

    action = _require_mapping(manifest["action"], "manifest.action")
    mode = action.get("mode", "incremental")
    if mode not in ACTION_MODES:
        raise ManifestError(f"manifest.action.mode must be one of {list(ACTION_MODES)}, got {mode!r}")
    if mode == "absolute_ema":
        _require_keys(action, ACTION_KEYS_ABSOLUTE, "manifest.action")
        if _number(action["window_rad"], "manifest.action.window_rad") <= 0:
            raise ManifestError(f"manifest.action.window_rad must be > 0, got {action['window_rad']!r}")
        ema = _number(action["alpha"], "manifest.action.alpha")
        if not 0.0 < ema <= 1.0:
            raise ManifestError(f"manifest.action.alpha must be in (0, 1], got {ema}")
        if not tool or delta:
            raise ManifestError("manifest.action.mode 'absolute_ema' is only supported for tool_space_ekf_v1")
        if (obs.get("layout", "tool_space") not in ("joint_only", "joint_only_ball3d")
                or obs.get("target_source") != "none"):
            raise ManifestError("manifest.action.mode 'absolute_ema' requires observation.layout 'joint_only' or "
                                "'joint_only_ball3d' with target_source 'none'")
    else:
        if delta:
            _require_keys(action, ACTION_KEYS_TOOL_DELTA, "manifest.action")
            for key in ("step", "bounds"):
                values = action[key]
                if not isinstance(values, list) or len(values) != 6:
                    raise ManifestError(f"manifest.action.{key} must be a list of 6 numbers")
                for index, value in enumerate(values):
                    if _number(value, f"manifest.action.{key}[{index}]") <= 0:
                        raise ManifestError(f"manifest.action.{key}[{index}] must be > 0")
        else:
            _require_keys(action, ACTION_KEYS, "manifest.action", optional=("mode",))
            if _number(action["step_rad"], "manifest.action.step_rad") <= 0:
                raise ManifestError(f"manifest.action.step_rad must be > 0, got {action['step_rad']!r}")
            if _number(action["max_offset_rad"], "manifest.action.max_offset_rad") <= 0:
                raise ManifestError("manifest.action.max_offset_rad must be > 0")
        ema = _number(action["ema"], "manifest.action.ema")
        if not 0.0 < ema <= 1.0:
            raise ManifestError(f"manifest.action.ema must be in (0, 1], got {ema}")
    if tool and not delta and obs.get("target_source") == "none" and mode != "absolute_ema":
        raise ManifestError("manifest.observation.target_source 'none' requires action.mode 'absolute_ema'")
    if "action_contract" in manifest:
        if delta:
            raise ManifestError("manifest.action_contract is not supported for the tool-delta format yet")
        from .contract import ContractError, validate_action_contract

        try:
            contract = validate_action_contract(manifest["action_contract"], n)
        except ContractError as error:
            raise ManifestError(str(error)) from error
        if contract["form"] == "absolute":
            if mode != "absolute_ema":
                raise ManifestError("manifest.action_contract form 'absolute' contradicts action.mode "
                                    f"{mode!r}; use 'absolute_ema'")
            if abs(float(contract["ema"]) - float(action["alpha"])) > 1e-9:
                raise ManifestError("manifest.action_contract.ema contradicts manifest.action.alpha")
            if abs(float(contract["window"]["half_range_rad"]) - float(action["window_rad"])) > 1e-9:
                raise ManifestError("manifest.action_contract.window.half_range_rad contradicts "
                                    "manifest.action.window_rad")
        else:
            if mode != "incremental":
                raise ManifestError("manifest.action_contract form 'incremental' contradicts action.mode "
                                    f"{mode!r}; use 'incremental'")
            if contract["step_rad"] is not None and abs(float(contract["step_rad"]) - float(action["step_rad"])) > 1e-9:
                raise ManifestError("manifest.action_contract.step_rad contradicts manifest.action.step_rad")
            if contract["window"] is not None and (
                    abs(float(contract["window"]["half_range_rad"]) - float(action["max_offset_rad"])) > 1e-9):
                raise ManifestError("manifest.action_contract.window.half_range_rad contradicts "
                                    "manifest.action.max_offset_rad")
            if abs(float(contract["ema"]) - float(action["ema"])) > 1e-9:
                raise ManifestError("manifest.action_contract.ema contradicts manifest.action.ema")

    if tool:
        _validate_tool_space(manifest["tool_space"], n, "manifest.tool_space")
    if delta:
        _validate_l3(manifest["l3"], "manifest.l3", manifest.get("joint_count"))

    if require_source and "source" in manifest:
        _require_mapping(manifest["source"], "manifest.source")

    if require_network or "network" in manifest:
        network = _require_mapping(manifest["network"], "manifest.network")
        _require_keys(network, NETWORK_KEYS, "manifest.network")
        if network["activation"] != "tanh":
            raise ManifestError(f"manifest.network.activation must be 'tanh', got {network['activation']!r}")
        layers = network["layers"]
        if not isinstance(layers, list) or len(layers) < 2:
            raise ManifestError("manifest.network.layers must be a list of at least two layer widths")
        layers = [_integer(width, f"manifest.network.layers[{index}]") for index, width in enumerate(layers)]
        if any(width < 1 for width in layers):
            raise ManifestError(f"manifest.network.layers widths must be >= 1, got {layers}")
        expected_dim = observation_dim({"format": manifest["format"], "joint_count": n, "observation": obs})
        if layers[0] != expected_dim:
            raise ManifestError(f"manifest.network.layers[0] is {layers[0]} but the observation layout has "
                                f"{expected_dim} values; change observation.action_history/integral_tau_s to match")
        if layers[-1] != n:
            raise ManifestError(f"manifest.network.layers[-1] is {layers[-1]} but joint_count is {n}")
    return manifest


def resolve_config(name_or_path: str | Path, subdir: str) -> Path:
    """Resolve a config name (``piper_pingpong``) or path, relative to cwd first then the repo root."""
    raw = str(name_or_path)
    path = Path(raw).expanduser()
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates += [Path.cwd() / path, REPO_ROOT / path]
        if path.suffix != ".json":
            candidates += [REPO_ROOT / subdir / f"{raw}.json", Path.cwd() / subdir / f"{raw}.json"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"config {raw!r} not found (tried {[str(c) for c in candidates]})")


def resolve_deploy(name_or_path: str | Path) -> Path:
    return resolve_config(name_or_path, "configs/policy")


def resolve_template(name_or_path: str | Path) -> Path:
    return resolve_config(name_or_path, "configs/policy/templates")


def resolve_repo_path(value: str | Path) -> Path:
    """Paths in configs: relative resolves against the robot_toolkit repo root; absolute allowed."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


class PolicyBundle:
    """A loaded bundle: validated manifest plus NumPy weights ``W{i}, b{i}`` (shapes like torch Linear)."""

    def __init__(self, manifest: dict, weights: list[tuple[np.ndarray, np.ndarray]], path: Path | None = None,
                 estimator: dict | None = None, estimation_dir: Path | None = None):
        self.manifest = manifest
        self.weights = weights
        self.path = path
        # EKF policies: the validated estimator.json content and the directory of the training estimator source.
        self.estimator = estimator
        self.estimation_dir = estimation_dir
        if is_ekf(manifest) != (estimator is not None):
            raise ManifestError(f"format {manifest['format']!r} "
                                + ("needs an estimator spec (estimator.json)" if is_ekf(manifest)
                                   else "does not read an estimator, but an estimator spec was given"))

    @property
    def format(self) -> str:
        return self.manifest["format"]

    @property
    def is_tool_space(self) -> bool:
        return is_tool_space(self.manifest)

    @property
    def is_tool_delta(self) -> bool:
        return is_tool_delta(self.manifest)

    @property
    def robot(self) -> str:
        return self.manifest["robot"]

    @property
    def joint_count(self) -> int:
        return int(self.manifest["joint_count"])

    @property
    def home_rad(self) -> np.ndarray:
        return np.asarray(self.manifest["home_rad"], float)

    @property
    def decision_dt_s(self) -> float:
        return float(self.manifest["decision_dt_s"])

    @property
    def history_order(self) -> str:
        return str(self.manifest["history_order"])

    @property
    def observation(self) -> dict:
        return self.manifest["observation"]

    @property
    def action(self) -> dict:
        return self.manifest["action"]

    @property
    def action_contract(self) -> dict | None:
        return self.manifest.get("action_contract")

    @property
    def layers(self) -> list[int]:
        return list(self.manifest["network"]["layers"])

    @property
    def obs_dim(self) -> int:
        return int(self.layers[0])

    @property
    def act_dim(self) -> int:
        return int(self.layers[-1])

    def describe_obs(self) -> str:
        blocks = observation_layout(self.manifest)
        parts = [f"{name} ({size})" for name, size in blocks]
        total = sum(size for _, size in blocks)
        return f"{total} = " + " + ".join(parts)

    def forward(self, obs) -> np.ndarray:
        """Tanh MLP forward pass, last layer linear. ``obs``: (in,) or (batch, in) -> same rank out."""
        x = np.asarray(obs, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.obs_dim:
            raise ValueError(f"observation must be ({self.obs_dim},) or (batch, {self.obs_dim}), got {np.shape(obs)}")
        for index, (weight, bias) in enumerate(self.weights):
            x = x @ weight.T + bias
            if index < len(self.weights) - 1:
                x = np.tanh(x)
        return x[0] if single else x

    @classmethod
    def load(cls, directory: str | Path) -> "PolicyBundle":
        directory = Path(directory)
        if not directory.is_dir():
            raise ManifestError(f"bundle directory {directory} does not exist")
        manifest_path = directory / "policy.json"
        weights_path = directory / "actor.npz"
        if not manifest_path.is_file():
            raise ManifestError(f"bundle {directory} has no policy.json")
        if not weights_path.is_file():
            raise ManifestError(f"bundle {directory} has no actor.npz")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ManifestError(f"{manifest_path}: invalid JSON: {error}") from error
        validate_manifest(manifest)
        layers = manifest["network"]["layers"]
        count = len(layers) - 1
        estimator = estimation_dir = None
        estimator_path = directory / ESTIMATOR_FILE
        if estimator_path.is_file():
            from .estimator import load_estimator_spec, verify_code

            estimator = load_estimator_spec(estimator_path)
            estimation_dir = directory / estimator["code"]["directory"]
            verify_code(estimation_dir, estimator["code"]["files"])
        if is_ekf(manifest) and estimator is None:
            raise ManifestError(f"bundle {directory} has format {FORMAT_EKF!r} but no {ESTIMATOR_FILE}")
        if estimator is not None and not is_ekf(manifest):
            raise ManifestError(f"bundle {directory} has {ESTIMATOR_FILE} but format {manifest['format']!r}; "
                                f"an estimator bundle must use {FORMAT_EKF!r}")
        with np.load(weights_path, allow_pickle=False) as data:
            expected = {f"W{i}" for i in range(count)} | {f"b{i}" for i in range(count)}
            present = set(data.files)
            missing = sorted(expected - present)
            extra = sorted(present - expected)
            if missing:
                raise ManifestError(f"{weights_path}: missing arrays {missing}")
            if extra:
                raise ManifestError(f"{weights_path}: unexpected arrays {extra}")
            weights = []
            for index in range(count):
                weight = np.asarray(data[f"W{index}"], dtype=np.float32)
                bias = np.asarray(data[f"b{index}"], dtype=np.float32)
                out_size, in_size = layers[index + 1], layers[index]
                if weight.shape != (out_size, in_size):
                    raise ManifestError(f"{weights_path}: W{index} shape {weight.shape} != expected "
                                        f"{(out_size, in_size)} from network.layers {layers}")
                if bias.shape != (out_size,):
                    raise ManifestError(f"{weights_path}: b{index} shape {bias.shape} != expected {(out_size,)}")
                if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
                    raise ManifestError(f"{weights_path}: W{index}/b{index} contain non-finite values")
                weights.append((weight, bias))
        return cls(manifest, weights, directory, estimator, estimation_dir)

    @classmethod
    def save(cls, directory: str | Path, manifest: dict,
             weights: list[tuple[np.ndarray, np.ndarray]], estimator: dict | None = None) -> "PolicyBundle":
        directory = Path(directory)
        validate_manifest(manifest)
        layers = manifest["network"]["layers"]
        count = len(layers) - 1
        if len(weights) != count:
            raise ManifestError(f"expected {count} weight layers for layers {layers}, got {len(weights)}")
        arrays = {}
        for index, (weight, bias) in enumerate(weights):
            weight = np.asarray(weight, dtype=np.float32)
            bias = np.asarray(bias, dtype=np.float32)
            out_size, in_size = layers[index + 1], layers[index]
            if weight.shape != (out_size, in_size) or bias.shape != (out_size,):
                raise ManifestError(f"layer {index}: weight {weight.shape}/bias {bias.shape} != "
                                    f"{(out_size, in_size)}/{(out_size,)}")
            arrays[f"W{index}"], arrays[f"b{index}"] = weight, bias
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "policy.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        np.savez(directory / "actor.npz", **arrays)
        estimation_dir = None
        if estimator is not None:
            (directory / ESTIMATOR_FILE).write_text(json.dumps(estimator, indent=2) + "\n", encoding="utf-8")
            estimation_dir = directory / estimator["code"]["directory"]
        return cls(manifest, list(weights), directory, estimator, estimation_dir)
