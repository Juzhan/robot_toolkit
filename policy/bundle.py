"""Policy bundle: a directory with ``policy.json`` (manifest) and ``actor.npz`` (tanh MLP weights).

Pure NumPy inference so a lightweight machine can run a trained joint-delta policy without torch.
The manifest describes the observation layout the network was trained on. A bundle directory is
either the optional cache written by ``rtk policy export`` on a machine without torch, or a legacy
so101-format export; the primary source is the training checkpoint itself (see ``policy.source``).

Two observation formats exist: ``joint_delta_v1`` (ball position + finite-difference velocity) and
``joint_delta_ekf_v1`` (the shared ball EKF's position, velocity, standard deviation and age). An EKF
bundle also holds ``estimator.json`` (the training scene's estimator settings) and ``estimation/``
(the training estimator source, hash-checked); see ``policy.estimator``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

FORMAT = "joint_delta_v1"
FORMAT_EKF = "joint_delta_ekf_v1"
FORMATS = (FORMAT, FORMAT_EKF)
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
ACTION_KEYS = ("step_rad", "ema", "max_offset_rad")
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
    return manifest.get("format") == FORMAT_EKF


def observation_dim(manifest: dict) -> int:
    """Length of the observation vector implied by ``format``, ``joint_count`` and ``observation``."""
    n = manifest["joint_count"]
    obs = manifest["observation"]
    history = obs["action_history"]
    dim = (7 if is_ekf(manifest) else 4) + 2 * n + history * n
    if float(obs["integral_tau_s"]) > 0:
        dim += 2
    return dim


def observation_layout(manifest: dict) -> list[tuple[str, int]]:
    """Ordered ``(name, size)`` blocks of the observation vector."""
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


def validate_manifest(manifest, *, require_network: bool = True, require_source: bool = True) -> dict:
    """Validate a manifest strictly; raises ``ManifestError`` with the offending path."""
    manifest = _require_mapping(manifest, "manifest")
    required = list(TOP_KEYS if require_network else TEMPLATE_KEYS)
    optional = [] if require_network else ["network", "source"]
    if not require_source:
        required = [key for key in required if key != "source"]
        optional = [key for key in optional if key != "source"]
    _require_keys(manifest, required, "manifest", optional=optional)
    if manifest["format"] not in FORMATS:
        raise ManifestError(f"manifest.format must be one of {list(FORMATS)}, got {manifest['format']!r}")
    ekf = is_ekf(manifest)
    if not isinstance(manifest["robot"], str) or not manifest["robot"]:
        raise ManifestError("manifest.robot must be a non-empty string")
    n = _integer(manifest["joint_count"], "manifest.joint_count")
    if n < 1:
        raise ManifestError(f"manifest.joint_count must be >= 1, got {n}")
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

    obs = _require_mapping(manifest["observation"], "manifest.observation")
    _require_keys(obs, OBSERVATION_KEYS_EKF if ekf else OBSERVATION_KEYS, "manifest.observation")
    positive = ["blade_radius_m", "ball_radius_m", "velocity_scale", "joint_scale", "joint_velocity_scale"]
    if ekf:
        positive += ["std_scale_m", "age_scale_s", "age_max_s"]
        estimate_history = _integer(obs["estimate_history"], "manifest.observation.estimate_history")
        if estimate_history < 1:
            raise ManifestError(f"manifest.observation.estimate_history must be >= 1, got {estimate_history}")
    for key in positive:
        if _number(obs[key], f"manifest.observation.{key}") <= 0:
            raise ManifestError(f"manifest.observation.{key} must be > 0, got {obs[key]!r}")
    for key in (("joint_velocity_smoothing",) if ekf else ("fd_alpha", "joint_velocity_smoothing")):
        value = _number(obs[key], f"manifest.observation.{key}")
        if not 0.0 <= value <= 1.0:
            raise ManifestError(f"manifest.observation.{key} must be in [0, 1], got {value}")
    history = _integer(obs["action_history"], "manifest.observation.action_history")
    if history < 1:
        raise ManifestError(f"manifest.observation.action_history must be >= 1, got {history}")
    if _number(obs["integral_tau_s"], "manifest.observation.integral_tau_s") < 0:
        raise ManifestError("manifest.observation.integral_tau_s must be >= 0 (0 disables the integral input)")

    action = _require_mapping(manifest["action"], "manifest.action")
    _require_keys(action, ACTION_KEYS, "manifest.action")
    if _number(action["step_rad"], "manifest.action.step_rad") <= 0:
        raise ManifestError(f"manifest.action.step_rad must be > 0, got {action['step_rad']!r}")
    ema = _number(action["ema"], "manifest.action.ema")
    if not 0.0 < ema <= 1.0:
        raise ManifestError(f"manifest.action.ema must be in (0, 1], got {ema}")
    if _number(action["max_offset_rad"], "manifest.action.max_offset_rad") <= 0:
        raise ManifestError("manifest.action.max_offset_rad must be > 0")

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
