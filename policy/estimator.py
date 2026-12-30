"""Ball-estimator policies: the training scene's shared EKF run on wrist-camera detections.

A ``joint_delta_ekf_v1`` policy reads the shared estimator's outputs (``ball.estimated_on_blade`` with
its history, ``estimated_velocity_blade``, ``estimated_std``, ``estimated_age``) instead of the ball
position and a finite-difference velocity. The bundle carries:

- ``estimator.json``: the scene's ``estimators.<entity>`` settings (process, noise covariance, EKF
  parameters, measurement height), the feature scales and the estimation source hashes;
- ``estimation/``: a copy of the training workspace's ``shared/estimation`` package (torch only). It is
  the single implementation: training builds ``BallEstimator`` from it in ``EstimatorRuntime``; this
  module imports the bundle copy under a private module name after checking every file's sha256 and
  builds the estimator with the package's own ``ball_estimator_from_scene``.

``EkfJointDeltaController`` feeds each new wrist detection (``on_blade_m`` in the deploy blade frame)
at its capture time (``now - image_age``) together with the modelled blade pose
``T_world_control @ T_control_blade`` (station encoders + the deploy mount), predicts to the decision
time and builds the 39-value feature vector with the same torch operations as the training
``features()``. Torch is imported only here (CPU, one row).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

from .bundle import ManifestError, PolicyBundle, is_ekf
from .controller import JointDeltaController

ESTIMATOR_FORMAT = "ball_estimator_v1"
SPEC_KEYS = ("format", "entity", "frame", "process", "measurement_source", "measurement_height", "noise",
             "measurement", "ekf", "camera_in_blade", "seed", "estimate_history", "decision_dt_s", "code")
OPTIONAL_SPEC_KEYS = ("mount", "provenance")
CODE_KEYS = ("directory", "files")
OPTIONAL_CODE_KEYS = ("source", "workspace_commit", "modified_after_training_start")
REQUIRED_CODE_FILES = ("__init__.py", "api.py", "ball_adapter.py", "engine.py", "measurement.py", "models.py")
DEFAULT_MAX_BLIND_S = 0.1          # coast through missed detections only this long (training: glitches <= 0.1 s)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_hashes(directory: Path) -> dict[str, str]:
    """``{file name: sha256}`` of the estimation package's ``*.py`` files (sorted)."""
    return {path.name: sha256_file(path) for path in sorted(Path(directory).glob("*.py"))}


def load_estimator_spec(path: str | Path) -> dict:
    """Read and validate ``estimator.json``; raises ``ManifestError`` with the offending key."""
    path = Path(path)
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ManifestError(f"{path}: invalid JSON: {error}") from error
    return validate_estimator_spec(spec, str(path))


def validate_estimator_spec(spec, where: str = "estimator") -> dict:
    if not isinstance(spec, dict):
        raise ManifestError(f"{where}: must be a JSON object")
    missing = sorted(set(SPEC_KEYS) - set(spec))
    extra = sorted(set(spec) - set(SPEC_KEYS) - set(OPTIONAL_SPEC_KEYS))
    if missing or extra:
        raise ManifestError(f"{where}: missing keys {missing}, unknown keys {extra}")
    if spec["format"] != ESTIMATOR_FORMAT:
        raise ManifestError(f"{where}.format must be {ESTIMATOR_FORMAT!r}, got {spec['format']!r}")
    for key in ("entity", "frame", "process", "measurement_source", "measurement_height"):
        if not isinstance(spec[key], str) or not spec[key]:
            raise ManifestError(f"{where}.{key} must be a non-empty string")
    if spec["measurement_height"] not in ("free", "plane"):
        raise ManifestError(f"{where}.measurement_height must be 'free' or 'plane'")
    for key in ("noise", "measurement"):
        if spec[key] is not None and not isinstance(spec[key], dict):
            raise ManifestError(f"{where}.{key} must be an object or null")
    if spec["noise"] is None and spec["measurement"] is None:
        raise ManifestError(f"{where}: needs noise or measurement (the measurement covariance)")
    if not isinstance(spec["ekf"], dict):
        raise ManifestError(f"{where}.ekf must be an object")
    history = spec["estimate_history"]
    if isinstance(history, bool) or not isinstance(history, int) or history < 1:
        raise ManifestError(f"{where}.estimate_history must be a positive integer")
    dt = spec["decision_dt_s"]
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ManifestError(f"{where}.decision_dt_s must be > 0")
    code = spec["code"]
    if not isinstance(code, dict):
        raise ManifestError(f"{where}.code must be an object")
    missing = sorted(set(CODE_KEYS) - set(code))
    extra = sorted(set(code) - set(CODE_KEYS) - set(OPTIONAL_CODE_KEYS))
    if missing or extra:
        raise ManifestError(f"{where}.code: missing keys {missing}, unknown keys {extra}")
    files = code["files"]
    if not isinstance(files, dict) or any(name not in files for name in REQUIRED_CODE_FILES):
        raise ManifestError(f"{where}.code.files must list sha256 hashes for {list(REQUIRED_CODE_FILES)}")
    directory = code["directory"]
    if not isinstance(directory, str) or not directory or Path(directory).is_absolute() or ".." in Path(directory).parts:
        raise ManifestError(f"{where}.code.directory must be a relative directory inside the bundle")
    return spec


def verify_code(directory: Path, files: dict[str, str]) -> None:
    """Every recorded file must exist with its sha256, and no other ``*.py`` file may be present."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ManifestError(f"estimation source {directory} does not exist")
    actual = code_hashes(directory)
    extra = sorted(set(actual) - set(files))
    missing = sorted(set(files) - set(actual))
    changed = sorted(name for name in set(files) & set(actual) if actual[name] != files[name])
    if extra or missing or changed:
        raise ManifestError(f"estimation source {directory} does not match estimator.json: changed {changed}, "
                            f"missing {missing}, unexpected {extra}")


def import_estimation(directory: Path, files: dict[str, str]):
    """Import the hash-checked estimation package from ``directory`` under a private name."""
    verify_code(directory, files)
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]
    name = f"_rtk_estimation_{digest}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(directory) / "__init__.py",
                                                  submodule_search_locations=[str(directory)])
    if spec is None or spec.loader is None:
        raise ManifestError(f"cannot import the estimation package from {directory}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        importlib.import_module(f"{name}.ball_adapter")
    except Exception:
        for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
            del sys.modules[key]
        raise
    return module


def build_estimator(spec: dict, estimation_dir: Path):
    """The robot-side ``BallEstimator`` (one row, torch CPU float32) for ``spec``, as training configures it.

    Training (``EstimatorRuntime``) builds ``BallEstimatorConfig(process, measurement, noise, ekf,
    camera_in_blade, seed, measurement_height)`` with ``dt`` = the policy period. Robot measurements are
    never generated, so the package's ``ball_estimator_from_scene`` drops the generator and keeps its
    covariance (``noise``, else ``measurement``): the same R, gate and process model as training.
    """
    import torch

    package = import_estimation(estimation_dir, spec["code"]["files"])
    adapter = sys.modules[f"{package.__name__}.ball_adapter"]
    scene = {"estimators": {spec["entity"]: {
        "process": spec["process"], "noise": spec["noise"], "measurement": spec["measurement"],
        "ekf": dict(spec["ekf"]), "camera_in_blade": spec["camera_in_blade"],
        "measurement_height": spec["measurement_height"]}}}
    return adapter.ball_estimator_from_scene(scene, spec["entity"], rows=1, dt=float(spec["decision_dt_s"]),
                                             device="cpu", dtype=torch.float32)


def quaternion_wxyz(rotation) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion (w, x, y, z) with w >= 0."""
    m = np.asarray(rotation, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


class EkfJointDeltaController(JointDeltaController):
    """Joint-delta controller whose ball inputs come from the bundle's shared EKF.

    ``T_control_blade``: 4x4 modelled blade pose in the station's control frame (the deploy mount:
    ``tcp_camera @ T_camera_blade``), so the contact plane is ``state["T_world_control"] @ T_control_blade``
    and detections (``on_blade_m``) are already in that blade frame. The station world frame must have
    +z up (the EKF's gravity is world -z, as in the simulator).

    ``step(state, frame_t, detection, now=, image_age_s=)``: ``now`` is the decision time (seconds, any
    monotonic clock; default ``state["t"]``) and ``image_age_s`` the age of the frame at ``now``
    (default 0, as in training where the measurement is taken at the decision). The estimator advances
    by the measured tick interval (``decision_dt_s`` when it is outside 1 ms..0.2 s).
    """

    def __init__(self, bundle: PolicyBundle, lower, upper, shift=None, *, T_control_blade,
                 max_blind_s: float = DEFAULT_MAX_BLIND_S):
        if not is_ekf(bundle.manifest) or bundle.estimator is None or bundle.estimation_dir is None:
            raise ValueError("EkfJointDeltaController needs a joint_delta_ekf_v1 bundle with estimator.json")
        import torch

        self.torch = torch
        self.estimator = None
        self.spec = bundle.estimator
        if not math.isclose(float(self.spec["decision_dt_s"]), bundle.decision_dt_s, rel_tol=1e-9):
            raise ValueError("estimator.json decision_dt_s does not match the policy decision_dt_s")
        if int(self.spec["estimate_history"]) != int(bundle.observation["estimate_history"]):
            raise ValueError("estimator.json estimate_history does not match the policy observation")
        self.T_control_blade = np.asarray(T_control_blade, float)
        if self.T_control_blade.shape != (4, 4) or not np.isfinite(self.T_control_blade).all():
            raise ValueError("T_control_blade must be a finite 4x4 matrix")
        self.max_blind_s = float(max_blind_s)
        # Rotation from the station world to a gravity-aligned one (robot base not level); None: level.
        self.R_level = None
        observation = bundle.observation
        self.ball_radius_scale = float(observation["blade_radius_m"])
        self.std_scale = float(observation.get("std_scale_m", 1.0))
        self.age_scale = float(observation.get("age_scale_s", 1.0))
        self.age_max = float(observation.get("age_max_s", 1.0))
        self.estimate_history = int(observation["estimate_history"])
        super().__init__(bundle, lower, upper, shift)
        self.estimator = build_estimator(self.spec, bundle.estimation_dir)
        self.reset()

    def reset(self) -> None:
        super().reset()
        if self.estimator is None:
            return
        self.estimator.reset(None, time=0.0)
        self.last_now = None
        self.last_measured_frame = None
        self.restart_track()

    def restart_track(self) -> None:
        """Start a new estimate window: the integral and its time restart (training: the episode start)."""
        torch = self.torch
        self.window = torch.zeros(1, self.estimate_history, 3, dtype=torch.float32)
        self.window_count = 0
        self.window_steps = 0

    def disarm(self) -> None:
        super().disarm()
        if self.estimator is not None:
            self.restart_track()

    def blade_pose(self, state: dict) -> tuple[np.ndarray, np.ndarray]:
        """Modelled blade (position, wxyz) in the station world frame from ``T_world_control``."""
        if "T_world_control" not in state:
            raise ValueError("the station state has no T_world_control (needed for the EKF contact plane)")
        pose = np.asarray(state["T_world_control"], float) @ self.T_control_blade
        if self.R_level is not None:
            pose[:3] = self.R_level @ pose[:3]
        return pose[:3, 3].copy(), quaternion_wxyz(pose[:3, :3])

    def _push(self, on_blade):
        """HistoryWindow.push for one row: the first frame of a track fills the whole window."""
        torch = self.torch
        frame = on_blade.to(torch.float32).reshape(1, 1, 3)
        if self.window_count == 0:
            self.window = frame.expand(1, self.estimate_history, 3).clone()
        else:
            self.window = torch.cat((self.window[:, 1:], frame), dim=1)
        self.window_count = min(self.window_count + 1, self.estimate_history)

    def features(self, estimate, q_policy: np.ndarray, steps: int):
        """The training ``features()`` for one row, same torch float32 operations and order.

        ``q_policy``: joints in policy space (``q - shift``); ``steps``: decisions since the track start
        (training: ``simulation.time / DECISION_DT``).
        """
        torch = self.torch
        blade_radius = self.ball_radius_scale
        on_blade = self.window
        position = on_blade[:, -1, :2] / blade_radius
        velocity = estimate.velocity_blade[:, :2] / self.velocity_scale
        std = estimate.std_blade[:, :2] / self.std_scale
        age = estimate.age.unsqueeze(-1).clamp(max=self.age_max) / self.age_scale
        joint_position = torch.tensor(q_policy[None], dtype=torch.float32)
        joints = (joint_position - joint_position.new_tensor(self.home.tolist())) / self.joint_scale
        joint_velocity = torch.tensor(self.qd[None], dtype=torch.float32) * self.joint_velocity_scale
        history = torch.tensor(self.history_block()[None], dtype=torch.float32)
        parts = [position, velocity, std, age, joints, joint_velocity, history]
        if self.integral_tau > 0:
            elapsed = torch.tensor([[steps * self.dt]], dtype=torch.float32)
            parts.append(leaky_integral(on_blade[:, :, :2] / blade_radius, elapsed, self.dt, self.integral_tau))
        return torch.cat(parts, -1)[0].numpy().astype(np.float32)

    def step(self, state: dict, frame_t: float, detection: dict, *, now: float | None = None,
             image_age_s: float | None = None) -> dict:
        torch = self.torch
        q = self.update_joint_velocity(state)
        record = {"q": q.tolist(), "frame_t": frame_t, "ball": detection, "would_command": None}
        now = float(state["t"]) if now is None else float(now)
        dt = self.dt if self.last_now is None else now - self.last_now
        if not 1e-3 <= dt <= 0.2:
            record["estimator_dt_fallback"] = dt
            dt = self.dt
        self.last_now = now
        position, orientation = self.blade_pose(state)
        measurement = None
        if detection.get("status") == "seen" and frame_t != self.last_measured_frame:
            self.last_measured_frame = frame_t
            age = 0.0 if image_age_s is None else float(image_age_s)
            stamp = self.estimator.estimator.clock + dt - age
            measurement = {"value": torch.tensor([detection["on_blade_m"]], dtype=torch.float32),
                           "timestamp": stamp}
            record["measurement_age_s"] = age
        estimate = self.estimator.step(dt, torch.tensor(position[None], dtype=torch.float32),
                                       torch.tensor(orientation[None], dtype=torch.float32),
                                       measurement=measurement)
        initialized = bool(estimate.estimate.initialized[0])
        visible = bool(estimate.visible[0])
        age_now = float(estimate.age[0])
        record["ekf"] = {"on_blade_m": estimate.on_blade[0].tolist(),
                         "velocity_blade_m_s": estimate.velocity_blade[0].tolist(),
                         "std_blade_m": estimate.std_blade[0].tolist(), "age_s": age_now,
                         "initialized": initialized, "visible": visible, "fused": measurement is not None,
                         "accepted": bool(estimate.estimate.accepted[0]),
                         "rejected": bool(estimate.estimate.rejected[0])}
        if not (initialized and visible and age_now <= self.max_blind_s):
            record["blocked"] = ("ball_" + detection.get("status", "not_seen")
                                 if detection.get("status") != "seen" else "ball_estimate_rejected")
            return record
        self._push(estimate.on_blade)
        steps = self.window_steps
        self.window_steps = steps + 1
        record["ball_filtered_m"] = estimate.on_blade[0].tolist()
        obs = self.features(estimate, q - self.shift, steps)
        return self.decide(obs, q, record)


def leaky_integral(position, elapsed, decision_dt: float, tau: float):
    """Training ``policy.leaky_integral``: [B, T, 2] positions and [B, 1] seconds since the track start
    -> [B, 2], so101's IIR from zero unrolled over the window (frames before the start count 0)."""
    import torch

    k = decision_dt / tau
    count = position.shape[1]
    age = torch.arange(count - 1, -1, -1, device=position.device, dtype=position.dtype)
    since = torch.round(elapsed.to(position.dtype) / decision_dt)
    weights = k * (1 - k) ** age[None] * (age[None] <= since)
    return (position * weights[:, :, None]).sum(1)
