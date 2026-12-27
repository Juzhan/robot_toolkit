"""Ball-estimator (EKF) policy deployment: export, bundle checks, and equivalence with the training path.

The equivalence test runs the training side exactly as RLinf does (``EstimatorRuntime`` fed by the
observation-noise detection in the world frame, ``HistoryWindow`` histories, the project's
``features()``/``Policy``/``decode_action``, the framework's action EMA) next to the robot runner's
``EkfJointDeltaController`` on one synthetic measurement/joint sequence. It needs the training workspace
(``RLINF_WORKSPACE``, default ``/home/jz/ws/rlinf-workspace``) with ``projects/my_scene_ur5_joint0_ekf``
and is skipped elsewhere. CPU only.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from robot_toolkit.policy.bundle import ManifestError, PolicyBundle  # noqa: E402
from robot_toolkit.policy.estimator import EkfJointDeltaController, code_hashes, quaternion_wxyz  # noqa: E402
from robot_toolkit.policy.export import export_checkpoint  # noqa: E402
from robot_toolkit.policy.source import SnapshotError, derive_spec, load_policy  # noqa: E402

RLINF = Path(os.environ.get("RLINF_WORKSPACE", "/home/jz/ws/rlinf-workspace"))
PROJECT_NAME = "my_scene_ur5_joint0_ekf"
PROJECT = RLINF / "projects" / PROJECT_NAME
ESTIMATION = RLINF / "shared" / "estimation"
REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not (PROJECT / "policy.py").is_file() or not (ESTIMATION / "ball_adapter.py").is_file(),
                                reason="needs the rlinf training workspace with my_scene_ur5_joint0_ekf")

DT = 1.0 / 30.0


def _training():
    """The project's policy module and the shared runtime pieces, imported from the training workspace."""
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    policy = importlib.import_module(f"projects.{PROJECT_NAME}.policy")
    observation = importlib.import_module(f"projects.{PROJECT_NAME}.observation")
    estimators = importlib.import_module("shared.assembly.estimators")
    history = importlib.import_module("shared.assembly.history")
    return policy, observation, estimators, history


def _make_run(tmp_path, seed=0):
    """A run directory like RLinf writes (snapshot + checkpoint) with a randomly initialised actor of the
    project's exact architecture (output layer re-drawn so the actions are not ~0)."""
    policy, *_ = _training()
    run = tmp_path / "run"
    experiment = run / "snapshot" / "source" / "_experiment_test"
    experiment.mkdir(parents=True)
    for name in ("__init__.py", "paddle.py", "policy.py", "observation.py", "scene.yaml", "task.py", "train.yaml"):
        shutil.copy2(PROJECT / name, experiment / name)
    (run / "snapshot" / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "project": PROJECT_NAME,
        "original_project": str(PROJECT), "package": "_experiment_test"}))
    torch.manual_seed(seed)

    class Config:
        hidden_dims = [256, 256]

    model = policy.Policy(Config())
    with torch.no_grad():
        model.net(torch.zeros(1, 39))
        model.value_head(torch.zeros(1, 49))
        last = model.net[-1]
        torch.nn.init.orthogonal_(last.weight, 0.3)
        last.bias.uniform_(-0.1, 0.1)
    weights = run / PROJECT_NAME / "checkpoints" / "global_step_50" / "actor" / "model_state_dict"
    weights.mkdir(parents=True)
    torch.save({f"model.{key}": value for key, value in model.state_dict().items()}, weights / "full_weights.pt")
    return run, weights.parents[1], model


def test_export_ekf_bundle_and_hash_checks(tmp_path):
    run, checkpoint, _ = _make_run(tmp_path)
    spec, _, _ = derive_spec(checkpoint)
    assert spec["format"] == "joint_delta_ekf_v1"
    assert spec["observation"]["estimate_history"] == 300 and spec["action"]["ema"] == 0.5
    out = tmp_path / "bundle"
    bundle = export_checkpoint(checkpoint, out)
    assert bundle.layers == [39, 256, 256, 6]
    assert bundle.describe_obs().startswith("39 = ")
    for name in ("policy.json", "actor.npz", "estimator.json", "SOURCE.txt", "checkpoint/full_weights.pt",
                 "checkpoint/full_weights.sha256", "snapshot/manifest.json",
                 "snapshot/source/_experiment_test/scene.yaml", "estimation/ball_adapter.py"):
        assert (out / name).is_file(), name
    digest = (out / "checkpoint" / "full_weights.sha256").read_text().split()[0]
    assert digest == bundle.manifest["source"]["weights_sha256"]
    estimator = json.loads((out / "estimator.json").read_text())
    scene = yaml.safe_load((PROJECT / "scene.yaml").read_text())["estimators"]["ball"]
    for key in ("frame", "process", "measurement_source", "measurement_height", "noise", "ekf"):
        assert estimator[key] == scene[key], key
    # Single source: the bundle's estimator code is byte-identical to the training workspace's.
    assert estimator["code"]["files"] == code_hashes(ESTIMATION) == code_hashes(out / "estimation")
    assert estimator["code"]["modified_after_training_start"] == []
    with pytest.raises(FileExistsError):
        export_checkpoint(checkpoint, out)
    # A changed estimator file or a missing estimator.json is refused.
    path = out / "estimation" / "models.py"
    path.write_text(path.read_text() + "\n# edited\n")
    with pytest.raises(ManifestError, match="changed"):
        PolicyBundle.load(out)
    shutil.copy2(ESTIMATION / "models.py", path)
    assert PolicyBundle.load(out).estimator is not None
    (out / "estimator.json").rename(out / "estimator.moved")
    with pytest.raises(ManifestError, match="estimator.json"):
        PolicyBundle.load(out)


def test_estimation_changed_after_training_start_is_refused(tmp_path):
    run, checkpoint, _ = _make_run(tmp_path)
    manifest = run / "snapshot" / "manifest.json"
    data = json.loads(manifest.read_text())
    data["created_at"] = "2000-01-01T00:00:00+00:00"
    manifest.write_text(json.dumps(data))
    with pytest.raises(SnapshotError, match="changed after the training run started"):
        load_policy(checkpoint=checkpoint)
    bundle = load_policy(checkpoint=checkpoint, allow_estimation_change=True)
    assert bundle.estimator["code"]["modified_after_training_start"]


def _rotation(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _sequence(steps, T_control_blade, home, shift, seed=1):
    """Synthetic decisions: joints near HOME (+ shift), a slowly tilting blade, a rolling ball with noise
    and one 4 cm glitch; each item is (state, detection, q_policy)."""
    rng = np.random.default_rng(seed)
    items = []
    for k in range(steps):
        t = k * DT
        q_policy = np.asarray(home) + 0.05 * np.sin(0.7 * t + np.arange(6))
        blade = np.eye(4)
        blade[:3, :3] = _rotation(0.03 * math.sin(1.3 * t), -0.02 * math.cos(0.9 * t), 0.4)
        blade[:3, 3] = [0.10 + 0.01 * math.sin(t), 0.05, 0.20 + 0.005 * math.cos(2 * t)]
        T_world_control = blade @ np.linalg.inv(T_control_blade)
        ball = np.array([0.03 * math.sin(1.1 * t), -0.02 * math.cos(0.8 * t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": (q_policy + shift).tolist(), "t": 100.0 + t, "T_world_control": T_world_control.tolist()}
        items.append((state, {"status": "seen", "on_blade_m": ball.tolist()}, q_policy))
    return items


def test_runner_features_and_actions_match_training_path(tmp_path):
    policy, observation, estimators, history = _training()
    run, checkpoint, model = _make_run(tmp_path, seed=3)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle")
    deploy = json.loads((REPO / "configs" / "policy" / "ur5e_pingpong.json").read_text())
    shift = np.asarray(deploy["home_shift_rad"], float)
    T_control_blade = np.asarray(deploy["T_tcp_blade"], float)
    lower, upper = np.full(6, -2 * math.pi), np.full(6, 2 * math.pi)
    controller = EkfJointDeltaController(bundle, lower, upper, shift, T_control_blade=T_control_blade)
    controller.reset()

    scene = yaml.safe_load((PROJECT / "scene.yaml").read_text())
    runtime = estimators.EstimatorRuntime(estimators.estimator_declarations(scene), 1, "cpu", torch.float32, DT)
    runtime.reset()
    window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    actions = history.HistoryWindow(torch.zeros(1, 6), policy.ACTION_HISTORY)
    output = torch.zeros(1, 6)
    previous = None
    ema = bundle.action["ema"]
    limits = torch.tensor([[[-2 * math.pi, 2 * math.pi]] * 6])
    worst = {"features": 0.0, "raw": 0.0, "target": 0.0}
    steps = 150
    for k, (state, detection, q_policy) in enumerate(_sequence(steps, T_control_blade, bundle.home_rad, shift)):
        record = controller.step(state, 100.0 + k * DT, detection, now=k * DT, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")

        # Training path: the sensor reading in the world frame, converted to the modelled frame by the runtime.
        blade = np.asarray(state["T_world_control"]) @ T_control_blade
        measured = blade[:3, :3] @ np.asarray(detection["on_blade_m"]) + blade[:3, 3]
        orientation = quaternion_wxyz(blade[:3, :3])
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        window.push(runtime.read("ball", "estimated_on_blade"))
        actions.push(output)
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "ball.estimated_std": runtime.read("ball", "estimated_std"),
            "ball.estimated_age": runtime.read("ball", "estimated_age"),
            "ur5.joint_position": torch.tensor(q_policy[None], dtype=torch.float32),
            # The robot estimates joint velocity from encoder differences; training reads it from the simulator.
            "ur5.joint_velocity": torch.tensor(controller.qd[None], dtype=torch.float32),
            "ur5.joint_limits": limits,
            "policy.output": actions.buffer,
            "simulation.time": torch.tensor([[k * DT]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = ema * raw + (1.0 - ema) * output
            if previous is None:
                previous = torch.tensor(q_policy[None], dtype=torch.float32)
            target = policy.decode_action(output, obs, {"ur5": previous})["ur5"]
            previous = target
        assert features.shape == (1, 39)
        assert float(raw.abs().max()) < 1.0  # inside the clip, so clip-then-EMA equals training's EMA-then-clip
        worst["features"] = max(worst["features"], float(np.abs(np.asarray(record["features"]) - features[0].numpy()).max()))
        runner_raw = bundle.forward(np.asarray(record["features"], np.float32))
        worst["raw"] = max(worst["raw"], float(np.abs(runner_raw - raw[0].numpy()).max()))
        worst["target"] = max(worst["target"], float(np.abs(np.asarray(record["would_command"]) - shift
                                                            - target[0].numpy()).max()))
    print("max |runner - training|:", worst)
    assert worst["features"] < 2e-6 and worst["raw"] < 2e-6 and worst["target"] < 2e-6


def test_measurement_timestamp_uses_image_age(tmp_path):
    """A delayed frame is fused at its capture time: the estimate differs from fusing it as current."""
    _, checkpoint, _ = _make_run(tmp_path)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle")
    T_control_blade = np.eye(4)
    controllers = [EkfJointDeltaController(bundle, np.full(6, -7.0), np.full(6, 7.0),
                                           T_control_blade=T_control_blade) for _ in range(2)]
    for k, (state, detection, _) in enumerate(_sequence(30, T_control_blade, bundle.home_rad, np.zeros(6))):
        records = [controller.step(state, k, detection, now=k * DT, image_age_s=age)
                   for controller, age in zip(controllers, (0.0, 0.05))]
    assert records[1]["measurement_age_s"] == 0.05
    assert records[1]["ekf"]["age_s"] == pytest.approx(0.05, abs=1e-5)
    assert records[0]["ekf"]["age_s"] == pytest.approx(0.0, abs=1e-5)
    assert records[0]["features"] != records[1]["features"]


# --------------------------------------------------------------------------- runner dry run
class FakeEkfStation:
    """Read-only station: joint state with ``T_world_control``, a rendered wrist frame; refuses motion."""

    def __init__(self, K, T_camera_blade, T_control_blade, ball, home):
        self.K, self.T, self.ball = K, T_camera_blade, ball
        self.q = np.asarray(home, float)
        self.T_world_control = np.eye(4) @ np.linalg.inv(T_control_blade)
        self.T_world_control[:3, 3] += [0.4, 0.1, 0.5]
        self.calls = []

    def call(self, method, *args, **kwargs):
        self.calls.append(method)
        if method == "station.status":
            return {"execute": True, "blocked": None}
        if method == "station.joint_limits":
            return {"lower": [-6.28] * 6, "upper": [6.28] * 6, "margin_rad": 0.05}
        if method == "station.capture":
            import cv2

            rgb = np.zeros((480, 640, 3), np.uint8)
            camera = self.T @ np.r_[self.ball, 1.0]
            pixel = (self.K @ camera[:3])[:2] / camera[2]
            colour = cv2.cvtColor(np.uint8([[[20, 220, 235]]]), cv2.COLOR_HSV2RGB)[0, 0].tolist()
            cv2.circle(rgb, (int(round(pixel[0])), int(round(pixel[1]))),
                       int(round(self.K[0, 0] * 0.02 / camera[2])), colour, -1)
            return {"wrist_camera": {"rgb": rgb, "t": time.monotonic() - 0.02, "K": self.K}}
        raise AssertionError(f"unexpected call {method}")

    def read(self):
        return {"q": self.q.tolist(), "t": time.monotonic(), "gripper_width": 0.03, "protective_stop": False,
                "fault": False, "T_world_control": self.T_world_control.tolist()}

    def servo_start(self, *args, **kwargs):
        raise AssertionError("dry run must not start the servo")

    def servo_target(self, *args, **kwargs):
        raise AssertionError("dry run must not send servo targets")


def test_runner_dry_run_with_estimator_bundle(tmp_path):
    pytest.importorskip("cv2")
    from robot_toolkit.policy.runner import DeployConfig, run

    _, checkpoint, _ = _make_run(tmp_path)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "bundle").path)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T_camera_blade = np.eye(4)
    T_camera_blade[:3, 3] = [0.0, 0.0, 0.3]
    tcp_camera = np.eye(4)
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": tcp_camera.tolist()}}}))
    deploy = DeployConfig.from_dict({
        "calibration": str(calibration), "T_tcp_blade": (tcp_camera @ T_camera_blade).tolist(),
        "mount_check": None, "gripper": {"mode": "none"}, "output_root": str(tmp_path / "runs"),
        "estimator": {"max_blind_s": 0.1},
    })
    station = FakeEkfStation(K, T_camera_blade, tcp_camera @ T_camera_blade, np.array([0.01, -0.01, 0.02]),
                             bundle.home_rad)
    summary = run(bundle, deploy, live=False, seconds=0.3, station=station, wait_ball_s=0.5, sleep=time.sleep)
    assert summary["targets_sent"] == 0 and summary["estimator"]["max_blind_s"] == 0.1
    assert set(station.calls) <= {"station.status", "station.joint_limits", "station.capture"}
    records = [json.loads(line) for line in (Path(summary["directory"]) / "run.jsonl").read_text().splitlines()]
    acted = [record for record in records if record["would_command"] is not None]
    assert acted and all(len(record["features"]) == 39 for record in acted)
    assert all(record["ekf"]["fused"] for record in acted)
    assert all(0.0 <= record["measurement_age_s"] <= 0.3 for record in acted)
    assert np.allclose(acted[-1]["ekf"]["on_blade_m"][:2], [0.01, -0.01], atol=0.004)
