"""juggle_nb deployment (26-feature joint_only_ball3d layout, hybrid EKF): export and parity with training.

The parity tests run the training project's own ``features()``, ``TargetIntegrator``, ``decode_action`` and
the shared hybrid ball EKF next to the robot runner's ``ToolSpaceEkfController`` on synthetic bouncing
measurements, for the same decision sequence (including resets and missed frames). They need the training
workspace (``RLINF_WORKSPACE``) with ``projects/my_scene_real_so101_juggle_nb`` and are skipped elsewhere.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
cv2 = pytest.importorskip("cv2")

from robot_toolkit.policy.bundle import (ManifestError, PolicyBundle, observation_dim,  # noqa: E402
                                         observation_layout, validate_manifest)
from robot_toolkit.policy.estimator import build_estimator, code_hashes, quaternion_wxyz  # noqa: E402
from robot_toolkit.policy.export import export_checkpoint  # noqa: E402
from robot_toolkit.policy.source import SnapshotError, derive_estimator, derive_spec  # noqa: E402
from robot_toolkit.policy.toolspace import ToolSpaceEkfController  # noqa: E402

RLINF = Path(os.environ.get("RLINF_WORKSPACE", "/home/jz/ws/rlinf-workspace"))
PROJECT_NAME = "my_scene_real_so101_juggle_nb"
STEP15_PROJECT_NAME = "my_scene_real_so101_juggle_nb_step15"
ABS_PROJECT_NAME = "my_scene_real_so101_juggle_nb_abs"
PROJECT = RLINF / "projects" / PROJECT_NAME
ESTIMATION = RLINF / "shared" / "estimation"
pytestmark = pytest.mark.skipif(
    not (PROJECT / "policy.py").is_file() or not (ESTIMATION / "ball_adapter.py").is_file(),
    reason="needs the rlinf training workspace with my_scene_real_so101_juggle_nb")

DT = 1.0 / 30.0
PROJECT_FILES = ("__init__.py", "paddle.py", "policy.py", "observation.py", "kinematics.py", "scene.yaml",
                 "task.py", "train.yaml")
EXPECTED_OBS = (
    "26 = ekf_on_blade[uw]/blade_radius (2) + ekf_on_blade[h-r]/height_scale (1) + "
    "ekf_velocity_blade[uw]/velocity_scale (2) + ekf_velocity_blade[h]/vertical_velocity_scale (1) + "
    "joint_target_offset/joint_scale (6) + leaky_integral (2) + joint_offset/joint_scale (6) + "
    "qd*joint_velocity_scale (6)")


def _training(project=PROJECT_NAME):
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    policy = importlib.import_module(f"projects.{project}.policy")
    observation = importlib.import_module(f"projects.{project}.observation")
    kinematics = importlib.import_module(f"projects.{project}.kinematics")
    estimators = importlib.import_module("shared.assembly.estimators")
    history = importlib.import_module("shared.assembly.history")
    return policy, observation, kinematics, estimators, history


def _make_run(tmp_path, seed=0, hidden=32, obs_dim=26, out_gain=0.01, project=PROJECT_NAME):
    """A synthetic RLinf run directory with a small randomly initialised actor of the project architecture."""
    policy, *_ = _training(project)
    root = RLINF / "projects" / project
    run = tmp_path / "run"
    experiment = run / "snapshot" / "source" / "_experiment_test"
    experiment.mkdir(parents=True)
    for filename in PROJECT_FILES:
        if (root / filename).is_file():
            shutil.copy2(root / filename, experiment / filename)
    (run / "snapshot" / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "project": project,
        "original_project": str(root), "package": "_experiment_test"}))
    torch.manual_seed(seed)

    class Config:
        hidden_dims = [hidden, hidden]

    model = policy.Policy(Config())
    with torch.no_grad():
        model.net(torch.zeros(1, obs_dim))
        model.value_head(torch.zeros(1, obs_dim + 10))
        torch.nn.init.orthogonal_(model.net[-1].weight, out_gain)
        model.net[-1].bias.uniform_(-0.05, 0.05)
    weights = run / project / "checkpoints" / "global_step_50" / "actor" / "model_state_dict"
    weights.mkdir(parents=True)
    torch.save({f"model.{key}": value for key, value in model.state_dict().items()}, weights / "full_weights.pt")
    model.eval()
    return run, weights.parents[1], model


def _pose_matrix(pose):
    from robot_toolkit.policy.kinematics import quaternion_matrix

    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_matrix(np.asarray(pose[1], float)[None])[0]
    matrix[:3, 3] = np.asarray(pose[0], float)
    return matrix


def _controller(bundle, kinematics, max_blind_s=0.1):
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(kinematics.BLADE_TOOL),
                                        qd_source="finite_difference", max_blind_s=max_blind_s)
    controller.reset()
    return controller


class _BouncingBall:
    """Blade-frame ball bouncing on the face (h = ball-centre height) with lateral drift."""

    def __init__(self, rng):
        self.rng = rng
        self.u = float(rng.uniform(-0.02, 0.02))
        self.w = float(rng.uniform(-0.02, 0.02))
        self.vu = float(rng.uniform(-0.04, 0.04))
        self.vw = float(rng.uniform(-0.04, 0.04))
        self.h = float(rng.uniform(0.14, 0.26))
        self.vh = float(rng.uniform(-0.15, 0.05))
        self.bounces = 0

    def step(self):
        self.vh -= 9.81 * DT
        self.h += self.vh * DT
        self.u += self.vu * DT
        self.w += self.vw * DT
        if self.h <= 0.02 and self.vh < 0:
            self.h = 0.02
            self.vh = -0.78 * self.vh
            self.bounces += 1
        if abs(self.u) > 0.06:
            self.vu = -self.vu
        if abs(self.w) > 0.06:
            self.vw = -self.vw
        return np.array([self.u, self.w, self.h], float)


def test_juggle_bundle_export_spec_and_estimator(tmp_path):
    _, checkpoint, _ = _make_run(tmp_path)
    spec, _, experiment = derive_spec(checkpoint)
    assert spec["format"] == "tool_space_ekf_v1"
    assert spec["observation"] == {
        "blade_radius_m": 0.08, "ball_radius_m": 0.02, "velocity_scale": 0.5,
        "vertical_velocity_scale": 2.0, "height_scale_m": 0.1, "joint_scale": 0.2,
        "joint_velocity_scale": 0.1, "joint_velocity_smoothing": 0.3, "action_history": 0,
        "integral_tau_s": 1.5, "estimate_history": 360, "layout": "joint_only_ball3d",
        "joint_features": True, "target_source": "state", "joint_velocity_source": "finite_difference",
        "joint_history": 64,
    }
    assert spec["action"] == {"step_rad": 0.06, "ema": 0.5, "max_offset_rad": 0.35}
    assert observation_dim(spec) == 26
    assert observation_layout(spec) == [
        ("ekf_on_blade[uw]/blade_radius", 2), ("ekf_on_blade[h-r]/height_scale", 1),
        ("ekf_velocity_blade[uw]/velocity_scale", 2),
        ("ekf_velocity_blade[h]/vertical_velocity_scale", 1),
        ("joint_target_offset/joint_scale", 6), ("leaky_integral", 2),
        ("joint_offset/joint_scale", 6), ("qd*joint_velocity_scale", 6)]

    bundle = export_checkpoint(checkpoint, tmp_path / "bundle")
    assert bundle.layers == [26, 32, 32, 6]
    assert bundle.describe_obs() == EXPECTED_OBS
    assert bundle.manifest["observation"]["layout"] == "joint_only_ball3d"
    estimator = bundle.estimator
    assert estimator["process"] == "hybrid"
    assert estimator["measurement_height"] == "free"
    assert estimator["measurement_source"] == "observation_noise"
    scene = yaml.safe_load((PROJECT / "scene.yaml").read_text())["estimators"]["ball"]
    for key in ("frame", "process", "measurement_source", "measurement_height", "noise", "ekf"):
        assert estimator[key] == scene[key], key
    assert estimator["code"]["files"] == code_hashes(ESTIMATION) == code_hashes(bundle.estimation_dir)
    assert estimator["code"]["modified_after_training_start"] == []
    built = build_estimator(estimator, bundle.estimation_dir)
    assert type(built.estimator.process).__name__ == "HybridPointProcess"
    # The manifest is reloaded and validated from disk (hash-checked estimation copy).
    loaded = PolicyBundle.load(tmp_path / "bundle")
    assert loaded.obs_dim == 26 and loaded.estimator["process"] == "hybrid"

    # A hybrid estimator without free height / observation_noise, or another process, is refused.
    scene_text = (PROJECT / "scene.yaml").read_text()
    for replace, match in ((("measurement_height: free", "measurement_height: plane"), "measurement_height"),
                           (("measurement_source: observation_noise", "measurement_source: generator"),
                            "measurement_source"),
                           (("process: hybrid", "process: flight"), "process")):
        (experiment / "scene.yaml").write_text(scene_text.replace(replace[0], replace[1]))
        with pytest.raises(SnapshotError, match=match):
            derive_estimator(experiment, spec)
    (experiment / "scene.yaml").write_text(scene_text)


@pytest.mark.parametrize("project,step_rad", [(PROJECT_NAME, 0.06), (STEP15_PROJECT_NAME, 0.15)])
def test_juggle_features_and_targets_match_training(tmp_path, project, step_rad):
    """26 features, filtered action and decoded joint targets vs the project's sim functions (with resets)."""
    if not (RLINF / "projects" / project / "policy.py").is_file():
        pytest.skip(f"missing project {project}")
    _, checkpoint, model = _make_run(tmp_path, seed=41, project=project)
    spec, _, _ = derive_spec(checkpoint)
    assert spec["observation"]["layout"] == "joint_only_ball3d"
    assert spec["action"] == {"step_rad": step_rad, "ema": 0.5, "max_offset_rad": 0.35}
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle")
    assert bundle.obs_dim == 26
    policy, observation, kinematics, estimators, history = _training(project)
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS
    chain = piper_x_chain(kinematics.BLADE_TOOL, dtype=torch.float64)
    controller = _controller(bundle, kinematics)
    runtime = estimators.EstimatorRuntime(estimators.estimator_declarations(yaml.safe_load(
        (RLINF / "projects" / project / "scene.yaml").read_text())), 1, "cpu", torch.float32, DT)
    runtime.reset()
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    integrator = policy.TargetIntegrator()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    home = np.asarray(bundle.home_rad, float)
    ema = bundle.action["ema"]
    executor_output = torch.zeros(1, 8)
    output = torch.zeros(1, 6)
    rng = np.random.default_rng(29)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 3), (3, 6), (6, 12), (12, 14), (14, 20), (20, 26)]
    block_worst = np.zeros(len(blocks))
    resets = [0, 140, 330]
    ball = None
    episode_start = 0
    for k in range(380):
        if k in resets:
            controller.reset()
            runtime.models["ball"].reset(None, time=0.0)
            est_window.reset()
            joint_window.reset()
            output = torch.zeros_like(output)
            executor_output = torch.zeros_like(executor_output)
            episode_start = k
            episode_t = 0.0
            q = home + 0.01 * np.sin(0.3 * np.arange(6))
            ball = _BouncingBall(rng)
        else:
            episode_t = (k - episode_start) * DT
            q = home + 0.05 * np.sin(0.8 * episode_t + np.arange(6))
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        position = ball.step() + rng.normal(0.0, 0.0015, 3)
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t,
                                 {"status": "seen", "on_blade_m": position.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        chain_position, chain_rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = chain_rotation[0].numpy(), chain_position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ position + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "piper_x.joint_position": joint_window.buffer,
            "piper_x.joint_velocity": torch.tensor(controller.qd[None], dtype=torch.float32),
            "executor.output": executor_output,
            "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = ema * raw + (1.0 - ema) * output
            executor_obs = observation.ExecutorObs({
                "piper_x.joint_position": torch.tensor(q[None], dtype=torch.float32),
                "piper_x.joint_limits": limits,
                "policy.output": output,
                "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
            })
            executor_output = integrator(executor_obs)
            target = policy.decode_action(executor_output, executor_obs)["piper_x"]
        assert features.shape == (1, 26)
        assert float(raw.abs().max()) < 1.0  # inside the clip: clip-then-EMA equals training's EMA-then-clip
        diff = np.abs(np.asarray(record["features"]) - features[0].numpy())
        worst["features"] = max(worst["features"], float(diff.max()))
        for index, (a, b) in enumerate(blocks):
            block_worst[index] = max(block_worst[index], float(diff[a:b].max()))
        runner_raw = bundle.forward(np.asarray(record["features"], np.float32))
        worst["raw"] = max(worst["raw"], float(np.abs(runner_raw - raw[0].numpy()).max()))
        worst["action"] = max(worst["action"],
                              float(np.abs(np.asarray(record["action"]) - output[0].numpy()).max()))
        worst["target"] = max(worst["target"],
                              float(np.abs(np.asarray(record["would_command"]) - target[0, :6].numpy()).max()))
    print("juggle parity:", worst, "blocks", block_worst, "bounces", ball.bounces)
    assert ball.bounces > 0
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_hybrid_ekf_runner_matches_shared_estimation_directly(tmp_path):
    """The runner's bundled hybrid EKF equals calling shared/estimation directly on bouncing measurements."""
    from shared.estimation import ball_adapter

    _, checkpoint, _ = _make_run(tmp_path, seed=7)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "bundle").path)
    scene = yaml.safe_load((PROJECT / "scene.yaml").read_text())
    direct = ball_adapter.ball_estimator_from_scene(scene, "ball", rows=1, dt=DT, device="cpu",
                                                    dtype=torch.float32)
    direct.reset(None, time=0.0)
    assert type(direct.estimator.process).__name__ == "HybridPointProcess"
    _, _, kinematics, *_ = _training()
    controller = _controller(bundle, kinematics, max_blind_s=0.15)
    home = np.asarray(bundle.home_rad, float)
    rng = np.random.default_rng(11)
    ball = _BouncingBall(rng)
    missed = {60, 61, 62}
    worst = {"on_blade": 0.0, "velocity": 0.0, "std": 0.0, "age": 0.0}
    acted = blocked = predicted = 0
    previous_now = None
    for k in range(200):
        t = k * DT
        now = 100.0 + t
        q = home + 0.06 * np.sin(0.9 * t + np.arange(6))
        position = ball.step() + rng.normal(0.0, 0.001, 3)
        if k == 120:
            position[0] += 0.06  # glitch: both must accept/reject it identically
        state = {"q": q.tolist(), "t": now, "T_world_control": np.eye(4).tolist()}
        seen = k not in missed
        detection = {"status": "seen", "on_blade_m": position.tolist()} if seen else {"status": "not_seen"}
        record = controller.step(state, now, detection, now=now, image_age_s=0.0)
        acted += record["would_command"] is not None
        blocked += record["would_command"] is None
        if not seen:
            predicted += record["would_command"] is not None and not record["ekf"]["fused"]
        # The same blade pose (and dt/timestamp) the controller's estimator saw, fed to shared/estimation directly.
        blade_position, blade_orientation = controller.blade_pose(state)
        dt = DT if previous_now is None else now - previous_now
        previous_now = now
        measurement = None
        if seen:
            measurement = {"value": torch.tensor([position], dtype=torch.float32),
                           "timestamp": direct.estimator.clock + dt}
        estimate = direct.step(dt, torch.tensor(blade_position[None], dtype=torch.float32),
                               torch.tensor(blade_orientation[None], dtype=torch.float32), measurement=measurement)
        ekf = record["ekf"]
        worst["on_blade"] = max(worst["on_blade"],
                                float(np.abs(np.asarray(ekf["on_blade_m"]) - estimate.on_blade[0].numpy()).max()))
        worst["velocity"] = max(worst["velocity"],
                                float(np.abs(np.asarray(ekf["velocity_blade_m_s"])
                                             - estimate.velocity_blade[0].numpy()).max()))
        worst["std"] = max(worst["std"],
                           float(np.abs(np.asarray(ekf["std_blade_m"]) - estimate.std_blade[0].numpy()).max()))
        worst["age"] = max(worst["age"], abs(float(ekf["age_s"]) - float(estimate.age[0])))
        assert ekf["visible"] == bool(estimate.visible[0]), k
        assert ekf["initialized"] == bool(estimate.estimate.initialized[0]), k
        assert ekf["accepted"] == bool(estimate.estimate.accepted[0]), k
        assert ekf["rejected"] == bool(estimate.estimate.rejected[0]), k
    print("hybrid EKF parity:", worst, "acted", acted, "blocked", blocked, "predicted", predicted,
          "bounces", ball.bounces)
    assert ball.bounces > 0
    # The hybrid EKF predicts through the 3-tick gap (max_blind_s 0.15) instead of blocking the policy.
    assert acted == 200 and blocked == 0 and predicted == len(missed)
    assert max(worst.values()) < 1e-6


EXPECTED_OBS_ABS = (
    "20 = ekf_on_blade[uw]/blade_radius (2) + ekf_on_blade[h-r]/height_scale (1) + "
    "ekf_velocity_blade[uw]/velocity_scale (2) + ekf_velocity_blade[h]/vertical_velocity_scale (1) + "
    "leaky_integral (2) + joint_offset/joint_scale (6) + qd*joint_velocity_scale (6)")


def test_juggle_abs_bundle_export_and_contract(tmp_path):
    """20-feature absolute-EMA juggle bundle: layout, framework action contract and manifest validation."""
    if not (RLINF / "projects" / ABS_PROJECT_NAME / "policy.py").is_file():
        pytest.skip(f"missing project {ABS_PROJECT_NAME}")
    _, checkpoint, _ = _make_run(tmp_path, seed=17, obs_dim=20, project=ABS_PROJECT_NAME)
    spec, _, experiment = derive_spec(checkpoint)
    assert spec["observation"]["layout"] == "joint_only_ball3d"
    assert spec["observation"]["target_source"] == "none"
    assert spec["observation"]["vertical_velocity_scale"] == 2.0
    assert spec["observation"]["height_scale_m"] == 0.1
    assert spec["observation"]["joint_velocity_source"] == "finite_difference"
    assert spec["observation"]["joint_history"] == 64 and spec["observation"]["action_history"] == 0
    assert spec["action"] == {"mode": "absolute_ema", "window_rad": 0.35, "alpha": 0.5}
    assert observation_dim(spec) == 20
    assert observation_layout(spec) == [
        ("ekf_on_blade[uw]/blade_radius", 2), ("ekf_on_blade[h-r]/height_scale", 1),
        ("ekf_velocity_blade[uw]/velocity_scale", 2),
        ("ekf_velocity_blade[h]/vertical_velocity_scale", 1),
        ("leaky_integral", 2), ("joint_offset/joint_scale", 6), ("qd*joint_velocity_scale", 6)]
    contract = spec["action_contract"]
    assert contract["form"] == "absolute" and contract["space"] == "joint"
    assert contract["step_rad"] is None and contract["ema"] == 0.5
    assert contract["rate_limit_rad"] is None
    assert contract["window"]["half_range_rad"] == 0.35
    assert np.allclose(contract["window"]["center_rad"], spec["home_rad"])
    assert contract["joint_names"] == [f"joint{index}" for index in range(1, 7)]
    assert contract["hold"] == {"gripper_joint1": 0.008665005702523668, "gripper_joint2": -0.03210281340866884}
    assert contract["target_lpf_s"] == pytest.approx(0.12)
    assert contract["target_lpf_range_s"] == [0.10, 0.14]
    assert contract["reset"] == {"previous_target": "measured_joints", "action_ema_previous": None}
    scene = yaml.safe_load((experiment / "scene.yaml").read_text())
    assert yaml.safe_load((RLINF / "projects" / ABS_PROJECT_NAME / "scene.yaml").read_text())["policy"]["layers"] == \
        scene["policy"]["layers"]
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle")
    assert bundle.obs_dim == 20 and bundle.layers == [20, 32, 32, 6]
    assert bundle.describe_obs() == EXPECTED_OBS_ABS
    assert bundle.action_contract == contract
    loaded = PolicyBundle.load(tmp_path / "bundle")
    assert loaded.obs_dim == 20 and loaded.action_contract == contract
    # ball3d + target_source 'none' requires the absolute_ema action, and vice versa
    bad = json.loads(json.dumps(bundle.manifest))
    bad["observation"]["target_source"] = "state"
    with pytest.raises(ManifestError):
        validate_manifest(bad)
    bad = json.loads(json.dumps(bundle.manifest))
    bad["action"] = {"step_rad": 0.15, "ema": 0.5, "max_offset_rad": 0.35}
    with pytest.raises(ManifestError):
        validate_manifest(bad)


def test_juggle_abs_features_and_targets_match_training(tmp_path):
    """20 features, raw action and decoded targets vs the project's features() and framework joint_target."""
    if not (RLINF / "projects" / ABS_PROJECT_NAME / "policy.py").is_file():
        pytest.skip(f"missing project {ABS_PROJECT_NAME}")
    run, checkpoint, model = _make_run(tmp_path, seed=43, obs_dim=20, out_gain=0.01, project=ABS_PROJECT_NAME)
    experiment = run / "snapshot" / "source" / "_experiment_test"
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle")
    policy, observation, kinematics, estimators, history = _training(ABS_PROJECT_NAME)
    from shared.assembly.action import discover_action, joint_target
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS
    action_spec = discover_action(experiment / "policy.py")
    assert action_spec["form"] == "absolute" and action_spec["window_rad"] == 0.35
    assert action_spec["ema"] == 0.5 and action_spec["joint_names"] == [f"joint{i}" for i in range(1, 7)]
    chain = piper_x_chain(kinematics.BLADE_TOOL, dtype=torch.float64)
    controller = _controller(bundle, kinematics)
    runtime = estimators.EstimatorRuntime(estimators.estimator_declarations(yaml.safe_load(
        (RLINF / "projects" / ABS_PROJECT_NAME / "scene.yaml").read_text())), 1, "cpu", torch.float32, DT)
    runtime.reset()
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    home = np.asarray(bundle.home_rad, float)
    home_t = torch.tensor(home[None], dtype=torch.float32)
    rng = np.random.default_rng(29)
    worst = {"features": 0.0, "raw": 0.0, "target": 0.0, "action": 0.0}
    blocks = [(0, 3), (3, 6), (6, 8), (8, 14), (14, 20)]
    block_worst = np.zeros(len(blocks))
    resets = [0, 140, 330]
    ball = None
    previous_target = None
    episode_start = 0
    for k in range(380):
        fresh = k in resets
        if fresh:
            controller.reset()
            runtime.models["ball"].reset(None, time=0.0)
            est_window.reset()
            joint_window.reset()
            previous_target = None
            episode_start = k
            episode_t = 0.0
            q = home + 0.01 * np.sin(0.3 * np.arange(6))
            ball = _BouncingBall(rng)
        else:
            episode_t = (k - episode_start) * DT
            q = home + 0.05 * np.sin(0.8 * episode_t + np.arange(6))
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        position = ball.step() + rng.normal(0.0, 0.0015, 3)
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t,
                                 {"status": "seen", "on_blade_m": position.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        chain_position, chain_rotation = chain.pose(torch.tensor(q[None], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = chain_rotation[0].numpy(), chain_position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ position + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "piper_x.joint_position": joint_window.buffer,
            "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            target = joint_target(action_spec, raw, torch.tensor(q[None], dtype=torch.float32), limits,
                                  center=home_t, previous=previous_target,
                                  fresh=torch.tensor([fresh]))
            previous_target = target
        assert features.shape == (1, 20)
        assert float(raw.abs().max()) < 1.0  # inside the clip: clip-then-decode equals the training recurrence
        diff = np.abs(np.asarray(record["features"]) - features[0].numpy())
        worst["features"] = max(worst["features"], float(diff.max()))
        for index, (a, b) in enumerate(blocks):
            block_worst[index] = max(block_worst[index], float(diff[a:b].max()))
        runner_raw = bundle.forward(np.asarray(record["features"], np.float32))
        worst["raw"] = max(worst["raw"], float(np.abs(runner_raw - raw[0].numpy()).max()))
        expected = target[0].numpy()
        worst["target"] = max(worst["target"],
                              float(np.abs(np.asarray(record["would_command"]) - expected).max()))
        worst["action"] = max(worst["action"], float(np.abs(np.asarray(record["action"]) - expected).max()))
    print("juggle abs parity:", worst, "blocks", block_worst, "bounces", ball.bounces)
    assert ball.bounces > 0
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["target"] < 1e-5 and worst["action"] < 1e-5

    # Extreme targets: window/joint-limit clamping, raw clipping and resets; contract and legacy decode equal sim.
    # A large output gain makes raw actions saturate [-1, 1] and exercises the window and joint-limit clamps.
    _, extreme_checkpoint, _ = _make_run(tmp_path / "extreme", seed=9, obs_dim=20, out_gain=5.0,
                                         project=ABS_PROJECT_NAME)
    extreme = export_checkpoint(extreme_checkpoint, tmp_path / "bundle_extreme")
    contract_ctrl = _controller(extreme, kinematics)
    legacy = _controller(extreme, kinematics)
    legacy.contract = None
    contract_ctrl.reset()
    legacy.reset()
    previous = None
    rng2 = np.random.default_rng(77)
    reset_ticks = {0, 40, 41, 80}
    worst_contract = worst_legacy = 0.0
    clipped = 0
    for k in range(100):
        if k in reset_ticks:
            contract_ctrl.reset()
            legacy.reset()
            previous = None
        fresh = k in reset_ticks
        q = home + 0.55 * np.sin(0.31 * k + 0.7 * np.arange(6))
        q = np.clip(q, lower + 1e-3, upper - 1e-3)
        obs = rng2.normal(0.0, 0.9, extreme.obs_dim).astype(np.float32)
        rec = contract_ctrl.decide(obs, q, {})
        rec_legacy = legacy.decide(obs, q, {})
        raw = extreme.forward(obs)
        target = joint_target(action_spec, torch.tensor(raw[None], dtype=torch.float32),
                              torch.tensor(q[None], dtype=torch.float32), limits, center=home_t,
                              previous=None if previous is None else previous,
                              fresh=torch.tensor([fresh]))
        previous = target
        expected = target[0].numpy()
        clipped += int(float(np.abs(raw).max()) > 1.0)
        worst_contract = max(worst_contract, float(np.abs(np.asarray(rec["would_command"]) - expected).max()))
        worst_legacy = max(worst_legacy, float(np.abs(np.asarray(rec_legacy["would_command"]) - expected).max()))
    print("juggle abs extreme:", worst_contract, worst_legacy, "clipped raw ticks", clipped)
    assert clipped > 0
    assert worst_contract < 1e-5 and worst_legacy < 1e-5


def test_juggle_deploy_config_and_runner_options():
    """The juggle deploy config keeps the side-camera geometry and opts into the juggle behaviour."""
    from robot_toolkit.policy.runner import DeployConfig, load_geometry

    configs = Path(__file__).resolve().parents[1] / "configs" / "policy"
    side = DeployConfig.load(configs / "piper_pingpong_side.json")
    juggle = DeployConfig.load(configs / "piper_juggle_nb_side.json")
    assert juggle.camera == "side_camera"
    assert np.allclose(juggle.T_tcp_blade, side.T_tcp_blade)
    assert np.allclose(juggle.home_shift_rad, side.home_shift_rad)
    assert np.allclose(juggle.camera_extrinsics_adjust, side.camera_extrinsics_adjust)
    assert juggle.qd_source == side.qd_source
    assert juggle.servo.contact_stop is False
    assert juggle.target_lpf_s == 0.12                       # training latency time_constant_s [0.10, 0.14]
    assert juggle.flight_max_m == 0.45
    assert juggle.engage_max_speed_m_s is None
    assert juggle.arm_frames == 1
    assert juggle.max_lost_s >= 1.0
    assert juggle.short_dropout_ticks is None
    # Sim single-episode blade lift above HOME: p50 0.107-0.118, p95 0.152-0.172, max 0.202-0.209 m
    # (2026-12-30 diagnosis report); the real run stopped at +0.183 m with the old 0.15 m limit.
    assert juggle.max_blade_lift_m == 0.25
    tcp_control = np.eye(4)
    tcp_control[2, 3] = 0.12
    assert np.allclose(juggle.T_tcp_control, tcp_control)
    assert np.allclose(side.T_tcp_control, tcp_control)
    # The existing side config is unchanged: default flight range, 2-tick dropout and a resting engage gate.
    assert side.flight_max_m == 0.15
    assert side.short_dropout_ticks == 2
    assert side.engage_max_speed_m_s == 0.35
    assert load_geometry(juggle, 6).camera_kind == "external"
    data = json.loads((configs / "piper_juggle_nb_side.json").read_text())
    for key, value, match in (("short_dropout_ticks", -1, "short_dropout_ticks"),
                              ("flight_max_m", 0, "flight_max_m")):
        bad = dict(data, **{key: value})
        with pytest.raises(Exception, match=match):
            DeployConfig.from_dict(bad)


def test_deploy_blade_pose_composes_tcp_control_for_external_camera(tmp_path):
    """A fixed-camera T_tcp_blade is in the station control frame (T_tcp_control out of link6); the
    tool-space EKF FK must compose it into the last-link frame. Parity against the bundle's exported sim
    chain and the station's control_pose convention (2026-12-30 diagnosis report section 2.2)."""
    if not (RLINF / "projects" / ABS_PROJECT_NAME / "policy.py").is_file():
        pytest.skip(f"missing project {ABS_PROJECT_NAME}")
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    from robot_toolkit.policy.runner import DeployConfig, load_geometry, make_controller
    _, checkpoint, _ = _make_run(tmp_path, seed=23, obs_dim=20, project=ABS_PROJECT_NAME)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "bundle").path)
    configs = Path(__file__).resolve().parents[1] / "configs" / "policy"
    deploy = DeployConfig.load(configs / "piper_juggle_nb_side.json")
    geometry = load_geometry(deploy, 6)
    lower = np.asarray([pair[0] for pair in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([pair[1] for pair in PIPER_X_JOINT_LIMITS], float)
    controller = make_controller(bundle, deploy, geometry, lower, upper)
    T_tcp_control = np.asarray(deploy.T_tcp_control, float)
    T_tcp_blade = np.asarray(deploy.T_tcp_blade, float)
    assert np.allclose(geometry.T_control_blade, T_tcp_blade)             # station control frame
    assert np.allclose(geometry.T_link_blade, T_tcp_control @ T_tcp_blade)  # link6 frame for FK

    def link6_pose(q):
        position, rotation, _, _ = controller.chain_link6.forward(q[None])
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation[0], position[0]
        return matrix

    home = np.asarray(bundle.home_rad, float)
    q_home = home + np.asarray(geometry.home_shift, float)
    for q in (q_home, q_home + np.array([0.1, -0.08, 0.05, 0.07, -0.04, 0.1])):
        T_world_link6 = link6_pose(q)
        expected = T_world_link6 @ T_tcp_control @ T_tcp_blade
        # station convention: control_pose(q) = FK_link6(q) @ T_tcp_control, blade = control_pose @ T_tcp_blade
        station_blade = (T_world_link6 @ T_tcp_control) @ T_tcp_blade
        blade_position, blade_orientation = controller.blade_pose({"q": q.tolist()})
        assert np.allclose(blade_position, station_blade[:3, 3], atol=1e-9)
        assert np.allclose(blade_position, expected[:3, 3], atol=1e-9)
        assert np.allclose(blade_orientation, quaternion_wxyz(expected[:3, :3]), atol=1e-9)
        missing_control = T_world_link6 @ T_tcp_blade   # the pre-fix composition
        assert np.linalg.norm(missing_control[:3, 3] - blade_position) > 0.10
    assert np.allclose(controller.home_blade_matrix(), link6_pose(q_home) @ T_tcp_control @ T_tcp_blade,
                       atol=1e-9)

    # The sim chain's nominal blade frame (bundle tool = BLADE_TOOL, link6 -> blade) agrees with the fitted
    # link6 blade within the measured fit offsets (1.2 cm, 3.5 deg), not the 0.12 m control-site offset.
    sim_position, sim_rotation = controller.chain.pose(q_home[None])
    sim_blade = link6_pose(q_home) @ T_tcp_control @ T_tcp_blade
    assert 0.005 < np.linalg.norm(sim_position[0] - sim_blade[:3, 3]) < 0.03
    angle = np.degrees(np.arccos(np.clip(
        (np.trace(sim_rotation[0].T @ sim_blade[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
    assert 1.0 < angle < 5.0
    # A wrist mount (flange -> blade) is already in the last-link frame and is left unchanged.
    wrist = load_geometry(DeployConfig.load(configs / "piper_pingpong.json"), 6)
    if wrist.camera_kind == "wrist":
        assert np.allclose(wrist.T_link_blade, wrist.T_control_blade)


def test_qd_finite_difference_uses_training_decision_dt(tmp_path):
    """Deployment qd uses the fixed 1/30 s decision period as training (filtered_joint_velocity), not
    the jittered wall-clock interval between station reads (2026-12-30 diagnosis report section 2.3)."""
    from robot_toolkit.policy.runner import seed_joint_velocity

    if not (RLINF / "projects" / ABS_PROJECT_NAME / "policy.py").is_file():
        pytest.skip(f"missing project {ABS_PROJECT_NAME}")
    policy, *_ = _training(ABS_PROJECT_NAME)
    _, checkpoint, _ = _make_run(tmp_path, seed=31, obs_dim=20, project=ABS_PROJECT_NAME)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "bundle").path)
    controller = ToolSpaceEkfController(bundle, np.full(6, -6.28), np.full(6, 6.28), np.zeros(6),
                                        T_control_blade=np.eye(4), qd_source="finite_difference")
    controller.reset()
    home = np.asarray(bundle.home_rad, float)
    alpha = float(bundle.observation.get("joint_velocity_smoothing", 0.0))
    q0 = home.copy()
    q1 = q0 + np.array([0.004, -0.012, 0.02, 0.008, -0.004, 0.016])
    # Wall-clock ticks are 45 ms apart (30-50 ms jitter measured on the station); the fixed 1/30 s dt applies.
    controller.update_joint_velocity({"q": q0, "t": 10.0})
    controller.update_joint_velocity({"q": q1, "t": 10.045})
    history = torch.tensor(np.stack([q0, q1])[None], dtype=torch.float32)
    expected = policy.filtered_joint_velocity(history)[0].numpy()
    assert np.allclose(controller.qd_raw, (q1 - q0) / DT, atol=1e-6)
    assert np.allclose(controller.qd, expected, atol=1e-6)
    assert np.allclose(controller.qd, alpha * (q1 - q0) / DT, atol=1e-6)
    # A repeated station timestamp is gated (raw zero, EMA decays), not divided by a tiny dt.
    previous = controller.qd.copy()
    controller.update_joint_velocity({"q": q1, "t": 10.045})
    assert np.allclose(controller.qd_raw, 0.0) and np.allclose(controller.qd, (1.0 - alpha) * previous)
    # Handover seeding replays the same fixed-dt recurrence.
    seeded = seed_joint_velocity(controller, [(10.0, q0), (10.045, q1)], max_age_s=1.0)
    assert np.allclose(seeded, expected, atol=1e-6)


def test_export_records_experiment_provenance_and_l3_searches_recursively(tmp_path):
    """The three experiment-provenance changes: source fields, SOURCE.txt lines and recursive L3 lookup."""
    from robot_toolkit.policy.source import (_Resolver, _derive_l3, _module_assignments,
                                             policy_from_checkpoint)

    run, checkpoint, _ = _make_run(tmp_path, seed=7)
    manifest_path = run / "snapshot" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    provenance = {"scene": "piper_pingpong", "name": "juggle_nb", "parent_chain": ["juggle_tc", "juggle_nb"],
                  "source_project": str(PROJECT.parent / "piper_pingpong")}
    manifest["experiment"] = provenance
    manifest_path.write_text(json.dumps(manifest))

    bundle = policy_from_checkpoint(checkpoint)
    source = bundle.manifest["source"]
    assert source["experiment"] == "_experiment_test"  # legacy package key stays
    assert source["scene"] == "piper_pingpong"
    assert source["experiment_name"] == "juggle_nb"
    assert source["parent_chain"] == ["juggle_tc", "juggle_nb"]
    assert source["source_project"] == provenance["source_project"]

    out = tmp_path / "bundle_provenance"
    exported = export_checkpoint(checkpoint, out, allow_estimation_change=True)
    assert exported.manifest["source"]["experiment_name"] == "juggle_nb"
    text = (out / "SOURCE.txt").read_text()
    assert "scene/experiment: piper_pingpong/juggle_nb" in text
    assert "parent chain: juggle_tc -> juggle_nb" in text
    assert f"source project: {provenance['source_project']}" in text

    manifest.pop("experiment")
    manifest_path.write_text(json.dumps(manifest))
    plain = policy_from_checkpoint(checkpoint)
    for key in ("scene", "experiment_name", "parent_chain", "source_project"):
        assert key not in plain.manifest["source"]
    legacy_text = tmp_path / "bundle_legacy"
    export_checkpoint(checkpoint, legacy_text, allow_estimation_change=True)
    assert "scene/experiment:" not in (legacy_text / "SOURCE.txt").read_text()

    nested = tmp_path / "ws" / "projects" / "group" / "nested"
    nested.mkdir(parents=True)
    shutil.copy2(PROJECT / "kinematics.py", nested / "kinematics.py")
    shutil.copy2(PROJECT / "paddle.py", nested / "paddle.py")
    kinematics = _module_assignments(nested / "kinematics.py")
    blade_tool = _Resolver(kinematics, nested / "kinematics.py").value("BLADE_TOOL")
    paddle = _module_assignments(nested / "paddle.py")
    home = _Resolver(paddle, nested / "paddle.py").value("HOME")
    l3 = _derive_l3([tmp_path / "ws"], "piper_x", blade_tool, home)
    assert l3 is not None and l3["max_joint_step"] == 0.18
