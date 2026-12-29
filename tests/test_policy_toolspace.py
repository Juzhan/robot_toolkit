"""Tool-space EKF policy deployment: kinematics/L3 parity, snapshot export, feature/action parity and runner.

The parity tests run the training project's own feature/decode code (rlinf-workspace venv) next to the
robot runner's ``ToolSpaceEkfController`` on the same synthetic measurement/joint sequence, for both
``tool_space_ekf_v1`` (joint action) and ``tool_space_ekf_tooldelta_v1`` (tool-delta action + L3).
They need the training workspace (``RLINF_WORKSPACE``) and are skipped elsewhere.
"""

from __future__ import annotations

import dataclasses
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
cv2 = pytest.importorskip("cv2")

from robot_toolkit.policy.bundle import (ManifestError, PolicyBundle, observation_dim,  # noqa: E402
                                         observation_layout, validate_manifest)
from robot_toolkit.policy.estimator import quaternion_wxyz  # noqa: E402
from robot_toolkit.policy.export import export_checkpoint  # noqa: E402
from robot_toolkit.policy.kinematics import SerialChain, ToolSpaceController  # noqa: E402
from robot_toolkit.policy.source import SnapshotError, derive_spec  # noqa: E402
from robot_toolkit.policy.toolspace import ToolSpaceEkfController  # noqa: E402

RLINF = Path(os.environ.get("RLINF_WORKSPACE", "/home/jz/ws/rlinf-workspace"))
ESTIMATION = RLINF / "shared" / "estimation"
TILT_PROJECT = RLINF / "projects" / "my_scene_real_so101_tilt_c_jointact"
TILT_Q_PROJECT = RLINF / "projects" / "my_scene_real_so101_tilt_c_jointact_q"
TILT_TGT_PROJECT = RLINF / "projects" / "my_scene_real_so101_tilt_c_jointact_q_tgt"
TILT_FD_PROJECT = RLINF / "projects" / "my_scene_real_so101_tilt_c_jointact_q_fd"
TILT_NOBLADE_PROJECT = RLINF / "projects" / "my_scene_real_so101_tilt_c_jointact_q_fd_noblade"
UR5_NOBLADE_PROJECT = RLINF / "projects" / "my_scene_ur5_tilt_c_jointact_level_qfd_d03_noblade"
TILT_ABS_PROJECT = (RLINF / "projects" /
                    "my_scene_real_so101_tilt_c_jointact_q_fd_noblade_edge_abs")
FLOAT_PROJECT = RLINF / "projects" / "paddle_float_balance"
TILT_SCENE = RLINF / "projects" / "my_scene_real_so101_tilt_c"
pytestmark = pytest.mark.skipif(
    not (TILT_PROJECT / "policy.py").is_file() or not (TILT_Q_PROJECT / "policy.py").is_file()
    or not (TILT_TGT_PROJECT / "policy.py").is_file() or not (TILT_FD_PROJECT / "policy.py").is_file()
    or not (TILT_NOBLADE_PROJECT / "policy.py").is_file()
    or not (UR5_NOBLADE_PROJECT / "policy.py").is_file()
    or not (TILT_ABS_PROJECT / "policy.py").is_file()
    or not (FLOAT_PROJECT / "policy.py").is_file() or not (ESTIMATION / "ball_adapter.py").is_file(),
    reason="needs the rlinf training workspace")

DT = 1.0 / 30.0
PROJECT_FILES = ("__init__.py", "paddle.py", "policy.py", "observation.py", "kinematics.py", "scene.yaml",
                 "task.py", "train.yaml")


def _make_run(tmp_path, project: Path, name: str, seed: int = 0, hidden: int = 32, obs_dim: int = 24,
              out_gain: float = 0.2):
    """A synthetic RLinf run directory with a small randomly initialised actor of the project architecture."""
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    policy = importlib.import_module(f"projects.{project.name}.policy")
    run = tmp_path / f"run_{name}"
    experiment = run / "snapshot" / "source" / "_experiment_test"
    experiment.mkdir(parents=True)
    for filename in PROJECT_FILES:
        if (project / filename).is_file():
            shutil.copy2(project / filename, experiment / filename)
    (run / "snapshot" / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(timezone.utc).isoformat(), "project": project.name,
        "original_project": str(project), "package": "_experiment_test"}))
    torch.manual_seed(seed)

    class Config:
        hidden_dims = [hidden, hidden]

    model = policy.Policy(Config())
    with torch.no_grad():
        model.net(torch.zeros(1, obs_dim))
        model.value_head(torch.zeros(1, obs_dim + 10))
        torch.nn.init.orthogonal_(model.net[-1].weight, out_gain)
        model.net[-1].bias.uniform_(-0.05, 0.05)
    weights = run / project.name / "checkpoints" / "global_step_50" / "actor" / "model_state_dict"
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


def test_kinematics_and_l3_match_torch_tool_control():
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    from shared.tool_control import ToolSpaceController as TorchController
    from shared.tool_control import compose_pose, piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS
    attachment = ((6.938893903907228e-18, -0.01581073022201701, 0.2176287077978956),
                  (0.5000000000000001, -0.5, -0.49999999999999994, -0.5000000000000002))
    blade_local = ((0.028, 0.0, 0.012), (0.0, 1.0, 0.0, 0.0))
    blade_tool = compose_pose(attachment, blade_local)
    home = (-0.047456, 0.532308, -0.327319, -0.117897, -0.106971, 0.0)
    lower = np.asarray([pair[0] for pair in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([pair[1] for pair in PIPER_X_JOINT_LIMITS], float)
    from shared.tool_control.robots import PIPER_X_LINKS

    numpy_chain = SerialChain([(t, q, ax) for t, q, ax in PIPER_X_LINKS], blade_tool, dtype=float)
    torch_chain = piper_x_chain(blade_tool, dtype=torch.float64)
    numpy_ctl = ToolSpaceController(numpy_chain, home, lower, upper, max_tilt=math.radians(10.0),
                                    max_joint_step=0.18, damping=0.02, iterations=16, null_gain=0.0)
    torch_ctl = TorchController(torch_chain, home, lower, upper, max_tilt=math.radians(10.0),
                                max_joint_step=0.18, damping=0.02, iterations=16, null_gain=0.0,
                                dtype=torch.float64)
    rng = np.random.default_rng(4)
    q = rng.uniform(-0.5, 0.5, (16, 6))
    qd = rng.normal(0.0, 0.5, (16, 6))
    target = rng.uniform(-0.1, 0.1, (16, 6))
    target[:, :3] *= 0.05
    qt = torch.tensor(q, dtype=torch.float64)
    position, rotation, jacobian = numpy_chain.pose_jacobian(q)
    tpos, trot, tjac = torch_chain.pose_jacobian(qt)
    assert np.abs(position - tpos.numpy()).max() < 1e-12
    assert np.abs(rotation - trot.numpy()).max() < 1e-12
    assert np.abs(jacobian - tjac.numpy()).max() < 1e-12
    assert np.abs(numpy_ctl.measured_offset(q) - torch_ctl.measured_offset(qt).numpy()).max() < 1e-12
    assert np.abs(numpy_ctl.measured_twist(q, qd) - torch_ctl.measured_twist(qt, torch.tensor(qd)).numpy()).max() < 1e-12
    got, info = numpy_ctl.solve_offset(q, target, return_info=True)
    expected, einfo = torch_ctl.solve_offset(qt, torch.tensor(target), return_info=True)
    assert np.abs(got - expected.numpy()).max() < 1e-10
    for key in ("position_error", "rotation_error", "ik_position_error", "ik_rotation_error"):
        assert np.abs(info[key] - einfo[key].numpy()).max() < 1e-10
    assert np.array_equal(info["speed_limited"], einfo["speed_limited"].numpy())
    assert np.array_equal(info["limit_clamped"], einfo["limit_clamped"].numpy())


def test_kinematics_and_l3_new_options_match_torch_tool_control():
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    from shared.tool_control import ToolSpaceController as TorchController
    from shared.tool_control import compose_pose, piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS, PIPER_X_LINKS
    attachment = ((6.938893903907228e-18, -0.01581073022201701, 0.2176287077978956),
                  (0.5000000000000001, -0.5, -0.49999999999999994, -0.5000000000000002))
    blade_local = ((0.028, 0.0, 0.012), (0.0, 1.0, 0.0, 0.0))
    blade_tool = compose_pose(attachment, blade_local)
    home = (-0.047456, 0.532308, -0.327319, -0.117897, -0.106971, 0.0)
    lower = np.asarray([pair[0] for pair in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([pair[1] for pair in PIPER_X_JOINT_LIMITS], float)
    params = dict(max_tilt=math.radians(10.0), max_joint_step=0.18, damping=0.02, iterations=16,
                  iteration_max_step=0.35, position_weight=1.0, orientation_weight=1.0, null_gain=0.0,
                  max_joint_offset=[[-1.3, 1.3], [-1.1, 1.1], [-0.75, 0.75],
                                    [-1.3, 1.3], [-0.85, 1.1], [-0.75, 0.75]],
                  joint_weights=[2.0, 1.0, 1.0, 1.0, 2.0, 1.0], home_gain=0.0005,
                  seed_measured_blend=0.5)
    rng = np.random.default_rng(9)
    q = rng.uniform(-0.3, 0.3, (16, 6))
    measured = rng.uniform(-0.3, 0.3, (16, 6))
    target = rng.uniform(-0.1, 0.1, (16, 6))
    target[:, :3] *= 0.5
    for dtype, tdt in ((np.float64, torch.float64), (np.float32, torch.float32)):
        numpy_chain = SerialChain([(t, qv, ax) for t, qv, ax in PIPER_X_LINKS], blade_tool, dtype=dtype)
        torch_chain = piper_x_chain(blade_tool, dtype=tdt)
        numpy_ctl = ToolSpaceController(numpy_chain, home, lower, upper, dtype=dtype, **params)
        torch_ctl = TorchController(torch_chain, home, lower, upper, dtype=tdt, **params)
        got, info = numpy_ctl.solve_offset(q, target, measured_joints=measured, return_info=True)
        expected, einfo = torch_ctl.solve_offset(
            torch.tensor(q, dtype=tdt), torch.tensor(target, dtype=tdt),
            measured_joints=torch.tensor(measured, dtype=tdt), return_info=True)
        assert np.abs(got - expected.numpy()).max() < 1e-5
        for key in ("position_error", "rotation_error", "ik_position_error", "ik_rotation_error"):
            assert np.abs(info[key] - einfo[key].numpy()).max() < 1e-5
        assert np.array_equal(info["speed_limited"], einfo["speed_limited"].numpy())
        assert np.array_equal(info["limit_clamped"], einfo["limit_clamped"].numpy())
        # Hard HOME bounds and per-joint weighting are actually applied.
        assert np.all(got >= numpy_ctl.lower_bound - 1e-6) and np.all(got <= numpy_ctl.upper_bound + 1e-6)


def test_export_tool_space_bundles_and_refuse_mismatch(tmp_path):
    for project, name, expected_format, expect_l3 in ((TILT_PROJECT, "tilt", "tool_space_ekf_v1", False),
                                                       (TILT_Q_PROJECT, "tilt_q", "tool_space_ekf_v1", False),
                                                       (TILT_TGT_PROJECT, "tilt_tgt", "tool_space_ekf_v1", False),
                                                       (TILT_FD_PROJECT, "tilt_fd", "tool_space_ekf_v1", False),
                                                       (TILT_NOBLADE_PROJECT, "tilt_noblade", "tool_space_ekf_v1", False),
                                                       (FLOAT_PROJECT, "float", "tool_space_ekf_tooldelta_v1", True)):
        obs_dim = 36 if name in ("tilt_q", "tilt_tgt", "tilt_fd") else 24
        run, checkpoint, _ = _make_run(tmp_path, project, name, seed=1, hidden=16, obs_dim=obs_dim)
        spec, _, _ = derive_spec(checkpoint)
        assert spec["format"] == expected_format
        assert spec["observation"]["estimate_history"] == 300
        assert spec["observation"]["action_history"] == (0 if name in ("tilt_tgt", "tilt_fd", "tilt_noblade") else 300)
        assert spec["tool_space"]["chain"]["links"] and len(spec["tool_space"]["joint_limits"]) == 6
        if expect_l3:
            assert spec["l3"]["max_joint_step"] == 0.18 and spec["l3"]["iterations"] == 16
            assert spec["l3"]["seed_measured_blend"] == 0.5
            assert spec["l3"]["joint_weights"] == [2.0, 1.0, 1.0, 1.0, 2.0, 1.0]
            assert spec["l3"]["max_joint_offset"] == [[-1.3, 1.3], [-1.1, 1.1], [-0.75, 0.75],
                                                       [-1.3, 1.3], [-0.85, 1.1], [-0.75, 0.75]]
            assert spec["l3"]["home_gain"] == 0.0005
            assert spec["action"]["step"][:3] == [0.012, 0.012, 0.020]
        else:
            assert spec["action"]["step_rad"] == 0.04 and spec["action"]["max_offset_rad"] == 0.35
        if name in ("tilt_q", "tilt_tgt", "tilt_fd", "tilt_noblade"):
            assert spec["observation"]["joint_features"] is True
            assert spec["observation"]["joint_scale"] == 0.2
            assert spec["observation"]["joint_velocity_scale"] == 0.1
        else:
            assert "joint_features" not in spec["observation"]
        if name in ("tilt_tgt", "tilt_fd", "tilt_noblade"):
            assert spec["observation"]["target_source"] == "state"
            assert spec["observation"]["action_history"] == 0
        else:
            assert "target_source" not in spec["observation"]
            assert spec["observation"]["action_history"] == 300
        if name == "tilt_noblade":
            assert spec["observation"]["layout"] == "joint_only"
            assert "position_scale" not in spec["observation"]
            assert "rotation_scale" not in spec["observation"]
            assert "linear_velocity_scale" not in spec["observation"]
            assert "angular_velocity_scale" not in spec["observation"]
            template = dict(spec, network={"activation": "tanh", "layers": [obs_dim, 16, 16, 6]})
            assert validate_manifest({**template, "observation": dict(spec["observation"])},
                                     require_source=False)["observation"]["layout"] == "joint_only"
            for change in ({"target_source": "history"}, {"joint_velocity_source": "default"},
                           {"joint_features": False}, {"layout": "other"},
                           {"position_scale": 0.02}):
                bad = dict(template, observation={**spec["observation"], **change})
                with pytest.raises(ManifestError):
                    validate_manifest(bad, require_source=False)
        else:
            assert "layout" not in spec["observation"]
        if name in ("tilt_fd", "tilt_noblade"):
            assert spec["observation"]["joint_velocity_source"] == "finite_difference"
            assert spec["observation"]["joint_history"] == 64
            assert spec["observation"]["joint_velocity_smoothing"] == 0.3
        else:
            assert "joint_velocity_source" not in spec["observation"]
            assert "joint_history" not in spec["observation"]
        out = tmp_path / f"bundle_{name}"
        bundle = export_checkpoint(checkpoint, out)
        assert bundle.format == expected_format and bundle.layers == [obs_dim, 16, 16, 6]
        assert bundle.describe_obs().startswith(f"{obs_dim} = ")
        for filename in ("policy.json", "actor.npz", "estimator.json", "snapshot/manifest.json",
                         "estimation/ball_adapter.py", "SOURCE.txt"):
            assert (out / filename).is_file(), filename
        # A changed feature scale or decode statement is refused by the snapshot check.
        experiment = run / "snapshot" / "source" / "_experiment_test"
        policy_path = experiment / "policy.py"
        original = policy_path.read_text()
        if name == "tilt_noblade":
            assert not any(line.startswith(("POSITION_SCALE", "ROTATION_SCALE", "LINEAR_VELOCITY_SCALE",
                                            "ANGULAR_VELOCITY_SCALE")) for line in original.splitlines())
            policy_path.write_text(original.replace("target_joint = (target_arm - joints.new_tensor(HOME)) / "
                                                    "JOINT_POSITION_SCALE",
                                                    "target_joint = (target_arm - joints.new_tensor(HOME)) / "
                                                    "(JOINT_POSITION_SCALE * 2)", 1))
            with pytest.raises(SnapshotError):
                derive_spec(checkpoint)
            policy_path.write_text(original)
        else:
            policy_path.write_text(original.replace("pose_offset[:, :3] / POSITION_SCALE",
                                                    "pose_offset[:, :3] / (POSITION_SCALE * 2)", 1))
            with pytest.raises(SnapshotError):
                derive_spec(checkpoint)
            policy_path.write_text(original)
        if name in ("tilt_tgt", "tilt_fd", "tilt_noblade"):
            policy_path.write_text(original.replace("target = base + ACTION_STEP * action",
                                                    "target = base + 2 * ACTION_STEP * action", 1))
            with pytest.raises(SnapshotError):
                derive_spec(checkpoint)
            policy_path.write_text(original)
        if name in ("tilt_fd", "tilt_noblade"):
            policy_path.write_text(original.replace("QD_ALPHA = 0.3", "QD_ALPHA = 0.4", 1))
            with pytest.raises(SnapshotError, match="QD_ALPHA"):
                derive_spec(checkpoint)
            policy_path.write_text(original)
            policy_path.write_text(original.replace("JOINT_HISTORY = 64", "JOINT_HISTORY = 32", 1))
            with pytest.raises(SnapshotError, match="JOINT_HISTORY|joint_position"):
                derive_spec(checkpoint)
            policy_path.write_text(original)


def test_export_joint_only_absolute_ema_bundle_and_refuse_mismatch(tmp_path):
    run, checkpoint, _ = _make_run(tmp_path, TILT_ABS_PROJECT, "abs", seed=7, hidden=16, obs_dim=18)
    spec, _, _ = derive_spec(checkpoint)
    assert spec["format"] == "tool_space_ekf_v1"
    assert spec["observation"]["layout"] == "joint_only"
    assert spec["observation"]["joint_features"] is True
    assert spec["observation"]["target_source"] == "none"
    assert spec["observation"]["joint_velocity_source"] == "finite_difference"
    assert spec["observation"]["joint_history"] == 64
    assert spec["observation"]["joint_velocity_smoothing"] == 0.3
    assert spec["observation"]["action_history"] == 0
    assert spec["observation"]["joint_scale"] == 0.2
    assert spec["observation"]["joint_velocity_scale"] == 0.1
    assert spec["action"] == {"mode": "absolute_ema", "window_rad": 0.35, "alpha": 0.5}
    for key in ("step_rad", "ema", "max_offset_rad"):
        assert key not in spec["action"]
    template = dict(spec, network={"activation": "tanh", "layers": [18, 16, 16, 6]})
    validated = validate_manifest(template, require_source=False)
    assert validated["observation"]["target_source"] == "none"
    assert validated["action"]["mode"] == "absolute_ema"
    assert validated["action"]["window_rad"] == 0.35 and validated["action"]["alpha"] == 0.5
    # Inconsistent absolute-EMA metadata is refused.
    for action in ({"step_rad": 0.04, "ema": 0.5, "max_offset_rad": 0.35},
                   {"mode": "absolute_ema", "window_rad": 0.35},
                   {"mode": "absolute_ema", "window_rad": 0.0, "alpha": 0.5},
                   {"mode": "absolute_ema", "window_rad": 0.35, "alpha": 1.5},
                   {"mode": "absolute_ema", "window_rad": 0.35, "alpha": 0.5, "ema": 0.5},
                   {"mode": "other", "window_rad": 0.35, "alpha": 0.5}):
        with pytest.raises(ManifestError):
            validate_manifest({**template, "action": action}, require_source=False)
    for change in ({"target_source": "state"}, {"action_history": 300},
                   {"layout": "tool_space", "position_scale": 0.02, "rotation_scale": 0.1,
                    "linear_velocity_scale": 0.1, "angular_velocity_scale": 0.5}):
        bad = dict(template, observation={**spec["observation"], **change})
        with pytest.raises(ManifestError):
            validate_manifest(bad, require_source=False)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_abs")
    assert bundle.format == "tool_space_ekf_v1" and bundle.layers == [18, 16, 16, 6]
    assert bundle.describe_obs() == (
        "18 = ekf_on_blade[uw]/blade_radius (2) + ekf_velocity_blade[uw]/velocity_scale (2) + "
        "leaky_integral (2) + joint_offset/joint_scale (6) + qd*joint_velocity_scale (6)")
    policy_path = run / "snapshot" / "source" / "_experiment_test" / "policy.py"
    scene_path = policy_path.parent / "scene.yaml"
    original = policy_path.read_text()
    original_scene = scene_path.read_text()
    # A changed EMA statement, feature or action mode is refused by the snapshot check.
    for old_text, new_text in (
            ("ema = EMA_ALPHA * target + (1.0 - EMA_ALPHA) * previous",
             "ema = EMA_ALPHA * target + (1.0 - EMA_ALPHA) * action"),
            ("target = home + MAX_OFFSET * action", "target = home + 0.5 * MAX_OFFSET * action"),
            ("integral = leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)",
             "integral = leaky_integral(on_blade[:, :, :2] / (BLADE_RADIUS * 2), obs.simulation.time)"),
            ('ACTION_MODE = "absolute_ema"', 'ACTION_MODE = "incremental"'),
            ("joint_velocity = velocity * JOINT_VELOCITY_SCALE",
             "joint_velocity = velocity * (JOINT_VELOCITY_SCALE * 2)")):
        policy_path.write_text(original.replace(old_text, new_text, 1))
        with pytest.raises(SnapshotError):
            derive_spec(checkpoint)
        policy_path.write_text(original)
    # The absolute-EMA scene must not also apply a policy-layer action EMA or another executor.
    scene_path.write_text(original_scene.replace("      model: .policy:EmaTargetIntegrator",
                                                 "      model: .policy:TargetIntegrator", 1))
    with pytest.raises(SnapshotError):
        derive_spec(checkpoint)
    scene_path.write_text(original_scene.replace("      period: 0.03333333333333333\n      # no action_ema",
                                                 "      period: 0.03333333333333333\n      action_ema: 0.5\n"
                                                 "      # no action_ema", 1))
    with pytest.raises(SnapshotError):
        derive_spec(checkpoint)
    scene_path.write_text(original_scene)


def _tilt_training(project_name="my_scene_real_so101_tilt_c_jointact"):
    if str(RLINF) not in sys.path:
        sys.path.insert(0, str(RLINF))
    policy = importlib.import_module(f"projects.{project_name}.policy")
    observation = importlib.import_module(f"projects.{project_name}.observation")
    tilt_kin = importlib.import_module("projects.my_scene_real_so101_tilt_c.kinematics")
    estimators = importlib.import_module("shared.assembly.estimators")
    history = importlib.import_module("shared.assembly.history")
    return policy, observation, tilt_kin, estimators, history


def _estimator_runtime(estimators, scene_path, history):
    scene = yaml.safe_load(Path(scene_path).read_text())
    runtime = estimators.EstimatorRuntime(estimators.estimator_declarations(scene), 1, "cpu", torch.float32, DT)
    runtime.reset()
    return runtime


def test_joint_tool_space_features_and_actions_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, TILT_PROJECT, "tilt_parity", seed=3, hidden=32)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_tilt")
    policy, observation, _, estimators, history = _tilt_training()
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    tilt_kin = importlib.import_module("projects.my_scene_real_so101_tilt_c_jointact.kinematics")
    chain = piper_x_chain(tilt_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower, upper = np.full(6, -2 * math.pi), np.full(6, 2 * math.pi)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, TILT_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    act_window = history.HistoryWindow(torch.zeros(1, 6), policy.ACTION_HISTORY)
    output = torch.zeros(1, 6)
    previous = None
    ema = bundle.action["ema"]
    rng = np.random.default_rng(1)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 16), (16, 22), (22, 24)]
    block_worst = np.zeros(6)
    for k in range(120):
        t = k * DT
        q = home + 0.04 * np.sin(0.7 * t + np.arange(6))
        ball = np.array([0.03 * math.sin(1.1 * t), -0.02 * math.cos(0.8 * t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        act_window.push(output)
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "piper_x.joint_position": joint_window.buffer,
            "piper_x.joint_velocity": torch.tensor(controller.qd[None], dtype=torch.float32),
            "piper_x.joint_limits": limits,
            "policy.output": act_window.buffer,
            "simulation.time": torch.tensor([[k * DT]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = ema * raw + (1.0 - ema) * output
            if previous is None:
                previous = torch.tensor(q[None], dtype=torch.float32)
            target = policy.decode_action(output, obs, {"piper_x": previous})["piper_x"]
            previous = target
        assert float(raw.abs().max()) < 1.0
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
    print("tiltcj parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_tool_space_with_joint_features_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, TILT_Q_PROJECT, "tcjq_parity", seed=7, hidden=32, obs_dim=36)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_tcjq")
    policy, observation, _, estimators, history = _tilt_training(TILT_Q_PROJECT.name)
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    tilt_kin = importlib.import_module("projects.my_scene_real_so101_tilt_c_jointact_q.kinematics")
    chain = piper_x_chain(tilt_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower, upper = np.full(6, -2 * math.pi), np.full(6, 2 * math.pi)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, TILT_Q_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    act_window = history.HistoryWindow(torch.zeros(1, 6), policy.ACTION_HISTORY)
    output = torch.zeros(1, 6)
    previous = None
    ema = bundle.action["ema"]
    rng = np.random.default_rng(11)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 16), (16, 22), (22, 24), (24, 30), (30, 36)]
    block_worst = np.zeros(len(blocks))
    for k in range(120):
        t = k * DT
        q = home + 0.06 * np.sin(0.8 * t + np.arange(6))
        ball = np.array([0.03 * math.sin(1.1 * t), -0.02 * math.cos(0.8 * t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        act_window.push(output)
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "piper_x.joint_position": joint_window.buffer,
            "piper_x.joint_velocity": torch.tensor(controller.qd[None], dtype=torch.float32),
            "piper_x.joint_limits": limits,
            "policy.output": act_window.buffer,
            "simulation.time": torch.tensor([[k * DT]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = ema * raw + (1.0 - ema) * output
            if previous is None:
                previous = torch.tensor(q[None], dtype=torch.float32)
            target = policy.decode_action(output, obs, {"piper_x": previous})["piper_x"]
            previous = target
        assert features.shape[1] == 36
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
    print("tcjq parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_tool_space_target_state_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, TILT_TGT_PROJECT, "tcjqtgt_parity", seed=13,
                                       hidden=32, obs_dim=36, out_gain=0.02)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_tcjqtgt")
    assert bundle.manifest["observation"]["target_source"] == "state"
    assert bundle.manifest["observation"]["action_history"] == 0
    policy, observation, _, estimators, history = _tilt_training(TILT_TGT_PROJECT.name)
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    tilt_kin = importlib.import_module("projects.my_scene_real_so101_tilt_c_jointact_q_tgt.kinematics")
    chain = piper_x_chain(tilt_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, TILT_TGT_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    integrator = policy.TargetIntegrator()
    executor_output = torch.zeros(1, 8)
    output = torch.zeros(1, 6)
    ema = bundle.action["ema"]
    rng = np.random.default_rng(17)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 16), (16, 22), (22, 24), (24, 30), (30, 36)]
    block_worst = np.zeros(len(blocks))
    for k in range(360):
        episode_t = k * DT
        q = home + 0.06 * np.sin(0.8 * episode_t + np.arange(6))
        ball = np.array([0.03 * math.sin(1.1 * episode_t), -0.02 * math.cos(0.8 * episode_t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "piper_x.joint_position": torch.tensor(q[None], dtype=torch.float32),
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
        assert features.shape[1] == 36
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
    print("tcjqtgt parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_tool_space_fd_velocity_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, TILT_FD_PROJECT, "tcjqfd_parity", seed=19,
                                       hidden=32, obs_dim=36, out_gain=0.01)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_tcjqfd")
    assert bundle.manifest["observation"]["joint_velocity_source"] == "finite_difference"
    assert bundle.manifest["observation"]["joint_history"] == 64
    assert bundle.manifest["observation"]["joint_velocity_smoothing"] == 0.3
    policy, observation, _, estimators, history = _tilt_training(TILT_FD_PROJECT.name)
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    tilt_kin = importlib.import_module("projects.my_scene_real_so101_tilt_c_jointact_q_fd.kinematics")
    chain = piper_x_chain(tilt_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    with pytest.raises(ValueError, match="qd_source 'station' is refused"):
        ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                               T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL), qd_source="station")
    fd = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL), qd_source="auto")
    fd.update_joint_velocity({"q": home, "t": 1.0, "qd": np.full(6, 4.0)})
    assert np.allclose(fd.qd, 0.0)  # zero raw on the first tick after reset
    fd.update_joint_velocity({"q": home + 0.003, "t": 1.0 + DT, "qd": np.full(6, 4.0)})
    assert fd.qd_from_station is False
    assert np.allclose(fd.qd, 0.3 * 0.003 / DT, atol=1e-6)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, TILT_FD_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    integrator = policy.TargetIntegrator()
    executor_output = torch.zeros(1, 8)
    output = torch.zeros(1, 6)
    ema = bundle.action["ema"]
    rng = np.random.default_rng(23)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 16), (16, 22), (22, 24), (24, 30), (30, 36)]
    block_worst = np.zeros(len(blocks))
    reset_tick = 330
    for k in range(360):
        if k == reset_tick:
            controller.reset()
            runtime.models["ball"].reset(None, time=0.0)
            est_window.reset()
            joint_window.reset()
            output = torch.zeros_like(output)
            executor_output = torch.zeros_like(executor_output)
            episode_t = 0.0
            q = home + 0.05 * np.sin(0.3 * np.arange(6))
        else:
            episode_t = (k if k < reset_tick else k - reset_tick) * DT
            q = home + 0.06 * np.sin(0.8 * episode_t + np.arange(6))
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        ball = np.array([0.03 * math.sin(1.1 * episode_t), -0.02 * math.cos(0.8 * episode_t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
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
        assert features.shape[1] == 36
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
    print("tcjqfd parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_only_tool_space_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, TILT_NOBLADE_PROJECT, "noblade_parity", seed=41,
                                       hidden=32, obs_dim=24, out_gain=0.01)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_noblade")
    assert bundle.manifest["observation"]["layout"] == "joint_only"
    assert bundle.manifest["observation"]["joint_features"] is True
    assert bundle.manifest["observation"]["target_source"] == "state"
    assert bundle.manifest["observation"]["joint_velocity_source"] == "finite_difference"
    assert bundle.manifest["observation"]["joint_history"] == 64
    assert bundle.manifest["observation"]["joint_velocity_smoothing"] == 0.3
    assert bundle.layers == [24, 32, 32, 6]
    assert bundle.describe_obs() == (
        "24 = ekf_on_blade[uw]/blade_radius (2) + ekf_velocity_blade[uw]/velocity_scale (2) + "
        "joint_target_offset/joint_scale (6) + leaky_integral (2) + joint_offset/joint_scale (6) + "
        "qd*joint_velocity_scale (6)")
    policy, observation, _, estimators, history = _tilt_training(TILT_NOBLADE_PROJECT.name)
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    tilt_kin = importlib.import_module("projects.my_scene_real_so101_tilt_c_jointact_q_fd_noblade.kinematics")
    chain = piper_x_chain(tilt_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, TILT_NOBLADE_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    integrator = policy.TargetIntegrator()
    executor_output = torch.zeros(1, 8)
    output = torch.zeros(1, 6)
    ema = bundle.action["ema"]
    rng = np.random.default_rng(29)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 12), (12, 18), (18, 24)]
    block_worst = np.zeros(len(blocks))
    reset_tick = 330
    for k in range(360):
        if k == reset_tick:
            controller.reset()
            runtime.models["ball"].reset(None, time=0.0)
            est_window.reset()
            joint_window.reset()
            output = torch.zeros_like(output)
            executor_output = torch.zeros_like(executor_output)
            episode_t = 0.0
            q = home + 0.05 * np.sin(0.3 * np.arange(6))
        else:
            episode_t = (k if k < reset_tick else k - reset_tick) * DT
            q = home + 0.06 * np.sin(0.8 * episode_t + np.arange(6))
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        ball = np.array([0.03 * math.sin(1.1 * episode_t), -0.02 * math.cos(0.8 * episode_t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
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
        assert features.shape[1] == 24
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
    print("noblade parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_only_tool_space_match_training_ur5(tmp_path):
    """UR5e chain version of the joint_only layout: 6 joint targets (no gripper) and ur5 joint history."""
    run, checkpoint, model = _make_run(tmp_path, UR5_NOBLADE_PROJECT, "ur5_noblade_parity", seed=41,
                                       hidden=32, obs_dim=24, out_gain=0.01)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_ur5_noblade")
    assert bundle.manifest["robot"] == "ur5"
    assert bundle.manifest["observation"]["layout"] == "joint_only"
    assert bundle.manifest["observation"]["joint_features"] is True
    assert bundle.manifest["observation"]["target_source"] == "state"
    assert bundle.manifest["observation"]["joint_velocity_source"] == "finite_difference"
    assert bundle.manifest["observation"]["joint_history"] == 64
    assert bundle.manifest["observation"]["joint_velocity_smoothing"] == 0.3
    assert bundle.manifest["action"] == {"step_rad": 0.04, "ema": 0.5, "max_offset_rad": 0.35}
    assert bundle.layers == [24, 32, 32, 6]
    assert bundle.describe_obs() == (
        "24 = ekf_on_blade[uw]/blade_radius (2) + ekf_velocity_blade[uw]/velocity_scale (2) + "
        "joint_target_offset/joint_scale (6) + leaky_integral (2) + joint_offset/joint_scale (6) + "
        "qd*joint_velocity_scale (6)")
    policy, observation, _, estimators, history = _tilt_training(UR5_NOBLADE_PROJECT.name)
    from shared.tool_control import ur5e_chain
    from shared.tool_control.robots import UR5E_JOINT_LIMITS

    ur5_kin = importlib.import_module(f"projects.{UR5_NOBLADE_PROJECT.name}.kinematics")
    chain = ur5e_chain(ur5_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower = np.asarray([a for a, _ in UR5E_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in UR5E_JOINT_LIMITS], float)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(ur5_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in UR5E_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, UR5_NOBLADE_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    integrator = policy.TargetIntegrator()
    executor_output = torch.zeros(1, 6)
    output = torch.zeros(1, 6)
    ema = bundle.action["ema"]
    rng = np.random.default_rng(29)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 12), (12, 18), (18, 24)]
    block_worst = np.zeros(len(blocks))
    reset_tick = 330
    for k in range(360):
        if k == reset_tick:
            controller.reset()
            runtime.models["ball"].reset(None, time=0.0)
            est_window.reset()
            joint_window.reset()
            output = torch.zeros_like(output)
            executor_output = torch.zeros_like(executor_output)
            episode_t = 0.0
            q = home + 0.05 * np.sin(0.3 * np.arange(6))
        else:
            episode_t = (k if k < reset_tick else k - reset_tick) * DT
            q = home + 0.06 * np.sin(0.8 * episode_t + np.arange(6))
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        ball = np.array([0.03 * math.sin(1.1 * episode_t), -0.02 * math.cos(0.8 * episode_t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "ur5.joint_position": joint_window.buffer,
            "ur5.joint_velocity": torch.tensor(controller.qd[None], dtype=torch.float32),
            "executor.output": executor_output,
            "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = ema * raw + (1.0 - ema) * output
            executor_obs = observation.ExecutorObs({
                "ur5.joint_position": torch.tensor(q[None], dtype=torch.float32),
                "ur5.joint_limits": limits,
                "policy.output": output,
                "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
            })
            executor_output = integrator(executor_obs)
            target = policy.decode_action(executor_output, executor_obs)["ur5"]
        assert features.shape[1] == 24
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
    print("ur5 noblade parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_only_absolute_ema_tool_space_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, TILT_ABS_PROJECT, "abs_parity", seed=43, hidden=32,
                                       obs_dim=18, out_gain=0.01)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_abs")
    assert bundle.manifest["observation"]["layout"] == "joint_only"
    assert bundle.manifest["observation"]["joint_features"] is True
    assert bundle.manifest["observation"]["target_source"] == "none"
    assert bundle.manifest["observation"]["joint_velocity_source"] == "finite_difference"
    assert bundle.manifest["observation"]["joint_history"] == 64
    assert bundle.manifest["observation"]["joint_velocity_smoothing"] == 0.3
    assert bundle.manifest["action"] == {"mode": "absolute_ema", "window_rad": 0.35, "alpha": 0.5}
    assert bundle.layers == [18, 32, 32, 6]
    assert bundle.describe_obs() == (
        "18 = ekf_on_blade[uw]/blade_radius (2) + ekf_velocity_blade[uw]/velocity_scale (2) + "
        "leaky_integral (2) + joint_offset/joint_scale (6) + qd*joint_velocity_scale (6)")
    policy, observation, _, estimators, history = _tilt_training(TILT_ABS_PROJECT.name)
    from shared.tool_control import piper_x_chain
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    tilt_kin = importlib.import_module(f"projects.{TILT_ABS_PROJECT.name}.kinematics")
    chain = piper_x_chain(tilt_kin.BLADE_TOOL, dtype=torch.float64)
    home = np.asarray(bundle.home_rad, float)
    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference", max_blind_s=0.2)
    controller.reset()
    limits = torch.tensor([[[a, b] for a, b in PIPER_X_JOINT_LIMITS]], dtype=torch.float32)
    runtime = _estimator_runtime(estimators, TILT_ABS_PROJECT / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    joint_window = history.HistoryWindow(torch.zeros(1, 6), policy.JOINT_HISTORY)
    integrator = policy.EmaTargetIntegrator()
    output = torch.zeros(1, 6)  # policy.output: no policy-layer action_ema, the executor carries the EMA
    rng = np.random.default_rng(31)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target": 0.0}
    blocks = [(0, 2), (2, 4), (4, 6), (6, 12), (12, 18)]
    block_worst = np.zeros(len(blocks))
    reset_tick = 330
    for k in range(360):
        if k == reset_tick:
            controller.reset()
            runtime.models["ball"].reset(None, time=0.0)
            est_window.reset()
            joint_window.reset()
            output = torch.zeros_like(output)
            integrator = policy.EmaTargetIntegrator()
            episode_t = 0.0
            q = home + 0.05 * np.sin(0.3 * np.arange(6))
        else:
            episode_t = (k if k < reset_tick else k - reset_tick) * DT
            reset_offset = 0.05 * np.sin(0.3 * np.arange(6)) if k > reset_tick else 0.0
            q = home + reset_offset + 0.06 * np.sin(0.8 * episode_t + np.arange(6))
        joint_window.push(torch.tensor(q[None], dtype=torch.float32))
        ball = np.array([0.03 * math.sin(1.1 * episode_t), -0.02 * math.cos(0.8 * episode_t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + episode_t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + episode_t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + episode_t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = chain.pose(torch.tensor([q], dtype=torch.float64))
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0].numpy(), position[0].numpy()
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        obs = observation.PolicyObs({
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "piper_x.joint_position": joint_window.buffer,
            "piper_x.joint_velocity": torch.tensor(controller.qd[None], dtype=torch.float32),
            "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = raw
            executor_obs = observation.ExecutorObs({
                "piper_x.joint_position": torch.tensor(q[None], dtype=torch.float32),
                "piper_x.joint_limits": limits,
                "policy.output": output,
                "simulation.time": torch.tensor([[episode_t]], dtype=torch.float32),
            })
            executor_output = integrator(executor_obs)
            target = policy.decode_action(executor_output, executor_obs)["piper_x"]
        assert features.shape[1] == 18
        diff = np.abs(np.asarray(record["features"]) - features[0].numpy())
        worst["features"] = max(worst["features"], float(diff.max()))
        for index, (a, b) in enumerate(blocks):
            block_worst[index] = max(block_worst[index], float(diff[a:b].max()))
        runner_raw = bundle.forward(np.asarray(record["features"], np.float32))
        worst["raw"] = max(worst["raw"], float(np.abs(runner_raw - raw[0].numpy()).max()))
        worst["action"] = max(worst["action"],
                              float(np.abs(np.asarray(record["action"]) - executor_output[0, :6].numpy()).max()))
        worst["target"] = max(worst["target"],
                              float(np.abs(np.asarray(record["would_command"]) - target[0, :6].numpy()).max()))
    print("abs parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5 and worst["target"] < 1e-5


def test_joint_only_manifest_validation():
    joint_only = {"format": "tool_space_ekf_v1", "joint_count": 6, "observation": {
        "layout": "joint_only", "joint_features": True, "target_source": "state",
        "joint_velocity_source": "finite_difference"}}
    assert observation_dim(joint_only) == 24
    assert observation_layout(joint_only) == [
        ("ekf_on_blade[uw]/blade_radius", 2), ("ekf_velocity_blade[uw]/velocity_scale", 2),
        ("joint_target_offset/joint_scale", 6), ("leaky_integral", 2),
        ("joint_offset/joint_scale", 6), ("qd*joint_velocity_scale", 6)]
    # The tool-space layout is the default and unchanged; joint_only rejects blade-space scales.
    assert observation_dim({"format": "tool_space_ekf_v1", "joint_count": 6, "observation": {}}) == 24
    assert observation_dim({"format": "tool_space_ekf_v1", "joint_count": 6,
                            "observation": {"joint_features": True}}) == 36
    del joint_only["observation"]["joint_features"]
    assert observation_dim(joint_only) == 24
    absolute = {"format": "tool_space_ekf_v1", "joint_count": 6, "observation": {
        "layout": "joint_only", "joint_features": True, "target_source": "none",
        "joint_velocity_source": "finite_difference"},
        "action": {"mode": "absolute_ema", "window_rad": 0.35, "alpha": 0.5}}
    assert observation_dim(absolute) == 18
    assert observation_layout(absolute) == [
        ("ekf_on_blade[uw]/blade_radius", 2), ("ekf_velocity_blade[uw]/velocity_scale", 2),
        ("leaky_integral", 2), ("joint_offset/joint_scale", 6), ("qd*joint_velocity_scale", 6)]


def test_tool_delta_features_actions_and_l3_match_training(tmp_path):
    run, checkpoint, model = _make_run(tmp_path, FLOAT_PROJECT, "float_parity", seed=5, hidden=32)
    bundle = export_checkpoint(checkpoint, tmp_path / "bundle_float")
    policy, observation, tilt_kin, estimators, history = _tilt_training()
    policy = importlib.import_module("projects.paddle_float_balance.policy")
    observation = importlib.import_module("projects.paddle_float_balance.observation")
    chain64 = SerialChain([(tuple(link[0]), tuple(link[1]), tuple(link[2]))
                           for link in bundle.manifest["tool_space"]["chain"]["links"]], None, dtype=float)
    target_controller = tilt_kin.controller(torch.float32, "cpu")
    home = np.asarray(bundle.home_rad, float)
    lower, upper = np.full(6, -2 * math.pi), np.full(6, 2 * math.pi)
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=_pose_matrix(tilt_kin.BLADE_TOOL),
                                        qd_source="finite_difference")
    controller.reset()
    runtime = _estimator_runtime(estimators, TILT_SCENE / "scene.yaml", history)
    est_window = history.HistoryWindow(torch.zeros(1, 3), policy.ESTIMATE_HISTORY)
    act_window = history.HistoryWindow(torch.zeros(1, 6), policy.ACTION_HISTORY)
    output = torch.zeros(1, 6)
    previous_offset = torch.zeros(1, 6)
    previous_joint = None
    ema = bundle.action["ema"]
    rng = np.random.default_rng(2)
    worst = {"features": 0.0, "raw": 0.0, "action": 0.0, "target_offset": 0.0, "l3": 0.0}
    blocks = [(0, 2), (2, 4), (4, 10), (10, 16), (16, 22), (22, 24)]
    block_worst = np.zeros(6)
    for k in range(120):
        t = k * DT
        q = home + 0.04 * np.sin(0.7 * t + np.arange(6))
        ball = np.array([0.03 * math.sin(1.1 * t), -0.02 * math.cos(0.8 * t), 0.02])
        ball[:2] += rng.normal(0.0, 0.002, 2)
        if k == 40:
            ball[0] += 0.04
        state = {"q": q.tolist(), "t": 100.0 + t, "T_world_control": np.eye(4).tolist()}
        record = controller.step(state, 100.0 + t, {"status": "seen", "on_blade_m": ball.tolist()},
                                 now=100.0 + t, image_age_s=0.0)
        assert record["would_command"] is not None, record.get("blocked")
        position, rotation = controller.chain64.pose(q[None])
        blade = np.eye(4)
        blade[:3, :3], blade[:3, 3] = rotation[0], position[0]
        orientation = quaternion_wxyz(blade[:3, :3])
        measured = blade[:3, :3] @ ball + blade[:3, 3]
        runtime.update("ball", None, torch.tensor(blade[None, :3, 3], dtype=torch.float32),
                       torch.tensor(orientation[None], dtype=torch.float32),
                       measured_position=torch.tensor(measured[None], dtype=torch.float32))
        est_window.push(runtime.read("ball", "estimated_on_blade"))
        act_window.push(output)
        position6, rotation6, _, _ = chain64.forward(q[None])
        jacobian6 = chain64.jacobian(q[None])[0]
        qd = np.asarray(controller.qd, float)
        linear = jacobian6[:3] @ qd
        angular = jacobian6[3:] @ qd
        qw = torch.tensor(quaternion_wxyz(rotation6[0])[None], dtype=torch.float32)
        obs = observation.PolicyObs({
            "simulation.time": torch.tensor([[k * DT]], dtype=torch.float32),
            "ball_truth.position": torch.zeros(1, 1, 3), "ball.linear_velocity": torch.zeros(1, 1, 3),
            "tool.position": torch.tensor(position6, dtype=torch.float32), "tool.orientation": qw,
            "tool.linear_velocity": torch.tensor(linear[None], dtype=torch.float32),
            "tool.angular_velocity": torch.tensor(angular[None], dtype=torch.float32),
            "blade.position": torch.zeros(1, 1, 3), "blade.orientation": torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]),
            "ball.estimated_on_blade": est_window.buffer,
            "ball.estimated_velocity_blade": runtime.read("ball", "estimated_velocity_blade"),
            "policy.output": act_window.buffer,
        })
        with torch.no_grad():
            features = policy.features(obs)
            raw = model.net(features)
            output = ema * raw + (1.0 - ema) * output
            target = policy.decode_action(output, obs, {"tool": previous_offset})["tool"]
            previous_offset = target
        assert float(raw.abs().max()) < 1.0
        diff = np.abs(np.asarray(record["features"]) - features[0].numpy())
        worst["features"] = max(worst["features"], float(diff.max()))
        for index, (a, b) in enumerate(blocks):
            block_worst[index] = max(block_worst[index], float(diff[a:b].max()))
        runner_raw = bundle.forward(np.asarray(record["features"], np.float32))
        worst["raw"] = max(worst["raw"], float(np.abs(runner_raw - raw[0].numpy()).max()))
        worst["action"] = max(worst["action"],
                              float(np.abs(np.asarray(record["action"]) - output[0].numpy()).max()))
        worst["target_offset"] = max(
            worst["target_offset"],
            float(np.abs(np.asarray(record["tool_target_offset"]) - target[0].numpy()).max()))
        if previous_joint is None:
            previous_joint = torch.tensor(q[None], dtype=torch.float32)
        torch_target, _ = target_controller.solve_offset(
            previous_joint, torch.tensor(np.asarray(record["tool_target_offset"])[None], dtype=torch.float32),
            measured_joints=torch.tensor(q[None], dtype=torch.float32), return_info=True)
        previous_joint = torch_target
        worst["l3"] = max(worst["l3"],
                          float(np.abs(np.asarray(record["l3_joint_targets"]) - torch_target[0].numpy()).max()))
    print("float parity:", worst, "blocks", block_worst)
    assert worst["features"] < 1e-5 and worst["raw"] < 1e-5 and worst["action"] < 1e-5
    assert worst["target_offset"] < 1e-5 and worst["l3"] < 1e-5


class FakeToolStation:
    """Read-only station with a rendered wrist frame; refuses motion."""

    def __init__(self, K, T_camera_blade, ball, home):
        self.K, self.T, self.ball = K, T_camera_blade, ball
        self.q = np.asarray(home, float)
        self.effort = None
        self.calls = []
        self.started = time.monotonic()

    def call(self, method, *args, **kwargs):
        self.calls.append(method)
        if method == "station.status":
            return {"execute": True, "blocked": None}
        if method == "station.joint_limits":
            return {"lower": [-6.28] * 6, "upper": [6.28] * 6, "margin_rad": 0.05}
        if method == "station.capture":
            rgb = np.zeros((480, 640, 3), np.uint8)
            camera = self.T @ np.r_[self.ball, 1.0]
            pixel = (self.K @ camera[:3])[:2] / camera[2]
            colour = cv2.cvtColor(np.uint8([[[20, 220, 235]]]), cv2.COLOR_HSV2RGB)[0, 0].tolist()
            cv2.circle(rgb, (int(round(pixel[0])), int(round(pixel[1]))),
                       int(round(self.K[0, 0] * 0.02 / camera[2])), colour, -1)
            return {"wrist_camera": {"rgb": rgb, "t": time.monotonic() - 0.02, "K": self.K}}
        raise AssertionError(f"unexpected call {method}")

    def read(self):
        state = {"q": self.q.tolist(), "t": time.monotonic(), "gripper_width": 0.03,
                 "protective_stop": False, "fault": False, "T_world_control": np.eye(4).tolist(),
                 "timestamp_clock": "sdk_or_host_elapsed"}
        if self.effort is not None:
            state["effort"] = np.asarray(self.effort, float).tolist()
        return state

    def servo_start(self, *args, **kwargs):
        raise AssertionError("dry run must not start the servo")

    def servo_target(self, *args, **kwargs):
        raise AssertionError("dry run must not send servo targets")


def test_runner_dry_run_tool_space_bundle_logs(tmp_path):
    from robot_toolkit.policy.runner import DeployConfig, run

    run_dir, checkpoint, _ = _make_run(tmp_path, FLOAT_PROJECT, "float_runner", seed=7, hidden=16)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "bundle_runner").path)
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
    station = FakeToolStation(K, T_camera_blade, np.array([0.01, -0.01, 0.02]), bundle.home_rad)
    station.effort = np.array([0.1, -0.2, -7.0, -1.9, 0.0, 0.05])
    summary = run(bundle, deploy, live=False, seconds=0.3, station=station, wait_ball_s=0.5, sleep=time.sleep)
    assert summary["spec"]["format"] == "tool_space_ekf_tooldelta_v1"
    records = [json.loads(line) for line in (Path(summary["directory"]) / "run.jsonl").read_text().splitlines()]
    acted = [record for record in records if record["would_command"] is not None]
    assert acted
    for record in acted:
        assert len(record["features"]) == 24 and len(record["raw_action"]) == 6
        assert len(record["tool_target_offset"]) == 6 and len(record["l3_joint_targets"]) == 6
        assert len(record["qd"]) == 6 and "l3" in record and "ekf" in record and "image_age_s" in record
    npz = np.load(summary["records_npz"])
    assert npz["features"].shape == (len(records), 24)
    assert npz["tool_target_offset"].shape == (len(records), 6) and npz["l3_joint_targets"].shape == (len(records), 6)
    assert npz["q"].shape == (len(records), 6) and npz["qd"].shape == (len(records), 6)
    assert npz["effort"].shape == (len(records), 6)
    np.testing.assert_allclose(npz["effort"], np.tile(station.effort, (len(records), 1)), atol=1e-5)
    assert records[0]["effort"] == pytest.approx(station.effort.tolist())
    metadata = summary["metadata"]
    assert metadata["bundle_sha256"] and metadata["calibration_sha256"] and metadata["deploy_sha256"]
    assert metadata["home_rad"] == summary["home_rad"] and metadata["station"]["status"]["execute"] is True


def _render_external_frame(K, T_world_optical, T_world_blade, ball_blade, radius=0.02, shape=(480, 640)):
    rgb = np.zeros((*shape, 3), np.uint8)
    depth = np.full(shape, 1.5, np.float32)
    colour = cv2.cvtColor(np.uint8([[[20, 220, 235]]]), cv2.COLOR_HSV2RGB)[0, 0].tolist()
    world = (T_world_blade @ np.r_[ball_blade, 1.0])[:3]
    centre = (np.linalg.inv(T_world_optical) @ np.r_[world, 1.0])[:3]
    X, Y = np.meshgrid(np.arange(shape[1], dtype=float), np.arange(shape[0], dtype=float))
    rays = np.stack([(X - K[0, 2]) / K[0, 0], (Y - K[1, 2]) / K[1, 1], np.ones_like(X)], axis=-1)
    a = (rays * rays).sum(-1)
    b = rays @ centre
    c = float(centre @ centre - radius * radius)
    disc = b * b - a * c
    hit = disc > 0
    t = np.where(hit, (b - np.sqrt(np.maximum(disc, 0.0))) / a, 0.0)
    front = hit & (t > 0.05)
    depth[front] = t[front]
    rgb[front] = colour
    return rgb, depth


class FakeExternalToolStation:
    """Read-only fixed-camera station for the UR5 external deploy config; refuses motion."""

    def __init__(self, K, T_reported, T_effective, T_world_control, T_tcp_blade, ball, q):
        self.K, self.T_reported, self.T_effective = K, T_reported, T_effective
        self.T_world_control, self.T_tcp_blade, self.ball = T_world_control, T_tcp_blade, ball
        self.q = np.asarray(q, float)
        self.started = time.monotonic()
        self.calls = []

    def call(self, method, *args, **kwargs):
        self.calls.append(method)
        if method == "station.status":
            return {"execute": True, "blocked": None}
        if method == "station.joint_limits":
            return {"lower": [-6.28] * 6, "upper": [6.28] * 6, "margin_rad": 0.05}
        if method == "station.capture":
            T_world_blade = self.T_world_control @ self.T_tcp_blade
            rgb, depth = _render_external_frame(self.K, self.T_effective, T_world_blade, self.ball)
            return {"external_camera": {"rgb": rgb, "depth_m": depth, "t": time.monotonic() - 0.02,
                                        "K": self.K, "T_world_optical": self.T_reported}}
        raise AssertionError(f"unexpected call {method}")

    def read(self):
        return {"q": self.q.tolist(), "t": time.monotonic() - self.started, "gripper_width": 0.03,
                "protective_stop": False, "fault": False, "T_world_control": self.T_world_control.tolist()}

    def control_pose(self, q):
        return self.T_world_control.copy()

    def servo_start(self, *args, **kwargs):
        raise AssertionError("dry run must not start the servo")

    def servo_target(self, *args, **kwargs):
        raise AssertionError("dry run must not send servo targets")

    def servo_stop(self):
        raise AssertionError("dry run must not stop a servo")


def test_ur5_joint_only_bundle_runs_with_ur5_deploy_configs(tmp_path):
    from robot_toolkit.policy.runner import DeployConfig, load_geometry, run

    run_dir, checkpoint, _ = _make_run(tmp_path, UR5_NOBLADE_PROJECT, "ur5_deploy_runner", seed=7, hidden=16,
                                       obs_dim=24)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "bundle_ur5_runner").path)
    assert bundle.manifest["robot"] == "ur5" and bundle.manifest["observation"]["layout"] == "joint_only"
    configs = Path(__file__).resolve().parents[1] / "configs" / "policy"
    ball = np.array([0.01, -0.01, 0.02])

    wrist = dataclasses.replace(DeployConfig.load(configs / "ur5e_pingpong.json"),
                                output_root=tmp_path / "runs")
    geometry = load_geometry(wrist, 6)
    station = FakeToolStation(geometry.K, geometry.T_camera_blade, ball,
                              bundle.home_rad + geometry.home_shift)
    summary = run(bundle, wrist, live=False, seconds=0.25, station=station, wait_ball_s=0.5, sleep=time.sleep)
    assert summary["camera_kind"] == "wrist" and summary["stop_reason"] == "time_limit"
    assert summary["first_detection"]["status"] == "seen" and summary["ball_seen_ticks"] >= 1
    records = [json.loads(line) for line in (Path(summary["directory"]) / "run.jsonl").read_text().splitlines()]
    acted = [record for record in records if record["would_command"] is not None]
    assert acted and all(len(record["features"]) == 24 and len(record["would_command"]) == 6 for record in acted)

    external = dataclasses.replace(DeployConfig.load(configs / "ur5e_pingpong_ext.json"),
                                   output_root=tmp_path / "runs_ext")
    geometry = load_geometry(external, 6)
    T_reported = geometry.T_camera_blade
    T_effective = geometry.adjust @ T_reported if geometry.adjust is not None else T_reported
    T_tcp_blade = np.asarray(external.T_tcp_blade, float)
    cam_z = T_effective[:3, 2]
    T_world_blade = np.eye(4)
    T_world_blade[:3, 3] = T_effective[:3, 3] + cam_z * (0.45 / max(1e-6, -cam_z[2]))
    T_world_control = T_world_blade @ np.linalg.inv(T_tcp_blade)
    station = FakeExternalToolStation(geometry.K, T_reported, T_effective, T_world_control, T_tcp_blade,
                                      ball, bundle.home_rad)
    summary = run(bundle, external, live=False, seconds=0.25, station=station, wait_ball_s=0.5, sleep=time.sleep)
    assert summary["camera_kind"] == "external" and summary["stop_reason"] == "time_limit"
    assert summary["first_detection"]["status"] == "seen" and summary["ball_seen_ticks"] >= 1
    records = [json.loads(line) for line in (Path(summary["directory"]) / "run.jsonl").read_text().splitlines()]
    acted = [record for record in records if record["would_command"] is not None]
    assert acted and all(len(record["features"]) == 24 and len(record["would_command"]) == 6 for record in acted)


# --------------------------------------------------------------------------- generic action contract
TMP_ACTION_PROJECT = (RLINF / "projects" /
                      "my_scene_real_so101_tilt_c_jointact_q_fd_noblade_edge_tmp_actionmode")
TMP_ACTION_ABS_PROJECT = (RLINF / "projects" /
                          "my_scene_real_so101_tilt_c_jointact_q_fd_noblade_edge_tmp_actionmode_abs")


def _bundle_contract(bundle, form):
    action = bundle.action
    limits = bundle.manifest["tool_space"]["joint_limits"]
    n = bundle.joint_count
    if form == "absolute":
        window_rad = float(action["window_rad"])
        ema = float(action["alpha"])
        step_rad = None
    else:
        window_rad = float(action["max_offset_rad"])
        ema = float(action["ema"])
        step_rad = float(action["step_rad"])
    return {
        "version": 1, "space": "joint", "form": form, "robot": bundle.robot,
        "joint_names": [f"joint{i + 1}" for i in range(n)], "hold": {},
        "window": {"center_rad": [float(v) for v in bundle.home_rad], "half_range_rad": window_rad},
        "step_rad": step_rad, "ema": ema, "rate_limit_rad": None,
        "limits": {"lower_rad": [float(a) for a, _ in limits], "upper_rad": [float(b) for _, b in limits]},
        "decision_dt_s": bundle.decision_dt_s, "target_lpf_s": 0.0, "target_lpf_range_s": None,
        "reset": {"previous_target": "measured_joints",
                  "action_ema_previous": 0.0 if form == "incremental" else None},
    }


def _with_contract(bundle, contract):
    manifest = json.loads(json.dumps(bundle.manifest))
    manifest["action_contract"] = contract
    validate_manifest(manifest)
    return PolicyBundle(manifest, bundle.weights, bundle.path, bundle.estimator, bundle.estimation_dir)


def _decode_sequence(bundle, lower, upper, ticks=70, reset_tick=30):
    controller = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6),
                                        T_control_blade=np.eye(4), qd_source="finite_difference",
                                        max_blind_s=0.2)
    controller.reset()
    rng = np.random.default_rng(20261230)
    home = np.asarray(bundle.home_rad, float)
    trace = []
    for k in range(ticks):
        if k == reset_tick:
            controller.reset()
        q = home + 0.05 * np.sin(0.4 * k + np.arange(6))
        obs = rng.normal(0.0, 0.6, bundle.obs_dim).astype(np.float32)
        record = controller.decide(obs, q, {})
        trace.append((np.asarray(record["action"], float), np.asarray(record["would_command"], float)))
    return trace


@pytest.mark.parametrize("project,name,form,obs_dim,qd_source", [
    (TILT_PROJECT, "tilt_contract", "incremental", 24, "finite_difference"),
    (TILT_NOBLADE_PROJECT, "noblade_contract", "incremental", 24, "finite_difference"),
    (TILT_ABS_PROJECT, "abs_contract", "absolute", 18, "finite_difference"),
])
def test_action_contract_decode_matches_legacy_controllers(tmp_path, project, name, form, obs_dim, qd_source):
    if form == "absolute":
        run, checkpoint, _ = _make_run(tmp_path, project, name, seed=43, hidden=16, obs_dim=obs_dim, out_gain=0.01)
    else:
        run, checkpoint, _ = _make_run(tmp_path, project, name, seed=41, hidden=16, obs_dim=obs_dim, out_gain=0.05)
    bundle = export_checkpoint(checkpoint, tmp_path / f"bundle_{name}")
    assert bundle.action_contract is None  # existing bundles keep the legacy decode
    from shared.tool_control.robots import PIPER_X_JOINT_LIMITS

    lower = np.asarray([a for a, _ in PIPER_X_JOINT_LIMITS], float)
    upper = np.asarray([b for _, b in PIPER_X_JOINT_LIMITS], float)
    legacy = _decode_sequence(bundle, lower, upper)
    contract_bundle = _with_contract(bundle, _bundle_contract(bundle, form))
    contracted = _decode_sequence(contract_bundle, lower, upper)
    worst_action = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(legacy, contracted))
    worst_target = max(float(np.abs(a[1] - b[1]).max()) for a, b in zip(legacy, contracted))
    assert worst_action < 1e-6 and worst_target < 1e-6, (worst_action, worst_target)


def test_action_contract_validation_and_smoothing_override():
    from robot_toolkit.policy.contract import (ContractError, smoothing_from_contract,
                                               validate_action_contract)

    contract = {
        "version": 1, "space": "joint", "form": "incremental", "robot": "piper_x",
        "joint_names": ["joint1", "joint2"], "hold": {},
        "window": {"center_rad": [0.0, 0.0], "half_range_rad": 0.35},
        "step_rad": 0.04, "ema": 0.5, "rate_limit_rad": None,
        "limits": {"lower_rad": [-1.0, -1.0], "upper_rad": [1.0, 1.0]},
        "decision_dt_s": 1.0 / 30.0, "target_lpf_s": 0.12, "target_lpf_range_s": [0.10, 0.14],
        "reset": {"previous_target": "measured_joints", "action_ema_previous": 0.0},
    }
    validate_action_contract(contract, 2)
    for mutation in ({"form": "velocity"}, {"space": "tool"}, {"joint_names": ["joint1"]},
                     {"ema": 0.0}, {"step_rad": -0.1}):
        bad = dict(contract, **mutation)
        with pytest.raises(ContractError):
            validate_action_contract(bad, 2)
    # bundle contract wins when the deploy config has no explicit smoothing
    assert smoothing_from_contract(contract, 0.0, False) == (0.12, False, None)
    # a contradicting explicit deploy value is rejected unless explicitly overridden (and logged)
    with pytest.raises(ContractError):
        smoothing_from_contract(contract, 0.0, True)
    value, override, message = smoothing_from_contract(contract, 0.0, True, allow_override=True)
    assert (value, override) == (0.0, True) and "override" in message
    # legacy bundles without a contract keep the deploy value unchanged
    assert smoothing_from_contract(None, 0.0, True) == (0.0, False, None)


@pytest.mark.skipif(not (TMP_ACTION_PROJECT / "policy.py").is_file()
                    or not (TMP_ACTION_ABS_PROJECT / "policy.py").is_file(),
                    reason="needs the temporary framework-action project copies")
def test_framework_action_export_emits_contract(tmp_path):
    for project, name, form, expected_lpf in ((TMP_ACTION_PROJECT, "tmp_action", "incremental", 0.12),
                                              (TMP_ACTION_ABS_PROJECT, "tmp_action_abs", "absolute", 0.12)):
        if str(RLINF) not in sys.path:
            sys.path.insert(0, str(RLINF))
        policy = importlib.import_module(f"projects.{project.name}.policy")
        run = tmp_path / f"run_{name}"
        experiment = run / "snapshot" / "source" / "_experiment_test"
        experiment.mkdir(parents=True)
        for filename in PROJECT_FILES:
            if (project / filename).is_file():
                shutil.copy2(project / filename, experiment / filename)
        torch.manual_seed(5)
        obs_dim = 24 if form == "incremental" else 18

        class Config:
            hidden_dims = [16, 16]

        model = policy.Policy(Config())
        with torch.no_grad():
            model.net(torch.zeros(1, obs_dim))
            model.value_head(torch.zeros(1, obs_dim + 10))
        weights = run / project.name / "checkpoints" / "global_step_50" / "actor" / "model_state_dict"
        weights.mkdir(parents=True)
        torch.save({f"model.{key}": value for key, value in model.state_dict().items()}, weights / "full_weights.pt")
        spec, _, _ = derive_spec(weights.parents[1])
        contract = spec["action_contract"]
        assert contract["form"] == form and contract["space"] == "joint"
        assert contract["target_lpf_s"] == pytest.approx(expected_lpf)
        assert contract["target_lpf_range_s"] == [0.10, 0.14]
        assert len(contract["joint_names"]) == 6
        assert contract["decision_dt_s"] == pytest.approx(DT)
        if form == "incremental":
            assert contract["step_rad"] == pytest.approx(0.04)
        else:
            assert contract["step_rad"] is None and contract["window"]["half_range_rad"] == pytest.approx(0.35)
