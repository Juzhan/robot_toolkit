"""Offline tests for the policy deployment package (bundle, export, controller parity, detector, runner)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")

from robot_toolkit.policy.ball import WristBallDetector, view_angle_deg
from robot_toolkit.policy.bundle import (ManifestError, PolicyBundle, observation_dim,
                                         validate_manifest)
from robot_toolkit.policy.controller import JointDeltaController
from robot_toolkit.policy.export import export_checkpoint, export_legacy, load_template
from robot_toolkit.policy.runner import DeployConfig, run
from robot_toolkit.policy.source import (SnapshotError, derive_spec, load_policy,
                                         policy_from_checkpoint, policy_from_legacy)

TEMPLATE = "piper_joint_delta"
HOME = [-0.047456, 0.532308, -0.327319, -0.117897, -0.106971, 0.0]


def _manifest(obs_dim=36, layers=(36, 16, 8, 6), **overrides):
    manifest = load_template(TEMPLATE)
    manifest["home_rad"] = list(HOME)
    manifest["network"] = {"activation": "tanh", "layers": list(layers)}
    manifest["source"] = {"kind": "test"}
    manifest.update(overrides)
    return manifest


def _random_weights(layers, seed=0):
    rng = np.random.default_rng(seed)
    packed = []
    for in_size, out_size in zip(layers[:-1], layers[1:]):
        packed.append((rng.normal(0, 0.2, (out_size, in_size)).astype(np.float32),
                       rng.normal(0, 0.1, (out_size,)).astype(np.float32)))
    return packed


def _torch_actor(layers, seed=0):
    torch.manual_seed(seed)
    modules = []
    for index, (in_size, out_size) in enumerate(zip(layers[:-1], layers[1:])):
        linear = torch.nn.Linear(in_size, out_size)
        modules.append(linear)
        if index < len(layers) - 2:
            modules.append(torch.nn.Tanh())
    return torch.nn.Sequential(*modules)


# --------------------------------------------------------------------------- bundle
def test_bundle_round_trip_and_numpy_forward_matches_torch(tmp_path):
    layers = [36, 16, 8, 6]
    manifest = _manifest(layers=layers)
    net = _torch_actor(layers, seed=1)
    weights = [(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy())
               for layer in net if isinstance(layer, torch.nn.Linear)]
    directory = tmp_path / "bundle"
    PolicyBundle.save(directory, manifest, weights)
    loaded = PolicyBundle.load(directory)
    assert loaded.layers == layers
    assert loaded.obs_dim == 36 and loaded.act_dim == 6
    assert (directory / "policy.json").is_file() and (directory / "actor.npz").is_file()
    rng = np.random.default_rng(2)
    obs = rng.normal(0, 1.5, (4, 36)).astype(np.float32)
    with torch.inference_mode():
        expected = net(torch.from_numpy(obs)).numpy()
    got = loaded.forward(obs)
    assert got.shape == (4, 6)
    assert np.allclose(got, expected, atol=1e-5, rtol=1e-5)
    assert np.allclose(loaded.forward(obs[0]), expected[0], atol=1e-5, rtol=1e-5)

    # Manifest validation rejects wrong dimensions and weight shapes.
    bad = _manifest(layers=[34, 16, 6])
    with pytest.raises(ManifestError, match="observation layout"):
        validate_manifest(bad)
    bad = _manifest(layers=[36, 16, 5])
    with pytest.raises(ManifestError, match="joint_count"):
        validate_manifest(bad)
    with pytest.raises(ManifestError, match="weight layers|shape"):
        PolicyBundle.save(tmp_path / "bad", manifest, weights[:-1])
    # Tampering with the saved manifest is caught on load.
    tampered = json.loads((directory / "policy.json").read_text())
    tampered["network"]["layers"] = [34, 16, 8, 6]
    (directory / "policy.json").write_text(json.dumps(tampered))
    with pytest.raises(ManifestError):
        PolicyBundle.load(directory)


# --------------------------------------------------------------------------- export
def _synthetic_so101_checkpoint(path, layers, seed=3):
    net = _torch_actor(layers, seed=seed)
    model = {}
    linear_indices = [index for index, layer in enumerate(net) if isinstance(layer, torch.nn.Linear)]
    for layer_index in linear_indices:
        layer = net[layer_index]
        model[f"actor.{layer_index}.weight"] = layer.weight.detach().clone()
        model[f"actor.{layer_index}.bias"] = layer.bias.detach().clone()
    model["log_std"] = torch.full((layers[-1],), -0.69)
    torch.save({"model": model, "args": {"integral_tau": 1.5, "act_hist": 3, "max_latency": 6}}, path)
    return net


def _write_snapshot(run, *, robot="piper_x", home=HOME, blade_radius=0.08, ball_radius=0.02,
                    decision_dt="1 / 30", action_step=0.04, max_offset=0.35, action_history=3,
                    fd_alpha=0.5, integral_tau=1.5, integral_from_start=True, ema=0.5,
                    joint_scale=0.2, velocity_scale=0.5, joint_velocity_scale=0.1,
                    flat_args=None, omit_policy_constant=None):
    """Write a minimal frozen RLinf training snapshot under ``run`` (the layout derive_spec reads)."""
    experiment = Path(run) / "snapshot" / "source" / "_experiment_test"
    experiment.mkdir(parents=True)
    home_values = tuple(float(value) for value in home)
    (experiment / "paddle.py").write_text(
        f"""HOME = {home_values!r}
GRIP = (0.0, 0.0)
BLADE_RADIUS = {blade_radius!r}
BALL_RADIUS = {ball_radius!r}
DECISION_DT = {decision_dt}
""", encoding="utf-8")
    constants = {
        "ACTION_STEP": action_step, "MAX_OFFSET": max_offset, "BALL_HISTORY": 300,
        "ACTION_HISTORY": action_history, "JOINT_HISTORY": False, "FD_ALPHA": fd_alpha,
        "INTEGRAL_TAU": integral_tau, "INTEGRAL_FROM_START": integral_from_start,
    }
    if omit_policy_constant:
        constants.pop(omit_policy_constant)
    lines = [f"{key} = {value!r}" for key, value in constants.items()]
    args = flat_args if flat_args is not None else (
        "position, velocity, joints, arm.joint_velocity[:, :6] * "
        f"{joint_velocity_scale}, obs.policy.output, integral")
    (experiment / "policy.py").write_text("\n".join(lines) + f"""

def features(obs):
    ball, blade, arm = obs.ball, obs.blade, obs.{robot}
    on_blade = ball_on_blade(ball.position, blade.position, blade.orientation)
    position = on_blade[:, -1, :2] / BLADE_RADIUS
    velocity = fd_velocity(on_blade) / {velocity_scale}
    joints = (arm.joint_position[:, :6] - arm.joint_position.new_tensor(HOME)) / {joint_scale}
    integral = leaky_integral(on_blade[:, :, :2] / BLADE_RADIUS, obs.simulation.time)
    return flat({args})


def decode_action(action, obs, previous):
    limits = obs.{robot}.joint_limits[:, :6]
    return {{'{robot}': previous['{robot}'][:, :6] + ACTION_STEP * action.clamp(-1.0, 1.0)}}
""", encoding="utf-8")
    (experiment / "scene.yaml").write_text(f"""schema_version: 1
name: world
entities:
- name: {robot}
  factory: {robot}
  kind: robot
- name: ball
  factory: ball
  kind: entity
policy:
  layers:
    policy:
      model: .policy:Policy
      period: 0.03333333333333333
      action_ema: {ema}
      inputs:
      - simulation.time
      history:
        ball.position: 300
        policy: {action_history}
  decode: .policy:decode_action
""", encoding="utf-8")
    return experiment


def _write_rlinf_checkpoint(checkpoint_dir, net, *, state=None):
    """Save Sequential/ActorCritic weights as an RLinf full_weights.pt (model.net.* keys, unflipped)."""
    weights_path = Path(checkpoint_dir) / "actor" / "model_state_dict" / "full_weights.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    source = state if state is not None else net.state_dict()
    saved = {}
    for key, value in source.items():
        if key.startswith("actor."):
            saved["model.net." + key[len("actor."):]] = value.detach().clone()
        elif key.startswith("model.net.") or key == "log_std":
            saved[key] = value.detach().clone()
    if not any(key.startswith("model.net.") for key in saved):
        for key, value in source.items():
            saved["model.net." + key] = value.detach().clone()
    torch.save(saved, weights_path)
    return weights_path


def test_export_legacy_controller_and_template_checks(tmp_path):
    layers = [36, 16, 16, 6]
    so101_src = tmp_path / "controller.pt"
    net = _synthetic_so101_checkpoint(so101_src, layers)
    bundle = policy_from_legacy(so101_src, TEMPLATE)
    assert bundle.layers == layers
    assert bundle.history_order == "newest_first"
    assert bundle.manifest["source"]["kind"] == "so101_controller"
    assert bundle.manifest["source"]["sha256"] == hashlib.sha256(so101_src.read_bytes()).hexdigest()
    obs = np.random.default_rng(4).normal(0, 1, (2, 36)).astype(np.float32)
    with torch.inference_mode():
        expected = net(torch.from_numpy(obs)).numpy()
    assert np.allclose(bundle.forward(obs), expected, atol=1e-5, rtol=1e-5)

    cache = tmp_path / "legacy_bundle"
    exported = export_legacy(so101_src, TEMPLATE, cache)
    loaded = PolicyBundle.load(cache)
    assert loaded.history_order == "newest_first"
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
               for a, b in zip(exported.weights, loaded.weights))
    assert np.allclose(loaded.forward(obs), expected, atol=1e-5, rtol=1e-5)
    assert load_policy(bundle=cache).history_order == "newest_first"

    # Refuses when the template dimensions or training args disagree with the controller.
    bad_template = load_template(TEMPLATE)
    bad_template["observation"]["integral_tau_s"] = 0
    bad_path = tmp_path / "bad_template.json"
    bad_path.write_text(json.dumps(bad_template))
    with pytest.raises(ValueError, match="observation"):
        policy_from_legacy(so101_src, bad_path)
    with pytest.raises(ValueError, match="joint_count"):
        short_src = tmp_path / "short.pt"
        _synthetic_so101_checkpoint(short_src, [36, 16, 16, 5])
        policy_from_legacy(short_src, TEMPLATE)
    with pytest.raises(ValueError):
        load_policy(checkpoint=so101_src, template=TEMPLATE)
    with pytest.raises(ValueError, match="exactly one"):
        load_policy()


def test_spec_derivation_from_snapshot_and_rejections(tmp_path):
    run = tmp_path / "run"
    experiment = _write_snapshot(run, home=HOME)
    checkpoint = run / "experiment" / "checkpoints" / "global_step_7"
    net = _torch_actor([36, 16, 16, 6], seed=6)
    weights_path = _write_rlinf_checkpoint(checkpoint, net)
    spec, weights, found_experiment = derive_spec(checkpoint)
    assert weights == weights_path.resolve()
    assert found_experiment == experiment.resolve()
    assert spec["format"] == "joint_delta_v1"
    assert spec["robot"] == "piper_x"
    assert spec["joint_count"] == 6
    assert spec["history_order"] == "oldest_first"
    assert spec["home_rad"] == pytest.approx(HOME)
    assert spec["decision_dt_s"] == pytest.approx(1.0 / 30.0)
    assert spec["observation"] == {
        "blade_radius_m": 0.08, "ball_radius_m": 0.02, "velocity_scale": 0.5, "fd_alpha": 0.5,
        "joint_scale": 0.2, "joint_velocity_scale": 0.1, "joint_velocity_smoothing": 0.3,
        "action_history": 3, "integral_tau_s": 1.5,
    }
    assert spec["action"] == {"step_rad": 0.04, "ema": 0.5, "max_offset_rad": 0.35}
    bundle = policy_from_checkpoint(checkpoint)
    # Weights are used as-is: same rows/columns as the checkpoint (no history flip, no rename).
    assert np.array_equal(bundle.weights[0][0], net[0].weight.detach().numpy())
    assert np.array_equal(bundle.weights[2][0], net[4].weight.detach().numpy())
    assert bundle.manifest["source"]["kind"] == "rlinf_checkpoint"

    # A missing constant is refused with the constant name.
    missing_run = tmp_path / "missing"
    _write_snapshot(missing_run, omit_policy_constant="MAX_OFFSET")
    missing_checkpoint = missing_run / "experiment" / "checkpoints" / "global_step_1"
    _write_rlinf_checkpoint(missing_checkpoint, _torch_actor([36, 8, 6], seed=1))
    with pytest.raises(SnapshotError, match="MAX_OFFSET"):
        derive_spec(missing_checkpoint)

    # A different flat(...) order is refused.
    wrong_order_run = tmp_path / "wrong_order"
    _write_snapshot(wrong_order_run, flat_args=(
        "velocity, position, joints, arm.joint_velocity[:, :6] * 0.1, obs.policy.output, integral"))
    wrong_checkpoint = wrong_order_run / "experiment" / "checkpoints" / "global_step_1"
    _write_rlinf_checkpoint(wrong_checkpoint, _torch_actor([36, 8, 6], seed=1))
    with pytest.raises(SnapshotError, match=r"flat\(\.\.\.\) order"):
        policy_from_checkpoint(wrong_checkpoint)

    # Different feature scales are refused.
    wrong_scale_run = tmp_path / "wrong_scale"
    _write_snapshot(wrong_scale_run, joint_scale=0.3)
    wrong_scale_checkpoint = wrong_scale_run / "experiment" / "checkpoints" / "global_step_1"
    _write_rlinf_checkpoint(wrong_scale_checkpoint, _torch_actor([36, 8, 6], seed=1))
    with pytest.raises(SnapshotError, match="joint scale"):
        policy_from_checkpoint(wrong_scale_checkpoint)


def test_export_cache_round_trip(tmp_path):
    run = tmp_path / "run"
    _write_snapshot(run, home=HOME)
    checkpoint = run / "experiment" / "checkpoints" / "global_step_1"
    net = _torch_actor([36, 16, 16, 6], seed=6)
    _write_rlinf_checkpoint(checkpoint, net)
    out = tmp_path / "cache"
    exported = export_checkpoint(checkpoint, out)
    assert (out / "policy.json").is_file() and (out / "actor.npz").is_file()
    loaded = PolicyBundle.load(out)
    assert loaded.history_order == "oldest_first"
    assert loaded.manifest == exported.manifest
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
               for a, b in zip(exported.weights, loaded.weights))
    assert np.array_equal(loaded.weights[0][0], net[0].weight.detach().numpy())
    obs = np.random.default_rng(9).normal(0, 1, (3, 36)).astype(np.float32)
    assert np.allclose(loaded.forward(obs), exported.forward(obs), atol=0, rtol=0)
    assert load_policy(bundle=out).history_order == "oldest_first"


def test_observation_dim_layout():
    manifest = load_template(TEMPLATE)
    assert observation_dim(manifest) == 4 + 2 * 6 + 3 * 6 + 2 == 36
    manifest["observation"]["integral_tau_s"] = 0
    assert observation_dim(manifest) == 34
    manifest["observation"]["action_history"] = 1
    assert observation_dim(manifest) == 4 + 12 + 6 == 22
    tool = {"format": "tool_space_ekf_v1", "joint_count": 6, "observation": {}}
    assert observation_dim(tool) == 24
    tool["observation"]["joint_features"] = True
    assert observation_dim(tool) == 36


# --------------------------------------------------------------------------- parity
def test_parity_with_reference_so_controller(tmp_path):
    reference_path = Path("/home/jz/ws/StrangeLoop/data/real-robot/pingpong/wrist_policy_run.py")
    so101_repo = Path("/home/jz/ws/so101-piper")
    if not reference_path.is_file() or not so101_repo.is_dir():
        pytest.skip("reference wrist_policy_run.py or so101-piper is not available")
    reference_dir = str(reference_path.parent)
    added = []
    for path in (reference_dir, str(so101_repo)):
        if path not in sys.path:
            sys.path.insert(0, path)
            added.append(path)
    try:
        try:
            import wrist_policy_run as reference
        except Exception as error:  # noqa: BLE001 - optional reference checkout
            pytest.skip(f"cannot import the reference SoController: {error}")
        from sim.ppo import ActorCritic

        home = np.asarray(reference.HOME, float)
        torch.manual_seed(7)
        net = ActorCritic(36, 6, hidden=16, layers=2)
        # RLinf checkpoint: unflipped weights, model.net.* keys, snapshot with the StrangeLoop PiPER constants.
        run = tmp_path / "run"
        _write_snapshot(run, robot="piper_x", home=home, blade_radius=reference.SoController.BLADE_R,
                        action_step=reference.SoController.ACTION_SCALE, max_offset=10.0,
                        fd_alpha=reference.SoController.FD_ALPHA, ema=0.5, action_history=3, integral_tau=1.5)
        checkpoint = run / "experiment" / "checkpoints" / "global_step_1"
        _write_rlinf_checkpoint(checkpoint, net, state=net.state_dict())
        ours_bundle = policy_from_checkpoint(checkpoint)
        assert np.array_equal(ours_bundle.weights[0][0], net.actor[0].weight.detach().numpy())

        # Legacy reference checkpoint: the same network with the action-history columns flipped to
        # newest-first, which SoController reads with its newest-first history.
        base = 4 + 2 * 6
        history, n = 3, 6
        flipped = {key: value.detach().clone() for key, value in net.state_dict().items()}
        weight0 = net.actor[0].weight.detach().clone()
        block = weight0[:, base:base + history * n].reshape(weight0.shape[0], history, n)
        weight0[:, base:base + history * n] = block.flip(1).reshape(weight0.shape[0], history * n)
        flipped["actor.0.weight"] = weight0
        ckpt_path = tmp_path / "parity_controller.pt"
        torch.save({"model": flipped, "args": {"integral_tau": 1.5, "act_hist": 3}}, ckpt_path)

        limits = {"lower": [-3.14] * 6, "upper": [3.14] * 6, "margin_rad": 0.05}
        shift = np.array([0.0, 0.01, -0.02, 0.0, 0.0, 0.005])
        margin = limits["margin_rad"]
        ours = JointDeltaController(ours_bundle, np.asarray(limits["lower"]) + margin,
                                    np.asarray(limits["upper"]) - margin, shift)
        theirs = reference.SoController(str(ckpt_path), limits, margin, shift, action_ema=0.5)

        rng = np.random.default_rng(8)
        q = home + shift + rng.normal(0, 0.01, 6)
        t = 100.0
        frame_t = 1000.0
        ball = np.array([0.01, -0.005, 0.02])
        checked_commands = 0
        for tick in range(40):
            # Fixed decision period as in training (the runner's qd divides by decision_dt_s, not the
            # wall-clock tick interval; the jittered-timestamp case is tested in test_policy_juggle.py).
            dt = 1.0 / 30.0
            t += dt
            q = q + rng.normal(0, 0.002, 6)
            if tick % 5 == 0:
                frame_t += 0.033  # some ticks repeat the last frame
            if tick == 12 or tick == 13:
                detection = {"status": "not_seen"}
            elif tick == 20:
                detection = {"status": "seen", "on_blade_m": [0.05, 0.05, 0.02]}  # glitch -> gated
            else:
                ball = ball + rng.normal(0, 0.002, 3) * [1, 1, 0]
                ball[2] = 0.02
                detection = {"status": "seen", "on_blade_m": ball.tolist()}
            state = {"q": q.copy(), "t": t}
            reference_record = theirs.step(state, frame_t, detection)
            record = ours.step({"q": q.copy(), "t": t}, frame_t, detection)
            assert record.get("blocked") == reference_record.get("blocked"), tick
            assert record.get("ball_gated") == reference_record.get("ball_gated"), tick
            if reference_record.get("ball_filtered_m") is not None:
                assert np.allclose(record["ball_filtered_m"], reference_record["ball_filtered_m"],
                                   atol=1e-6, rtol=0), tick
            if reference_record["would_command"] is None:
                assert record["would_command"] is None, tick
                continue
            checked_commands += 1
            assert np.allclose(record["action"], reference_record["action"], atol=1e-6, rtol=0), tick
            assert np.allclose(record["would_command"], reference_record["would_command"], atol=1e-6, rtol=0), tick
            assert abs(record["max_step_rad"] - reference_record["max_step_rad"]) < 1e-6, tick
        assert checked_commands > 20
    finally:
        for path in added:
            if path in sys.path:
                sys.path.remove(path)


def test_controller_clips_target_to_home_max_offset(tmp_path):
    manifest = _manifest(layers=[36, 4, 6])
    weights = [(np.zeros((4, 36), np.float32), np.ones(4, np.float32)),  # hidden = tanh(1)
               (np.full((6, 4), 100.0, np.float32), np.zeros(6, np.float32))]  # raw action >> 1 -> clipped to +1
    manifest["action"]["max_offset_rad"] = 0.05
    manifest["action"]["ema"] = 1.0
    bundle = PolicyBundle.save(tmp_path / "b", manifest, weights)
    limits = {"lower": [-3.14] * 6, "upper": [3.14] * 6, "margin_rad": 0.05}
    controller = JointDeltaController(bundle, np.asarray(limits["lower"]) + 0.05,
                                      np.asarray(limits["upper"]) - 0.05, np.zeros(6))
    state = {"q": np.asarray(HOME) - 0.04, "t": 1.0}
    detection = {"status": "seen", "on_blade_m": [0.0, 0.0, 0.02]}
    record = controller.step(state, 0.0, detection)
    assert np.isfinite(record["would_command"]).all()
    assert np.array_equal(record["action"], np.ones(6, np.float32))
    state = {"q": np.asarray(HOME), "t": 1.03}
    record = controller.step(state, 0.033, detection)
    target = np.asarray(record["would_command"])
    assert np.all(target <= np.asarray(HOME) + 0.05 + 1e-9)
    assert np.all(target >= np.asarray(HOME) - 0.05 - 1e-9)


# --------------------------------------------------------------------------- detector
def _camera_and_transform():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, 0.3]
    return K, T


def _render_ball(K, T, ball, radius=0.02, shape=(480, 640)):
    rgb = np.zeros((*shape, 3), np.uint8)
    hsv = np.uint8([[[20, 220, 235]]])
    colour = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].tolist()
    camera = T @ np.r_[ball, 1.0]
    pixel = (K @ camera[:3])[:2] / camera[2]
    focal = (K[0, 0] + K[1, 1]) / 2
    radius_px = focal * radius / camera[2]
    cv2.circle(rgb, (int(round(pixel[0])), int(round(pixel[1]))), int(round(radius_px)), colour, -1)
    return rgb, pixel


def test_detector_geometry_and_view_angle(tmp_path):
    K, T = _camera_and_transform()
    ball = np.array([0.02, -0.015, 0.02])
    rgb, _ = _render_ball(K, T, ball)
    detector = WristBallDetector(K, T, rgb.shape[:2], 0.08, 0.02)
    result = detector.detect(rgb)
    assert result["status"] == "seen"
    assert np.linalg.norm(np.asarray(result["on_blade_m"]) - ball) < 0.003
    blank = np.zeros_like(rgb)
    assert detector.detect(blank)["status"] == "not_seen"
    overlay = detector.overlay(rgb, result)
    assert overlay.shape == rgb.shape

    assert view_angle_deg(T) < 1e-6
    edge = np.eye(4)
    edge[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    edge[:3, 3] = [0.0, 0.0, 0.3]
    assert view_angle_deg(edge) > 75.0

    # The runner refuses an edge-on mount before touching the station.
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": np.eye(4).tolist()}}}))
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": edge.tolist(), "home_shift_rad": [0.0] * 6}))
    manifest = _manifest(layers=[36, 8, 6])
    bundle = PolicyBundle.save(tmp_path / "edge_bundle", manifest, _random_weights([36, 8, 6]))
    deploy = DeployConfig.from_dict({
        "calibration": str(calibration), "mount": str(mount), "mount_check": None,
        "gripper": {"mode": "none"}, "output_root": str(tmp_path / "runs"),
    })
    with pytest.raises(RuntimeError, match="edge-on"):
        run(bundle, deploy, live=False, seconds=1.0, station=object(), wait_ball_s=0.01)


# --------------------------------------------------------------------------- runner
class FakeStation:
    """Station-like object: records every call and refuses any motion call."""

    def __init__(self, K, T, ball, home):
        self.K, self.T, self.ball = K, T, ball
        self.home = np.asarray(home, float)
        self.q = self.home.copy()
        self.started = time.monotonic()
        self.calls = []

    def call(self, method, *args, **kwargs):
        self.calls.append((method, args, kwargs))
        if method == "station.status":
            return {"execute": True, "blocked": None}
        if method == "station.joint_limits":
            return {"lower": [-3.14] * 6, "upper": [3.14] * 6, "margin_rad": 0.05}
        if method == "station.capture":
            rgb, _ = _render_ball(self.K, self.T, self.ball)
            return {"wrist_camera": {"rgb": rgb, "t": time.monotonic(), "K": self.K}}
        raise AssertionError(f"unexpected call {method} {args} {kwargs}")

    def read(self):
        return {"q": self.q.tolist(), "t": time.monotonic() - self.started, "gripper_width": 0.03,
                "protective_stop": False, "fault": False}

    def servo_start(self, *args, **kwargs):
        raise AssertionError("dry run must not start the servo")

    def servo_target(self, *args, **kwargs):
        raise AssertionError("dry run must not send servo targets")

    def servo_stop(self):
        raise AssertionError("dry run must not stop a servo")


def test_runner_dry_run_fake_station(tmp_path):
    K, T = _camera_and_transform()
    ball = np.array([0.015, -0.01, 0.02])
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": np.eye(4).tolist()}}}))
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T.tolist(), "home_shift_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                 "face": "red"}))
    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.08
    manifest["action"]["ema"] = 0.5
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    config_path = tmp_path / "deploy.json"
    config_path.write_text(json.dumps({
        "calibration": str(calibration), "mount": str(mount),
        "ball": {"hsv_lo": [10, 150, 110], "hsv_hi": [32, 255, 255]},
        "gripper": {"mode": "hold", "force": 3.0, "width_range": [0.015, 0.065],
                    "held_max_width": 0.0345, "max_drift": 0.003},
        "mount_check": {}, "servo": {"rate_hz": 100, "max_speed_rad_s": 3.0, "hold_timeout_s": 0.15},
        "target_lpf_s": 0.12, "max_home_move_rad": 1.3, "home_speed_rad_s": 0.8, "arm_frames": 3,
        "max_lost_s": 0.8, "short_dropout_ticks": 2, "limit_spare_rad": 0.02, "max_refused": 3,
        "output_root": str(tmp_path / "runs"),
    }))
    deploy = DeployConfig.load(config_path)
    station = FakeStation(K, T, ball, HOME)
    summary = run(bundle, deploy, live=False, seconds=0.06, standby=False, station=station,
                  wait_ball_s=0.2, sleep=time.sleep)
    assert summary["targets_sent"] == 0
    assert summary["live"] is False
    assert summary["stop_reason"] in ("time_limit", "ball_never_arrived")
    assert summary["ticks"] >= 2
    assert summary["ball_seen_ticks"] >= 1
    called = {method for method, _, _ in station.calls}
    assert called <= {"station.status", "station.joint_limits", "station.capture"}
    output = Path(summary["directory"])
    assert (output / "summary.json").is_file()
    assert (output / "run.jsonl").is_file()
    lines = (output / "run.jsonl").read_text().strip().splitlines()
    assert len(lines) == summary["ticks"]
    assert json.loads((output / "summary.json").read_text())["ticks"] == summary["ticks"]
    assert (output / "wrist_start_overlay.png").is_file()
    # No servo/move methods were called on the fake station (they would have raised).
    assert not any(method in {"station.move_joints", "station.hold", "station.servo_start"}
                   for method in called)


# --------------------------------------------------------------------------- station compatibility
def test_wrist_frame_rectifies_old_station_frames(tmp_path):
    from robot_toolkit.policy.runner import Geometry, wrist_frame

    K_cal = np.array([[611.15, 0.0, 317.6], [0.0, 606.98, 248.4], [0.0, 0.0, 1.0]])
    K_driver = np.array([[611.03, 0.0, 317.4], [0.0, 611.01, 247.2], [0.0, 0.0, 1.0]])
    geometry = Geometry(np.eye(4), np.zeros(6), "red", None, K_cal, (480, 640),
                        np.array([0.1635, -0.3608, 0.0, 0.0, 0.0]))
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[100:200, 100:200] = (200, 60, 60)
    calls = []

    class OldStation:
        def call(self, method, *args, **kwargs):
            calls.append((method, args, kwargs))
            if "depth" in kwargs:
                raise RuntimeError("station.capture: got an unexpected keyword argument 'depth'")
            return {"wrist_camera": {"rgb": rgb, "t": 1.5, "K": K_driver}}

    frame, t, K = wrist_frame(OldStation(), "wrist_camera", geometry)
    assert t == 1.5 and np.allclose(K, K_cal)
    assert len(calls) == 2 and "depth" in calls[0][2] and calls[1][2] == {}
    map_x, map_y = cv2.initUndistortRectifyMap(K_cal, geometry.distortion, None, K_cal, (640, 480), cv2.CV_32FC1)
    assert np.array_equal(frame, cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR))
    # A station that already returns the calibrated pinhole K is used as is (no extra call, no remap).
    calls.clear()

    class NewStation:
        def call(self, method, *args, **kwargs):
            calls.append((method, args, kwargs))
            return {"wrist_camera": {"rgb": rgb, "t": 2.0, "K": K_cal}}

    frame, _, K = wrist_frame(NewStation(), "wrist_camera", geometry)
    assert len(calls) == 1 and np.array_equal(frame, rgb) and np.allclose(K, K_cal)


def test_runner_home_outside_station_limits(tmp_path):
    from robot_toolkit.policy.runner import DeployConfig, run

    K, T = _camera_and_transform()
    ball = np.array([0.015, -0.01, 0.02])
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": np.eye(4).tolist()}}}))
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T.tolist(), "home_shift_rad": [0.0] * 6, "face": "red"}))
    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.08
    manifest["action"]["ema"] = 0.5
    manifest["home_rad"] = list(HOME)
    manifest["home_rad"][3] = -3.45  # outside the fake station's [-3.14, 3.14] limits
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    deploy = DeployConfig.from_dict({
        "calibration": str(calibration), "mount": str(mount), "mount_check": None,
        "gripper": {"mode": "none"}, "max_home_move_rad": 1.3, "output_root": str(tmp_path / "runs"),
    })
    station = FakeStation(K, T, ball, manifest["home_rad"])
    summary = run(bundle, deploy, live=False, seconds=0.06, standby=False, station=station,
                  wait_ball_s=0.2, sleep=time.sleep)
    assert summary["home_outside_station_limits"]["joints"] == [3]
    assert summary["ticks"] >= 1 and summary["ball_seen_ticks"] >= 1
    assert all(method in {"station.status", "station.joint_limits", "station.capture"}
               for method, _, _ in station.calls)
    # A live run refuses the same home before any motion call (the fake station raises on motion).
    station = FakeStation(K, T, ball, manifest["home_rad"])
    with pytest.raises(RuntimeError, match="outside the station's joint limits"):
        run(bundle, deploy, live=True, seconds=0.06, station=station, wait_ball_s=0.2, sleep=time.sleep)
    assert not any(method in {"station.move_joints", "station.hold", "station.servo_start"}
                   for method, _, _ in station.calls)


def test_deploy_home_shift_with_tcp_blade(tmp_path):
    from robot_toolkit.policy.runner import DeployConfig, DeployError, load_geometry

    K, T = _camera_and_transform()
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": np.eye(4).tolist()}}}))
    shift = [0.7, 0.4, -0.2, -0.25, -0.02, -1.61]
    deploy = DeployConfig.from_dict({"calibration": str(calibration), "T_tcp_blade": T.tolist(),
                                     "home_shift_rad": shift})
    assert np.allclose(load_geometry(deploy, 6).home_shift, shift)
    assert deploy.flight_max_m == 0.15 and deploy.short_dropout_ticks == 2
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T.tolist()}))
    with pytest.raises(DeployError, match="home_shift_rad"):
        DeployConfig.from_dict({"calibration": str(calibration), "mount": str(mount), "home_shift_rad": shift})


def test_piper_fixed_camera_deploy_configs_share_the_control_site_blade_transform():
    """piper_pingpong_side/ext share one T_tcp_blade relative to the station control site (0.12 m out of
    link6), fitted from side-camera depth of the paddle face, and use the calibration's base_camera."""
    from robot_toolkit.policy.runner import DeployConfig, load_geometry

    root = Path(__file__).resolve().parents[1]
    side_path = root / "configs" / "policy" / "piper_pingpong_side.json"
    ext_path = root / "configs" / "policy" / "piper_pingpong_ext.json"
    if not side_path.is_file() or not ext_path.is_file():
        pytest.skip("Piper fixed-camera deploy configs not present")
    side = DeployConfig.load(side_path)
    ext = DeployConfig.load(ext_path)
    assert side.camera == "side_camera" and ext.camera == "external_camera"
    assert np.allclose(side.T_tcp_blade, ext.T_tcp_blade)
    assert side.T_tcp_blade.shape == (4, 4)
    rotation = side.T_tcp_blade[:3, :3]
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(rotation) - 1.0) < 1e-6
    assert 0.10 < np.linalg.norm(side.T_tcp_blade[:3, 3]) < 0.20      # control site -> blade ~0.13 m
    assert side.home_shift_rad is not None and np.linalg.norm(side.home_shift_rad) > 0.1
    calibration = json.loads(side.calibration.read_text(encoding="utf-8"))
    assert side.camera_extrinsics_adjust is not None and side.camera_extrinsics_adjust.shape == (4, 4)
    assert np.allclose(side.camera_extrinsics_adjust[:3, :3].T @ side.camera_extrinsics_adjust[:3, :3], np.eye(3), atol=1e-5)
    # The side path reports the depth-measured ball centre in the fitted face frame (no wrist emulation).
    assert side.wrist_mount is None and side.ball_rest_height_m is None
    for deploy, camera in ((side, "side_camera"), (ext, "external_camera")):
        geometry = load_geometry(deploy, 6)
        assert geometry.camera_kind == "external"
        assert geometry.T_control_blade is not None and np.allclose(geometry.T_control_blade, deploy.T_tcp_blade)
        assert np.allclose(geometry.T_camera_blade,
                           np.asarray(calibration["cameras"][camera]["base_camera"], float))
    mount_path = Path("/home/jz/ws/StrangeLoop/data/real-robot/pingpong/mount.json")
    task_path = root / "configs" / "tasks" / "piper_agent.json"
    if not mount_path.is_file() or not task_path.is_file():
        pytest.skip("Piper wrist mount or task config not available")
    mount = json.loads(mount_path.read_text(encoding="utf-8"))
    task = json.loads(task_path.read_text(encoding="utf-8"))
    tcp_camera = np.asarray(calibration["cameras"]["wrist_camera"]["tcp_camera"], float)
    T_tcp_control = np.asarray(task["agent"]["T_tcp_control"], float)
    derived = np.linalg.inv(T_tcp_control) @ tcp_camera @ np.asarray(mount["T_camera_blade"], float)
    # The fitted face frame stays within the measured offsets of the wrist-derived frame (2026-12-29:
    # centre (-15, +8, +7) mm, normal 3.3 deg).
    assert np.linalg.norm(side.T_tcp_blade[:3, 3] - derived[:3, 3]) < 0.03
    assert np.degrees(np.arccos(np.clip(side.T_tcp_blade[:3, 2] @ derived[:3, 2], -1, 1))) < 5.0
    assert np.allclose(side.home_shift_rad, np.asarray(mount["home_shift_rad"], float))


# --------------------------------------------------------------------------- external camera
def _external_setup():
    """K, T_world_optical, T_world_control and T_tcp_blade for a fixed camera looking down at the blade."""
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T_world_control = np.eye(4)
    T_world_control[:3, 3] = [0.0, 0.0, 0.2]
    T_tcp_blade = np.eye(4)
    T_tcp_blade[:3, 3] = [0.0, 0.0, 0.1]
    T_world_optical = np.eye(4)
    T_world_optical[:3, 3] = [0.22, -0.05, 0.55]
    view = np.array([0.0, 0.0, 0.3]) - T_world_optical[:3, 3]  # camera looks at the blade
    z_axis = view / np.linalg.norm(view)
    x_axis = np.cross([0.0, 1.0, 0.0], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    T_world_optical[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=1)
    return K, T_world_optical, T_world_control, T_tcp_blade


def _render_external(K, T_world_optical, T_world_blade, ball_blade, radius=0.02, shape=(480, 640)):
    """RGB-D frame of a ball sphere (orange) on a blank background, rendered by ray casting."""
    rgb = np.zeros((*shape, 3), np.uint8)
    depth = np.full(shape, 1.5, np.float32)
    hsv = np.uint8([[[20, 220, 235]]])
    colour = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].tolist()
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


def test_rgbd_detector_geometry_and_world_point():
    from robot_toolkit.policy.ball import RgbdBallDetector

    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    T_world_blade = T_world_control @ T_tcp_blade
    ball = np.array([0.015, -0.012, 0.02])
    rgb, depth = _render_external(K, T_world_optical, T_world_blade, ball)
    T_camera_blade = np.linalg.inv(T_world_optical) @ T_world_blade
    detector = RgbdBallDetector(K, rgb.shape[:2], 0.075, 0.02)
    detector.set_pose(T_camera_blade, T_world_optical)
    assert detector.view_angle_deg() < 80.0
    result = detector.detect(rgb, depth)
    assert result["status"] == "seen"
    assert np.linalg.norm(np.asarray(result["on_blade_m"]) - ball) < 0.004
    expected_world = (T_world_blade @ np.r_[ball, 1.0])[:3]
    assert np.linalg.norm(np.asarray(result["world_m"]) - expected_world) < 0.004
    assert detector.overlay(rgb, result).shape == rgb.shape
    blank_rgb = np.zeros_like(rgb)
    assert detector.detect(blank_rgb, depth)["status"] == "not_seen"
    # The default flight range (0.15 m) rejects a high ball; an explicit flight_max_m widens the ROI to it.
    high_optical = np.eye(4)
    high_optical[:3, 3] = [0.28, -0.05, 0.88]
    view = np.array([0.0, 0.0, 0.30]) - high_optical[:3, 3]
    z_axis = view / np.linalg.norm(view)
    x_axis = np.cross([0.0, 1.0, 0.0], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    high_optical[:3, :3] = np.stack([x_axis, np.cross(z_axis, x_axis), z_axis], axis=1)
    high_camera_blade = np.linalg.inv(high_optical) @ T_world_blade
    high_ball = np.array([0.0, -0.005, 0.30])
    high_rgb, high_depth = _render_external(K, high_optical, T_world_blade, high_ball)
    default = RgbdBallDetector(K, rgb.shape[:2], 0.075, 0.02)
    assert default.flight_max_m == 0.15
    default.set_pose(high_camera_blade, high_optical)
    assert default.detect(high_rgb, high_depth)["status"] != "seen"
    wide = RgbdBallDetector(K, rgb.shape[:2], 0.075, 0.02, flight_max_m=0.45)
    wide.set_pose(high_camera_blade, high_optical)
    wide_result = wide.detect(high_rgb, high_depth)
    assert wide_result["status"] == "seen"
    assert np.linalg.norm(np.asarray(wide_result["on_blade_m"]) - high_ball) < 0.008
    camera_point = high_camera_blade @ np.r_[high_ball, 1.0]
    pixel = np.round((K @ camera_point[:3])[:2] / camera_point[2]).astype(int)
    assert wide.roi[pixel[1], pixel[0]] > 0 and default.roi[pixel[1], pixel[0]] == 0
    # A ball outside the projected blade ROI is not a ball on the blade.
    far = np.array([0.4, 0.3, 0.02])
    rgb_far, depth_far = _render_external(K, T_world_optical, T_world_blade, far)
    assert detector.detect(rgb_far, depth_far)["status"] != "seen"
    # Face coverage of a red disc in the blade plane.
    red = np.full_like(rgb, 0)
    red[..., 0] = 200
    coverage = RgbdBallDetector(K, rgb.shape[:2], 0.075, 0.02)
    coverage.set_pose(T_camera_blade, T_world_optical)
    assert coverage.face_coverage(red, "red") > 0.8
    assert coverage.face_coverage(blank_rgb, "red") < 0.05


class FakeExternalStation:
    """Station with one fixed external camera; no motion calls allowed."""

    def __init__(self, K, T_base_camera, T_world_control, T_world_blade, ball_blade, q, fk_pose=None):
        self.K = K
        self.T_base_camera = T_base_camera
        self.T_world_control = T_world_control
        self.fk_pose = T_world_control if fk_pose is None else fk_pose
        self.T_world_blade = T_world_blade
        self.ball_blade = ball_blade
        self.q = np.asarray(q, float)
        self.started = time.monotonic()
        self.calls = []

    def call(self, method, *args, **kwargs):
        self.calls.append((method, args, kwargs))
        if method == "station.status":
            return {"execute": True, "blocked": None}
        if method == "station.joint_limits":
            return {"lower": [-3.14] * 6, "upper": [3.14] * 6, "margin_rad": 0.05}
        if method == "station.capture":
            rgb, depth = _render_external(self.K, self.T_base_camera, self.T_world_blade, self.ball_blade)
            frame = {"rgb": rgb, "depth_m": depth, "t": time.monotonic(), "K": self.K,
                     "T_world_optical": self.T_base_camera}
            return {"external_camera": frame}
        raise AssertionError(f"unexpected call {method} {args} {kwargs}")

    def read(self):
        return {"q": self.q.tolist(), "t": time.monotonic() - self.started, "gripper_width": 0.03,
                "protective_stop": False, "fault": False, "T_world_control": self.T_world_control.tolist()}

    def control_pose(self, q):
        return self.fk_pose.copy()

    def servo_start(self, *args, **kwargs):
        raise AssertionError("dry run must not start the servo")

    def servo_target(self, *args, **kwargs):
        raise AssertionError("dry run must not send servo targets")

    def servo_stop(self):
        raise AssertionError("dry run must not stop a servo")


def _external_config(tmp_path, T_base_camera, T_tcp_blade, adjust=None, **extra):
    K, _, _, _ = _external_setup()
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"external_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "base_camera": T_base_camera.tolist()}}}))
    data = {"camera": "external_camera", "calibration": str(calibration),
            "T_tcp_blade": T_tcp_blade.tolist(), "home_shift_rad": [0.0] * 6,
            "mount_check": None, "gripper": {"mode": "none"},
            "output_root": str(tmp_path / "runs")}
    if adjust is not None:
        data["camera_extrinsics_adjust"] = adjust.tolist()
    data.update(extra)
    return DeployConfig.from_dict(data)


def test_external_camera_runner_dry_run(tmp_path):
    from robot_toolkit.policy.runner import external_frame, load_geometry

    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    T_world_blade = T_world_control @ T_tcp_blade
    ball = np.array([0.012, -0.015, 0.02])
    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.075
    manifest["action"]["ema"] = 0.5
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    deploy = _external_config(tmp_path, T_world_optical, T_tcp_blade, max_blade_lift_m=0.05,
                              max_joint_offset_rad=0.4)
    geometry = load_geometry(deploy, 6)
    assert geometry.camera_kind == "external"
    assert np.allclose(geometry.T_control_blade, T_tcp_blade)
    station = FakeExternalStation(K, T_world_optical, T_world_control, T_world_blade, ball, HOME)
    summary = run(bundle, deploy, live=False, seconds=0.06, standby=False, station=station,
                  wait_ball_s=0.2, sleep=time.sleep)
    assert summary["camera_kind"] == "external" and summary["camera"] == "external_camera"
    assert summary["first_detection"]["status"] == "seen"
    assert np.linalg.norm(np.asarray(summary["first_detection"]["on_blade_m"]) - ball) < 0.004
    assert summary["frame_clock_offset_s"] == 0.0
    assert summary["view_angle_deg"] < 80.0
    assert summary["targets_sent"] == 0 and summary["ticks"] >= 2 and summary["ball_seen_ticks"] >= 1
    called = {method for method, _, _ in station.calls}
    assert called <= {"station.status", "station.joint_limits", "station.capture", "station.clock"}
    output = Path(summary["directory"])
    assert (output / "camera_start_overlay.png").is_file() and (output / "summary.json").is_file()
    records = [json.loads(line) for line in (output / "run.jsonl").read_text().strip().splitlines()]
    assert "q_capture_rad" in records[0]["ball"]

    # camera_extrinsics_adjust is applied on the left of the calibration's base_camera pose.
    adjust = np.eye(4)
    adjust[:3, 3] = [0.5, -0.25, 0.125]
    geometry_adjusted = load_geometry(_external_config(tmp_path, T_world_optical, T_tcp_blade, adjust=adjust), 6)
    frame = external_frame(station, "external_camera", geometry_adjusted)
    assert np.allclose(frame["T_world_optical"], adjust @ T_world_optical)

    # Simulated captured blade pose equals FK(q) @ T_tcp_blade at the capture time.
    geometry_plain = load_geometry(_external_config(tmp_path, T_world_optical, T_tcp_blade), 6)
    frame = external_frame(station, "external_camera", geometry_plain)
    assert np.allclose(frame["T_world_optical"], T_world_optical)


def test_external_camera_safety_stops(tmp_path):
    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    T_world_blade = T_world_control @ T_tcp_blade
    ball = np.array([0.012, -0.015, 0.02])
    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.075
    manifest["action"]["ema"] = 0.5
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    deploy = _external_config(tmp_path, T_world_optical, T_tcp_blade, max_blade_lift_m=0.05,
                              max_joint_offset_rad=0.4)
    lifted_control = T_world_control.copy()
    lifted_control[2, 3] += 0.1
    station = FakeExternalStation(K, T_world_optical, lifted_control, T_world_blade, ball, HOME,
                                  fk_pose=T_world_control)
    summary = run(bundle, deploy, live=False, seconds=0.06, standby=False, station=station,
                  wait_ball_s=0.2, sleep=time.sleep)
    assert summary["stop_reason"].startswith("blade_lift")
    station = FakeExternalStation(K, T_world_optical, T_world_control, T_world_blade, ball,
                                  np.asarray(HOME) + [0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    summary = run(bundle, deploy, live=False, seconds=0.06, standby=False, station=station,
                  wait_ball_s=0.2, sleep=time.sleep)
    assert summary["stop_reason"].startswith("joint_offset")


def test_external_geometry_requires_tcp_blade_and_rejects_mount(tmp_path):
    from robot_toolkit.policy.runner import DeployError, load_geometry

    K, T_world_optical, _, T_tcp_blade = _external_setup()
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"external_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "base_camera": T_world_optical.tolist()}}}))
    with pytest.raises(DeployError, match="T_tcp_blade"):
        load_geometry(DeployConfig.from_dict({"camera": "external_camera", "calibration": str(calibration)}), 6)
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T_tcp_blade.tolist()}))
    with pytest.raises(DeployError, match="eye-to-hand"):
        load_geometry(DeployConfig.from_dict({"camera": "external_camera", "calibration": str(calibration),
                                              "mount": str(mount)}), 6)
    with pytest.raises(DeployError, match="camera_extrinsics_adjust"):
        DeployConfig.from_dict({"calibration": str(calibration), "T_tcp_blade": T_tcp_blade.tolist(),
                                "camera_extrinsics_adjust": [[1.0, 2.0]]})


def test_deploy_and_runner_contact_threshold_override(tmp_path):
    from robot_toolkit.policy.runner import DeployConfig, DeployError

    K, T = _camera_and_transform()
    ball = np.array([0.015, -0.01, 0.02])
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": np.eye(4).tolist()}}}))
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T.tolist(), "home_shift_rad": [0.0] * 6,
                                 "face": "red"}))
    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.08
    manifest["action"]["ema"] = 0.5
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    data = {"calibration": str(calibration), "mount": str(mount), "mount_check": None,
            "gripper": {"mode": "none"}, "output_root": str(tmp_path / "runs"),
            "contact_min_threshold_nm": [2.5, 4.5, 3.5, 2.0, 1.2, 1.2]}
    deploy = DeployConfig.from_dict(data)
    assert deploy.contact_min_threshold_nm == (2.5, 4.5, 3.5, 2.0, 1.2, 1.2)
    with pytest.raises(DeployError):
        DeployConfig.from_dict({**data, "contact_min_threshold_nm": "2.5,4.5"})
    with pytest.raises(DeployError):
        DeployConfig.from_dict({**data, "contact_min_threshold_nm": [2.5, -1.0]})
    with pytest.raises(DeployError, match="needs 6 values"):
        run(bundle, deploy, live=False, seconds=0.1, station=object(), wait_ball_s=0.01,
            contact_min_threshold_nm=[1.0, 2.0])

    class LiveFakeStation(FakeStation):
        def __init__(self):
            super().__init__(K, T, ball, HOME)
            self.servo_kwargs = None
            self.targets = []

        def call(self, method, *args, **kwargs):
            self.calls.append((method, args, kwargs))
            if method == "station.move_joints":
                return {"outcome": "completed"}
            return super().call(method, *args, **kwargs)

        def servo_start(self, *args, **kwargs):
            self.servo_kwargs = dict(kwargs)
            return {"active": True, "contact_stop": True,
                    "contact_thresholds_nm": kwargs.get("contact_min_threshold_nm")}

        def servo_target(self, *args, **kwargs):
            self.targets.append(kwargs.get("joints"))
            return {"active": True, "tracking_rad": 0.0}

        def servo_stop(self):
            return {"reason": "stopped", "contact_thresholds_nm": None}

    station = LiveFakeStation()
    summary = run(bundle, deploy, live=True, seconds=0.12, station=station, wait_ball_s=0.2,
                  contact_min_threshold_nm=[3.5, 6.0, 5.0, 2.5, 1.5, 1.5], sleep=time.sleep)
    assert summary["contact_min_threshold_nm"] == [3.5, 6.0, 5.0, 2.5, 1.5, 1.5]
    assert station.servo_kwargs["contact_min_threshold_nm"] == [3.5, 6.0, 5.0, 2.5, 1.5, 1.5]
    assert summary["metadata"]["contact_min_threshold_nm"] == [3.5, 6.0, 5.0, 2.5, 1.5, 1.5]
    assert station.targets

    # Without any override the runner does not send the optional keyword at all.
    station = LiveFakeStation()
    deploy_default = DeployConfig.from_dict({**data, "contact_min_threshold_nm": None})
    run(bundle, deploy_default, live=True, seconds=0.12, station=station, wait_ball_s=0.2,
        sleep=time.sleep)
    assert "contact_min_threshold_nm" not in station.servo_kwargs


def test_home_ramp_is_acceleration_limited_and_speed_capped():
    from robot_toolkit.policy.runner import HomeRamp

    now = [0.0]
    ramp = HomeRamp(speed_rad_s=3.0, dt=0.01, clock=lambda: now[0])
    home, q = np.zeros(6), np.full(6, 1.0)
    ramp.sent(q)
    targets = []
    for _ in range(160):
        now[0] += 0.01
        targets.append(np.asarray(ramp.toward(home, q), float))
    path = np.vstack([q, targets])
    steps = np.abs(np.diff(path, axis=0))
    speeds = steps / 0.01
    assert speeds.max() <= 1.0 + 1e-9                    # capped at 1.0 rad/s even though 3.0 requested
    assert np.max(np.abs(np.diff(speeds, axis=0)) / 0.01) <= 2.0 + 1e-6  # accelerations <= 2 rad/s²
    assert steps[0].max() <= 2.0 * 0.01 * 0.01 + 1e-12  # starts from rest
    # A normal policy target resets the return ramp to rest.
    ramp.sent(np.full(6, 0.8))
    now[0] += 0.01
    resumed = np.abs(np.asarray(ramp.toward(home, q)) - 0.8)
    assert resumed.max() <= 2.0 * 0.01 * 0.01 + 1e-12


# --------------------------------------------------------------------------- pre-flight and qd_source
def test_preflight_rejects_a_joint_past_its_hardware_limit_and_leader_or_disabled_arm():
    from robot_toolkit.policy.runner import _preflight_problems

    limits = {"lower": [-1.0] * 6, "upper": [1.0] * 6, "margin_rad": 0.09}
    status = {"execute": True, "blocked": None, "arm_fault": None, "start_limit_tolerance_rad": 0.05}
    ok = {"q": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "extra": {"feedback": "follower", "enabled": True}}
    assert _preflight_problems(ok, limits, status, live=True) == []
    # excess 0.02 rad is inside the 0.05 - 0.01 safety-margin allowance
    inside = {"q": [0.0] * 6, "extra": {"enabled": True}}
    inside["q"][1] = 1.02
    assert _preflight_problems(inside, limits, status, live=False) == []
    past = {"q": [0.0] * 6, "extra": {"enabled": True}}
    past["q"][1] = 1.10
    problems = _preflight_problems(past, limits, status, live=True)
    assert any("joint 2 is 0.100 rad past its limit; push it back by hand" in item for item in problems)

    leader = {"q": [0.0] * 6, "extra": {"feedback": "leader", "enabled": True}}
    problems = _preflight_problems(leader, limits, status, live=True)
    assert any("leader/freedrive" in item and "station.freedrive(False)" in item for item in problems)
    disabled = {"q": [0.0] * 6, "extra": {"feedback": "follower", "enabled": False}}
    problems = _preflight_problems(disabled, limits, status, live=True)
    assert any("not enabled" in item and "station.recover()" in item for item in problems)
    blocked = {"execute": True, "blocked": "protective_stop", "arm_fault": None}
    assert any("station.recover()" in item for item in _preflight_problems(ok, limits, blocked, live=True))
    assert _preflight_problems(ok, limits, blocked, live=False) == []


def test_runner_refuses_to_start_in_leader_mode_or_past_a_joint_limit(tmp_path):
    K, T = _camera_and_transform()
    ball = np.array([0.015, -0.01, 0.02])
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"wrist_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480, "tcp_camera": np.eye(4).tolist()}}}))
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T.tolist(), "home_shift_rad": [0.0] * 6, "face": "red"}))
    manifest = _manifest(layers=[36, 16, 6])
    bundle = PolicyBundle.save(tmp_path / "preflight_bundle", manifest, _random_weights([36, 16, 6]))
    deploy = DeployConfig.from_dict({
        "calibration": str(calibration), "mount": str(mount),
        "ball": {"hsv_lo": [10, 150, 110], "hsv_hi": [32, 255, 255]},
        "gripper": {"mode": "none"}, "mount_check": None,
        "output_root": str(tmp_path / "runs"),
    })

    class ModeStation(FakeStation):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.extra = {"feedback": "follower", "enabled": True}
            self.lower = [-1.0] * 6
            self.upper = [1.0] * 6

        def call(self, method, *args, **kwargs):
            if method == "station.joint_limits":
                return {"lower": self.lower, "upper": self.upper, "margin_rad": 0.09}
            return super().call(method, *args, **kwargs)

        def read(self):
            state = super().read()
            state["extra"] = dict(self.extra)
            return state

    station = ModeStation(K, T, ball, HOME)
    station.extra = {"feedback": "leader", "enabled": True}
    with pytest.raises(RuntimeError, match="pre-flight failed: .*leader/freedrive.*station.freedrive\\(False\\)"):
        run(bundle, deploy, live=False, seconds=0.05, station=station, wait_ball_s=0.01, sleep=time.sleep)
    assert not any(method == "station.capture" for method, _, _ in station.calls)

    station = ModeStation(K, T, ball, HOME)
    station.extra = {"feedback": "follower", "enabled": False}
    with pytest.raises(RuntimeError, match="pre-flight failed: .*not enabled.*station.recover\\(\\)"):
        run(bundle, deploy, live=False, seconds=0.05, station=station, wait_ball_s=0.01, sleep=time.sleep)

    station = ModeStation(K, T, ball, HOME)
    station.q = np.asarray(HOME, float).copy()
    station.q[1] = 1.1
    with pytest.raises(RuntimeError, match="joint 2 is 0.100 rad past its limit; push it back by hand"):
        run(bundle, deploy, live=False, seconds=0.05, station=station, wait_ball_s=0.01, sleep=time.sleep)
    assert not any(method in {"station.capture", "station.servo_start"} for method, _, _ in station.calls)


def test_qd_source_is_validated_and_matches_the_finite_difference_deploy_path(tmp_path):
    from robot_toolkit.policy.runner import DeployError, _qd_source

    assert _qd_source({}) == "auto"
    assert _qd_source({"qd_source": "finite_difference"}) == "finite_difference"
    with pytest.raises(DeployError, match="qd_source"):
        _qd_source({"qd_source": "driver"})
    deploy = DeployConfig.from_dict({
        "calibration": "/tmp/does_not_need_to_exist.json", "T_tcp_blade": np.eye(4).tolist(),
        "gripper": {"mode": "none"}, "mount_check": None, "qd_source": "finite_difference",
    })
    assert deploy.qd_source == "finite_difference"
    repo_config = Path(__file__).resolve().parents[1] / "configs" / "policy" / "piper_pingpong_fdqd.json"
    if repo_config.is_file():
        assert DeployConfig.load(repo_config).qd_source == "finite_difference"

    from robot_toolkit.policy.toolspace import ToolSpaceEkfController
    if not (Path("/home/jz/ws/rlinf-workspace/projects/paddle_float_balance/policy.py").is_file()):
        pytest.skip("needs the rlinf training workspace")
    from tests.test_policy_toolspace import FLOAT_PROJECT, _make_run  # noqa: F401
    if str(Path("/home/jz/ws/rlinf-workspace")) not in sys.path:
        sys.path.insert(0, "/home/jz/ws/rlinf-workspace")
    run_dir, checkpoint, _ = _make_run(tmp_path, FLOAT_PROJECT, "qd_source", seed=7, hidden=16)
    bundle = PolicyBundle.load(export_checkpoint(checkpoint, tmp_path / "qd_bundle").path)
    lower, upper = np.full(6, -6.28), np.full(6, 6.28)
    q0 = np.asarray(bundle.home_rad, float)
    q1 = q0 + 0.003
    dt = 1.0 / 30.0
    fd = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=np.eye(4),
                                qd_source="finite_difference")
    fd.update_joint_velocity({"q": q0, "t": 1.0, "qd": np.full(6, 4.0)})
    fd.update_joint_velocity({"q": q1, "t": 1.0 + dt, "qd": np.full(6, 4.0)})
    alpha = float(bundle.observation.get("joint_velocity_smoothing", 0.0)) or 1.0
    assert fd.qd_from_station is False
    assert np.allclose(fd.qd, alpha * (q1 - q0) / dt, atol=1e-5)

    station = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=np.eye(4),
                                     qd_source="station")
    station.update_joint_velocity({"q": q0, "t": 1.0, "qd": np.full(6, 4.0)})
    station.update_joint_velocity({"q": q1, "t": 1.0 + dt, "qd": np.full(6, 4.0)})
    assert station.qd_from_station is True
    assert np.allclose(station.qd, 4.0 * (1.0 - (1.0 - alpha) ** 2), atol=1e-6)
    # "auto" keeps the cleaner finite-difference path even when the station reports qd
    auto = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=np.eye(4))
    auto.update_joint_velocity({"q": q0, "t": 1.0})
    assert auto.qd_from_station is False
    auto.update_joint_velocity({"q": q1, "t": 1.0 + dt, "qd": np.ones(6)})
    assert auto.qd_from_station is False
    assert np.allclose(auto.qd, alpha * (q1 - q0) / dt, atol=1e-5)

    with pytest.raises(ValueError, match="no qd"):
        ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=np.eye(4),
                               qd_source="station").update_joint_velocity({"q": q0, "t": 1.0})


def test_engage_gate_waits_for_a_resting_slow_ball():
    from types import SimpleNamespace

    from robot_toolkit.policy.runner import _ball_calm

    deploy = SimpleNamespace(engage_max_speed_m_s=0.2)
    seen = {"status": "seen", "on_blade_m": [0.01, 0.0, 0.02]}
    assert _ball_calm({"ekf": {"velocity_blade_m_s": [0.05, 0.1, 0.0]}}, seen, deploy, 0.02)
    assert not _ball_calm({"ekf": {"velocity_blade_m_s": [1.2, -0.8, 0.0]}}, seen, deploy, 0.02)
    lifted = {"status": "seen", "on_blade_m": [0.01, 0.0, 0.06]}
    assert not _ball_calm({"ekf": {"velocity_blade_m_s": [0.0, 0.0, 0.0]}}, lifted, deploy, 0.02)
    assert not _ball_calm({}, seen, deploy, 0.02)
    assert _ball_calm({}, seen, SimpleNamespace(engage_max_speed_m_s=None), 0.02)


@pytest.mark.parametrize("ball", [[0.015, -0.012, 0.02], [-0.05, 0.03, 0.02], [0.0, 0.06, 0.02]])
def test_color_detector_places_a_resting_ball_without_depth(ball):
    from robot_toolkit.policy.ball import ColorBallDetector

    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    T_world_blade = T_world_control @ T_tcp_blade
    rgb, _ = _render_external(K, T_world_optical, T_world_blade, ball)
    detector = ColorBallDetector(K, rgb.shape[:2], 0.075, 0.02)
    detector.set_pose(np.linalg.inv(T_world_optical) @ T_world_blade, T_world_optical)
    result = detector.detect(rgb)
    assert result["status"] == "seen"
    assert np.linalg.norm(np.asarray(result["on_blade_m"]) - ball) < 0.002
    assert np.linalg.norm(np.asarray(result["world_m"]) - (T_world_blade @ np.r_[ball, 1.0])[:3]) < 0.002


class FakeColorStation(FakeExternalStation):
    """Publishes the rendered image in a shared-memory ring, as ``serve --image-channels`` does."""

    def __init__(self, *args, ring=None, seq_offset=0):
        super().__init__(*args)
        self.ring, self.seq_offset = ring, seq_offset
        self.rgb = _render_external(self.K, self.T_base_camera, self.T_world_blade, self.ball_blade)[0]

    def publish(self):
        now = time.perf_counter()
        self.ring.write(self.rgb, {"frame_number": 1, "capture_t": now - 0.02, "host_time": now})

    def call(self, method, *args, **kwargs):
        if method == "station.capture":
            assert kwargs == {"depth": False}                  # colour only: never pay for depth
            self.calls.append((method, args, kwargs))
            return {"external_camera": {"rgb": self.rgb, "t": time.perf_counter(), "K": self.K,
                                        "T_world_optical": self.T_base_camera}}
        if method == "station.image_channels":
            if self.ring is None:
                return {}
            entry = self.ring.describe()
            return {"external_camera": {**entry, "latest_seq": entry["latest_seq"] + self.seq_offset}}
        return super().call(method, *args, **kwargs)

    def read(self):
        if self.ring is not None:
            self.publish()
        return super().read()


@pytest.mark.parametrize("ring, seq_offset, source", [(True, 0, "shared_memory"), (True, 5000, "http"),
                                                      (False, 0, "http")])
def test_color_runner_reads_shared_memory_or_falls_back(tmp_path, ring, seq_offset, source):
    from robot_toolkit.camera.shm import FrameRing

    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    ball = np.array([0.012, -0.015, 0.02])
    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.075
    manifest["action"]["ema"] = 0.5
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    deploy = _external_config(tmp_path, T_world_optical, T_tcp_blade, ball_measurement="color")
    channel = FrameRing(f"rtktest_{time.time_ns()}", 480, 640) if ring else None
    station = FakeColorStation(K, T_world_optical, T_world_control, T_world_control @ T_tcp_blade, ball, HOME,
                               ring=channel, seq_offset=seq_offset)
    try:
        summary = run(bundle, deploy, live=False, seconds=0.2, station=station, wait_ball_s=0.2)
    finally:
        if channel is not None:
            channel.close()
    assert summary["frame_source"] == source and summary["ball_seen_ticks"] >= 2
    assert np.linalg.norm(np.asarray(summary["ball_on_blade_median_m"]) - ball) < 0.002
    if source == "shared_memory":
        assert sum(method == "station.capture" for method, _, _ in station.calls) == 1
        assert summary["image_age_ms_p50"] >= 20                # the age counts from the exposure


def test_color_and_depth_agree_only_with_a_good_calibration(tmp_path):
    from robot_toolkit.examples.ur5_ball_color_vs_depth import compare

    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    station = FakeExternalStation(K, T_world_optical, T_world_control, T_world_control @ T_tcp_blade,
                                  [0.01, 0.02, 0.02], HOME)
    good = compare(station, _external_config(tmp_path, T_world_optical, T_tcp_blade), frames=2)
    assert good["difference_mm"] < 3
    low = T_tcp_blade.copy()
    low[2, 3] -= 0.012                                           # the face is 12 mm higher than calibrated
    bad = compare(station, _external_config(tmp_path, T_world_optical, low), frames=2)
    assert bad["difference_mm"] > 4 and bad["face_height_error_mm"] == pytest.approx(12, abs=3)


def test_image_delay_pairs_the_frame_with_the_pose_it_was_taken_at(tmp_path):
    """A dropping blade seen in frames 60 ms older than stamped: the resting ball must not move on it."""
    K, T_world_optical, T_world_control, T_tcp_blade = _external_setup()
    ball = np.array([0.012, -0.015, 0.02])
    delay, speed = 0.06, -0.3

    class Dropping(FakeExternalStation):
        def pose(self, t):
            T = T_world_control.copy()
            T[2, 3] += speed * (t - self.started)
            return T

        def call(self, method, *args, **kwargs):
            if method == "station.capture":
                now = time.monotonic()
                rgb, _ = _render_external(self.K, self.T_base_camera, self.pose(now - delay) @ T_tcp_blade, ball)
                return {"external_camera": {"rgb": rgb, "t": now, "K": self.K, "T_world_optical": self.T_base_camera}}
            if method == "station.image_channels":
                return {}
            return super().call(method, *args, **kwargs)

        def read(self):
            now = time.monotonic()
            return {**super().read(), "q": [now - self.started] * 6, "T_world_control": self.pose(now).tolist()}

        def control_pose(self, q):
            return self.pose(self.started + float(q[0]))

    manifest = _manifest(layers=[36, 16, 6])
    manifest["observation"]["blade_radius_m"] = 0.075
    manifest["action"]["ema"] = 0.5
    bundle = PolicyBundle.save(tmp_path / "bundle", manifest, _random_weights([36, 16, 6]))
    spread = {}
    for told in (0.0, delay):
        deploy = _external_config(tmp_path, T_world_optical, T_tcp_blade, ball_measurement="color", image_delay_s=told)
        station = Dropping(K, T_world_optical, T_world_control, None, ball, [0.0] * 6)
        summary = run(bundle, deploy, live=False, seconds=0.35, station=station, wait_ball_s=0.2)
        lines = (Path(summary["directory"]) / "run.jsonl").read_text().strip().splitlines()
        seen = [r["ball"]["on_blade_m"] for r in map(json.loads, lines) if r["ball"]["status"] == "seen"][2:]
        assert len(seen) >= 2
        spread[told] = np.linalg.norm(np.median(seen, axis=0) - ball)
    assert spread[delay] < 0.005 < spread[0.0]
