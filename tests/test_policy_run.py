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
            dt = 0.03 + rng.uniform(-0.002, 0.002)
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
    mount = tmp_path / "mount.json"
    mount.write_text(json.dumps({"T_camera_blade": T.tolist()}))
    with pytest.raises(DeployError, match="home_shift_rad"):
        DeployConfig.from_dict({"calibration": str(calibration), "mount": str(mount), "home_shift_rad": shift})
