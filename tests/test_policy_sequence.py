"""Sequence mode: the unified launcher (one policy alone or several alternating in one session).

Synthetic bundles are exported from the training workspace projects (24-feature ``joint_only`` balance
and 26-feature ``joint_only_ball3d`` juggle) and run on a fake external-camera station that renders a
scripted blade-frame ball and accepts servo targets, so handover, switching and standby are tested
without hardware. Needs the rlinf training workspace.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
cv2 = pytest.importorskip("cv2")

from robot_toolkit.policy import runner  # noqa: E402
from robot_toolkit.policy.bundle import PolicyBundle, validate_manifest  # noqa: E402
from robot_toolkit.policy.export import export_checkpoint  # noqa: E402
from robot_toolkit.policy.kinematics import SerialChain  # noqa: E402
from robot_toolkit.policy.runner import (DeployError, handover_controller, run,  # noqa: E402
                                         seed_joint_velocity)
from robot_toolkit.policy.sequence import (SequenceConfig, SequenceSegment, load_sequence,  # noqa: E402
                                           prepare_sequence, run_sequence)
from robot_toolkit.policy.toolspace import ToolSpaceEkfController  # noqa: E402
from tests.test_policy_run import _render_external  # noqa: E402

RLINF = Path(os.environ.get("RLINF_WORKSPACE", "/home/jz/ws/rlinf-workspace"))
BALANCE_PROJECT = RLINF / "projects" / "my_scene_real_so101_tilt_c_jointact_q_fd_noblade"
JUGGLE_PROJECT = RLINF / "projects" / "my_scene_real_so101_juggle_nb"
pytestmark = pytest.mark.skipif(
    not (BALANCE_PROJECT / "policy.py").is_file() or not (JUGGLE_PROJECT / "policy.py").is_file()
    or not (RLINF / "shared" / "estimation" / "ball_adapter.py").is_file(),
    reason="needs the rlinf training workspace with the balance and juggle_nb projects")


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("sequence_bundles")
    from tests.test_policy_juggle import _make_run as _make_juggle_run
    from tests.test_policy_toolspace import _make_run as _make_tool_run

    _, checkpoint, _ = _make_tool_run(root, BALANCE_PROJECT, "seq_balance", seed=11, hidden=16, obs_dim=24,
                                      out_gain=1.0)
    balance = PolicyBundle.load(export_checkpoint(checkpoint, root / "balance_bundle").path)
    _, checkpoint, _ = _make_juggle_run(root, seed=12, hidden=16, out_gain=1.0)
    juggle = PolicyBundle.load(export_checkpoint(checkpoint, root / "juggle_bundle").path)
    assert balance.manifest["observation"]["layout"] == "joint_only" and balance.obs_dim == 24
    assert juggle.manifest["observation"]["layout"] == "joint_only_ball3d" and juggle.obs_dim == 26
    return {"balance": balance, "juggle": juggle}


def _link6_pose(bundle, q):
    chain = bundle.manifest["tool_space"]["chain"]
    link6 = SerialChain([(item[0], item[1], item[2]) for item in chain["links"]], None, dtype=float)
    position, rotation, _, _ = link6.forward(np.asarray(q, float)[None])
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation[0], position[0]
    return matrix


def _environment(tmp_path, bundles, **overrides):
    """Fake external-camera geometry: camera 0.5 m above the blade along its normal (view angle 0)."""
    home = np.asarray(bundles["balance"].home_rad, float)
    T_link6 = _link6_pose(bundles["balance"], home)
    T_tcp_blade = np.eye(4)
    T_tcp_blade[:3, 3] = [0.0, 0.0, 0.1]
    T_world_blade = T_link6 @ T_tcp_blade
    blade_z, blade_x = T_world_blade[:3, 2], T_world_blade[:3, 0]
    T_world_optical = np.eye(4)
    T_world_optical[:3, :3] = np.column_stack([blade_x, np.cross(-blade_z, blade_x), -blade_z])
    T_world_optical[:3, 3] = T_world_blade[:3, 3] + blade_z * 0.5
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"cameras": {"external_camera": {
        "intrinsics": K.tolist(), "width": 640, "height": 480,
        "base_camera": T_world_optical.tolist()}}}))
    data = {
        "camera": "external_camera", "calibration": str(calibration),
        "T_tcp_blade": T_tcp_blade.tolist(), "home_shift_rad": [0.0] * 6,
        "mount_check": None, "gripper": {"mode": "none"},
        "servo": {"rate_hz": 100, "max_speed_rad_s": 3.0, "hold_timeout_s": 0.15, "contact_stop": False},
        "target_lpf_s": 0.12, "max_home_move_rad": 2.0, "home_speed_rad_s": 0.8,
        "arm_frames": 1, "engage_max_speed_m_s": None, "engage_calm_frames": 1,
        "max_lost_s": 1.0, "short_dropout_ticks": None, "limit_spare_rad": 0.02, "max_refused": 3,
        "output_root": str(tmp_path / "runs"), "max_view_angle_deg": 85.0, "wait_ball_s": 5.0,
        "estimator": {"max_blind_s": 0.2, "max_image_age_s": 0.5, "fallback_image_age_s": 0.0667},
        "flight_max_m": 0.15,
    }
    data.update(overrides)
    base_path = tmp_path / "base_deploy.json"
    base_path.write_text(json.dumps(data))
    return {"K": K, "T_world_optical": T_world_optical, "T_world_control": T_link6,
            "T_tcp_blade": T_tcp_blade, "home": home, "base_path": base_path}


def _write_sequence(tmp_path, name, env, segments, repeat=None):
    data = {"base": str(env["base_path"]), "repeat": repeat, "segments": segments}
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(data))
    return path


def _segment(bundles, env, name, seconds, **extra):
    spec = {"name": name, "bundle": str(bundles[name].path), "seconds": seconds}
    spec.update(extra)
    return spec


class SequenceStation:
    """Live external-camera station: scripted blade-frame ball, records calls and servo targets."""

    def __init__(self, env, ball_fn=None):
        self.K = env["K"]
        self.T_world_optical = env["T_world_optical"]
        self.T_world_control = env["T_world_control"]
        self.T_tcp_blade = env["T_tcp_blade"]
        self.q = np.asarray(env["home"], float)
        self.ball_fn = ball_fn or (lambda t: np.array([0.01, -0.01, 0.02]))
        self.started = time.monotonic()
        self.phase_t0 = self.started
        self.calls = []
        self.targets = []
        self.servo_starts = 0

    def call(self, method, *args, **kwargs):
        self.calls.append(method)
        if method == "station.status":
            return {"execute": True, "blocked": None}
        if method == "station.joint_limits":
            return {"lower": [-3.14] * 6, "upper": [3.14] * 6, "margin_rad": 0.05}
        if method == "station.move_joints":
            return {"outcome": "completed"}
        if method == "station.hold":
            return {"outcome": "held", "diagnostics": {}}
        if method == "station.capture":
            ball = self.ball_fn(time.monotonic() - self.phase_t0)
            T_world_blade = self.T_world_control @ self.T_tcp_blade
            if ball is None:
                rgb = np.zeros((480, 640, 3), np.uint8)
                depth = np.full((480, 640), 1.5, np.float32)
            else:
                rgb, depth = _render_external(self.K, self.T_world_optical, T_world_blade, ball)
            frame = {"rgb": rgb, "depth_m": depth, "t": time.monotonic(), "K": self.K,
                     "T_world_optical": self.T_world_optical}
            return {"external_camera": frame}
        raise AssertionError(f"unexpected call {method}")

    def read(self):
        return {"q": self.q.tolist(), "t": time.monotonic() - self.started, "gripper_width": 0.03,
                "protective_stop": False, "fault": False,
                "T_world_control": self.T_world_control.tolist(),
                "timestamp_clock": "sdk_or_host_elapsed"}

    def control_pose(self, q):
        return self.T_world_control.copy()

    def servo_start(self, *args, **kwargs):
        self.servo_starts += 1
        self.phase_t0 = time.monotonic()
        return {"active": True}

    def servo_target(self, *args, **kwargs):
        self.targets.append(np.asarray(kwargs.get("joints"), float))
        return {"active": True, "tracking_rad": 0.0}

    def servo_stop(self):
        return {"reason": "stopped"}


def _records(summary):
    return [json.loads(line) for line in (Path(summary["directory"]) / "run.jsonl").read_text().splitlines()]


# --------------------------------------------------------------------------- config validation
def test_sequence_config_loading_selection_and_validation(tmp_path, bundles):
    env = _environment(tmp_path, bundles)
    cfg = _write_sequence(tmp_path, "cfg", env, [
        _segment(bundles, env, "balance", 15.0, flight_max_m=0.15, max_lost_s=0.8,
                 engage_max_speed_m_s=0.35, short_dropout_ticks=2, max_blade_lift_m=None),
        _segment(bundles, env, "juggle", 20.0, flight_max_m=0.45, max_lost_s=1.5,
                 engage_max_speed_m_s=None, short_dropout_ticks=None, max_blade_lift_m=0.15,
                 arm_frames=1),
    ], repeat=3)
    sequence = load_sequence(cfg)
    assert [seg.name for seg in sequence.segments] == ["balance", "juggle"]
    assert sequence.repeat == 3
    # Default switch rules: 24-feature joint_only -> immediate, 26-feature joint_only_ball3d -> ball_low.
    assert sequence.segments[0].switch_when == "immediate"
    assert sequence.segments[1].switch_when == "ball_low"
    assert sequence.segments[0].deploy.flight_max_m == 0.15
    assert sequence.segments[1].deploy.flight_max_m == 0.45
    assert sequence.segments[1].deploy.max_lost_s == 1.5
    assert sequence.segments[1].deploy.short_dropout_ticks is None
    assert sequence.segments[1].deploy.engage_max_speed_m_s is None
    assert sequence.segments[1].deploy.max_blade_lift_m == 0.15
    assert sequence.segments[0].deploy.path == cfg.resolve()
    # Shared fields stay the base deploy's.
    assert sequence.segments[1].deploy.gripper.mode == "none"
    assert sequence.segments[1].deploy.target_lpf_s == 0.12
    prepared = prepare_sequence(sequence)
    assert prepared.flight_max_m == 0.45                       # detector uses the largest flight_max_m
    assert prepared.obs_dim == 26
    assert np.allclose(prepared.home, bundles["balance"].home_rad)

    # --segment selection runs only the chosen segment(s), in config order, with their overrides.
    only_juggle = load_sequence(cfg, select=["juggle"])
    assert [seg.name for seg in only_juggle.segments] == ["juggle"]
    assert only_juggle.segments[0].deploy.flight_max_m == 0.45
    both = load_sequence(cfg, select=["juggle", "balance"])
    assert [seg.name for seg in both.segments] == ["balance", "juggle"]
    with pytest.raises(DeployError, match="unknown segment"):
        load_sequence(cfg, select=["middle"])

    # Validation: only the policy-specific overrides are allowed per segment.
    bad_cfgs = [
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0, camera="wrist")]},
         "unknown keys"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0, max_lost_s=-1)]},
         "max_lost_s"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0, flight_max_m=0)]},
         "flight_max_m"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0, switch_when="x")]},
         "switch_when"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 0.0)]}, "seconds"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0),
                                                     _segment(bundles, env, "balance", 1.0)]}, "duplicate"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0)], "repeat": 0},
         "repeat"),
        ({"base": str(env["base_path"]), "segments": [_segment(bundles, env, "balance", 1.0)], "bogus": 1},
         "unknown keys"),
        ({"base": str(env["base_path"]), "segments": []}, "non-empty"),
    ]
    for index, (data, match) in enumerate(bad_cfgs):
        path = tmp_path / f"bad_{index}.json"
        path.write_text(json.dumps(data))
        with pytest.raises(DeployError, match=match):
            load_sequence(path)

    # Different HOME / decision_dt between bundles is refused against the shared geometry.
    manifest = json.loads(json.dumps(bundles["balance"].manifest))
    manifest["home_rad"] = [value + 0.01 for value in manifest["home_rad"]]
    validate_manifest(manifest)
    altered = PolicyBundle(manifest, bundles["balance"].weights, bundles["balance"].path,
                           bundles["balance"].estimator, bundles["balance"].estimation_dir)
    seg_a = sequence.segments[0]
    seg_b = SequenceSegment(name="other", bundle=altered, bundle_path=seg_a.bundle_path, seconds=1.0,
                            switch_when="immediate", max_wait_s=1.0, ball_low_threshold_m=0.08,
                            overrides={}, deploy=seg_a.deploy)
    with pytest.raises(DeployError, match="different HOME"):
        prepare_sequence(SequenceConfig(path=cfg, base=sequence.base, segments=[seg_a, seg_b], repeat=None))

    # A bundle action_contract target_lpf_s that contradicts the shared deploy value is refused per bundle.
    from tests.test_policy_toolspace import _bundle_contract

    contract = _bundle_contract(bundles["balance"], "incremental")
    contract["target_lpf_s"] = 0.0
    contract_manifest = json.loads(json.dumps(bundles["balance"].manifest))
    contract_manifest["action_contract"] = contract
    validate_manifest(contract_manifest)
    contracted = PolicyBundle(contract_manifest, bundles["balance"].weights, bundles["balance"].path,
                              bundles["balance"].estimator, bundles["balance"].estimation_dir)
    seg_contract = SequenceSegment(name="contracted", bundle=contracted, bundle_path=seg_a.bundle_path,
                                   seconds=1.0, switch_when="immediate", max_wait_s=1.0,
                                   ball_low_threshold_m=0.08, overrides={}, deploy=seg_a.deploy)
    seq_contract = SequenceConfig(path=cfg, base=sequence.base, segments=[seg_contract], repeat=None)
    with pytest.raises(DeployError, match="contradicts"):
        prepare_sequence(seq_contract)
    overridden = prepare_sequence(seq_contract, allow_smoothing_override=True)
    assert overridden.segments[0].smoothing_override is True
    assert overridden.segments[0].target_lpf_s == 0.12


def test_sequence_check_cli_and_single_segment_is_the_single_bundle_run(tmp_path, bundles, capsys):
    from robot_toolkit.cli import main

    env = _environment(tmp_path, bundles)
    cfg = _write_sequence(tmp_path, "single", env, [
        _segment(bundles, env, "balance", 15.0, flight_max_m=0.15, max_lost_s=0.8),
        _segment(bundles, env, "juggle", 15.0, flight_max_m=0.45, max_lost_s=1.5, short_dropout_ticks=None),
    ])
    assert main(["policy", "check", "--sequence", str(cfg)]) == 0
    output = capsys.readouterr().out
    assert "segments: ['balance', 'juggle']" in output
    assert "flight_max_m=0.45" in output
    assert "controller: built" in output
    assert main(["policy", "check", "--sequence", str(cfg), "--segment", "juggle"]) == 0
    output = capsys.readouterr().out
    assert "segments: ['juggle']" in output and "segment balance" not in output

    # One segment (a one-segment config or --segment juggle) is the ordinary single-bundle runner.
    ball = lambda t: np.array([0.01, -0.01, 0.02])  # noqa: E731
    one_cfg = _write_sequence(tmp_path, "one", env, [_segment(
        bundles, env, "juggle", 15.0, flight_max_m=0.45, max_lost_s=1.5, short_dropout_ticks=None)])
    seq = load_sequence(one_cfg)
    station_a = SequenceStation(env, ball)
    summary_seq = run_sequence(seq, live=False, seconds=0.25, standby=False, station=station_a,
                               wait_ball_s=0.5, sleep=time.sleep)
    station_b = SequenceStation(env, ball)
    summary_run = run(seq.segments[0].bundle, seq.segments[0].deploy, live=False, seconds=0.25,
                      standby=False, station=station_b, wait_ball_s=0.5, sleep=time.sleep)
    assert "sequence" not in summary_seq
    assert set(summary_seq) == set(summary_run)
    records_seq, records_run = _records(summary_seq), _records(summary_run)
    acting_seq = [record for record in records_seq if record["would_command"] is not None]
    acting_run = [record for record in records_run if record["would_command"] is not None]
    assert acting_seq and acting_run and set(acting_seq[0]) == set(acting_run[0])
    assert all("segment" not in record for record in records_seq)
    assert summary_seq["stop_reason"] == summary_run["stop_reason"] == "time_limit"
    assert summary_seq["flight_max_m"] == summary_run["flight_max_m"] == 0.45
    assert summary_seq["target_lpf_s"] == summary_run["target_lpf_s"]
    assert summary_seq["metadata"]["bundle_sha256"] == summary_run["metadata"]["bundle_sha256"]
    npz = np.load(summary_seq["records_npz"])
    assert "segment" not in npz.files and npz["features"].shape[1] == 26
    # --segment juggle from the two-segment config is the same single-bundle run with the juggle overrides.
    juggle = load_sequence(cfg, select=["juggle"])
    assert len(juggle.segments) == 1 and juggle.segments[0].deploy.max_lost_s == 1.5
    summary_sel = run_sequence(juggle, live=False, seconds=0.25, standby=False,
                               station=SequenceStation(env, ball), wait_ball_s=0.5, sleep=time.sleep)
    assert "sequence" not in summary_sel and summary_sel["flight_max_m"] == 0.45
    assert all(len(record["features"]) == 26 for record in _records(summary_sel)
               if record["would_command"] is not None)


# --------------------------------------------------------------------------- handover / switching
def test_sequence_alternation_handover_and_logging(tmp_path, bundles, monkeypatch):
    monkeypatch.setattr(runner, "SWITCH_HOLD_CONFIRM_S", 0.15)
    env = _environment(tmp_path, bundles)
    # Balance runs ~9 ticks so the sent target moves away from the measured joints before the switch.
    cfg = _write_sequence(tmp_path, "alt", env, [
        _segment(bundles, env, "balance", 0.30, switch_when="immediate"),
        _segment(bundles, env, "juggle", 0.12, switch_when="immediate"),
    ])
    station = SequenceStation(env)
    summary = run_sequence(load_sequence(cfg), live=True, seconds=0.86, standby=True, station=station)
    assert summary["stop_reason"] == "session_time_limit"
    assert station.servo_starts == 1                      # one servo session
    assert station.calls.count("station.capture") >= summary["ticks"]
    records = _records(summary)
    assert all("segment" in record for record in records)
    names = [record["segment"] for record in records]
    # Alternation order and timing: every visit lasts its segment seconds (+ up to one tick).
    visits = summary["sequence"]["visits"]
    assert [visit["segment"] for visit in visits[:4]] == ["balance", "juggle", "balance", "juggle"]
    summaries = summary["sequence"]["segments"]
    assert len(summaries) == 2
    for visit in visits:
        if visit["end"] != "switch":
            continue  # the last visit is cut by the session time limit
        duration = visit["leave_s"] - visit["start_s"]
        expected = 0.30 if visit["segment"] == "balance" else 0.12
        assert expected - 0.01 <= duration <= expected + 0.12, (visit, duration)
    balance_meta, juggle_meta = summaries
    assert balance_meta["name"] == "balance" and juggle_meta["name"] == "juggle"
    assert balance_meta["visits"] >= 2 and juggle_meta["visits"] >= 2
    assert balance_meta["hold_total_s"] > 0 and juggle_meta["hold_total_s"] > 0
    assert balance_meta["hold_max_s"] is not None and balance_meta["hold_median_s"] is not None

    # No joint jump at the switches: the new policy starts from the last target actually sent, so its
    # first unfiltered target moves by at most its own step_rad * EMA (the normal per-step bound) and
    # far less than a reset to the measured joints would.
    dq_bounds = {"balance": 0.04 * 0.5, "juggle": 0.06 * 0.5}
    switch_steps = []
    for index in range(1, len(records)):
        prev, cur = records[index - 1], records[index]
        if cur.get("sent") is None or prev.get("sent") is None or cur["segment"] == prev["segment"]:
            continue
        switch_steps.append(cur["segment"])
        base = np.asarray(prev["sent"], float)
        unfiltered = np.asarray(cur["target_unfiltered"], float)
        sent = np.asarray(cur["sent"], float)
        step = float(np.max(np.abs(unfiltered - base)))
        reset_jump = float(np.max(np.abs(base - np.asarray(cur["q"]))))
        assert reset_jump > 0.02, "the sent target should have moved away from the measured joints"
        assert step <= dq_bounds[cur["segment"]] * 1.05 + 1e-6, (cur["segment"], step)
        assert step < 0.6 * reset_jump, (cur["segment"], step, reset_jump)
        # Target LPF state is continuous: the sent value is a convex step from the previous sent
        # target toward the new policy's unfiltered target (never back toward the measured joints).
        alpha = np.linalg.lstsq((unfiltered - base)[:, None], (sent - base), rcond=None)[0][0]
        assert 0.0 < alpha < 1.0, (cur["segment"], alpha)
        np.testing.assert_allclose(sent, base + alpha * (unfiltered - base), atol=1e-5)
    assert len(switch_steps) >= 3

    # Switch log: attempted == executed, hold confirmation and first-action delay recorded.
    switches = summary["sequence"]["switches"]
    assert summary["sequence"]["switches_attempted"] == len(switches) >= 3
    assert summary["sequence"]["switches_executed"] == len(switches)
    assert all(entry["rule"] == "immediate" and entry["reason"] == "elapsed" for entry in switches)
    assert all(entry["executed"] and 0.0 <= entry["first_action_s"] < 0.1 for entry in switches)
    assert any(entry["held_2s"] is True and entry["succeeded"] for entry in switches)
    assert summary["sequence"]["switches_succeeded"] >= 1
    assert all(entry["waited_s"] is not None and entry["switched_at_s"] >= entry["attempted_at_s"]
               for entry in switches)

    # records.npz mixes the two layouts: widest features, NaN padding and a segment index column.
    npz = np.load(summary["records_npz"])
    assert "segment" in npz.files and npz["features"].shape == (len(records), 26)
    assert npz["segment"].tolist() == [0 if record["segment"] == "balance" else 1 for record in records]
    balance_rows = npz["segment"] == 0
    assert np.isnan(npz["features"][balance_rows][:, 24:]).all()
    assert not np.isnan(npz["features"][~balance_rows]).any()


def test_sequence_features_match_the_new_controller_after_the_documented_reset(tmp_path, bundles):
    env = _environment(tmp_path, bundles)
    cfg = _write_sequence(tmp_path, "feat", env, [
        _segment(bundles, env, "balance", 0.12, switch_when="immediate"),
        _segment(bundles, env, "juggle", 0.12, switch_when="immediate"),
    ], repeat=2)
    station = SequenceStation(env)
    summary = run_sequence(load_sequence(cfg), live=True, seconds=5.0, standby=False, station=station)
    assert summary["stop_reason"] == "sequence_complete"
    records = _records(summary)
    assert all(record["segment"] == "balance" for record in records[:2])
    starts = [index for index in range(1, len(records))
              if records[index]["segment"] == "juggle" and records[index - 1]["segment"] == "balance"]
    repeat_starts = [index for index in range(1, len(records))
                     if records[index]["segment"] == "balance" and records[index - 1]["segment"] == "juggle"]
    assert starts and repeat_starts

    def replay(bundle_name, first_index):
        bundle = bundles[bundle_name]
        controller = ToolSpaceEkfController(
            bundle, np.full(6, -3.14 + 0.05), np.full(6, 3.14 - 0.05), np.zeros(6),
            T_control_blade=env["T_tcp_blade"], qd_source="finite_difference", max_blind_s=0.2)
        previous = records[first_index - 1]
        last_sent = np.asarray(previous["sent"], float)
        controller.reset()
        controller.target = (last_sent - controller.shift).astype(np.float32)
        # Joint velocity seeded from the recent joint history (constant measured q here -> zero).
        points = [(record["state_t"], np.asarray(record["q"], float))
                  for record in records[max(0, first_index - 30):first_index]]
        assert np.allclose(points[-1][1], records[first_index - 1]["q"])
        controller.qd = np.zeros(6)
        controller.q_prev = (float(points[-1][0]), points[-1][1].copy())
        out = []
        index = first_index
        while index < len(records) and records[index]["segment"] == bundle_name:
            record = records[index]
            state = {"q": record["q"], "t": record["state_t"]}
            replayed = controller.step(
                state, record["frame_t"], record["ball"], now=record["decision_t_s"],
                image_age_s=record.get("measurement_age_s", record["image_age_s"]))
            out.append((record, replayed))
            index += 1
        return out

    for bundle_name, first_index in (("juggle", starts[0]), ("balance", repeat_starts[0])):
        replayed = replay(bundle_name, first_index)
        assert replayed and all(item[0]["would_command"] is not None for item in replayed)
        for original, again in replayed:
            np.testing.assert_allclose(again["features"], original["features"], atol=2e-5)
            np.testing.assert_allclose(again["would_command"], original["would_command"], atol=2e-5)
        # First tick of the new policy: the carried target feature is the last sent target (training
        # reset would use the measured joints), the action EMA starts from zero and the EKF restarts.
        first_record, first_again = replayed[0]
        bundle = bundles[bundle_name]
        home = bundle.home_rad
        target_block = (first_record["features"][6:12] if bundle_name == "juggle"
                        else first_record["features"][4:10])
        expected_target = (np.asarray(records[first_index - 1]["sent"], float) - home) / 0.2
        np.testing.assert_allclose(target_block, expected_target, atol=1e-5)
        measured_block = (np.asarray(first_record["q"], float) - home) / 0.2
        assert np.max(np.abs(np.asarray(target_block) - measured_block)) > 0.02
        np.testing.assert_allclose(first_again["action"],
                                   np.asarray(first_again["raw_action"]).clip(-1, 1) * 0.5, atol=1e-5)
        assert first_again["ekf"]["fused"] is True
    # The first tick of the whole run is a training-style reset: carried target = measured joints.
    first_record = records[0]
    np.testing.assert_allclose(first_record["features"][4:10],
                               (np.asarray(first_record["q"], float) - bundles["balance"].home_rad) / 0.2,
                               atol=1e-5)


def test_handover_controller_and_seed_joint_velocity(tmp_path, bundles):
    bundle = bundles["balance"]
    lower, upper = np.full(6, -3.14), np.full(6, 3.14)
    T_control_blade = np.eye(4)
    fresh = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=T_control_blade,
                                   qd_source="finite_difference", max_blind_s=0.2)
    reference = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=T_control_blade,
                                       qd_source="finite_difference", max_blind_s=0.2)
    reference.reset()
    dt = 1.0 / 30.0
    rng = np.random.default_rng(5)
    q0 = np.asarray(bundle.home_rad, float)
    velocity = np.array([0.25, -0.11, 0.07, 0.2, -0.05, 0.3])
    points = []
    for k in range(24):
        t = 10.0 + k * dt
        q = q0 + velocity * (k * dt) + rng.normal(0.0, 0.001, 6)
        points.append((t, q))
    for t, q in points[:-1]:
        reference.update_joint_velocity({"q": q, "t": t})
    reference_qd_prefix = reference.qd.copy()
    reference.update_joint_velocity({"q": points[-1][1], "t": points[-1][0]})
    reference_qd = reference.qd.copy()

    # Handover: target from the last sent target, action EMA zero, qd seeded from the recent history.
    last_sent = q0 + np.array([0.03, -0.02, 0.01, 0.0, 0.02, -0.01])
    handover_controller(fresh, last_sent, points[:-1])
    assert fresh.target is not None
    np.testing.assert_allclose(fresh.target, (last_sent - fresh.shift).astype(np.float32), atol=1e-7)
    assert np.all(fresh.filtered == 0) and np.all(fresh.hist == 0)
    assert fresh.window_count == 0 and fresh.window_steps == 0 and fresh.last_now is None
    np.testing.assert_allclose(seed_joint_velocity(fresh, points[:-1]), reference_qd_prefix, atol=1e-9)
    fresh.update_joint_velocity({"q": points[-1][1], "t": points[-1][0]})
    np.testing.assert_allclose(fresh.qd, reference_qd, atol=1e-9)
    assert fresh.q_prev[0] == points[-1][0]
    # Without a last target the carried target stays the measured joints (fresh reset).
    fresh2 = ToolSpaceEkfController(bundle, lower, upper, np.zeros(6), T_control_blade=T_control_blade,
                                    qd_source="finite_difference", max_blind_s=0.2)
    handover_controller(fresh2, None, [])
    assert fresh2.target is None
    assert np.all(seed_joint_velocity(fresh2, []) == 0)


def test_sequence_ball_low_switch_waits_for_a_falling_ball_and_times_out(tmp_path, bundles):
    env = _environment(tmp_path, bundles)

    def falling(t):
        # Ball descending at 0.25 m/s from 0.20 m: crosses the 0.12 m threshold at ~0.32 s, still
        # descending during the balance segment (robust to tick timing jitter).
        height = max(0.02, 0.20 - 0.25 * t)
        return np.array([0.01, -0.01, height])

    cfg = _write_sequence(tmp_path, "ball_low", env, [
        _segment(bundles, env, "juggle", 0.08, switch_when="ball_low", max_wait_s=1.0,
                 ball_low_threshold_m=0.12, flight_max_m=0.45, max_lost_s=1.0, short_dropout_ticks=None,
                 engage_max_speed_m_s=None, arm_frames=1),
        _segment(bundles, env, "balance", 0.15, switch_when="immediate", flight_max_m=0.15),
    ], repeat=1)
    summary = run_sequence(load_sequence(cfg), live=True, seconds=3.0, standby=False,
                           station=SequenceStation(env, falling))
    assert summary["stop_reason"] == "sequence_complete"
    switches = summary["sequence"]["switches"]
    assert len(switches) == 1
    entry = switches[0]
    assert entry["rule"] == "ball_low" and entry["reason"] == "ball_low" and entry["executed"]
    assert entry["waited_s"] > 0.02 and entry["switched_at_s"] > entry["attempted_at_s"]
    state = entry["ball_state"]
    assert state["source"] == "ekf" and state["height_m"] <= 0.12 and state["vertical_velocity_m_s"] < 0
    assert entry["first_action_s"] is not None
    # The shared detector uses the largest flight_max_m (0.45): the balance segment still sees the ball.
    assert summary["flight_max_m"] == 0.45
    assert summary["sequence"]["detector_flight_max_m"] == 0.45
    assert {item["name"]: item["flight_max_m"] for item in summary["sequence"]["segments"]} == {
        "juggle": 0.45, "balance": 0.15}

    # Ball held high and not descending: ball_low waits max_wait_s and switches on timeout.
    cfg_timeout = _write_sequence(tmp_path, "ball_low_timeout", env, [
        _segment(bundles, env, "juggle", 0.08, switch_when="ball_low", max_wait_s=0.12,
                 ball_low_threshold_m=0.12, flight_max_m=0.45, max_lost_s=1.0, short_dropout_ticks=None,
                 engage_max_speed_m_s=None, arm_frames=1),
        _segment(bundles, env, "balance", 0.12, switch_when="immediate", flight_max_m=0.15),
    ], repeat=1)
    high = SequenceStation(env, lambda t: np.array([0.01, -0.01, 0.30]))
    summary = run_sequence(load_sequence(cfg_timeout), live=True, seconds=3.0, standby=False, station=high)
    entry = summary["sequence"]["switches"][0]
    assert entry["rule"] == "ball_low" and entry["reason"] == "timeout" and entry["executed"]
    assert entry["waited_s"] >= 0.11
    assert entry["ball_state"]["source"] == "ekf"
    records = _records(summary)
    balance_records = [record for record in records if record["segment"] == "balance"]
    assert balance_records and all(record["ball"]["status"] == "seen" for record in balance_records)


def test_sequence_lost_ball_uses_segment_behaviour_and_standby_restarts(tmp_path, bundles):
    env = _environment(tmp_path, bundles)

    def schedule(t):
        if 0.20 <= t < 0.95:
            return None
        return np.array([0.01, -0.01, 0.02])

    cfg = _write_sequence(tmp_path, "lost", env, [
        _segment(bundles, env, "balance", 0.10, switch_when="immediate", max_lost_s=0.10,
                 short_dropout_ticks=2, flight_max_m=0.15),
        _segment(bundles, env, "juggle", 2.0, switch_when="immediate", max_lost_s=0.35,
                 short_dropout_ticks=None, flight_max_m=0.45),
    ])
    station = SequenceStation(env, schedule)
    summary = run_sequence(load_sequence(cfg), live=True, seconds=1.5, standby=True, station=station)
    assert summary["stop_reason"] == "session_time_limit"
    visits = summary["sequence"]["visits"]
    assert visits[0]["segment"] == "balance" and visits[0]["end"] == "switch"
    assert visits[1]["segment"] == "juggle" and visits[1]["end"] == "ball_lost"
    # The loss was handled with the juggle segment's max_lost_s (0.35 s), not balance's 0.10 s.
    records = _records(summary)
    juggle_records = [idx for idx, record in enumerate(records) if record["segment"] == "juggle"]
    assert juggle_records
    lost_index = next(idx for idx in juggle_records if records[idx]["would_command"] is None)
    last_held = records[lost_index - 1]
    assert visits[1]["leave_s"] - last_held["t_s"] > 0.25
    assert not any(record.get("sent_home") for record in records if record["segment"] == "juggle")
    assert summary["episodes"] and summary["episodes"][0]["end"] == "ball_not_seen"
    # A new ball arrives at 0.95 s: standby restarts the sequence at segment 0 (balance), new episode.
    later = visits[2:]
    assert later and later[0]["segment"] == "balance" and later[0]["episode"] >= 2
    restarted = [record for record in records if record["segment"] == "balance"]
    assert len(restarted) >= 2                         # segment 0 before the loss and again after it


def test_sequence_short_dropout_and_complete_repeat_in_standby(tmp_path, bundles):
    # max_blind_s 0.05 s: a 0.15 s gap gives blocked ticks (the EKF no longer predicts through it).
    env = _environment(tmp_path, bundles, estimator={"max_blind_s": 0.05, "max_image_age_s": 0.5,
                                                     "fallback_image_age_s": 0.0667})

    def schedule(t):
        # Hide the ball during balance (0.15-0.36 s -> several blocked ticks, < max_lost_s 0.5) and
        # during juggle (0.60-0.77 s) where short_dropout_ticks is null.
        if 0.15 <= t < 0.36 or 0.60 <= t < 0.77:
            return None
        return np.array([0.01, -0.01, 0.02])

    cfg = _write_sequence(tmp_path, "dropout", env, [
        _segment(bundles, env, "balance", 0.45, switch_when="immediate", max_lost_s=0.5,
                 short_dropout_ticks=2, flight_max_m=0.15),
        _segment(bundles, env, "juggle", 0.45, switch_when="immediate", max_lost_s=0.5,
                 short_dropout_ticks=None, flight_max_m=0.45),
    ], repeat=1)
    summary = run_sequence(load_sequence(cfg), live=True, seconds=1.2, standby=True,
                           station=SequenceStation(env, schedule))
    records = _records(summary)
    sent_home = [record for record in records if record.get("sent_home")]
    assert sent_home and all(record["segment"] == "balance" for record in sent_home)
    # repeat 1: the sequence completes after the juggle segment, returns home and (standby) restarts at
    # segment 0 when the ball is seen again.
    visits = summary["sequence"]["visits"]
    completed = [visit for visit in visits if visit["end"] == "sequence_complete"]
    assert completed and completed[0]["segment"] == "juggle"
    assert any(entry["end"] == "sequence_complete" for entry in summary["episodes"])
    restarts = [visit for visit in visits if visit["episode"] > completed[0]["episode"]]
    assert restarts and restarts[0]["segment"] == "balance"
