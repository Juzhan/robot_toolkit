"""Sequence mode: run several trained policies alternately (or one of them) in one session.

A sequence config is the unified launcher over a shared base deploy config::

    {
      "base": "configs/policy/piper_pingpong_side.json",
      "repeat": null,
      "segments": [
        {"name": "balance", "bundle": ".../piper_noblade_250", "seconds": 15,
         "engage_max_speed_m_s": 0.35, "flight_max_m": 0.15, ...},
        {"name": "juggle", "bundle": ".../piper_juggle_nb_300", "seconds": 15,
         "switch_when": "ball_low", "engage_max_speed_m_s": null, "flight_max_m": 0.45, ...}
      ]
    }

Shared geometry, camera, servo and safety settings come from ``base``. A segment may override only
the policy-specific fields (``arm_frames``, ``engage_max_speed_m_s``, ``engage_calm_frames``,
``flight_max_m``, ``short_dropout_ticks``, ``max_lost_s``, ``max_blade_lift_m``). ``seconds`` is the
segment duration before the switch attempt; ``switch_when`` is ``immediate`` (default for a 24-feature
``joint_only`` balance bundle) or ``ball_low`` (default for a ``joint_only_ball3d`` juggle bundle: wait
at most ``max_wait_s`` for the outgoing controller's EKF/detector height to be at most
``ball_low_threshold_m`` and descending). ``repeat`` is the number of full passes per ball episode;
``null`` cycles until the ball is lost or the session limit.

One controller per bundle is built once before the session (both validated by the same action-contract
/ legacy / tool-space checks and target-LPF consistency as a single bundle), the detector uses the
largest ``flight_max_m`` among the segments, and a switch hands the arm over without a joint jump: the
new controller's carried target starts from the last target actually sent, its action EMA state starts
at zero (training reset), its joint-velocity FD/EMA state is seeded from the recent joint history and
its EKF restarts and is initialised by the first detection of the new segment. The target LPF state on
sent targets is continuous across switches.

A single effective segment (a one-segment config, or ``--segment <name>`` selecting one) runs through
the ordinary single-bundle :func:`robot_toolkit.policy.runner.run` unchanged.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bundle import (REPO_ROOT, ManifestError, PolicyBundle, observation_layout_name, resolve_config,
                     uses_ball3d_layout)
from .contract import ContractError, smoothing_from_contract
from .runner import (SWITCH_DEFAULT_BALL_LOW_M, SWITCH_DEFAULT_WAIT_S, DeployConfig, DeployError, Geometry,
                     _bundle_digest, _deploy_digest, load_geometry, make_controller)

SEGMENT_KEYS = ("name", "bundle", "seconds", "switch_when", "max_wait_s", "ball_low_threshold_m")
ALLOWED_OVERRIDES = ("arm_frames", "engage_max_speed_m_s", "engage_calm_frames", "flight_max_m",
                     "short_dropout_ticks", "max_lost_s", "max_blade_lift_m")
CONFIG_KEYS = ("base", "segments", "repeat", "notes")
SWITCH_RULES = ("immediate", "ball_low")


@dataclass
class SequenceSegment:
    """One configured segment: a bundle, its duration, switch rule and allowed deploy overrides."""

    name: str
    bundle: PolicyBundle
    bundle_path: Path
    seconds: float
    switch_when: str
    max_wait_s: float
    ball_low_threshold_m: float
    overrides: dict
    deploy: DeployConfig


@dataclass
class SequenceConfig:
    """A loaded sequence config (``select`` narrows ``segments`` to the chosen names, in config order)."""

    path: Path
    base: DeployConfig
    segments: list[SequenceSegment]
    repeat: int | None


@dataclass
class PreparedSegment:
    name: str
    bundle: PolicyBundle
    deploy: DeployConfig
    seconds: float
    switch_when: str
    max_wait_s: float
    ball_low_threshold_m: float
    overrides: dict
    target_lpf_s: float
    smoothing_override: bool
    smoothing_message: str | None
    bundle_digest: dict


@dataclass
class PreparedSequence:
    """Validated sequence: shared geometry and per-segment deploy/LPF checks applied to every bundle."""

    config: SequenceConfig
    segments: list[PreparedSegment]
    geometry: Geometry
    home: np.ndarray
    joint_count: int
    decision_dt_s: float
    obs_dim: int
    flight_max_m: float
    blade_radius_m: float
    ball_radius_m: float


def _finite(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise DeployError(f"sequence config: {where} must be a finite number, got {value!r}")
    return float(value)


def _integer(value, where: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DeployError(f"sequence config: {where} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _validate_override(key: str, value, where: str):
    label = f"{where}.{key}"
    if key in ("arm_frames", "engage_calm_frames"):
        return _integer(value, label, minimum=1)
    if key == "flight_max_m":
        number = _finite(value, label)
        if number <= 0:
            raise DeployError(f"sequence config: {label} must be > 0, got {value!r}")
        return number
    if key == "max_lost_s":
        number = _finite(value, label)
        if number < 0:
            raise DeployError(f"sequence config: {label} must be >= 0, got {value!r}")
        return number
    if key in ("engage_max_speed_m_s", "max_blade_lift_m"):
        if value is None:
            return None
        number = _finite(value, label)
        if number < 0:
            raise DeployError(f"sequence config: {label} must be >= 0 or null, got {value!r}")
        return number
    if key == "short_dropout_ticks":
        if value is None:
            return None
        return _integer(value, label, minimum=0)
    raise DeployError(f"sequence config: {label} is not an allowed segment override")


def _resolve_path(raw, config_dir: Path, kind: str) -> Path:
    value = Path(str(raw)).expanduser()
    candidates = []
    if value.is_absolute():
        candidates.append(value)
    else:
        candidates += [config_dir / value, Path.cwd() / value, REPO_ROOT / value]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise DeployError(f"sequence config: {kind} {str(raw)!r} not found (tried "
                      f"{[str(item) for item in candidates]})")


def _load_base(raw: str, config_dir: Path) -> DeployConfig:
    value = Path(str(raw)).expanduser()
    if not value.is_absolute():
        local = config_dir / value
        if local.is_file():
            return DeployConfig.load(local)
    try:
        return DeployConfig.load(raw)
    except (DeployError, FileNotFoundError) as error:
        raise DeployError(f"sequence config: base deploy config {raw!r}: {error}") from error


def _load_config_path(source) -> Path:
    raw_path = Path(str(source)).expanduser()
    if raw_path.is_file():
        return raw_path.resolve()
    try:
        return resolve_config(source, "configs/policy")
    except FileNotFoundError as error:
        raise DeployError(f"sequence config {str(source)!r} not found") from error


def load_sequence(source, *, select=None) -> SequenceConfig:
    """Load and validate a sequence config; ``select`` keeps only the named segments (config order)."""
    path = _load_config_path(source)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DeployError(f"{path}: invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise DeployError(f"{path}: sequence config must be a JSON object")
    unknown = sorted(set(data) - set(CONFIG_KEYS))
    if unknown:
        raise DeployError(f"{path}: unknown keys {unknown}")
    if "base" not in data or not isinstance(data["base"], str) or not data["base"]:
        raise DeployError(f"{path}: 'base' must name the shared deploy config")
    base = _load_base(data["base"], path.parent)
    repeat_raw = data.get("repeat")
    repeat = None if repeat_raw is None else _integer(repeat_raw, "repeat", minimum=1)
    raw_segments = data.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise DeployError(f"{path}: 'segments' must be a non-empty list")
    segments: list[SequenceSegment] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_segments):
        where = f"segments[{index}]"
        if not isinstance(raw, dict):
            raise DeployError(f"{path}: {where} must be an object")
        unknown = sorted(set(raw) - set(SEGMENT_KEYS) - set(ALLOWED_OVERRIDES))
        if unknown:
            raise DeployError(f"{path}: {where}: unknown keys {unknown}; a segment may override only "
                              f"{list(ALLOWED_OVERRIDES)}")
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise DeployError(f"{path}: {where}.name must be a non-empty string")
        if name in seen:
            raise DeployError(f"{path}: duplicate segment name {name!r}")
        seen.add(name)
        if not isinstance(raw.get("bundle"), str) or not raw["bundle"]:
            raise DeployError(f"{path}: {where}.bundle must name a bundle directory")
        if "seconds" not in raw:
            raise DeployError(f"{path}: {where}.seconds is required")
        seconds = _finite(raw["seconds"], f"{where}.seconds")
        if seconds <= 0:
            raise DeployError(f"{path}: {where}.seconds must be > 0, got {raw['seconds']!r}")
        switch_raw = raw.get("switch_when")
        if switch_raw is not None and switch_raw not in SWITCH_RULES:
            raise DeployError(f"{path}: {where}.switch_when must be 'immediate' or 'ball_low', "
                              f"got {switch_raw!r}")
        max_wait = _finite(raw.get("max_wait_s", SWITCH_DEFAULT_WAIT_S), f"{where}.max_wait_s")
        if max_wait < 0:
            raise DeployError(f"{path}: {where}.max_wait_s must be >= 0, got {raw['max_wait_s']!r}")
        threshold = _finite(raw.get("ball_low_threshold_m", SWITCH_DEFAULT_BALL_LOW_M),
                            f"{where}.ball_low_threshold_m")
        if threshold < 0:
            raise DeployError(f"{path}: {where}.ball_low_threshold_m must be >= 0, "
                              f"got {raw['ball_low_threshold_m']!r}")
        overrides = {key: _validate_override(key, raw[key], f"{path}: {where}")
                     for key in ALLOWED_OVERRIDES if key in raw}
        bundle_path = _resolve_path(raw["bundle"], path.parent, f"{where}.bundle")
        try:
            bundle = PolicyBundle.load(bundle_path)
        except ManifestError as error:
            raise DeployError(f"{path}: {where}: {error}") from error
        switch_when = switch_raw if switch_raw is not None else (
            "ball_low" if uses_ball3d_layout(bundle.manifest) else "immediate")
        deploy = dataclasses.replace(base, path=path, **overrides)
        segments.append(SequenceSegment(name=name, bundle=bundle, bundle_path=bundle_path,
                                        seconds=seconds, switch_when=switch_when, max_wait_s=max_wait,
                                        ball_low_threshold_m=threshold, overrides=overrides,
                                        deploy=deploy))
    if select:
        wanted = [str(name) for name in select]
        unknown = sorted(set(wanted) - seen)
        if unknown:
            raise DeployError(f"{path}: unknown segment(s) {unknown} (have {sorted(seen)})")
        chosen = [seg for seg in segments if seg.name in set(wanted)]
        if not chosen:
            raise DeployError(f"{path}: --segment selected no segment")
        segments = chosen
    return SequenceConfig(path=path, base=base, segments=segments, repeat=repeat)


def _validation_limits(bundle: PolicyBundle):
    tool_space = bundle.manifest.get("tool_space")
    if isinstance(tool_space, dict) and tool_space.get("joint_limits") is not None:
        limits = tool_space["joint_limits"]
        return (np.asarray([pair[0] for pair in limits], float),
                np.asarray([pair[1] for pair in limits], float))
    count = bundle.joint_count
    return np.full(count, -1e6), np.full(count, 1e6)


def _validate_segment_controller(seg: SequenceSegment, geometry: Geometry) -> None:
    lower, upper = _validation_limits(seg.bundle)
    try:
        make_controller(seg.bundle, seg.deploy, geometry, lower, upper)
    except DeployError:
        raise
    except Exception as error:  # noqa: BLE001 - surface the bundle/geometry refusal as a deploy error
        raise DeployError(f"segment {seg.name!r}: {type(error).__name__}: {error}") from error


def prepare_sequence(sequence: SequenceConfig, *, allow_smoothing_override: bool = False) -> PreparedSequence:
    """Shared geometry, per-bundle target-LPF consistency and controller validation for every segment."""
    segments = sequence.segments
    base = sequence.base
    first = segments[0]
    joint_count = first.bundle.joint_count
    for seg in segments[1:]:
        bundle = seg.bundle
        if bundle.joint_count != joint_count:
            raise DeployError(f"sequence: segment {seg.name!r} has {bundle.joint_count} joints, "
                              f"{first.name!r} has {joint_count}")
        if bundle.robot != first.bundle.robot:
            raise DeployError(f"sequence: segment {seg.name!r} is for robot {bundle.robot!r}, "
                              f"{first.name!r} for {first.bundle.robot!r}")
        if not math.isclose(bundle.decision_dt_s, first.bundle.decision_dt_s, rel_tol=1e-9):
            raise DeployError(f"sequence: segments need the same decision_dt_s "
                              f"({bundle.decision_dt_s} vs {first.bundle.decision_dt_s})")
        if not np.allclose(bundle.home_rad, first.bundle.home_rad, atol=1e-9):
            raise DeployError(f"sequence: segment {seg.name!r} has a different HOME than {first.name!r}")
        for key in ("blade_radius_m", "ball_radius_m"):
            if not math.isclose(float(bundle.observation[key]), float(first.bundle.observation[key]),
                                rel_tol=1e-9):
                raise DeployError(f"sequence: segment {seg.name!r} has a different {key} than {first.name!r}")
    geometry = load_geometry(base, joint_count)
    home = first.bundle.home_rad + geometry.home_shift
    explicit_lpf = (base.target_lpf_explicit if base.target_lpf_explicit is not None
                    else base.target_lpf_s != 0.0)
    prepared: list[PreparedSegment] = []
    for seg in segments:
        try:
            target_lpf_s, smoothing_override, smoothing_message = smoothing_from_contract(
                seg.bundle.action_contract, seg.deploy.target_lpf_s, explicit_lpf,
                allow_override=allow_smoothing_override)
        except ContractError as error:
            raise DeployError(f"segment {seg.name!r}: {error}") from error
        if smoothing_message:
            print("WARNING: " + smoothing_message, flush=True)
        _validate_segment_controller(seg, geometry)
        prepared.append(PreparedSegment(
            name=seg.name, bundle=seg.bundle, deploy=seg.deploy, seconds=seg.seconds,
            switch_when=seg.switch_when, max_wait_s=seg.max_wait_s,
            ball_low_threshold_m=seg.ball_low_threshold_m, overrides=dict(seg.overrides),
            target_lpf_s=target_lpf_s, smoothing_override=smoothing_override,
            smoothing_message=smoothing_message, bundle_digest=_bundle_digest(seg.bundle)))
    return PreparedSequence(
        config=sequence, segments=prepared, geometry=geometry, home=home, joint_count=joint_count,
        decision_dt_s=first.bundle.decision_dt_s, obs_dim=max(item.bundle.obs_dim for item in prepared),
        flight_max_m=max(item.deploy.flight_max_m for item in prepared),
        blade_radius_m=float(first.bundle.observation["blade_radius_m"]),
        ball_radius_m=float(first.bundle.observation["ball_radius_m"]))


def _sha256_file(path) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _segment_metadata(item: PreparedSegment) -> dict:
    bundle = item.bundle
    deploy = item.deploy
    return {
        "name": item.name,
        "bundle": str(bundle.path) if bundle.path else None,
        "bundle_sha256": item.bundle_digest["sha256"],
        "bundle_files": item.bundle_digest["files"],
        "format": bundle.format,
        "robot": bundle.robot,
        "layout": observation_layout_name(bundle.manifest),
        "obs_dim": bundle.obs_dim,
        "observation": bundle.describe_obs(),
        "decision_dt_s": bundle.decision_dt_s,
        "seconds": item.seconds,
        "switch_when": item.switch_when,
        "max_wait_s": item.max_wait_s,
        "ball_low_threshold_m": item.ball_low_threshold_m,
        "overrides": dict(item.overrides),
        "deploy_sha256": _deploy_digest(deploy),
        "target_lpf_s": item.target_lpf_s,
        "smoothing_override": item.smoothing_override,
        "smoothing_override_message": item.smoothing_message,
        "action_contract": bundle.action_contract,
        "estimator": (None if bundle.estimator is None else {
            "spec": bundle.estimator,
            "estimation_dir": str(bundle.estimation_dir),
            "max_blind_s": deploy.estimator.max_blind_s,
            "max_image_age_s": deploy.estimator.max_image_age_s,
            "fallback_image_age_s": deploy.estimator.fallback_image_age_s,
        }),
        "flight_max_m": deploy.flight_max_m,
        "engage_max_speed_m_s": deploy.engage_max_speed_m_s,
        "engage_calm_frames": deploy.engage_calm_frames,
        "arm_frames": deploy.arm_frames,
        "max_lost_s": deploy.max_lost_s,
        "short_dropout_ticks": deploy.short_dropout_ticks,
        "max_blade_lift_m": deploy.max_blade_lift_m,
    }


def run_sequence(sequence: SequenceConfig, *, live: bool = False, seconds: float = 8.0,
                 standby: bool = False, station=None, url: str | None = None,
                 wait_ball_s: float | None = None, contact_min_threshold_nm=None,
                 clock=None, sleep=None, allow_smoothing_override: bool = False) -> dict:
    """Run a loaded sequence; a single selected segment is exactly a single-bundle run."""
    from . import runner

    options = {"clock": time.monotonic if clock is None else clock,
               "sleep": time.sleep if sleep is None else sleep}
    if len(sequence.segments) == 1:
        seg = sequence.segments[0]
        return runner.run(seg.bundle, seg.deploy, live=live, seconds=seconds, standby=standby,
                          station=station, url=url, wait_ball_s=wait_ball_s,
                          contact_min_threshold_nm=contact_min_threshold_nm,
                          allow_smoothing_override=allow_smoothing_override, **options)
    prepared = prepare_sequence(sequence, allow_smoothing_override=allow_smoothing_override)
    base_path = sequence.base.path
    base_digest = (_sha256_file(base_path) if base_path and Path(base_path).is_file()
                   else _deploy_digest(sequence.base))
    sequence_metadata = {
        "config": str(sequence.path),
        "config_sha256": _sha256_file(sequence.path),
        "base": str(base_path) if base_path else None,
        "base_sha256": base_digest,
        "segments": [_segment_metadata(item) for item in prepared.segments],
    }
    plan = runner.RunPlan(
        segments=[runner.PlanSegment(
            bundle=item.bundle, deploy=item.deploy, target_lpf_s=item.target_lpf_s,
            smoothing_override=item.smoothing_override, smoothing_message=item.smoothing_message,
            bundle_digest=item.bundle_digest, name=item.name, seconds=item.seconds,
            switch_when=item.switch_when, max_wait_s=item.max_wait_s,
            ball_low_threshold_m=item.ball_low_threshold_m, overrides=item.overrides)
            for item in prepared.segments],
        deploy=sequence.base, geometry=prepared.geometry, home=prepared.home, sequence_mode=True,
        sequence_metadata=sequence_metadata, repeat=sequence.repeat,
        decision_dt_s=prepared.decision_dt_s, joint_count=prepared.joint_count, obs_dim=prepared.obs_dim,
        flight_max_m=prepared.flight_max_m, blade_radius_m=prepared.blade_radius_m,
        ball_radius_m=prepared.ball_radius_m)
    return runner._run_plan(plan, live=live, seconds=seconds, standby=standby, station=station, url=url,
                            wait_ball_s=wait_ball_s, contact_min_threshold_nm=contact_min_threshold_nm,
                            **options)
