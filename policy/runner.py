"""Policy deployment runner: runs a joint-delta policy (checkpoint-derived spec) on the real arm.

Dry run (default) reads the station only and never sends motion; ``live=True`` clamps/checks the
gripper, moves to the bundle HOME, checks the paddle mount and streams one joint target per tick
through the station's servo session. Stops on the time limit, ball loss, gripper drift, a station
fault, refused targets, Ctrl-C or SIGTERM.

A ball-estimator bundle (``estimator.json``) runs ``EkfJointDeltaController``: each new detection is
fused at its capture time (``now - image age``) with the blade pose from ``T_world_control`` and the
deploy mount; bundles without an estimator use ``JointDeltaController`` unchanged.
"""

from __future__ import annotations

HOME_RETURN_MAX_SPEED_RAD_S = 1.0
HOME_RETURN_MAX_ACCEL_RAD_S2 = 2.0

import hashlib
import json
import math
import os
import signal
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .ball import (DEFAULT_HSV_HI, DEFAULT_HSV_LO, FLIGHT_MAX_M, ColorBallDetector, RgbdBallDetector, WristBallDetector,
                   skin_pixels, view_angle_deg)
from .bundle import (FORMAT_TOOL_DELTA, FORMAT_TOOL_JOINT, PolicyBundle, resolve_deploy,
                     resolve_repo_path)
from .controller import JointDeltaController

HAND_CLEAR_PX = 8000          # skin px in the whole wrist image: ~1.5k with no hand, ~60k with one
MIN_FACE_COVERAGE = 0.85      # dark paddle face over the trained blade disc (aligned mount: 0.97)


class DeployError(ValueError):
    """A deploy config is invalid."""


def _require(mapping: dict, key: str, where: str):
    if key not in mapping:
        raise DeployError(f"{where}: missing key {key!r}")
    return mapping[key]


def _number(mapping: dict, key: str, where: str, default=None) -> float:
    if key not in mapping or mapping[key] is None:
        if default is None:
            raise DeployError(f"{where}: missing number {key!r}")
        return float(default)
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise DeployError(f"{where}.{key} must be a finite number, got {value!r}")
    return float(value)


@dataclass
class GripperConfig:
    mode: str = "none"                    # hold | watch | none
    force: float = 3.0
    width_range: tuple[float, float] = (0.015, 0.065)
    held_max_width: float = 0.0345
    max_drift_m: float = 0.003
    reclamp: bool = False
    settle_s: float = 0.5


@dataclass
class MountCheckConfig:
    face: str | None = None
    min_iou: float | None = None


@dataclass
class ServoConfig:
    rate_hz: float = 100.0
    max_speed_rad_s: float = 3.0
    hold_timeout_s: float = 0.15
    contact_stop: bool | None = None     # False: a fast policy that would trip contact detection by itself


@dataclass
class EstimatorDeployConfig:
    """Robot-side settings of a ball-estimator bundle (``deploy.estimator``)."""

    max_blind_s: float = 0.1             # act on the prediction only this long after the last accepted detection
    max_image_age_s: float = 0.3         # a larger (or negative) runner-clock image age means another clock
    fallback_image_age_s: float = 1.0 / 30.0  # image age used then


def _parse_contact_thresholds(value, label: str) -> tuple[float, ...]:
    """Validate an explicit per-joint minimum contact threshold vector (N·m)."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise DeployError(f"{label} must be a list of non-negative numbers")
    values = np.asarray(value, float).ravel()
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise DeployError(f"{label} must be one or more finite non-negative numbers")
    return tuple(float(item) for item in values)


@dataclass
class DeployConfig:
    station_url: str = "http://127.0.0.1:8770"
    camera: str = "wrist_camera"
    calibration: Path = Path()
    mount: Path | None = None
    T_tcp_blade: np.ndarray | None = None
    # Last link (flange) -> control site, as the station's control_pose uses it (piper_agent.json
    # agent.T_tcp_control: +0.12 m along link6 z). Fixed-camera configs express T_tcp_blade in the
    # station control frame, so tool-space EKF controllers that run the bundle's FK chain compose
    # T_tcp_control @ T_tcp_blade into the last-link frame (None = identity).
    T_tcp_control: np.ndarray | None = None
    # Joint offset added to the bundle HOME (and removed from policy observations) for the
    # T_tcp_blade path; a mount.json carries its own home_shift_rad.
    home_shift_rad: np.ndarray | None = None
    hsv_lo: tuple = DEFAULT_HSV_LO
    hsv_hi: tuple = DEFAULT_HSV_HI
    # Detector search height above the blade face (ROI to this height, and the largest accepted ball height).
    flight_max_m: float = FLIGHT_MAX_M
    gripper: GripperConfig = field(default_factory=GripperConfig)
    mount_check: MountCheckConfig | None = None
    servo: ServoConfig = field(default_factory=ServoConfig)
    target_lpf_s: float = 0.0
    # None: infer from target_lpf_s != 0; from_dict sets it from key presence so an explicit 0.0 is known.
    target_lpf_explicit: bool | None = None
    max_home_move_rad: float = 0.4
    home_speed_rad_s: float = 0.8
    # Opt-in per-session minimum contact thresholds (N·m per joint); the station clamps them to
    # its agent.contact_options.policy_max_threshold_nm and restores its own thresholds afterwards.
    contact_min_threshold_nm: tuple[float, ...] | None = None
    # Tool-space bundles: where joint velocity comes from ("auto", "station", "finite_difference").
    qd_source: str = "auto"
    arm_frames: int = 3
    # Standby engage gate (None = off): the ball must rest on the face with the filtered in-plane speed
    # at most this many m/s for engage_calm_frames consecutive frames, so a hand placement's estimator
    # transient never becomes the first observation (training starts within +/-0.2 m/s).
    engage_max_speed_m_s: float | None = None
    engage_calm_frames: int = 5
    max_lost_s: float = 0.8
    # None: never level at HOME during a dropout (the estimator predicts through the gap, as in juggling).
    short_dropout_ticks: int | None = 2
    limit_spare_rad: float = 0.02
    max_refused: int = 3
    output_root: Path = Path("outputs/policy_runs")
    max_view_angle_deg: float = 80.0
    wait_ball_s: float = 15.0
    estimator: EstimatorDeployConfig = field(default_factory=EstimatorDeployConfig)
    # 4x4 transform applied on the left of the calibration's base_camera to move a fixed camera's
    # calibration frame onto the station's robot base frame (e.g. an external calibration's world).
    camera_extrinsics_adjust: np.ndarray | None = None
    # Fixed camera: "depth" ranges the ball in the aligned depth image; "color" meets its pixel ray with
    # the blade plane, like the wrist camera, and reads the image from shared memory on the station's host.
    ball_measurement: str = "depth"
    # Fixed camera: how much older its frames are than their stamp says (s). RealSense stamps on Windows are
    # arrival times; matched with later joints, a dropping paddle makes the ball seem to fly.
    image_delay_s: float = 0.0
    # Fixed-camera measurement convention: the wrist mount (camera->blade) and the physical rest
    # height of a ball centre in the deployed blade frame; when both are set, resting detections
    # are reported in the wrist detector's z = ball_radius measurement frame.
    wrist_mount: Path | None = None
    ball_rest_height_m: float | None = None
    # Safety stops (None = off): blade centre rising this far above HOME and |q - HOME| in rad.
    max_blade_lift_m: float | None = None
    # True up in the station world (gravity), when the robot base does not stand level; None: +z.
    # The ball estimator needs it: 6 deg of unknown tilt is 1 m/s^2 of unexplained ball acceleration.
    up_world: np.ndarray | None = None
    max_joint_offset_rad: float | None = None
    notes: str | None = None
    path: Path | None = None

    @classmethod
    def from_dict(cls, data: dict, path: Path | None = None) -> "DeployConfig":
        if not isinstance(data, dict):
            raise DeployError("deploy config must be a JSON object")
        known = {"station_url", "camera", "calibration", "mount", "T_tcp_blade", "home_shift_rad", "ball", "gripper",
                 "mount_check", "servo", "target_lpf_s", "max_home_move_rad", "home_speed_rad_s",
                 "contact_min_threshold_nm", "qd_source", "arm_frames", "engage_max_speed_m_s", "engage_calm_frames", "max_lost_s", "short_dropout_ticks",
                 "limit_spare_rad", "max_refused",
                 "output_root", "max_view_angle_deg", "wait_ball_s", "estimator", "notes",
                 "camera_extrinsics_adjust", "ball_measurement", "image_delay_s", "wrist_mount", "ball_rest_height_m",
                 "max_blade_lift_m", "max_joint_offset_rad", "up_world", "flight_max_m", "T_tcp_control"}
        extra = sorted(set(data) - known)
        if extra:
            raise DeployError(f"deploy config: unknown keys {extra}")
        ball = data.get("ball") or {}
        if not isinstance(ball, dict):
            raise DeployError("deploy.ball must be an object")
        hsv_lo = tuple(ball.get("hsv_lo", DEFAULT_HSV_LO))
        hsv_hi = tuple(ball.get("hsv_hi", DEFAULT_HSV_HI))
        if len(hsv_lo) != 3 or len(hsv_hi) != 3:
            raise DeployError("deploy.ball.hsv_lo/hsv_hi must each have 3 values")
        gripper_raw = data.get("gripper") or {}
        if not isinstance(gripper_raw, dict):
            raise DeployError("deploy.gripper must be an object")
        mode = gripper_raw.get("mode", "none")
        if mode not in ("hold", "watch", "none"):
            raise DeployError(f"deploy.gripper.mode must be hold, watch or none, got {mode!r}")
        width_range = tuple(gripper_raw.get("width_range", (0.015, 0.065)))
        if len(width_range) != 2 or not width_range[0] < width_range[1]:
            raise DeployError(f"deploy.gripper.width_range must be [low, high], got {width_range}")
        gripper = GripperConfig(
            mode=mode,
            force=_number(gripper_raw, "force", "deploy.gripper", 3.0),
            width_range=(float(width_range[0]), float(width_range[1])),
            held_max_width=_number(gripper_raw, "held_max_width", "deploy.gripper", 0.0345),
            max_drift_m=_number(gripper_raw, "max_drift", "deploy.gripper", 0.003),
            reclamp=bool(gripper_raw.get("reclamp", False)),
            settle_s=_number(gripper_raw, "settle_s", "deploy.gripper", 0.5),
        )
        mount_check_raw = data.get("mount_check", None)
        mount_check = None
        if mount_check_raw is not None:
            if not isinstance(mount_check_raw, dict):
                raise DeployError("deploy.mount_check must be an object or null")
            mount_check = MountCheckConfig(
                face=mount_check_raw.get("face"),
                min_iou=(None if mount_check_raw.get("min_iou") is None
                         else _number(mount_check_raw, "min_iou", "deploy.mount_check")),
            )
        servo_raw = data.get("servo") or {}
        if not isinstance(servo_raw, dict):
            raise DeployError("deploy.servo must be an object")
        servo = ServoConfig(
            rate_hz=_number(servo_raw, "rate_hz", "deploy.servo", 100.0),
            max_speed_rad_s=_number(servo_raw, "max_speed_rad_s", "deploy.servo", 3.0),
            hold_timeout_s=_number(servo_raw, "hold_timeout_s", "deploy.servo", 0.15),
            contact_stop=servo_raw.get("contact_stop"),
        )
        if servo.contact_stop not in (None, True, False):
            raise DeployError("deploy.servo.contact_stop must be true, false or null")
        estimator_raw = data.get("estimator") or {}
        if not isinstance(estimator_raw, dict) or set(estimator_raw) - {"max_blind_s", "max_image_age_s",
                                                                        "fallback_image_age_s"}:
            raise DeployError("deploy.estimator must be an object with max_blind_s, max_image_age_s, "
                              "fallback_image_age_s")
        estimator = EstimatorDeployConfig(
            max_blind_s=_number(estimator_raw, "max_blind_s", "deploy.estimator", 0.1),
            max_image_age_s=_number(estimator_raw, "max_image_age_s", "deploy.estimator", 0.3),
            fallback_image_age_s=_number(estimator_raw, "fallback_image_age_s", "deploy.estimator", 1.0 / 30.0),
        )
        if estimator.max_blind_s < 0 or estimator.max_image_age_s <= 0 or estimator.fallback_image_age_s < 0:
            raise DeployError("deploy.estimator values must be >= 0 (max_image_age_s > 0)")
        calibration = resolve_repo_path(str(_require(data, "calibration", "deploy")))
        mount = None if data.get("mount") is None else resolve_repo_path(str(data["mount"]))
        tcp_blade = None
        home_shift = None
        if data.get("home_shift_rad") is not None:
            if data.get("mount") is not None:
                raise DeployError("deploy.home_shift_rad applies to T_tcp_blade; put it in mount.json instead")
            home_shift = np.asarray(data["home_shift_rad"], float).ravel()
            if not np.isfinite(home_shift).all():
                raise DeployError("deploy.home_shift_rad must be finite numbers")
        if data.get("T_tcp_blade") is not None:
            tcp_blade = np.asarray(data["T_tcp_blade"], float)
            if tcp_blade.shape != (4, 4) or not np.isfinite(tcp_blade).all():
                raise DeployError("deploy.T_tcp_blade must be a finite 4x4 matrix")
        if (mount is None) == (tcp_blade is None):
            raise DeployError("deploy needs exactly one of 'mount' (mount.json) or 'T_tcp_blade'")
        tcp_control = None
        if data.get("T_tcp_control") is not None:
            tcp_control = np.asarray(data["T_tcp_control"], float)
            if tcp_control.shape != (4, 4) or not np.isfinite(tcp_control).all():
                raise DeployError("deploy.T_tcp_control must be a finite 4x4 matrix")
        engage_calm_frames = data.get("engage_calm_frames", 5)
        if isinstance(engage_calm_frames, bool) or not isinstance(engage_calm_frames, int) or engage_calm_frames < 1:
            raise DeployError(f"deploy.engage_calm_frames must be a positive integer, got {engage_calm_frames!r}")
        arm_frames = data.get("arm_frames", 3)
        if isinstance(arm_frames, bool) or not isinstance(arm_frames, int) or arm_frames < 1:
            raise DeployError(f"deploy.arm_frames must be a positive integer, got {arm_frames!r}")
        drop = data.get("short_dropout_ticks", 2)
        if drop is not None and (isinstance(drop, bool) or not isinstance(drop, int) or drop < 0):
            raise DeployError(f"deploy.short_dropout_ticks must be a non-negative integer or null, got {drop!r}")
        flight_max_m = _number(data, "flight_max_m", "deploy", FLIGHT_MAX_M)
        if flight_max_m <= 0:
            raise DeployError(f"deploy.flight_max_m must be > 0, got {flight_max_m}")
        max_refused = data.get("max_refused", 3)
        if isinstance(max_refused, bool) or not isinstance(max_refused, int) or max_refused < 1:
            raise DeployError(f"deploy.max_refused must be a positive integer, got {max_refused!r}")
        adjust = None
        if data.get("camera_extrinsics_adjust") is not None:
            adjust = np.asarray(data["camera_extrinsics_adjust"], float)
            if adjust.shape != (4, 4) or not np.isfinite(adjust).all():
                raise DeployError("deploy.camera_extrinsics_adjust must be a finite 4x4 matrix")
        wrist_mount = None if data.get("wrist_mount") is None else resolve_repo_path(str(data["wrist_mount"]))
        ball_rest_height = None
        if data.get("ball_rest_height_m") is not None:
            ball_rest_height = _number(data, "ball_rest_height_m", "deploy")
            if ball_rest_height <= 0:
                raise DeployError(f"deploy.ball_rest_height_m must be > 0, got {ball_rest_height}")
        if wrist_mount is not None and ball_rest_height is None:
            raise DeployError("deploy.wrist_mount needs deploy.ball_rest_height_m")
        contact_thresholds = data.get("contact_min_threshold_nm")
        if contact_thresholds is not None:
            contact_thresholds = _parse_contact_thresholds(
                contact_thresholds, "deploy.contact_min_threshold_nm")
        def _optional_number(key):
            value = data.get(key)
            if value is None:
                return None
            number = _number(data, key, "deploy")
            if number < 0:
                raise DeployError(f"deploy.{key} must be >= 0, got {number}")
            return number
        up_world = None
        if data.get("up_world") is not None:
            up_world = np.asarray(data["up_world"], float)
            if up_world.shape != (3,) or not np.isfinite(up_world).all() or not up_world[2] > 0.9 * np.linalg.norm(up_world):
                raise DeployError("deploy.up_world must be a 3-vector within about 25 deg of +z")
            up_world = up_world / np.linalg.norm(up_world)
        ball_measurement = data.get("ball_measurement", "depth")
        if ball_measurement not in ("depth", "color"):
            raise DeployError(f"deploy.ball_measurement must be depth or color, got {ball_measurement!r}")
        image_delay = _number(data, "image_delay_s", "deploy", 0.0)
        if not 0 <= image_delay <= 0.3:
            raise DeployError(f"deploy.image_delay_s must be in [0, 0.3] s, got {image_delay}")
        if ball_measurement == "color" and wrist_mount is not None:
            raise DeployError("deploy.wrist_mount re-expresses depth measurements; it needs ball_measurement depth")
        return cls(
            station_url=str(data.get("station_url", "http://127.0.0.1:8770")),
            camera=str(data.get("camera", "wrist_camera")),
            calibration=calibration,
            mount=mount,
            T_tcp_blade=tcp_blade,
            T_tcp_control=tcp_control,
            home_shift_rad=home_shift,
            hsv_lo=hsv_lo,
            hsv_hi=hsv_hi,
            flight_max_m=flight_max_m,
            gripper=gripper,
            mount_check=mount_check,
            servo=servo,
            target_lpf_s=_number(data, "target_lpf_s", "deploy", 0.0),
            target_lpf_explicit="target_lpf_s" in data,
            max_home_move_rad=_number(data, "max_home_move_rad", "deploy", 0.4),
            home_speed_rad_s=_number(data, "home_speed_rad_s", "deploy", 0.8),
            contact_min_threshold_nm=contact_thresholds,
            qd_source=_qd_source(data),
            arm_frames=arm_frames,
            engage_max_speed_m_s=_optional_number("engage_max_speed_m_s"),
            engage_calm_frames=engage_calm_frames,
            max_lost_s=_number(data, "max_lost_s", "deploy", 0.8),
            short_dropout_ticks=drop,
            limit_spare_rad=_number(data, "limit_spare_rad", "deploy", 0.02),
            max_refused=max_refused,
            output_root=resolve_repo_path(str(data.get("output_root", "outputs/policy_runs"))),
            max_view_angle_deg=_number(data, "max_view_angle_deg", "deploy", 80.0),
            wait_ball_s=_number(data, "wait_ball_s", "deploy", 15.0),
            estimator=estimator,
            camera_extrinsics_adjust=adjust,
            ball_measurement=ball_measurement,
            image_delay_s=image_delay,
            wrist_mount=wrist_mount,
            ball_rest_height_m=ball_rest_height,
            max_blade_lift_m=_optional_number("max_blade_lift_m"),
            up_world=up_world,
            max_joint_offset_rad=_optional_number("max_joint_offset_rad"),
            notes=data.get("notes"),
            path=path,
        )

    @classmethod
    def load(cls, source: str | Path) -> "DeployConfig":
        path = Path(source)
        if not path.is_file():
            path = resolve_deploy(source)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise DeployError(f"{path}: invalid JSON: {error}") from error
        return cls.from_dict(data, path)


@dataclass
class Geometry:
    T_camera_blade: np.ndarray
    home_shift: np.ndarray
    face: str
    mount_iou_ref: float | None
    K: np.ndarray
    shape: tuple[int, int]
    distortion: np.ndarray = field(default_factory=lambda: np.zeros(5))
    T_control_camera: np.ndarray | None = None   # calibration tcp_camera (control site -> camera)
    camera_kind: str = "wrist"                   # wrist (eye-in-hand) | external (eye-to-hand)
    T_tcp_blade: np.ndarray | None = None        # control site -> blade (always set for external)
    adjust: np.ndarray | None = None             # calibration base frame -> station base frame
    T_wrist_camera_blade: np.ndarray | None = None  # wrist mount frame for the fixed-camera measurement convention
    ball_rest_height_m: float | None = None      # resting ball centre height in the deployed blade frame
    T_tcp_control: np.ndarray | None = None      # last link (flange) -> control site (deploy config)

    @property
    def T_control_blade(self) -> np.ndarray | None:
        """Blade pose in the station's control frame (``tcp_camera @ T_camera_blade``)."""
        if self.camera_kind == "external":
            return self.T_tcp_blade
        return None if self.T_control_camera is None else self.T_control_camera @ self.T_camera_blade

    @property
    def T_link_blade(self) -> np.ndarray | None:
        """Blade pose in the last link frame, for FK chains (``FK_link6(q) @ T_link_blade``).

        An external camera's ``T_tcp_blade`` is in the station control frame, ``T_tcp_control`` out of
        link6, so it is composed with ``T_tcp_control``; a wrist mount (``tcp_camera`` from the flange)
        is already relative to the last link.
        """
        blade = self.T_control_blade
        if blade is None:
            return None
        if self.camera_kind == "external" and self.T_tcp_control is not None:
            return self.T_tcp_control @ blade
        return blade


def load_geometry(deploy: DeployConfig, joint_count: int) -> Geometry:
    """Camera intrinsics, camera->blade transform and mount metadata from the deploy config."""
    calibration = json.loads(deploy.calibration.read_text(encoding="utf-8"))
    cameras = calibration.get("cameras", {})
    if deploy.camera not in cameras:
        raise DeployError(f"{deploy.calibration}: no camera {deploy.camera!r} (have {sorted(cameras)})")
    camera = cameras[deploy.camera]
    K = np.asarray(camera["intrinsics"], float)
    shape = (int(camera.get("height", 480)), int(camera.get("width", 640)))
    distortion = np.asarray(camera.get("distortion", [0.0] * 5), float)
    tcp_camera = None if camera.get("tcp_camera") is None else np.asarray(camera["tcp_camera"], float)
    base_camera = None if camera.get("base_camera") is None else np.asarray(camera["base_camera"], float)
    if base_camera is not None and tcp_camera is None:
        return _load_external_geometry(deploy, joint_count, K, shape, distortion, base_camera)
    if deploy.mount is not None:
        mount = json.loads(deploy.mount.read_text(encoding="utf-8"))
        T = np.asarray(mount["T_camera_blade"], float)
        shift = np.asarray(mount.get("home_shift_rad", [0.0] * joint_count), float)
        face = str(mount.get("face", "red"))
        iou_ref = mount.get("mount_iou_ref")
    else:
        if tcp_camera is None:
            raise DeployError(f"{deploy.calibration}: camera {deploy.camera!r} has no tcp_camera")
        T = np.linalg.inv(tcp_camera) @ deploy.T_tcp_blade
        shift = (np.zeros(joint_count) if deploy.home_shift_rad is None
                 else np.asarray(deploy.home_shift_rad, float))
        face = "red"
        iou_ref = None
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise DeployError("T_camera_blade must be a finite 4x4 matrix")
    if shift.shape != (joint_count,):
        raise DeployError(f"home_shift_rad must have {joint_count} values, got shape {shift.shape}")
    tcp_blade = None if deploy.T_tcp_blade is None else np.asarray(deploy.T_tcp_blade, float)
    return Geometry(T, shift, face, iou_ref, K, shape, distortion, tcp_camera, "wrist", tcp_blade,
                    deploy.camera_extrinsics_adjust, T_tcp_control=deploy.T_tcp_control)


def _load_external_geometry(deploy: DeployConfig, joint_count: int, K: np.ndarray, shape, distortion,
                            base_camera: np.ndarray) -> Geometry:
    """Eye-to-hand camera: the blade pose comes from FK(q) @ T_tcp_blade; the camera is fixed."""
    if deploy.mount is not None:
        raise DeployError("deploy.mount (T_camera_blade) is a wrist-camera mount; an eye-to-hand camera "
                          "(base_camera calibration) needs deploy.T_tcp_blade")
    if deploy.T_tcp_blade is None:
        raise DeployError(f"deploy.calibration: camera {deploy.camera!r} is eye-to-hand (base_camera); "
                          "deploy.T_tcp_blade is required to place the blade")
    T_tcp_blade = np.asarray(deploy.T_tcp_blade, float)
    if T_tcp_blade.shape != (4, 4) or not np.isfinite(T_tcp_blade).all():
        raise DeployError("deploy.T_tcp_blade must be a finite 4x4 matrix")
    shift = np.zeros(joint_count) if deploy.home_shift_rad is None else np.asarray(deploy.home_shift_rad, float)
    if shift.shape != (joint_count,):
        raise DeployError(f"home_shift_rad must have {joint_count} values, got shape {shift.shape}")
    wrist_camera_blade = None
    if deploy.wrist_mount is not None:
        try:
            wrist_mount = json.loads(deploy.wrist_mount.read_text(encoding="utf-8"))
            wrist_camera_blade = np.asarray(wrist_mount["T_camera_blade"], float)
        except (OSError, json.JSONDecodeError, KeyError) as error:
            raise DeployError(f"deploy.wrist_mount: cannot read T_camera_blade: {error}") from error
        if wrist_camera_blade.shape != (4, 4) or not np.isfinite(wrist_camera_blade).all():
            raise DeployError("deploy.wrist_mount: T_camera_blade must be a finite 4x4 matrix")
    return Geometry(base_camera, shift, "red", None, K, shape, distortion, None, "external", T_tcp_blade,
                    deploy.camera_extrinsics_adjust, wrist_camera_blade, deploy.ball_rest_height_m,
                    T_tcp_control=deploy.T_tcp_control)


def _ball_calm(record: dict, detection: dict, deploy: DeployConfig, ball_radius_m: float,
               resting_margin_m: float = 0.01) -> bool:
    """Engage gate: the ball rests on the face and its filtered in-plane speed is small."""
    if deploy.engage_max_speed_m_s is None:
        return True
    if detection.get("status") != "seen":
        return False
    on_blade = detection.get("on_blade_m")
    if on_blade is None or float(on_blade[2]) > ball_radius_m + resting_margin_m:
        return False
    velocity = (record.get("ekf") or {}).get("velocity_blade_m_s")
    if velocity is None:
        return False
    return math.hypot(float(velocity[0]), float(velocity[1])) <= deploy.engage_max_speed_m_s


def _qd_source(data: dict) -> str:
    value = data.get("qd_source", "auto")
    if value not in ("auto", "station", "finite_difference"):
        raise DeployError(f"deploy qd_source must be auto, station or finite_difference, got {value!r}")
    return value


def level_rotation(up_world) -> np.ndarray:
    """Smallest rotation taking the unit vector ``up_world`` to +z."""
    x, y, z = np.asarray(up_world, float)
    k = 1.0 / (1.0 + z)
    return np.array([[1 - k * x * x, -k * x * y, -x], [-k * x * y, 1 - k * y * y, -y], [x, y, z]])


def make_controller(bundle: PolicyBundle, deploy: DeployConfig, geometry: Geometry, lower, upper):
    """Controller for the bundle format: joint delta, EKF joint delta, or tool-space EKF."""
    controller = _make_controller(bundle, deploy, geometry, lower, upper)
    if deploy.up_world is not None:
        if bundle.estimator is None or getattr(controller, "station_blade_pose", True) is False:
            raise DeployError("deploy.up_world needs an estimator bundle that takes the blade pose from the station")
        controller.R_level = level_rotation(deploy.up_world)
    return controller


def _make_controller(bundle: PolicyBundle, deploy: DeployConfig, geometry: Geometry, lower, upper):
    if bundle.format in (FORMAT_TOOL_JOINT, FORMAT_TOOL_DELTA):
        from .toolspace import ToolSpaceEkfController

        # The tool-space controller runs the bundle's FK chain from the last link (link6), so the blade
        # transform must be in that frame; an external camera's control-frame T_tcp_blade gets T_tcp_control.
        # On a UR the controller takes the blade pose from the station's control pose, not from that chain.
        T_link_blade = (geometry.T_control_blade if ToolSpaceEkfController.uses_station_pose(bundle)
                        else geometry.T_link_blade)
        T_link_blade = np.eye(4) if T_link_blade is None else T_link_blade
        return ToolSpaceEkfController(bundle, lower, upper, geometry.home_shift,
                                      T_control_blade=T_link_blade,
                                      max_blind_s=deploy.estimator.max_blind_s,
                                      qd_source=deploy.qd_source)
    if bundle.estimator is None:
        return JointDeltaController(bundle, lower, upper, geometry.home_shift)
    from .estimator import EkfJointDeltaController

    if geometry.T_control_blade is None:
        raise DeployError(f"{deploy.calibration}: camera {deploy.camera!r} has no tcp_camera, needed for the "
                          "estimator's blade pose (T_world_control @ tcp_camera @ T_camera_blade)")
    return EkfJointDeltaController(bundle, lower, upper, geometry.home_shift,
                                   T_control_blade=geometry.T_control_blade,
                                   max_blind_s=deploy.estimator.max_blind_s)


def mount_check_threshold(deploy: DeployConfig, geometry: Geometry) -> tuple[str, float] | None:
    """(face, min_iou) when the mount check is enabled, else None."""
    if deploy.mount_check is None:
        return None
    face = deploy.mount_check.face or geometry.face
    min_iou = deploy.mount_check.min_iou
    if min_iou is None:
        min_iou = (float(geometry.mount_iou_ref) - 0.1) if geometry.mount_iou_ref is not None else 0.8
    return face, float(min_iou)


K_TOLERANCE_PX = 0.5          # a frame K this far from the calibration's means an unrectified frame


def _capture_frame(station, camera: str) -> dict:
    """Colour frame from a station; stations older than the rectified-frame change reject ``depth``."""
    try:
        return station.call("station.capture", [camera], depth=False)[camera]
    except Exception as error:  # noqa: BLE001 - retry only the old capture signature
        text = str(error)
        if "depth" not in text and "unexpected keyword" not in text:
            raise
        return station.call("station.capture", [camera])[camera]


def rectify_to_calibrated(rgb, geometry: Geometry):
    """Undistort a raw station frame to the calibration's pinhole K (as current stations do).

    Calibrations are solved with ``intrinsics`` + ``distortion``; a station that predates frame
    rectification returns the driver image and driver K, which would bias the detector and the
    mount check near the image edges.
    """
    height, width = rgb.shape[:2]
    map_x, map_y = cv2.initUndistortRectifyMap(geometry.K, geometry.distortion, None, geometry.K,
                                               (width, height), cv2.CV_32FC1)
    return cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)


def wrist_frame(station, camera: str, geometry: Geometry | None = None):
    frame = _capture_frame(station, camera)
    rgb = np.asarray(frame["rgb"], np.uint8)
    K = frame.get("K")
    if geometry is not None and K is not None:
        K_frame = np.asarray(K, float)
        if (rgb.shape[:2] == geometry.shape
                and np.abs(K_frame - geometry.K).max() > K_TOLERANCE_PX):
            rgb = rectify_to_calibrated(rgb, geometry)
            K = geometry.K
    return rgb, float(frame["t"]), K


def external_frame(station, camera: str, geometry: Geometry, clock=time.perf_counter, *, depth: bool = True) -> dict:
    """RGB(-D) frame from a fixed station camera plus its world pose (calibration ``base_camera``,
    moved onto the station base frame by ``deploy.camera_extrinsics_adjust`` when set)."""
    began = clock()
    want_depth = bool(depth)
    try:
        frames = station.call("station.capture", [camera], depth=want_depth)
    except Exception as error:  # noqa: BLE001 - retry only the old capture signature
        text = str(error)
        if "depth" not in text and "unexpected keyword" not in text:
            raise
        frames = station.call("station.capture", [camera])
    receipt = clock()
    frame = frames[camera]
    rgb = np.asarray(frame["rgb"], np.uint8)
    depth = frame.get("depth_m")
    if depth is None and frame.get("depth_mm") is not None:  # the served station sends depth as uint16 mm
        depth = np.asarray(frame["depth_mm"], np.float32) / 1000.0
    depth = None if depth is None else np.asarray(depth, np.float32)
    pose = frame.get("T_world_optical")
    T_world_optical = geometry.T_camera_blade if pose is None else np.asarray(pose, float)
    if T_world_optical.shape == (4, 4) and geometry.adjust is not None:
        T_world_optical = geometry.adjust @ T_world_optical
    return {"rgb": rgb, "depth": depth, "t": float(frame["t"]), "T_world_optical": T_world_optical,
            "receipt": receipt, "capture_s": receipt - began}


class SharedColorFrames:
    """A fixed camera's colour frames from the station's shared memory (``serve --image-channels``).

    ``station.capture`` serialises the image through HTTP (~30 ms a frame on the UR5 PC, about one
    control period); this is a copy. Frames carry their capture time and are rectified as the station
    does. ``open`` raises with the reason when this process cannot read the station's own live frames.
    """

    MAX_AGE_S = 0.5

    def __init__(self, reader, geometry: Geometry, T_world_optical):
        self.reader, self.T_world_optical = reader, np.asarray(T_world_optical, float)
        self.maps = None
        if np.any(geometry.distortion):
            height, width = geometry.shape
            self.maps = cv2.initUndistortRectifyMap(geometry.K, geometry.distortion, None, geometry.K,
                                                    (width, height), cv2.CV_32FC1)

    @classmethod
    def open(cls, station, camera: str, geometry: Geometry, T_world_optical) -> "SharedColorFrames":
        from ..camera.shm import FrameReader

        channel = (station.call("station.image_channels") or {}).get(camera)
        if channel is None:
            raise RuntimeError("the station publishes no image channel (serve it with --image-channels)")
        reader = FrameReader(channel["name"])         # fails on another computer than the station's
        try:
            if tuple(reader.shape) != (*geometry.shape, 3):
                raise RuntimeError(f"image channel is {reader.shape}, the calibration {geometry.shape}")
            # A second station here could own a ring of the same name: the counters tell them apart.
            if not 0 <= reader.latest_seq - int(channel["latest_seq"]) < 200:
                raise RuntimeError("the local image channel is not the one this station publishes")
            frames = cls(reader, geometry, T_world_optical)
            frames.read()
            return frames
        except Exception:
            reader.close()
            raise

    def read(self, clock=time.perf_counter) -> dict:
        latest = self.reader.latest()
        now = time.perf_counter()
        if latest is None or now - latest[1]["host_time"] > self.MAX_AGE_S:
            raise RuntimeError("the camera stopped delivering frames to shared memory")
        rgb, meta = latest
        stamp = meta["host_time"] if meta["capture_t"] is None else meta["capture_t"]
        if self.maps is not None:
            rgb = cv2.remap(rgb, *self.maps, cv2.INTER_LINEAR)
        return {"rgb": rgb, "depth": None, "t": stamp, "t_local": clock() - (time.perf_counter() - stamp),
                "T_world_optical": self.T_world_optical}

    def close(self) -> None:
        self.reader.close()


def frame_clock_offset(client, clock, read_rtt: float, frame_t: float, receipt: float,
                       capture_s: float) -> float:
    """Add to a station frame stamp to get local ``clock`` time.

    A station with a ``station.clock`` route reports the frame stamps' own clock; a station on this
    host shares the local clock; a remote station without the route is estimated from the frame's
    round trip minus the measured state-read round trip (the one-way capture delay is unknown, so
    the frame is placed at its receipt time minus the network+decode time).
    """
    try:
        samples = []
        for _ in range(3):
            t0 = clock()
            reply = client.call("station.clock")
            t1 = clock()
            stamp = None
            if isinstance(reply, dict):
                for key in ("perf_counter_s", "perf", "perf_counter", "monotonic_s", "t"):
                    if reply.get(key) is not None:
                        stamp = float(reply[key])
                        break
            if stamp is not None:
                samples.append(((t0 + t1) / 2.0 - stamp, t1 - t0))
        if samples:
            return min(samples, key=lambda item: item[1])[0]
    except Exception:  # noqa: BLE001 - older stations have no clock route
        samples = []
    if abs(frame_t - receipt) < 10.0:
        return 0.0
    return receipt - frame_t - max(0.0, capture_s - read_rtt)


def joint_at(history, t: float) -> np.ndarray:
    """Interpolate (and hold at the ends) the station joint history at local time ``t``."""
    stamps = [item[0] for item in history]
    if len(history) == 1 or t <= stamps[0]:
        return np.asarray(history[0][1], float)
    if t >= stamps[-1]:
        return np.asarray(history[-1][1], float)
    index = int(np.searchsorted(stamps, t))
    (t0, q0), (t1, q1) = history[index - 1], history[index]
    alpha = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
    return np.asarray(q0, float) + alpha * (np.asarray(q1, float) - np.asarray(q0, float))


class HomeRamp:
    """Planned targets that move toward HOME from the last target sent (or the measured joints).

    The return speed is capped at ``HOME_RETURN_MAX_SPEED_RAD_S`` (1 rad/s) and acceleration-limited
    to ``HOME_RETURN_MAX_ACCEL_RAD_S2`` (2 rad/s², the station's planned move profile), starting
    from rest whenever a normal policy target was sent, so returning after a lost ball does not
    make the dynamic-torque contact stop fire. ``sent`` marks an externally sent policy target
    (starts the next return from rest); ``toward`` advances its own planned trajectory.
    """

    def __init__(self, speed_rad_s: float = 0.8, dt: float = 1.0 / 30.0, clock=time.monotonic,
                 accel_rad_s2: float = HOME_RETURN_MAX_ACCEL_RAD_S2):
        self.speed = min(max(float(speed_rad_s), 1e-6), HOME_RETURN_MAX_SPEED_RAD_S)
        self.accel, self.dt, self.clock = float(accel_rad_s2), float(dt), clock
        self.last, self.t, self.velocity = None, None, None

    def _store(self, target, t):
        self.last, self.t = np.asarray(target, float).copy(), t

    def sent(self, target):
        self._store(target, self.clock())
        self.velocity = None

    def toward(self, home, q):
        now = self.clock()
        start = np.asarray(q, float) if self.last is None else self.last
        dt = self.dt if self.t is None else min(max(now - self.t, 1e-3), 0.1)
        error = np.asarray(home, float) - start
        if self.velocity is None:
            velocity = np.zeros_like(error)
        else:
            velocity = np.asarray(self.velocity, float)
        # Planned speed: never faster than the cap, and slow enough to stop on arrival with the
        # discrete linear deceleration (v²/(2a) + v dt/2 = |error|).
        half = 0.5 * self.accel * dt
        stop_speed = -half + np.sqrt(half * half + 2.0 * self.accel * np.abs(error))
        desired = np.sign(error) * np.minimum(np.minimum(self.speed, stop_speed), np.abs(error) / dt)
        velocity = np.clip(desired, velocity - self.accel * dt, velocity + self.accel * dt)
        step = np.clip(velocity * dt, -np.abs(error), np.abs(error))
        arrived = np.abs(error) <= 1e-9
        step[arrived] = 0.0
        velocity[arrived] = 0.0
        target = start + step
        self._store(target, now)
        self.velocity = velocity
        return target.tolist()


def clamp_paddle(station, force: float, summary: dict, width_range, held_max_width: float, reclamp: bool,
                 settle_s: float = 0.5) -> float:
    """Check the paddle is held; close the jaws with ``force`` only when they are not already on the
    handle (or ``reclamp``)."""
    width = station.read()["gripper_width"]
    held = width is not None and width_range[0] <= width <= held_max_width
    if held and not reclamp:
        summary["grip"] = {"force_n": None, "outcome": "already_held", "width_m": width}
        print(f"paddle already held: jaw width {width:.4f} m (not re-clamped; reclamp to close again)", flush=True)
        return float(width)
    receipt = station.call("station.hold", gripper=0.0, wait=True, force=float(force))
    time.sleep(settle_s)
    width = station.read()["gripper_width"]
    diagnostics = receipt.get("diagnostics", {}) if isinstance(receipt, dict) else {}
    summary["grip"] = {"force_n": force, "outcome": receipt.get("outcome") if isinstance(receipt, dict) else None,
                       "width_m": width, "diagnostics": (diagnostics or {}).get("gripper")}
    print(f"gripper closed with {force} N: width {width:.4f} m", flush=True)
    if width is None or not width_range[0] <= width <= width_range[1]:
        raise RuntimeError(f"jaw width {width} m is not a held paddle handle {tuple(width_range)}; refusing")
    return float(width)


def setup_gripper(station, gripper: GripperConfig, summary: dict) -> float | None:
    """Prepare the gripper per deploy.gripper.mode; returns the width to monitor for drift (or None)."""
    if gripper.mode == "hold":
        width = clamp_paddle(station, gripper.force, summary, gripper.width_range, gripper.held_max_width,
                             gripper.reclamp, gripper.settle_s)
        return width
    width = station.read()["gripper_width"]
    summary["gripper_width_m"] = width
    if gripper.mode == "watch":
        summary["grip"] = {"mode": "watch", "width_m": width}
        if width is None:
            print("gripper width unavailable: drift monitoring skipped", flush=True)
        return None if width is None else float(width)
    summary["grip"] = {"mode": "none"}
    return None


def _sha256_file(path: Path) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deploy_digest(deploy: DeployConfig) -> str:
    payload = deploy.__dict__

    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value

    return hashlib.sha256(json.dumps(encode(payload), sort_keys=True, default=str).encode()).hexdigest()


def _bundle_digest(bundle: PolicyBundle) -> dict:
    directory = Path(bundle.path) if bundle.path is not None else None
    files = {}
    if directory is not None:
        for name in ("policy.json", "actor.npz", "estimator.json"):
            digest = _sha256_file(directory / name)
            if digest is not None:
                files[name] = digest
        estimator = bundle.estimator
        if estimator is not None and bundle.estimation_dir is not None:
            for name in estimator["code"]["files"]:
                digest = _sha256_file(Path(bundle.estimation_dir) / name)
                if digest is not None:
                    files[f"estimation/{name}"] = digest
    combined = hashlib.sha256()
    for name in sorted(files):
        combined.update(name.encode())
        combined.update(files[name].encode())
    return {"sha256": combined.hexdigest(), "files": files}


def _column(values, width=None, dtype=np.float32):
    rows = [np.asarray(v, dtype=float).ravel() for v in values if v is not None]
    if not rows:
        return np.full((len(values), width or 0), np.nan, dtype=dtype)
    width = width or max(row.size for row in rows)
    out = np.full((len(values), width), np.nan, dtype=dtype)
    for index, value in enumerate(values):
        if value is not None:
            row = np.asarray(value, dtype=float).ravel()[:width]
            out[index, : row.size] = row
    return out


def _write_records_npz(directory: Path, records: list[dict], obs_dim: int,
                       segment_names: list[str] | None = None) -> Path:
    """Dense per-tick arrays (compact float32/float64 NPZ next to the compact jsonl).

    A sequence run mixes observation layouts (e.g. 24 and 26 features): the features array is then as wide
    as the largest layout (shorter rows NaN-padded) and ``segment`` holds the segment index.
    """
    count = len(records)
    scalars = lambda key, default=np.nan: np.asarray(
        [record.get(key, default) if record.get(key, default) is not None else default for record in records],
        dtype=float)
    feature_width = obs_dim
    if segment_names is not None:
        feature_width = max([obs_dim] + [len(record["features"]) for record in records
                                         if record.get("features")])
    arrays = {
        "tick": np.arange(count, dtype=np.int64),
        "t_s": scalars("t_s"),
        "state_t": scalars("state_t"),
        "frame_t": scalars("frame_t"),
        "image_age_s": scalars("image_age_s"),
        "tick_dt_s": scalars("tick_dt_s"),
        "observe_ms": scalars("observe_ms"),
        "compute_ms": scalars("compute_ms"),
        "tick_ms": scalars("tick_ms"),
        "blocked": np.asarray([record.get("would_command") is None for record in records], dtype=bool),
        "ball_seen": np.asarray([record.get("ball", {}).get("status") == "seen" for record in records], dtype=bool),
        "clipped": np.asarray([bool(record.get("clipped", False)) for record in records], dtype=bool),
        "features": _column([record.get("features") for record in records], feature_width),
        "raw_action": _column([record.get("raw_action") for record in records], 6),
        "action": _column([record.get("action") for record in records], 6),
        "would_command": _column([record.get("would_command") for record in records], 6),
        "sent": _column([record.get("sent") for record in records], 6),
        "tool_target_offset": _column([record.get("tool_target_offset") for record in records], 6),
        "l3_joint_targets": _column([record.get("l3_joint_targets") for record in records], 6),
        "q": _column([record.get("q") for record in records], 6),
        "qd": _column([record.get("qd") for record in records], 6),
        "qd_raw": _column([record.get("qd_raw") for record in records], 6),
        "qd_station": _column([record.get("state_qd") for record in records], 6),
        "effort": _column([record.get("effort") for record in records], 6),
        "ball_on_blade_m": _column([record.get("ball", {}).get("on_blade_m") for record in records], 3),
        "ekf_on_blade_m": _column([(record.get("ekf") or {}).get("on_blade_m") for record in records], 3),
        "ekf_velocity_blade_m_s": _column([(record.get("ekf") or {}).get("velocity_blade_m_s")
                                          for record in records], 3),
        "ekf_std_blade_m": _column([(record.get("ekf") or {}).get("std_blade_m") for record in records], 3),
        "ekf_age_s": np.asarray([(record.get("ekf") or {}).get("age_s", np.nan) if record.get("ekf")
                                 else np.nan for record in records], dtype=float),
    }
    if segment_names is not None:
        arrays["segment"] = np.asarray(
            [segment_names.index(record["segment"]) if record.get("segment") in segment_names else -1
             for record in records], dtype=np.int64)
    path = directory / "records.npz"
    np.savez_compressed(path, **arrays)
    return path


PREFLIGHT_TOLERANCE_MARGIN_RAD = 0.01


def _preflight_problems(state: dict, limits: dict, status: dict, live: bool) -> list[str]:
    """Read-only start checks: hardware joint limits, leader/freedrive mode, disabled joints, station block."""
    problems: list[str] = []
    extra = state.get("extra") if isinstance(state, dict) else None
    extra = extra if isinstance(extra, dict) else {}
    feedback = str(extra.get("feedback") or "").lower()
    if feedback == "leader" or extra.get("freedrive") is True:
        problems.append("the arm reports leader/freedrive mode (it ignores joint targets): exit it with "
                        "station.freedrive(False) or station.recover() before starting")
    elif extra.get("enabled") is False:
        problems.append("the arm reports a joint not enabled (enabled=false), so a move to HOME would stall "
                        "on a tracking error: call station.recover() (or station.freedrive(False)) and retry")
    q = state.get("q") if isinstance(state, dict) else None
    lower, upper = (limits or {}).get("lower"), (limits or {}).get("upper")
    if q is not None and lower is not None and upper is not None:
        q = np.asarray(q, float).ravel()
        lower = np.asarray(lower, float).ravel()
        upper = np.asarray(upper, float).ravel()
        excess = np.maximum(np.maximum(lower - q, q - upper), 0.0)
        tolerance = float((status or {}).get("start_limit_tolerance_rad",
                                             (limits or {}).get("start_limit_tolerance_rad", 0.05)))
        allowed = max(0.0, tolerance - PREFLIGHT_TOLERANCE_MARGIN_RAD)
        worst = int(np.argmax(excess)) if excess.size else 0
        if excess.size and excess[worst] > allowed:
            problems.append(f"joint {worst + 1} is {excess[worst]:.3f} rad past its limit; push it back by hand "
                            f"(station start tolerance {tolerance:.3f} rad, pre-flight margin "
                            f"{PREFLIGHT_TOLERANCE_MARGIN_RAD:.3f} rad)")
    if live and isinstance(status, dict):
        if status.get("blocked") is not None:
            problems.append(f"station is blocked ({status.get('blocked')}): clear the cause and call "
                            "station.recover()")
        elif status.get("arm_fault"):
            problems.append(f"arm fault ({status.get('arm_fault')}): clear the cause and call station.recover()")
        elif not status.get("execute", True):
            problems.append("station is read-only (execute=false); start it with execute enabled")
    return problems


def _terminate(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def install_sigterm() -> None:
    try:
        signal.signal(signal.SIGTERM, _terminate)
    except ValueError:  # not the main thread
        pass


SWITCH_HOLD_CONFIRM_S = 2.0      # a sequence switch succeeds when the ball is still held this long after it
SWITCH_DEFAULT_WAIT_S = 1.0      # ball_low: wait at most this long before switching anyway
SWITCH_DEFAULT_BALL_LOW_M = 0.08


@dataclass
class PlanSegment:
    """One policy of a run plan: bundle, per-segment deploy settings and (sequence) switch rule."""

    bundle: PolicyBundle
    deploy: DeployConfig
    target_lpf_s: float = 0.0
    smoothing_override: bool = False
    smoothing_message: str | None = None
    bundle_digest: dict | None = None
    name: str | None = None             # None for a single-bundle run
    seconds: float | None = None        # sequence: duration before the switch attempt
    switch_when: str | None = None      # sequence: immediate | ball_low
    max_wait_s: float = SWITCH_DEFAULT_WAIT_S
    ball_low_threshold_m: float = SWITCH_DEFAULT_BALL_LOW_M
    overrides: dict = field(default_factory=dict)
    controller: object = None           # built in the session once station limits are known


@dataclass
class RunPlan:
    """What one runner session executes: one bundle (``sequence_mode=False``) or alternating segments."""

    segments: list[PlanSegment]
    deploy: DeployConfig
    geometry: Geometry
    home: np.ndarray
    sequence_mode: bool = False
    sequence_metadata: dict | None = None
    repeat: int | None = None
    decision_dt_s: float = 0.0
    joint_count: int = 0
    obs_dim: int = 0
    flight_max_m: float = 0.0
    blade_radius_m: float = 0.0
    ball_radius_m: float = 0.0


def seed_joint_velocity(controller, points, *, max_points: int = 30, max_age_s: float = 1.0) -> np.ndarray:
    """Joint-velocity state of ``controller`` at the end of recent ``(station time, q)`` samples.

    Replays the controller's own finite-difference + EMA recurrence over the recent history so a
    handover continues the joint velocity the previous controller observed instead of starting at zero.
    The step denominator is the controller's fixed decision period ``controller.dt`` (training's
    ``DECISION_DT``); the sample timestamps only gate repeated samples.
    """
    qd = np.zeros(controller.n)
    if not points:
        return qd
    last_t = float(points[-1][0])
    window = [item for item in points if last_t - float(item[0]) <= max_age_s][-max_points:]
    alpha = float(getattr(controller, "qd_alpha", 0.0))
    dt = float(controller.dt)
    for (t0, q0), (t1, q1) in zip(window, window[1:]):
        if float(t1) <= float(t0):
            continue
        raw = (np.asarray(q1, float).reshape(-1)[: controller.n]
               - np.asarray(q0, float).reshape(-1)[: controller.n]) / dt
        if alpha > 0.0:
            qd = (1.0 - alpha) * qd + alpha * raw
        else:
            qd = raw
    return qd


def handover_controller(controller, last_sent_target, velocity_points) -> None:
    """Reset ``controller`` for a sequence switch without a joint jump.

    The carried target starts from the last target actually sent (not the measured joints), the action
    EMA / action history / leaky integral restart at zero (the training reset rule), the joint-velocity
    FD/EMA state is seeded from the recent joint history, and the EKF restarts and is initialised by the
    first detection of the new segment (the switch tick).
    """
    controller.reset()
    if last_sent_target is not None:
        last = np.asarray(last_sent_target, float).reshape(-1)[: controller.n]
        controller.target = (last - controller.shift).astype(np.float32)
    if velocity_points:
        controller.qd = seed_joint_velocity(controller, velocity_points)
        last_t, last_q = velocity_points[-1]
        controller.q_prev = (float(last_t), np.asarray(last_q, float).copy())


def _ball_low_state(last_record, prev_record, threshold_m: float):
    """(low-and-descending, info) for a ``switch_when: ball_low`` handover.

    Uses the outgoing controller's EKF height and blade-frame vertical velocity when the record has an
    EKF, else the measured detection height and the change from the previous record.
    """
    if not last_record:
        return False, None
    ball = last_record.get("ball") or {}
    if ball.get("status") != "seen":
        return False, None
    ekf = last_record.get("ekf")
    if ekf and ekf.get("on_blade_m") is not None and ekf.get("velocity_blade_m_s") is not None:
        height = float(ekf["on_blade_m"][2])
        vz = float(ekf["velocity_blade_m_s"][2])
        info = {"source": "ekf", "height_m": height, "vertical_velocity_m_s": vz}
        return bool(height <= threshold_m and vz < 0.0), info
    height = float(ball["on_blade_m"][2])
    descending = False
    prev_ball = (prev_record or {}).get("ball") or {}
    if prev_ball.get("status") == "seen":
        descending = height < float(prev_ball["on_blade_m"][2])
    info = {"source": "detector", "height_m": height, "vertical_velocity_m_s": None}
    return bool(height <= threshold_m and descending), info


def _sequence_summary(plan: "RunPlan", visits: list[dict], switch_entries: list[dict]) -> dict:
    """Per-segment hold times and switch statistics of a multi-segment run (JSON-ready)."""
    meta = plan.sequence_metadata or {}
    segments_meta = json.loads(json.dumps(meta.get("segments", [])))
    clean_visits = [{key: value for key, value in item.items() if not key.startswith("_")}
                    for item in visits]
    for item in segments_meta:
        holds = [float(v["held_s"]) for v in clean_visits
                 if v["segment"] == item["name"] and v.get("held_s") is not None]
        item["visits"] = len(holds)
        item["hold_s"] = holds
        item["hold_total_s"] = float(sum(holds))
        item["hold_max_s"] = float(max(holds)) if holds else None
        item["hold_median_s"] = float(np.median(holds)) if holds else None
    switches = [{key: value for key, value in entry.items() if not key.startswith("_")}
                for entry in switch_entries]
    return {
        "config": meta.get("config"), "config_sha256": meta.get("config_sha256"),
        "base": meta.get("base"), "base_sha256": meta.get("base_sha256"),
        "repeat": plan.repeat, "detector_flight_max_m": plan.flight_max_m,
        "hold_confirm_s": SWITCH_HOLD_CONFIRM_S,
        "segments": segments_meta, "visits": clean_visits, "switches": switches,
        "switches_attempted": len(switches),
        "switches_executed": int(sum(1 for entry in switches if entry.get("executed"))),
        "switches_succeeded": int(sum(1 for entry in switches if entry.get("succeeded"))),
    }


def run(bundle, deploy, *, live: bool = False, seconds: float = 8.0, standby: bool = False,
        station=None, url: str | None = None, wait_ball_s: float | None = None,
        contact_min_threshold_nm=None, clock=time.monotonic, sleep=time.sleep,
        allow_smoothing_override: bool = False) -> dict:
    """Run one policy session; returns the summary dict (also written to the output directory).

    ``bundle``: ``PolicyBundle`` (from a checkpoint, legacy controller or cache); ``deploy``: ``DeployConfig`` or
    config name/path.
    ``station``: an optional station-like object (``read``/``call``/``servo_*``) to use instead of
    connecting to ``url`` (tests pass a fake client).
    """
    bundle = bundle if isinstance(bundle, PolicyBundle) else PolicyBundle.load(bundle)
    deploy = deploy if isinstance(deploy, DeployConfig) else DeployConfig.load(deploy)
    from .contract import ContractError, smoothing_from_contract

    explicit_lpf = (deploy.target_lpf_explicit if deploy.target_lpf_explicit is not None
                    else deploy.target_lpf_s != 0.0)
    try:
        target_lpf_s, smoothing_override, smoothing_message = smoothing_from_contract(
            bundle.action_contract, deploy.target_lpf_s, explicit_lpf, allow_override=allow_smoothing_override)
    except ContractError as error:
        raise DeployError(str(error)) from error
    if smoothing_message:
        print("WARNING: " + smoothing_message, flush=True)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"seconds must be > 0, got {seconds}")
    geometry = load_geometry(deploy, bundle.joint_count)
    home = bundle.home_rad + geometry.home_shift
    plan = RunPlan(
        segments=[PlanSegment(bundle=bundle, deploy=deploy, target_lpf_s=target_lpf_s,
                              smoothing_override=smoothing_override, smoothing_message=smoothing_message,
                              bundle_digest=_bundle_digest(bundle))],
        deploy=deploy, geometry=geometry, home=home, sequence_mode=False,
        decision_dt_s=bundle.decision_dt_s, joint_count=bundle.joint_count, obs_dim=bundle.obs_dim,
        flight_max_m=deploy.flight_max_m, blade_radius_m=float(bundle.observation["blade_radius_m"]),
        ball_radius_m=float(bundle.observation["ball_radius_m"]))
    return _run_plan(plan, live=live, seconds=seconds, standby=standby, station=station, url=url,
                     wait_ball_s=wait_ball_s, contact_min_threshold_nm=contact_min_threshold_nm,
                     clock=clock, sleep=sleep)


def _run_plan(plan: RunPlan, *, live: bool, seconds: float, standby: bool, station, url: str | None,
              wait_ball_s: float | None, contact_min_threshold_nm, clock, sleep) -> dict:
    segments = plan.segments
    deploy = plan.deploy
    base_segment = segments[0]
    bundle = base_segment.bundle
    geometry = plan.geometry
    home = plan.home
    joint_count = plan.joint_count
    target_lpf_s = base_segment.target_lpf_s
    smoothing_override = base_segment.smoothing_override
    smoothing_message = base_segment.smoothing_message
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"seconds must be > 0, got {seconds}")
    wait = deploy.wait_ball_s if wait_ball_s is None else float(wait_ball_s)
    contact_thresholds = (deploy.contact_min_threshold_nm if contact_min_threshold_nm is None
                          else _parse_contact_thresholds(contact_min_threshold_nm, "contact_min_threshold_nm"))
    if contact_thresholds is not None and len(contact_thresholds) != joint_count:
        raise DeployError(f"contact_min_threshold_nm needs {joint_count} values, "
                          f"got {len(contact_thresholds)}")
    external = geometry.camera_kind == "external"
    # The wrist camera rides on the blade, so the view angle is fixed and checkable up front; an
    # external camera's view of the blade depends on the pose and is checked on the first frame.
    angle = None if external else view_angle_deg(geometry.T_camera_blade)
    if angle is not None and angle > deploy.max_view_angle_deg:
        raise RuntimeError(f"blade is edge-on to the wrist camera (view angle {angle:.1f} deg > "
                           f"{deploy.max_view_angle_deg:.1f} deg): the ball cannot be located; fix the "
                           "camera/paddle mount or verify the calibration first")
    directory = deploy.output_root / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_live" if live else "_dryrun"))
    directory.mkdir(parents=True, exist_ok=True)
    manifest = bundle.manifest
    from .. import __version__ as toolkit_version

    bundle_digest = base_segment.bundle_digest or _bundle_digest(bundle)
    station_url = url or os.environ.get("ROBOT_STATION_URL") or deploy.station_url
    metadata = {
        "bundle": str(bundle.path) if bundle.path else None,
        "bundle_sha256": bundle_digest["sha256"],
        "bundle_files": bundle_digest["files"],
        "deploy_config": str(deploy.path) if deploy.path else None,
        "deploy_sha256": (_sha256_file(deploy.path) if deploy.path and Path(deploy.path).is_file()
                          else _deploy_digest(deploy)),
        "calibration": str(deploy.calibration),
        "calibration_sha256": _sha256_file(deploy.calibration),
        "mount": str(deploy.mount) if deploy.mount else None,
        "mount_sha256": _sha256_file(deploy.mount) if deploy.mount else None,
        "home_rad": home.tolist(),
        "home_shift_rad": geometry.home_shift.tolist(),
        "flight_max_m": plan.flight_max_m,
        "format": bundle.format,
        "robot_toolkit_version": toolkit_version,
        "station_url": station_url,
        "contact_min_threshold_nm": (None if contact_thresholds is None
                                     else list(contact_thresholds)),
        "action_contract": bundle.action_contract,
        "target_lpf_s": target_lpf_s,
        "smoothing_override": smoothing_override,
        "smoothing_override_message": smoothing_message,
    }
    if plan.sequence_mode and plan.sequence_metadata:
        seq_meta = plan.sequence_metadata
        metadata.update({
            "sequence_config": seq_meta.get("config"), "sequence_sha256": seq_meta.get("config_sha256"),
            "base_deploy": seq_meta.get("base"), "base_deploy_sha256": seq_meta.get("base_sha256"),
            "segments": [{"name": item["name"], "bundle": item["bundle"],
                          "bundle_sha256": item["bundle_sha256"], "target_lpf_s": item["target_lpf_s"],
                          "seconds": item["seconds"], "switch_when": item["switch_when"],
                          "overrides": item.get("overrides", {})}
                         for item in seq_meta.get("segments", [])],
        })
    summary = {"directory": str(directory), "live": bool(live), "standby": bool(standby), "stop_reason": None,
               "targets_sent": 0, "bundle": str(bundle.path) if bundle.path else None,
               "spec": manifest,
               "deploy": str(deploy.path) if deploy.path else None, "robot": bundle.robot,
               "layers": bundle.layers, "history_order": bundle.history_order,
               "max_offset_rad": (None if bundle.action.get("max_offset_rad") is None
                                  else float(bundle.action["max_offset_rad"])),
               "camera": deploy.camera, "camera_kind": geometry.camera_kind,
               "flight_max_m": plan.flight_max_m,
               "ball_measurement": deploy.ball_measurement if external else "color",
               "image_delay_s": deploy.image_delay_s if external else 0.0,
               "T_camera_blade": geometry.T_camera_blade.tolist(), "view_angle_deg": angle,
               "home_shift_rad": geometry.home_shift.tolist(), "home_rad": home.tolist(),
               "target_lpf_s": target_lpf_s, "action_contract": bundle.action_contract,
               "smoothing_override": smoothing_override,
              "contact_min_threshold_nm": (None if contact_thresholds is None
                                           else list(contact_thresholds)),
              "metadata": metadata}
    if plan.sequence_mode:
        summary["sequence"] = None
    if bundle.estimator is not None:
        summary["estimator"] = {"spec": bundle.estimator, "estimation_dir": str(bundle.estimation_dir),
                                "max_blind_s": deploy.estimator.max_blind_s,
                                "max_image_age_s": deploy.estimator.max_image_age_s,
                                "fallback_image_age_s": deploy.estimator.fallback_image_age_s}
    records: list[dict] = []
    color_only = external and deploy.ball_measurement == "color"
    shared: SharedColorFrames | None = None

    def session(client) -> None:
        nonlocal shared
        status = client.call("station.status")
        limits = client.call("station.joint_limits")
        metadata["station"] = {
            "url": station_url, "toolkit_version": toolkit_version, "status": status,
            "joint_limits": {"lower": np.asarray(limits["lower"], float).tolist(),
                             "upper": np.asarray(limits["upper"], float).tolist(),
                             "margin_rad": float(limits["margin_rad"])},
        }
        margin = float(limits["margin_rad"])
        lower = np.asarray(limits["lower"], float) + margin
        upper = np.asarray(limits["upper"], float) - margin
        # A home outside the station's configured limits blocks a live run (the station would refuse the
        # move and the servo targets); a read-only dry run notes it and widens its target clip to home.
        outside = [int(index) for index in np.nonzero((home < lower) | (home > upper))[0]]
        if outside:
            message = (f"policy HOME is outside the station's joint limits on joints {outside} "
                       f"(HOME {np.round(home[outside], 3).tolist()} vs limits "
                       f"{np.round(lower[outside], 3).tolist()}..{np.round(upper[outside], 3).tolist()}); "
                       "set the station's robot.limits to the arm's real joint limits")
            summary["home_outside_station_limits"] = {"joints": outside, "message": message}
            if live:
                raise RuntimeError(message)
            print("WARNING: " + message + " (read-only dry run widens the target clip to HOME)", flush=True)
            lower = np.minimum(lower, home) - deploy.limit_spare_rad
            upper = np.maximum(upper, home) + deploy.limit_spare_rad
        start_state = client.read()
        check_limits = limits if not outside else {**limits, "lower": None, "upper": None}
        problems = _preflight_problems(start_state, check_limits, status, live)
        summary["preflight"] = {"ok": not problems, "problems": problems,
                                "q_rad": np.asarray(start_state.get("q", []), float).tolist(),
                                "feedback": (start_state.get("extra") or {}).get("feedback")
                                if isinstance(start_state.get("extra"), dict) else None,
                                "enabled": (start_state.get("extra") or {}).get("enabled")
                                if isinstance(start_state.get("extra"), dict) else None}
        if problems:
            raise RuntimeError("pre-flight failed: " + "; ".join(problems))
        # One controller per bundle, built once; segments that repeat a bundle share it (a handover
        # resets the controller, so sharing across segments is safe).
        controllers_by_bundle: dict = {}
        for seg in segments:
            key = str(seg.bundle.path) if seg.bundle.path is not None else id(seg.bundle)
            if key not in controllers_by_bundle:
                controllers_by_bundle[key] = make_controller(seg.bundle, seg.deploy, geometry, lower, upper)
            seg.controller = controllers_by_bundle[key]
        controllers = list(controllers_by_bundle.values())
        controller = controllers[0]
        estimating = [seg.bundle.estimator is not None for seg in segments]
        safe_lower = lower + deploy.limit_spare_rad
        safe_upper = upper - deploy.limit_spare_rad
        prefix = "camera" if external else "wrist"
        T_control_blade = geometry.T_control_blade
        read_rtt = 0.0
        if external:
            began = clock()
            client.read()
            read_rtt = clock() - began
        joint_history: list[tuple[float, np.ndarray]] = []
        clock_offset: float | None = None

        def control_pose(q):
            """FK of the station's control site at joints ``q`` (falls back to the measured pose)."""
            try:
                return np.asarray(client.control_pose(q), float)
            except Exception:  # noqa: BLE001 - older stations (and test doubles) have no FK route
                return np.asarray(client.read()["T_world_control"], float)

        def observe():
            """One state read plus one frame; external frames also carry the blade pose at capture."""
            nonlocal clock_offset
            if not external:
                state = client.read()
                rgb, t_frame, _ = wrist_frame(client, deploy.camera, geometry)
                return state, {"rgb": rgb, "t": t_frame, "t_local": t_frame}
            frame = (shared.read(clock) if shared is not None
                     else external_frame(client, deploy.camera, geometry, clock, depth=not color_only))
            state = client.read()
            t_state = clock()
            joint_history.append((t_state, np.asarray(state["q"], float)))
            if "t_local" in frame:
                t_frame = frame["t_local"]
            else:
                if clock_offset is None:
                    clock_offset = frame_clock_offset(client, clock, read_rtt, frame["t"], frame["receipt"],
                                                      frame["capture_s"])
                t_frame = frame["t"] + clock_offset
            t_frame -= deploy.image_delay_s
            q_capture = joint_at(joint_history, t_frame)
            T_world_blade = control_pose(q_capture) @ geometry.T_tcp_blade
            frame.update({"t_local": t_frame, "q_capture": q_capture, "T_world_blade": T_world_blade,
                          "T_camera_blade": np.linalg.inv(frame["T_world_optical"]) @ T_world_blade})
            return state, frame

        home_blade_z = None
        controller_with_home = next((item for item in controllers if hasattr(item, "home_blade_matrix")
                                     and not getattr(item, "station_blade_pose", False)), None)
        if controller_with_home is not None:
            try:
                home_blade_z = float(controller_with_home.home_blade_matrix()[2, 3])
            except Exception:  # noqa: BLE001 - safety stop disabled when FK is unavailable
                home_blade_z = None
        elif T_control_blade is not None:
            try:
                home_blade = control_pose(home) @ T_control_blade
                level = getattr(controller, "R_level", None)
                home_blade_z = float(home_blade[2, 3] if level is None else level[2] @ home_blade[:3, 3])
            except Exception:  # noqa: BLE001 - safety stop disabled when FK is unavailable
                home_blade_z = None
        if external:
            options = {"rest_height_m": geometry.ball_rest_height_m} if color_only else {}
            detector = (ColorBallDetector if color_only else RgbdBallDetector)(
                geometry.K, geometry.shape, plan.blade_radius_m, plan.ball_radius_m, deploy.hsv_lo, deploy.hsv_hi,
                flight_max_m=plan.flight_max_m, **options)
            if geometry.T_wrist_camera_blade is not None and geometry.ball_rest_height_m is not None:
                detector.set_wrist_measurement(geometry.T_wrist_camera_blade, geometry.ball_rest_height_m)
            state0, frame0 = observe()
            detector.set_pose(frame0["T_camera_blade"], frame0["T_world_optical"])
            first = detector.detect(frame0["rgb"], frame0["depth"])
            angle = detector.view_angle_deg()
            summary.update({"view_angle_deg": angle, "camera_pose_world": frame0["T_world_optical"].tolist(),
                            "frame_clock_offset_s": clock_offset,
                            "frame_capture_s": frame0["capture_s"], "frame_source": "http"})
            if color_only:
                # The first frame came over HTTP and brought the camera's pose, which never changes.
                try:
                    shared = SharedColorFrames.open(client, deploy.camera, geometry, frame0["T_world_optical"])
                    summary["frame_source"] = "shared_memory"
                except Exception as error:  # noqa: BLE001 - e.g. another computer: slower, still correct
                    print(f"WARNING: no shared-memory images ({type(error).__name__}: {error}); reading them over "
                          "HTTP costs about 30 ms a frame, too slow for 30 Hz control", flush=True)
            if angle > deploy.max_view_angle_deg:
                cv2.imwrite(str(directory / f"{prefix}_start_overlay.png"),
                            detector.overlay(frame0["rgb"], first))
                raise RuntimeError(f"blade is edge-on to {deploy.camera} (view angle {angle:.1f} deg > "
                                   f"{deploy.max_view_angle_deg:.1f} deg): the ball cannot be located; "
                                   "check the camera placement or T_tcp_blade")
            cv2.imwrite(str(directory / f"{prefix}_start_overlay.png"),
                        detector.overlay(frame0["rgb"], first))
            q_now = np.asarray(state0["q"], float)
        else:
            rgb, frame_t, K = wrist_frame(client, deploy.camera, geometry)
            detector = WristBallDetector(K if K is not None else geometry.K, geometry.T_camera_blade,
                                         rgb.shape[:2], plan.blade_radius_m,
                                         plan.ball_radius_m, deploy.hsv_lo, deploy.hsv_hi,
                                         flight_max_m=plan.flight_max_m,
                                         rest_height_m=deploy.ball_rest_height_m)
            first = detector.detect(rgb)
            cv2.imwrite(str(directory / "wrist_start_overlay.png"), detector.overlay(rgb, first))
            q_now = np.asarray(client.read()["q"], float)
        home_move = float(np.max(np.abs(home - q_now)))
        summary.update({"status": status, "q_start_rad": q_now.tolist(), "first_detection": first,
                        "home_minus_now_rad": (home - q_now).tolist(), "home_move_rad": home_move,
                        "max_home_move_rad": deploy.max_home_move_rad,
                        "home_move_within_limit": bool(home_move <= deploy.max_home_move_rad)})
        print(f"{'LIVE' if live else 'READ ONLY'}; first detection {first}; "
              f"HOME - now {np.round(home - q_now, 3).tolist()}", flush=True)
        grip_width = None
        if live:
            if not status.get("execute") or status.get("blocked") is not None:
                raise RuntimeError(f"station not ready: {status}; if it is blocked, clear the cause and call "
                                   "station.recover()")
            q_now = np.asarray(client.read()["q"], float)
            move = float(np.max(np.abs(home - q_now)))
            if move > deploy.max_home_move_rad:
                raise RuntimeError(f"HOME is {move:.3f} rad away (limit {deploy.max_home_move_rad}); refusing")
            grip_width = setup_gripper(client, deploy.gripper, summary)
            receipt = client.call("station.move_joints", list(home))
            summary["home_outcome"] = receipt.get("outcome")
            if receipt.get("outcome") != "completed":
                raise RuntimeError(f"move to HOME did not complete: {receipt.get('outcome')} {receipt.get('reason')}; "
                                   "if the arm is in leader/freedrive mode or a joint is not enabled, call "
                                   "station.recover() or station.freedrive(False) and retry")
            sleep(0.3)
            deadline = clock() + 10.0
            if external:
                home_frame = observe()[1]
                detector.set_pose(home_frame["T_camera_blade"], home_frame["T_world_optical"])
                while True:  # a hand over the blade would read as a moved paddle: wait
                    hand = detector.hand_pixels(home_frame["rgb"])
                    if hand < HAND_CLEAR_PX or clock() > deadline:
                        break
                    sleep(0.1)
                    home_frame = observe()[1]
                    detector.set_pose(home_frame["T_camera_blade"], home_frame["T_world_optical"])
                home_rgb = home_frame["rgb"]
                summary["home_camera_pose_world"] = home_frame["T_world_optical"].tolist()
            else:
                home_rgb = wrist_frame(client, deploy.camera, geometry)[0]
                while True:  # a hand (and its shadow) over the face would read as a moved paddle: wait
                    hand = skin_pixels(home_rgb, deploy.hsv_lo, deploy.hsv_hi)
                    if hand < HAND_CLEAR_PX or clock() > deadline:
                        break
                    sleep(0.1)
                    home_rgb = wrist_frame(client, deploy.camera, geometry)[0]
            threshold = mount_check_threshold(deploy, geometry)
            if threshold is not None:
                face, min_iou = threshold
                iou = detector.face_iou(home_rgb, face)
                summary["mount_iou"], summary["mount_check_hand_px"] = iou, hand
                summary["mount_check"] = {"face": face, "min_iou": min_iou}
                print(f"paddle face vs calibration: IoU {iou:.2f} (min {min_iou:.2f}"
                      f"{', hand still in view' if hand >= HAND_CLEAR_PX else ''})", flush=True)
                if iou < min_iou:
                    cv2.imwrite(str(directory / f"{prefix}_home_overlay.png"), detector.overlay(home_rgb))
                    raise RuntimeError(f"the paddle has moved in the gripper since calibration (IoU {iou:.2f}): "
                                       "fix it and recalibrate, or lower mount_check.min_iou")
            coverage = detector.face_coverage(home_rgb, threshold[0] if threshold is not None else "anything")
            summary["face_coverage"] = coverage
            cv2.imwrite(str(directory / f"{prefix}_home_overlay.png"), detector.overlay(home_rgb))
            if coverage < MIN_FACE_COVERAGE:
                print(f"WARNING: face colour covers only {coverage:.2f} of the blade disc; check that the "
                      f"paddle edge lies on the green ring in {prefix}_home_overlay.png", flush=True)
            print("at HOME; waiting for the ball on the blade", flush=True)
        else:
            summary["gripper_width_m"] = client.read()["gripper_width"]

        # Probe the station's contact configuration even in a dry run so the requested/effective
        # per-session thresholds are visible before any motion. Older stations or fakes may lack it.
        contact_info = status.get("contact") if isinstance(status, dict) else None
        if contact_info is None:
            probe_contact = getattr(client, "contact_status", None)
            if callable(probe_contact):
                try:
                    contact_info = probe_contact()
                except Exception:  # noqa: BLE001 - optional status route
                    contact_info = None
        if isinstance(contact_info, dict) or contact_thresholds is not None:
            info = contact_info if isinstance(contact_info, dict) else {}
            requested = None if contact_thresholds is None else [float(v) for v in contact_thresholds]
            default_nm = info.get("default_thresholds_nm")
            max_nm = info.get("policy_max_threshold_nm")
            expected = None
            if requested is not None:
                expected = (requested if max_nm is None
                            else [round(float(v), 4) for v in np.minimum(requested, max_nm)])
            summary["contact_thresholds"] = {
                "requested_nm": requested, "station_default_nm": default_nm,
                "station_policy_max_nm": max_nm, "expected_active_nm": expected,
                "watching": info.get("watching")}
            if requested is not None:
                print(f"CONTACT THRESHOLDS requested {requested} Nm; station default {default_nm} Nm, "
                      f"max {max_nm} Nm; active (clamped) {expected} Nm", flush=True)
            elif default_nm is not None:
                print(f"CONTACT THRESHOLDS station default {default_nm} Nm", flush=True)
        started = None
        segment_index, segment_enter_wall = 0, None
        episode_no, passes_completed = 0, 0
        visits: list[dict] = []
        switch_entries: list[dict] = []
        pending_confirm: list[tuple[dict, float, int]] = []
        visit, switch_attempt = None, None
        last_record, prev_record = None, None
        last_target_out = None          # last joint target actually sent (or would be in a dry run)
        velocity_history: list[tuple[float, np.ndarray]] = []
        repeat_count = plan.repeat
        try:
            for candidate in controllers:
                candidate.reset()
            if live:
                servo_options = {"rate_hz": deploy.servo.rate_hz,
                                 "max_speed_rad_s": deploy.servo.max_speed_rad_s,
                                 "hold_timeout_s": deploy.servo.hold_timeout_s,
                                 "contact_stop": deploy.servo.contact_stop}
                if contact_thresholds is not None:
                    servo_options["contact_min_threshold_nm"] = list(contact_thresholds)
                summary["servo"] = client.servo_start(**servo_options)
                active = (summary["servo"].get("contact_thresholds_nm")
                          if isinstance(summary["servo"], dict) else None)
                if isinstance(summary.get("contact_thresholds"), dict):
                    summary["contact_thresholds"]["active_nm"] = active
                if contact_thresholds is not None:
                    print(f"CONTACT MIN THRESHOLDS requested {list(contact_thresholds)} Nm; "
                          f"station active {active} Nm", flush=True)
                    expected = summary.get("contact_thresholds", {}).get("expected_active_nm")
                    if (active is not None and expected is not None
                            and not np.allclose(active, expected, atol=1e-3)):
                        print(f"WARNING: station active contact thresholds {active} Nm differ from the "
                              f"expected clamped values {expected} Nm", flush=True)
                print(f"SERVO ACTIVE {summary['servo']}", flush=True)
            started, tick, lost, refused, lost_since = clock(), 0, 0, 0, None
            lpf_state, lpf_t = None, None
            ramp = HomeRamp(deploy.home_speed_rad_s, plan.decision_dt_s, clock)
            engaged = None
            seen_run, calm_run, episodes = 0, 0, []
            first_seen = clock()
            summary["episodes"] = episodes
            saved = 0
            if standby:
                print(f"STANDBY: servo holding HOME; put the ball on the paddle any time (session {seconds:.0f} s, "
                      "Ctrl+C to stop). A lost ball sends the arm home and it waits for the next one.", flush=True)
            elif live:
                print(f"servo holding HOME; throw or drop the ball on the paddle (within {wait:.0f} s)", flush=True)
            last_loop_now = None
            while True:
                now = clock()
                loop_dt_s = None if last_loop_now is None else now - last_loop_now
                last_loop_now = now
                if standby:
                    if now - started >= seconds:
                        summary["stop_reason"] = "session_time_limit"
                        break
                else:
                    if engaged is None and now - started >= wait:
                        summary["stop_reason"] = "ball_never_arrived"
                        break
                    if engaged is not None and now - engaged >= seconds:
                        summary["stop_reason"] = "time_limit"
                        break
                # A switch attempt whose 2 s hold confirmation is due is resolved with the previous tick's
                # outcome: the ball must still be held in the same episode (policy acting, not lost).
                if pending_confirm:
                    remaining = []
                    for entry, confirm_at, ep in pending_confirm:
                        if now >= confirm_at:
                            held = bool(ep == episode_no and engaged is not None and lost_since is None)
                            entry["held_2s"] = held
                            entry["succeeded"] = bool(entry["executed"] and held)
                        else:
                            remaining.append((entry, confirm_at, ep))
                    pending_confirm = remaining
                delay = started + tick * plan.decision_dt_s - now
                if delay > 0:
                    sleep(delay)
                tick += 1
                began = time.perf_counter()
                state, frame = observe()
                rgb, frame_t = frame["rgb"], frame["t_local"]
                observed = time.perf_counter()
                if state.get("t") is not None:
                    velocity_history.append((float(state["t"]), np.asarray(state["q"], float).copy()))
                    if len(velocity_history) > 150:
                        del velocity_history[:-150]
                if state.get("protective_stop") or state.get("fault"):
                    summary["stop_reason"] = "station_fault"
                    break
                width_now = state.get("gripper_width")
                if (grip_width is not None and width_now is not None
                        and abs(width_now - grip_width) > deploy.gripper.max_drift_m):
                    summary["stop_reason"] = f"gripper_width_changed {width_now:.4f}"
                    break
                # ---- sequence switching / completion (multi-segment plans only) ----
                if plan.sequence_mode and engaged is not None and visit is not None:
                    seg_now = segments[segment_index]
                    if seg_now.seconds is not None and now >= segment_enter_wall + seg_now.seconds:
                        next_index = segment_index + 1
                        complete = False
                        if next_index >= len(segments):
                            passes_completed += 1
                            if repeat_count is not None and passes_completed >= repeat_count:
                                complete = True
                            else:
                                next_index = 0
                        if complete:
                            end_t = clock()
                            visit["leave_s"] = end_t - visit["_episode_start"]
                            visit["held_s"] = max(0.0, visit["_last_active"] - visit["_enter"])
                            visit["end"] = "sequence_complete"
                            visit = None
                            switch_attempt = None
                            episodes.append({"start_s": engaged - started,
                                             "held_s": end_t - engaged, "end": "sequence_complete"})
                            for entry, _, ep in pending_confirm:
                                if ep == episode_no and entry["held_2s"] is None:
                                    entry["held_2s"] = False
                                    entry["succeeded"] = False
                            pending_confirm = [item for item in pending_confirm if item[2] != episode_no]
                            for candidate in controllers:
                                candidate.reset()
                            if live:
                                home_target = ramp.toward(home, np.asarray(state["q"], float))
                                client.servo_target(joints=home_target)
                                last_target_out = np.asarray(home_target, float).copy()
                            if not standby:
                                summary["stop_reason"] = "sequence_complete"
                                break
                            print(f"sequence complete after {end_t - engaged:.1f} s: back home, waiting for the "
                                  "next ball", flush=True)
                            engaged, lost, lost_since, lpf_state, seen_run, calm_run = None, 0, None, None, 0, 0
                            segment_index, segment_enter_wall = 0, None
                            last_record, prev_record, last_target_out = None, None, None
                            passes_completed = 0
                            continue
                        if switch_attempt is None:
                            switch_attempt = {
                                "from": seg_now.name, "to": segments[next_index].name,
                                "rule": seg_now.switch_when, "episode": episode_no,
                                "attempted_at_s": now - engaged, "switched_at_s": None, "waited_s": None,
                                "reason": None, "executed": False, "first_action_s": None,
                                "held_2s": None, "succeeded": False, "ball_state": None,
                                "_attempt_wall": now, "_switch_wall": None, "_to_index": next_index}
                            switch_entries.append(switch_attempt)
                        do_switch, reason, ball_state = False, None, None
                        rule = seg_now.switch_when or "immediate"
                        if rule == "immediate":
                            do_switch, reason = True, "elapsed"
                        else:
                            low, ball_state = _ball_low_state(last_record, prev_record,
                                                             seg_now.ball_low_threshold_m)
                            if low:
                                do_switch, reason = True, "ball_low"
                            elif last_record is not None and last_record.get("would_command") is None:
                                do_switch, reason = True, "ball_lost"
                            elif now - switch_attempt["_attempt_wall"] >= seg_now.max_wait_s:
                                do_switch, reason = True, "timeout"
                        switch_attempt["ball_state"] = ball_state if ball_state is not None else switch_attempt["ball_state"]
                        if do_switch:
                            switch_wall = clock()
                            visit["leave_s"] = switch_wall - visit["_episode_start"]
                            visit["held_s"] = max(0.0, visit["_last_active"] - visit["_enter"])
                            visit["end"] = "switch"
                            switch_attempt["_switch_wall"] = switch_wall
                            switch_attempt["switched_at_s"] = switch_wall - engaged
                            switch_attempt["waited_s"] = switch_wall - switch_attempt["_attempt_wall"]
                            switch_attempt["reason"] = reason
                            switch_attempt["executed"] = True
                            pending_confirm.append((switch_attempt, switch_wall + SWITCH_HOLD_CONFIRM_S,
                                                    episode_no))
                            new_seg = segments[next_index]
                            handover_controller(new_seg.controller, last_target_out, velocity_history[:-1])
                            segment_index = next_index
                            segment_enter_wall = switch_wall
                            switch_attempt = None
                            lost, lost_since, seen_run, calm_run = 0, None, 0, 0
                            visit = {"episode": episode_no, "segment": new_seg.name, "index": segment_index,
                                     "start_s": switch_wall - engaged, "leave_s": None, "held_s": None,
                                     "end": None, "switched_from": switch_entries[-1]["from"],
                                     "_enter": switch_wall, "_last_active": switch_wall,
                                     "_episode_start": engaged, "_switch_entry": switch_entries[-1]}
                            visits.append(visit)
                seg = segments[segment_index]
                controller = seg.controller
                seg_deploy = seg.deploy
                if deploy.max_joint_offset_rad is not None:
                    offset = float(np.max(np.abs(np.asarray(state["q"], float) - home)))
                    if offset > deploy.max_joint_offset_rad:
                        summary["stop_reason"] = f"joint_offset {offset:.3f} rad from HOME"
                        break
                if (seg_deploy.max_blade_lift_m is not None and home_blade_z is not None
                        and (state.get("T_world_control") is not None or hasattr(controller, "blade_pose"))):
                    if hasattr(controller, "blade_pose"):
                        blade_position, _ = controller.blade_pose(state)
                        blade_z = float(blade_position[2])
                    else:
                        blade_z = float((np.asarray(state["T_world_control"], float) @ T_control_blade)[2, 3])
                    blade_lift = blade_z - home_blade_z
                    if blade_lift > seg_deploy.max_blade_lift_m:
                        summary["stop_reason"] = f"blade_lift {blade_lift:.3f} m above HOME"
                        break
                if external:
                    detector.set_pose(frame["T_camera_blade"], frame["T_world_optical"])
                    detection = detector.detect(rgb, frame["depth"])
                    detection["q_capture_rad"] = frame["q_capture"].tolist()
                    detection["capture_lag_s"] = observed - frame["t_local"]
                else:
                    detection = detector.detect(rgb)
                sim_clock = state.get("timestamp_clock") == "simulation"
                if estimating[segment_index]:
                    if sim_clock:
                        # A simulated station advances one decision per read on a sim clock; frame
                        # stamps are wall times, so fuse the frame one decision old in sim time.
                        now = float(state["t"])
                        age = plan.decision_dt_s
                    else:
                        now = clock()
                        age = now - frame_t
                        if not 0.0 <= age <= seg_deploy.estimator.max_image_age_s:
                            age = seg_deploy.estimator.fallback_image_age_s
                    record = controller.step(state, frame_t, detection, now=now, image_age_s=age)
                    step_now = now
                else:
                    record = controller.step(state, frame_t, detection)
                    step_now = None
                record["observe_ms"] = (observed - began) * 1000
                record["compute_ms"] = (time.perf_counter() - observed) * 1000
                record.update({"tick": tick, "t_s": clock() - (engaged or started), "state_t": state.get("t"),
                               "frame_t": frame_t,
                               "image_age_s": (plan.decision_dt_s if sim_clock else clock() - frame_t),
                               "sim_clock": bool(sim_clock), "tick_dt_s": loop_dt_s,
                               "gripper_width_m": width_now, "qd": controller.qd.tolist(),
                               "qd_raw": np.asarray(getattr(controller, "qd_raw", controller.qd), float).tolist(),
                               "qd_source": ("station" if getattr(controller, "qd_from_station", False)
                                             else "finite_difference")})
                if plan.sequence_mode:
                    record["segment"] = seg.name
                    record["segment_index"] = segment_index
                    if step_now is not None:
                        # The EKF decision time relative to the same origin as t_s (lets a replay reuse
                        # the exact estimator dt sequence).
                        record["decision_t_s"] = float(step_now) - (engaged or started)
                if state.get("qd") is not None:
                    qd_station = np.asarray(state["qd"], float).ravel()
                    if qd_station.size >= joint_count and np.isfinite(qd_station).all():
                        record["state_qd"] = qd_station[:joint_count].tolist()
                if state.get("effort") is not None:
                    effort = np.asarray(state["effort"], float).ravel()
                    if effort.size >= joint_count and np.isfinite(effort).all():
                        record["effort"] = effort[:joint_count].tolist()
                if saved < 6 and tick % 30 == 1:
                    cv2.imwrite(str(directory / f"{prefix}_{tick:04d}.png"), detector.overlay(rgb, detection))
                    saved += 1
                if engaged is None:
                    first_deploy = segments[0].deploy
                    seen_run = seen_run + 1 if detection["status"] == "seen" else 0
                    if seen_run == 1:
                        first_seen = clock()
                    calm_run = calm_run + 1 if seen_run and _ball_calm(record, detection, first_deploy,
                                                                        plan.ball_radius_m) else 0
                    waiting_calm = (first_deploy.engage_max_speed_m_s is not None
                                    and calm_run < first_deploy.engage_calm_frames)
                    if standby and seen_run > 0 and (seen_run < first_deploy.arm_frames or waiting_calm):
                        # Armed but not yet sure: the ball filter warms up, no action is taken and nothing integrates.
                        controllers[0].disarm()
                        if live:
                            client.servo_target(joints=ramp.toward(home, record["q"]))
                        continue
                    if detection["status"] != "seen":
                        controllers[0].reset()
                        if live:
                            client.servo_target(joints=ramp.toward(home, record["q"]))
                        continue
                    engaged = clock()
                    episode_no += 1
                    passes_completed = 0
                    segment_index = 0
                    segment_enter_wall = engaged
                    switch_attempt = None
                    last_record, prev_record, last_target_out = None, None, None
                    visit = {"episode": episode_no, "segment": segments[0].name, "index": 0, "start_s": 0.0,
                             "leave_s": None, "held_s": None, "end": None,
                             "_enter": engaged, "_last_active": engaged, "_episode_start": engaged,
                             "_switch_entry": None}
                    visits.append(visit)
                    summary["engaged_after_s"] = engaged - started
                    print(f"ball seen at {np.round(detection['on_blade_m'], 3).tolist()}: reacting "
                          f"(armed {engaged - first_seen:.2f} s after first sight)", flush=True)
                prev_record, last_record = last_record, record
                if record["would_command"] is None:
                    lost += 1
                    lost_since = lost_since or clock()
                    records.append(record)
                    if live:
                        if clock() - lost_since >= seg_deploy.max_lost_s:
                            if not standby:
                                summary["stop_reason"] = record["blocked"]
                                break
                            episodes.append({"start_s": engaged - started, "held_s": lost_since - engaged,
                                             "end": record["blocked"]})
                            print(f"ball lost after {lost_since - engaged:.1f} s ({record['blocked']}): back home, "
                                  "waiting for the next ball", flush=True)
                            home_target = ramp.toward(home, record["q"])
                            client.servo_target(joints=home_target)
                            last_target_out = np.asarray(home_target, float).copy()
                            for candidate in controllers:
                                candidate.reset()
                            for entry, _, ep in pending_confirm:
                                if ep == episode_no and entry["held_2s"] is None:
                                    entry["held_2s"] = False
                                    entry["succeeded"] = False
                            pending_confirm = [item for item in pending_confirm if item[2] != episode_no]
                            if visit is not None:
                                end_t = clock()
                                visit["leave_s"] = end_t - visit["_episode_start"]
                                visit["held_s"] = max(0.0, visit["_last_active"] - visit["_enter"])
                                visit["end"] = "ball_lost"
                                visit = None
                            engaged, lost, lost_since, lpf_state, seen_run, calm_run = None, 0, None, None, 0, 0
                            segment_index, segment_enter_wall = 0, None
                            switch_attempt = None
                            last_record, prev_record, last_target_out = None, None, None
                            passes_completed = 0
                            continue
                        # A bounce or a glitch hides the ball for a few frames: after a short dropout
                        # level the paddle at home until the ball is seen again (off when null: juggling).
                        if seg_deploy.short_dropout_ticks is not None and lost > seg_deploy.short_dropout_ticks:
                            home_target = ramp.toward(home, record["q"])
                            client.servo_target(joints=home_target)
                            last_target_out = np.asarray(home_target, float).copy()
                            record["sent_home"] = True
                            lpf_state = None
                            controller.target = None  # restart the integrated target from the measured joints
                    continue
                lost, lost_since = 0, None
                target = np.asarray(record["would_command"])
                contract = seg.bundle.action_contract
                if contract is not None and contract.get("window") is not None:
                    center = np.asarray(contract["window"]["center_rad"], float) + geometry.home_shift
                    half = float(contract["window"]["half_range_rad"])
                    target = np.clip(target, center - half, center + half)
                elif seg.bundle.action.get("max_offset_rad") is not None:
                    target = np.clip(target, home - float(seg.bundle.action["max_offset_rad"]),
                                     home + float(seg.bundle.action["max_offset_rad"]))
                target = np.clip(target, safe_lower, safe_upper)
                record["clipped"] = bool(np.any(target != np.asarray(record["would_command"])))
                if seg.target_lpf_s:
                    now_lpf = clock()
                    if lpf_state is None:
                        lpf_state, lpf_t = np.asarray(record["q"], float), now_lpf
                    gain = 1.0 - math.exp(-max(now_lpf - lpf_t, 1e-3) / seg.target_lpf_s)
                    lpf_state = lpf_state + gain * (target - lpf_state)
                    lpf_t = now_lpf
                    record["target_unfiltered"] = target.tolist()
                    target = np.clip(lpf_state, safe_lower, safe_upper)
                else:
                    lpf_state, lpf_t = np.asarray(target, float), clock()
                if live:
                    try:
                        reply = client.servo_target(joints=target)
                        ramp.sent(target)
                    except Exception as error:  # noqa: BLE001 - a refused target keeps the previous one
                        refused += 1
                        record.update({"sent": target.tolist(), "refused": f"{type(error).__name__}: {error}"})
                        records.append(record)
                        if refused >= deploy.max_refused:
                            summary["stop_reason"] = "targets_refused: " + record["refused"][:200]
                            break
                        continue
                    refused = 0
                    summary["targets_sent"] += 1
                    record.update({"sent": target.tolist(), "tracking_rad": reply.get("tracking_rad")})
                    last_target_out = np.asarray(target, float).copy()
                    if not reply.get("active", True):
                        summary["stop_reason"] = "servo_inactive"
                        break
                else:
                    last_target_out = np.asarray(target, float).copy()
                act_time = clock()
                if visit is not None:
                    visit["_last_active"] = act_time
                    entry = visit.get("_switch_entry")
                    if entry is not None and entry["first_action_s"] is None:
                        entry["first_action_s"] = max(0.0, act_time - entry["_switch_wall"])
                record["tick_ms"] = (time.perf_counter() - began) * 1000
                records.append(record)
                if tick % 33 == 1:
                    u, w, h = (record["ekf"] if "ekf" in record else record["ball"])["on_blade_m"]
                    label = f"[{record['segment']}] " if plan.sequence_mode else ""
                    print(f"{label}{record['t_s']:5.2f}s ball u={u:+.3f} w={w:+.3f} h={h:+.3f} "
                          f"offset={np.round(target - home, 3).tolist()}", flush=True)
        except KeyboardInterrupt as stop:
            summary["stop_reason"] = f"interrupted ({stop})"
        except Exception as error:
            summary["stop_reason"] = f"error {type(error).__name__}: {error}"
            raise
        finally:
            if live and "servo" in summary:
                try:
                    summary["servo_stop"] = client.servo_stop()
                except Exception as error:  # noqa: BLE001 - keep the original failure visible
                    summary["servo_stop_error"] = f"{type(error).__name__}: {error}"
            if visit is not None:
                end_t = clock()
                visit["leave_s"] = end_t - visit["_episode_start"]
                visit["held_s"] = max(0.0, visit["_last_active"] - visit["_enter"])
                visit["end"] = summary.get("stop_reason") or "session_end"
                visit = None
            if plan.sequence_mode:
                summary["sequence"] = _sequence_summary(plan, visits, switch_entries)
            summary["ran_s"] = None if started is None else clock() - started
            seen = [r for r in records if r["ball"].get("status") == "seen"]
            summary["ticks"], summary["ball_seen_ticks"] = len(records), len(seen)
            if seen:
                positions = np.array([r["ball"]["on_blade_m"] for r in seen])
                summary["ball_on_blade_median_m"] = np.median(positions, axis=0).tolist()
                summary["image_age_ms_p50"] = float(np.median([r["image_age_s"] for r in seen]) * 1000)
            produced = [r for r in records if r["would_command"] is not None]
            if produced:
                summary["max_step_rad_p95"] = float(np.percentile([r["max_step_rad"] for r in produced], 95))
                summary["tick_ms_p95"] = float(np.percentile(
                    [r["tick_ms"] for r in produced if "tick_ms" in r] or [0.0], 95))
            periods = [r["tick_dt_s"] * 1000 for r in records if r.get("tick_dt_s") is not None]
            if periods:
                summary["loop_ms_p50_p95"] = np.percentile(periods, [50, 95]).round(1).tolist()
            with (directory / "run.jsonl").open("x", encoding="utf-8") as output:
                for record in records:
                    output.write(json.dumps(record, allow_nan=False, default=float) + "\n")
            segment_names = [item.name for item in segments] if plan.sequence_mode else None
            summary["records_npz"] = str(_write_records_npz(directory, records, plan.obs_dim,
                                                            segment_names=segment_names))
            (directory / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            print(json.dumps({k: v for k, v in summary.items() if k != "T_camera_blade"}, indent=2, default=str),
                  flush=True)

    try:
        if station is not None:
            session(station)
            return summary
        from ..agent.station_client import StationClient

        address = url or os.environ.get("ROBOT_STATION_URL") or deploy.station_url
        token = (os.environ.get("ROBOT_STATION_TOKEN", "").strip()
                 or os.environ.get("UR5_TOKEN", "").strip() or None)
        with StationClient(address, token=token, timeout_s=10) as client:
            session(client)
    finally:
        if shared is not None:
            shared.close()
    return summary
