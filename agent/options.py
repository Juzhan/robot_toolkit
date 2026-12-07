"""Task-config section ``agent``: how one station is exposed to agent frameworks."""

from __future__ import annotations

from dataclasses import dataclass, field

_IDENTITY = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


@dataclass
class AgentOptions:
    arm_name: str = 'arm'
    robot_id: str = ''
    # World pose of the robot base, and the public control point in the backend TCP frame.
    T_world_base: list = field(default_factory=lambda: [row[:] for row in _IDENTITY])
    T_tcp_control: list = field(default_factory=lambda: [row[:] for row in _IDENTITY])
    control_site: str = 'grasp site between the fingertips'
    rotation_radius_m: float = 0.1
    calibration_paths: list = field(default_factory=list)
    # Camera name -> Fast-FoundationStereo URL; that camera's depth comes from its IR pair.
    stereo_depth: dict = field(default_factory=dict)
    # Which camera serves a purpose: {'scene': name, 'wrist': name}. Unset purposes come
    # from the calibrations (hand-eye to the TCP: wrist, otherwise scene) when that leaves
    # exactly one camera; several candidates must be named here.
    camera_roles: dict = field(default_factory=dict)
    position_tolerance_m: float = 0.01
    rotation_tolerance_rad: float = 0.05
    joint_tolerance_rad: float = 0.02
    # Paths may not go deeper into this band at each joint limit than they start; drivers
    # that clamp or refuse targets near a limit would otherwise stall on tracking errors.
    joint_margin_rad: float = 0.09
    # A path may start from joints resting this far outside a hardware limit (folded rest
    # poses do); it then begins at the nearest in-limit pose. Farther outside is refused.
    start_limit_tolerance_rad: float = 0.05
    move_timeout_s: float = 20.0
    # The station's one motion profile: peak joint speed (rad/s) and accel (rad/s^2).
    move_options: dict = field(default_factory=dict)
    gripper_timeout_s: float = 5.0
    gripper_deadband: float = 0.05
    stationary_window_s: float = 0.2
    stationary_joint_rad: float = 0.002
    # Arrival may still ring; stillness is awaited this long before it counts as not observed.
    settle_timeout_s: float = 1.5
    control_frequency_hz: float = 2.0
    max_episode_steps: int = 400
    # Joint pose that ``Station.home`` returns to; empty means no home pose is configured.
    home_joints_rad: list = field(default_factory=list)
    # Continuous camera/arm recording for looking back (agent/recording.py RecordingOptions:
    # fps, window_s, width, jpeg_quality, directory, keep_s); empty disables it.
    recording: dict = field(default_factory=dict)
    # Contact model fitted from free motion (control/contact.py); when set, a motion stops
    # as soon as the measured joint torque departs from it (e.g. the gripper pressing on
    # an object) and its receipt says contact_detected. Empty disables the monitor.
    contact_calibration: str = ''
    # Sensitivity without refitting: thresholds become max(scale * fitted, min_threshold_nm)
    # (one value or one per joint), and a contact must last ``consecutive`` samples at
    # ``rate_hz``. Larger values tolerate more pushing before a motion stops.
    contact_options: dict = field(default_factory=dict)
    # Settling while no client commands anything (agent/remote.py IdleKeeper): after
    # ``after_s`` seconds idle, back the arm 2 cm off a contact it was stopped on
    # (``relieve_contact``) and open a gripper commanded closed on nothing, measured at or
    # below ``empty_width_m`` (``open_empty_gripper``). Empty disables it.
    idle: dict = field(default_factory=dict)
