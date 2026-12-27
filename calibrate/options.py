"""Calibration task options; the JSON ``calibrate`` section maps onto these fields."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CalibrateOptions:
    """Board-based calibration.

    ``kind``: ``handeye`` (robot/board pose pairs), ``intrinsics`` (board views
    only) or ``both``. ``eye`` selects the mounting; capture and execution are
    identical for both, only the solve differs.
    """

    kind: str = 'handeye'
    eye: str = 'eye_in_hand'
    camera: str = ''
    # ``chessboard``: ``pattern`` = inner corners.  ``charuco``: ``squares`` =
    # squares per side of the board in assets/board_charuco_300dpi.pdf.
    # ``hybrid``: ChArUco + AprilGrid on one sheet (assets/Hybrid_Calibration_A4_*),
    # with ``board_preset`` naming the sheet; ``squares`` still selects it.
    # ``tag_cluster``: a few sparse AprilTag/ArUco markers rigidly attached to the
    # end-effector for a fixed (eye_to_hand) camera; see tag_dictionary/tag_ids/tag_size.
    board: str = 'chessboard'
    board_preset: str = ''
    # Board deformation solved jointly with the hand-eye transform, so one bent
    # sheet cannot bias the extrinsic: 'none', 'quadratic' (one smooth surface)
    # or 'fold' (rigid tilt between the two patches of a hybrid sheet).
    shape: str = 'none'
    pattern: list = field(default_factory=lambda: [9, 6])
    squares: list = field(default_factory=lambda: [7, 10])
    aruco_dict: str = 'DICT_5X5_100'
    marker_size: float = 0.0
    min_corners: int = 6
    # End-effector sparse marker cluster (board='tag_cluster', eye='eye_to_hand').
    # ``tag_size`` is the black marker square edge in metres.
    tag_dictionary: str = 'DICT_APRILTAG_36h11'
    tag_ids: list = field(default_factory=list)
    tag_size: float = 0.0
    min_tags: int = 1
    # Corner refinement: 'apriltag' (most precise, needs a white quiet zone on all
    # four sides), 'subpix' (tolerates a tag that touches an edge or a finger) or 'none'.
    tag_corner_refine: str = 'apriltag'
    # Optional fixed scene board ('hybrid' or 'aprilgrid').  It may be hidden
    # behind the arm in some frames; missing detections are skipped, not fatal.
    # 'aprilgrid' uses scene_board_preset='tag6_150' and scene_square_size as the
    # measured tag black-square edge (0 keeps the nominal 16.5 mm).
    scene_board: str = ''
    scene_board_preset: str = ''
    scene_squares: list = field(default_factory=lambda: [5, 6])
    scene_pattern: list = field(default_factory=lambda: [9, 6])
    scene_square_size: float = 0.0
    scene_marker_size: float = 0.0
    scene_aruco_dict: str = 'DICT_5X5_100'
    scene_min_corners: int = 6
    scene_min_views: int = 1
    require_scene_board: bool = False
    square_size: float = 0.025
    min_samples: int = 8
    path: str = ''
    apply: bool = False
    # Unattended capture (calibrate/auto.py). Moves the robot; needs --yes.
    # Single host-controlled arm only, not a hardware-linked leader/follower pair.
    auto: bool = False
    poses: list = field(default_factory=list)
    pose_count: int = 10
    pose_delta_rad: float = 0.25
    pose_seed: int = 0
    pose_plan_path: str = ''
    settle_s: float = 0.8
    # Fixed sleeps leave 0.1-0.9 px of capture smear: the servo is still closing the
    # last millimetres after move_j returns. Wait for the joints to stop instead.
    settle_tol_rad: float = 5e-5
    settle_timeout_s: float = 4.0
    # Reject views whose board sits far from the principal point: with a zero-distortion
    # model, peripheral corners bias the hand-eye range by a centimetre.
    board_center_tol_px: float = 0.0
    # Visual-servo the camera onto the board centre before sweeping, using the store's
    # existing extrinsic as a rough hint (aiming only needs ~1 cm accuracy).
    aim_at_board: bool = True
    aim_distance_m: float = 0.40
    aim_iterations: int = 3
    aim_hint_path: str = ''
    # Aimed grid: camera offsets around the board centre, each still looking at it.
    # It keeps the board centred, but it only pans and tilts the camera, so the
    # extrinsic orientation is weakly determined: on the UR5 two grid runs agreed
    # with each other yet sat ~1 deg off, and split halves of one run differed by
    # ~0.5 deg. The adaptive walk (aim_grid false) repeated to 0.05 deg there.
    aim_grid: bool = True
    aim_grid_heights: list = field(default_factory=lambda: [0.32, 0.40, 0.48])
    aim_grid_offsets: list = field(default_factory=lambda: [0.0, 0.05, -0.05, 0.10, -0.10])
    # Camera roll about the optical axis, cycled over the grid stations (deg). [0]
    # keeps the plain look-at grid. [0, 30, -30] halved the run-to-run translation
    # spread on the UR5 but did not fix the orientation spread.
    aim_grid_rolls_deg: list = field(default_factory=lambda: [0.0])
    # Spherical look-at stations (needs aim_grid): the camera keeps the board centred from
    # every combination of distance, tilt from the board normal and azimuth, which spreads
    # the viewing direction in two angles instead of only translating over the board.
    aim_sphere: bool = False
    aim_sphere_distances: list = field(default_factory=lambda: [0.33, 0.42])
    aim_sphere_tilts_deg: list = field(default_factory=lambda: [0.0, 12.0, 24.0, 34.0])
    aim_sphere_azimuths: int = 8
    # Coverage stations visited before the adaptive walk: look-at viewpoints (the aim
    # distance, the aimed viewing direction plus coverage_tilts_deg from it at
    # coverage_azimuths azimuths) panned so the board centre lands at the image corners
    # and edge midpoints, coverage_image_fraction of the way from the principal point.
    # They are exempt from board_center_tol_px; 0 disables them.
    coverage_count: int = 0
    coverage_image_fraction: float = 0.5
    coverage_tilts_deg: list = field(default_factory=lambda: [30.0])
    coverage_azimuths: int = 4
    # Drop coverage stations that move any joint further than this from the aimed pose
    # (rad); 0 keeps every reachable one, including far base swings.
    coverage_max_joint_delta_rad: float = 0.0
    # Intrinsics-only sweep (kind=intrinsics with auto): the same look-at walk, but
    # the offsets reach far enough to push the board into the image corners, which
    # is where distortion is observable. Heights act as camera distances.
    intrinsics_offsets: list = field(
        default_factory=lambda: [0.0, 0.07, -0.07, 0.14, -0.14])
    intrinsics_distances: list = field(default_factory=lambda: [0.36, 0.46])
    # Fixed tilt added to every intrinsics station; 0 keeps the views frontal,
    # which is where the distortion sampling is cleanest.
    intrinsics_tilt_rad: float = 0.0
    speed_scale: float = 0.3
    # None follows the backend (Piper: host min-jerk stream; UR: controller moveJ). True forces the
    # controller planner: on Piper the sweep's 0.2 rad/s maps to its 5-6 % speed band, where the
    # firmware planner stick-slips and visibly shakes as it stops. False forces the host stream.
    use_native: bool | None = None
    sweep_joint_margin_rad: float = 0.05
    # Adaptive sweep: each station is drawn as a small step from the last pose whose
    # capture actually contained the board, so the wrist camera keeps it in view.
    sweep_step_rad: float = 0.12
    sweep_joint_weights: list = field(default_factory=lambda: [0.0, 0.25, 0.25, 1.0, 1.0, 1.0])
    # Re-anchoring turns the sweep into a random walk that drifts away from the aimed
    # pose: after 30 stations the board sat at grazing angles and the held-out views
    # failed at 3-6 px. Keep it off unless the board cannot stay in view otherwise.
    sweep_reanchor: bool = False
    # Same-side approach against joint backlash: each station is first reached at
    # q - approach_rad, then at q, so every joint arrives moving in the positive
    # direction. 0 disables it (stations are reached from wherever the last one was).
    approach_rad: float = 0.0
    safety_path: str = ''
    require_safety_envelope: bool = True
    # Board or end-effector tag target must be visible before any motion.
    require_initial_board: bool = True
    path_clearance_m: float = 0.01
    # Rigidly held object (board in the gripper): every point within this radius
    # of the TCP stays above its starting height minus ``held_object_drop_m``.
    held_object_radius_m: float = 0.0
    held_object_drop_m: float = 0.0
    # Exact shape instead of the radius bound: points (m) in the TCP frame, e.g. the corners
    # of a clamped flat board. The lowest of them may drop at most held_object_drop_m below
    # the lowest of them at the reference pose. Non-empty enables the check by itself.
    held_object_points_tool_m: list = field(default_factory=list)
    # Drag capture: the arm goes into freedrive and the operator moves it by hand; a view is
    # taken whenever the joints have stayed within drag_still_tol_rad for drag_still_s and the
    # pose differs from every captured one by at least drag_min_change_rad in some joint.
    # No key presses; Ctrl-C ends early and solves what was captured. drag_timeout_s bounds
    # the whole session. The Piper releases its gripper in freedrive, so a board for
    # eye_to_hand must be fixed to the flange some other way.
    drag: bool = False
    drag_still_s: float = 0.6
    drag_still_tol_rad: float = 0.003
    drag_min_change_rad: float = 0.06
    drag_timeout_s: float = 900.0
    # Joints where the drop allowance was given; empty means the run's start pose.
    held_object_reference_q: list = field(default_factory=list)
    # Clamp the gripper (N) after enabling and stop on width change. 0 disables.
    clamp_force_n: float = 0.0
    clamp_slip_m: float = 0.003
    # Capture only once board corners move less than this between frames (px).
    board_jitter_px: float = 0.0
    capture_timeout_s: float = 5.0
    quality_protocol: bool = False
    action: str = 'solve'
    frames_per_pose: int = 6
    verify_samples: int = 8
    verify_after: bool = False
    solution_path: str = ''
    intrinsics_mode: str = 'auto'
    # Verified calibration store whose intrinsics are the solve's baseline (the
    # ``factory`` candidate). Empty falls back to the camera driver's values.
    intrinsics_path: str = ''
