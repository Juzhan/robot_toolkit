"""Hardware-free tests of the shared unattended calibration executor."""
from types import SimpleNamespace

import numpy as np
import pytest

from robot_toolkit.calibrate import auto
from robot_toolkit.calibrate.options import CalibrateOptions
from robot_toolkit.core.workspace_guard import held_object_slack


def fk(q):
    """Joint 1 lifts the TCP (m), joint 2 tilts it about world x (rad)."""
    q = np.asarray(q, float)
    return np.array([0.3, 0.0, 0.3 + q[1], q[2], 0.0, 0.0])


class Robot:
    def __init__(self, width=0.013, slip_at=None):
        self.q = np.zeros(3)
        self.moves, self.width, self.slip_at = [], width, slip_at
        self.forward_kinematics = fk

    def state(self):
        return SimpleNamespace(q=self.q.copy(), tcp=fk(self.q))

    def prepare_motion(self):
        return True

    def move_gripper(self, width, force=None):
        self.force = force

    @property
    def gripper_width(self):
        if self.slip_at is not None and len(self.moves) >= self.slip_at:
            return self.width + 0.01
        return self.width

    def move_j(self, q, speed=None, wait=True, use_native=True, timeout=None):
        self.moves.append((list(q), use_native))
        self.q = np.asarray(q, float)
        return True

    def stop_motion(self):
        self.stopped = True


class Camera:
    opened = True

    def snapshot(self):
        return SimpleNamespace(rgb=np.zeros((2, 2, 3), np.uint8), age=lambda: 0.0)

    def close(self):
        pass


def session():
    return SimpleNamespace(camera=Camera(), detector=SimpleNamespace(detect=lambda image: True))


def options(**kw):
    base = dict(quality_protocol=True, settle_s=0.0, min_samples=2, require_initial_board=True)
    base.update(kw)
    return CalibrateOptions(**base)


def run(stations, abort):
    return dict(source='test', stations=[dict(id=f's{i}', q_rad=q) for i, q in enumerate(stations)],
                start_q=None, abort_on_miss=abort, max_joint_error_rad=None)


def test_held_object_slack_with_board_corners_is_exact():
    corners = [[0, .15, -.3], [0, -.15, -.3]]
    start = np.zeros(3)
    target = [0, .03, .2]                    # lift 3 cm, tilt 0.2 rad about x
    exact = held_object_slack(fk, fk(start), start, target, 0.0, points_tool=corners)
    assert exact == pytest.approx(0.0, abs=1e-9)  # never below the corners' start height
    lowered = held_object_slack(fk, fk(start), start, [0, 0, .2], 0.0, points_tool=corners)
    lowest = min(.15 * np.sin(.2) * s - .3 * np.cos(.2) for s in (1, -1))
    assert lowered == pytest.approx(lowest + .3, abs=1e-6) and lowered < 0
    assert held_object_slack(fk, fk(start), start, target, np.hypot(.15, .3)) < -.03


def test_held_object_slack_covers_tilt_and_lift():
    start = np.zeros(3)
    assert held_object_slack(fk, fk(start), start, [0, .05, 0], .5) == pytest.approx(0.0)
    tilt = held_object_slack(fk, fk(start), start, [0, 0, .2], .5)
    assert tilt == pytest.approx(-.5 * 2 * np.sin(.1), abs=1e-6)
    assert held_object_slack(fk, fk(start), start, [0, .11, .2], .5) == pytest.approx(0.0)
    assert held_object_slack(fk, fk(start), start, [0, .09, .2], .5) < 0


def test_screen_rejects_lowering_held_object_and_chains_from_accepted():
    robot = Robot()
    cfg = options(held_object_radius_m=.5)
    poses = [[0, .02, 0], [0, .02, .2], [0, .12, .2]]
    accepted, reasons = auto.screen(robot, robot.state(), poses, cfg)
    assert accepted == [poses[0], poses[2]]
    assert reasons == [None, 'held_object_height', None]
    accepted, _ = auto.screen(robot, robot.state(), poses, options(held_object_radius_m=.5,
                                                                   held_object_drop_m=.2))
    assert accepted == poses


def test_fixed_height_reference_does_not_move_with_the_start_pose():
    robot = Robot()
    robot.q = np.array([0, -.03, 0])
    cfg = options(held_object_radius_m=.5, held_object_drop_m=.04, held_object_reference_q=[0, 0, 0])
    accepted, reasons = auto.screen(robot, robot.state(), [[0, -.035, 0], [0, -.045, 0]], cfg)
    assert reasons == [None, 'held_object_height']


def test_sweep_skips_missed_station_and_uses_host_interpolation(monkeypatch):
    captures = iter([{'board_jitter_px': .1}, None, {'board_jitter_px': .2}])
    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: next(captures))
    robot = Robot()
    views, failure = auto.run_stations(robot, Camera(), session(),
                                       options(held_object_radius_m=.5, clamp_force_n=2.0),
                                       run([[0, .01, 0], [0, .02, 0], [0, .03, 0]], False), 2)
    assert failure is None
    assert [v['view_id'] for v in views] == ['s0', 's2']
    assert [v['role'] for v in views] == ['train', 'train']
    assert robot.force == 2.0
    assert all(native is False for _, native in robot.moves)


def test_stations_are_approached_from_below(monkeypatch):
    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: {'board_jitter_px': .1})
    robot = Robot()
    robot.config = SimpleNamespace(limits_lower=[-1.0, -1.0, 0.0], limits_upper=[1.0] * 3)
    stations = [[0, .3, .5], [0, .1, .02]]
    views, failure = auto.run_stations(robot, Camera(), session(), options(approach_rad=.1),
                                       run(stations, False), 2)
    assert failure is None and len(views) == 2
    targets = [np.asarray(q) for q, _ in robot.moves]
    np.testing.assert_allclose(targets[0], [-.1, .2, .4])
    np.testing.assert_allclose(targets[1], stations[0])
    # Joint 3 cannot go below its limit plus the sweep margin; it stays at the target.
    np.testing.assert_allclose(targets[2], [-.1, 0.0, .02])
    np.testing.assert_allclose(targets[3], stations[1])


def test_plan_aborts_on_miss_and_slip_stops(monkeypatch):
    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: None)
    robot = Robot()
    views, failure = auto.run_stations(robot, Camera(), session(), options(),
                                       run([[0, .01, 0], [0, .02, 0]], True), 2)
    assert views == [] and 'aborted' in failure and len(robot.moves) == 1
    assert robot.moves[0][1] is None            # unset: the backend picks (Piper: host stream)
    robot = Robot()
    auto.run_stations(robot, Camera(), session(), options(use_native=True),
                      run([[0, .01, 0], [0, .02, 0]], True), 2)
    assert robot.moves[0][1] is True

    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: {'board_jitter_px': .1})
    robot = Robot(slip_at=2)
    views, failure = auto.run_stations(robot, Camera(), session(), options(clamp_force_n=2.0),
                                       run([[0, .01, 0], [0, .02, 0], [0, .03, 0]], False), 3)
    assert len(views) == 1 and 'slipping' in failure


def test_no_motion_without_visible_board():
    robot = Robot()
    blind = SimpleNamespace(camera=Camera(), detector=SimpleNamespace(detect=lambda image: None))
    monkey = auto._wait_board
    auto._wait_board = lambda camera, detector, timeout=8.0: False
    try:
        views, failure = auto.run_stations(robot, Camera(), blind, options(),
                                           run([[0, .01, 0]], False), 1)
    finally:
        auto._wait_board = monkey
    assert views == [] and 'nothing was moved' in failure and robot.moves == []


def test_sweep_poses_reproducible_and_keep_base_yaw():
    cfg = options(pose_count=5, pose_delta_rad=.3, pose_seed=7)
    a, b = auto.sweep_poses([0.1, 0.2, 0.3], cfg), auto.sweep_poses([0.1, 0.2, 0.3], cfg)
    assert a == b and len(a) == 5 and all(p[0] == 0.1 for p in a)


def test_walker_steps_from_the_last_good_pose_and_stays_in_limits():
    import numpy as np
    cfg = options(pose_count=40, pose_delta_rad=.4, pose_seed=3, sweep_step_rad=.12,
                  sweep_joint_weights=[0., .25, .25, 1., 1., 1.])
    start = [0.2, 1.0, -1.4, 1.5, 0.1, 0.0]          # j4 already near its 1.5533 limit
    bounds = (np.array([-2.6, 0., -2.96, -1.5533, -1.5533, -2.96]),
              np.array([2.6, 3.14, 0., 1.5533, 1.5533, 2.96]))
    walker = auto.SweepWalker(start, cfg, bounds)
    first = walker.next()
    assert np.max(np.abs(np.asarray(first['q_rad']) - start)) <= .12 + 1e-9
    assert first['q_rad'][0] == start[0]              # base yaw is kept
    walker.accept(first['q_rad'])
    second = walker.next()
    assert np.max(np.abs(np.asarray(second['q_rad']) - first['q_rad'])) <= .12 + 1e-9
    poses = [first['q_rad'], second['q_rad']]
    while (station := walker.next()) is not None:
        poses.append(station['q_rad'])
    arr = np.asarray(poses)
    assert walker.exhausted and len(poses) == cfg.pose_count
    assert np.all(arr >= bounds[0] + cfg.sweep_joint_margin_rad - 1e-9)
    assert np.all(arr <= bounds[1] - cfg.sweep_joint_margin_rad + 1e-9)
    assert np.all(np.abs(arr[:, 1:3] - np.asarray(start)[1:3]) <= .1 + 1e-9)


def test_held_out_views_are_spread_over_the_run():
    from robot_toolkit.calibrate.protocol import split_roles, verify_indices
    held = sorted(verify_indices(35, 8))
    assert len(held) == 8
    # A nearest-neighbour sweep ends in one corner of pose space; verifying on the
    # tail measured extrapolation. Every quarter of the run must contribute.
    assert all(any(q * 35 / 4 <= i < (q + 1) * 35 / 4 for i in held) for q in range(4))
    cfg = SimpleNamespace(verify_after=True, min_samples=27)
    views = [dict(index=i, role='verify' if i in held else 'train') for i in range(35)]
    train, heldout = split_roles(views, cfg)
    assert [v['index'] for v in heldout] == held and len(train) == 27
    # A run cut short cannot honour the roles; keep the old train-first split.
    train, heldout = split_roles(views[:30], cfg)
    assert len(train) == 27 and [v['index'] for v in heldout] == [27, 28, 29]


class _LookAtRobot:
    """IK is the identity on 6-vector poses, so stations carry the camera pose."""

    def __init__(self):
        self.q = np.zeros(6)

    def state(self):
        return SimpleNamespace(q=self.q.copy(), tcp=self.q.copy())

    def forward_kinematics(self, joints):
        return np.asarray(joints, float)

    def inverse_kinematics(self, pose, seed=None):
        return np.asarray(pose, float)[:6].copy()


def _camera_rolls(cfg):
    from robot_toolkit.core.mathutils import pose_to_matrix
    board = pose_to_matrix([0.30, 0.0, 0.05, np.pi, 0.0, 0.0])
    tcp_cam = pose_to_matrix([0.0, 0.0, 0.14, 0.0, 0.0, 0.0])
    rolls = []
    for station in auto.look_at_poses(_LookAtRobot(), cfg, board, tcp_cam):
        rotation = (pose_to_matrix(station['q_rad']) @ tcp_cam)[:3, :3]
        z_axis = rotation[:, 2]
        reference = board[:3, 0] - z_axis * (board[:3, 0] @ z_axis)
        reference /= np.linalg.norm(reference)
        rolls.append(np.degrees(np.arctan2(np.cross(reference, rotation[:, 0]) @ z_axis,
                                           reference @ rotation[:, 0])))
    return np.asarray(rolls)


def test_aim_grid_cycles_the_camera_roll():
    plain = _camera_rolls(CalibrateOptions())
    assert np.ptp(plain) < 1e-6                          # default: unchanged look-at grid
    rolled = _camera_rolls(CalibrateOptions(aim_grid_rolls_deg=[0, 30, -30]))
    assert set(np.round(rolled).astype(int)) == {0, 30, -30}


def test_aim_sphere_views_the_board_centre_from_each_tilt_and_distance():
    from robot_toolkit.core.mathutils import pose_to_matrix
    board = pose_to_matrix([0.30, 0.0, 0.05, np.pi, 0.0, 0.0])
    tcp_cam = pose_to_matrix([0.0, 0.0, 0.14, 0.0, 0.0, 0.0])
    cfg = CalibrateOptions(aim_sphere=True, aim_sphere_distances=[0.3, 0.4],
                           aim_sphere_tilts_deg=[0, 20], aim_sphere_azimuths=4)
    stations = auto.look_at_poses(_LookAtRobot(), cfg, board, tcp_cam, centre_xy=(0.0, 0.0))
    assert len(stations) == 2 * (1 + 4)
    centre = board[:3, 3]
    seen = set()
    for station in stations:
        camera = pose_to_matrix(station['q_rad']) @ tcp_cam
        ray = centre - camera[:3, 3]
        distance = np.linalg.norm(ray)
        # The optical axis points at the board centre, and the tilt is from the board normal.
        assert camera[:3, 2] @ ray / distance == pytest.approx(1.0, abs=1e-9)
        tilt = np.degrees(np.arccos(abs(ray[2]) / distance))
        seen.add((round(distance, 3), round(tilt)))
    assert seen == {(0.3, 0), (0.3, 20), (0.4, 0), (0.4, 20)}


def test_coverage_stations_put_the_board_centre_on_image_corners_and_edges():
    from robot_toolkit.core.mathutils import pose_to_matrix
    board = pose_to_matrix([0.30, 0.0, 0.05, np.pi, 0.0, 0.0])
    tcp_cam = pose_to_matrix([0.0, 0.0, 0.14, 0.0, 0.0, 0.0])
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    cfg = CalibrateOptions(coverage_image_fraction=0.5, coverage_tilts_deg=[30], coverage_azimuths=4)
    eyes, pixels = auto.coverage_aims(cfg, board, K, (640, 480), centre_xy=(0.0, 0.0))
    assert len(eyes) == 8 * 5 and len({(tuple(np.round(e, 6)), p) for e, p in zip(eyes, pixels)}) == 40
    stations = auto.look_at_poses(_LookAtRobot(), cfg, board, tcp_cam, centre_xy=(0.0, 0.0),
                                  eyes=eyes, pixels=pixels,
                                  intrinsics=K, limit=12, prefix='cover')
    assert len(stations) == 12 and all(s['coverage'] for s in stations)
    tilts, targets = set(), set()
    for station in stations:
        camera = pose_to_matrix(station['q_rad']) @ tcp_cam
        point = np.linalg.inv(camera) @ np.r_[board[:3, 3], 1.0]
        uv = (K @ (point[:3] / point[2]))[:2]
        np.testing.assert_allclose(uv, station['target_px'], atol=1e-6)
        ray = board[:3, 3] - camera[:3, 3]
        tilts.add(round(np.degrees(np.arccos(abs(ray[2]) / np.linalg.norm(ray)))))
        targets.add(tuple(np.round(station['target_px']).astype(int)))
    assert tilts == {0, 30}
    assert {(480, 360), (160, 120), (480, 240), (320, 120)} <= targets


def test_coverage_stations_run_first_and_skip_the_centre_tolerance(monkeypatch):
    def captured(session, **kwargs):
        # Coverage views see the board in a corner; walk views see it centred.
        corner = robot.q[1] > 0.5
        return {'board_jitter_px': .1,
                'image_points': [[600.0, 450.0]] if corner else [[320.0, 240.0]]}

    monkeypatch.setattr(auto, 'capture_station', captured)
    cam = Camera()
    cam.intrinsics = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    robot = Robot()
    cfg = options(board_center_tol_px=150, pose_count=20, sweep_step_rad=.05, pose_delta_rad=.1,
                  sweep_joint_weights=[0, 1, 1])
    coverage = [dict(id='cover_001', q_rad=[0, .6, 0], coverage=True),
                dict(id='cover_002', q_rad=[0, .7, 0], coverage=True)]
    plan = auto.sweep_stations(robot, cfg, robot.state(), 4, coverage=coverage)
    views, failure = auto.run_stations(robot, cam, SimpleNamespace(camera=cam, detector=SimpleNamespace(detect=lambda image: True)),
                                       cfg, plan, 4)
    assert failure is None and plan['source'] == 'coverage+sweep'
    ids = [v['view_id'] for v in views]
    assert ids[:2] == ['cover_001', 'cover_002'] and all(i.startswith('sweep_') for i in ids[2:])


def test_sweep_refuses_a_start_outside_the_safety_envelope():
    from robot_toolkit.safety.envelope import SafetyEnvelope

    robot = Robot()
    q = np.asarray(robot.state().q, float)
    envelope = SafetyEnvelope(q - 0.2, q + 0.2, -np.ones(6), np.ones(6))
    assert auto.sweep_stations(robot, options(), robot.state(), 4, envelope)['walker'] is not None
    narrow = SafetyEnvelope(q - 0.2, q + 0.2, -np.ones(6), np.ones(6))
    narrow.q_upper[2] = q[2] - 0.1                       # the wrist starts 0.1 rad past it
    with pytest.raises(auto.CalibrationError, match='outside the safety envelope.*j3'):
        auto.sweep_stations(robot, options(), robot.state(), 4, narrow)


def test_sweep_skips_a_station_that_would_lower_the_held_object(monkeypatch):
    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: {'board_jitter_px': .1})
    robot = Robot()
    cfg = options(held_object_radius_m=.5, held_object_drop_m=.01)
    stations = [[0, -.05, 0], [0, .02, .3], [0, .01, 0]]
    views, failure = auto.run_stations(robot, Camera(), session(), cfg, run(stations, False), 1)
    assert failure is None and [v['view_id'] for v in views] == ['s2']
    assert all(move[0][1] >= 0 for move in robot.moves)


class _Script:
    """Fake clock + joint script for the drag source: q(t) is piecewise constant."""

    def __init__(self, segments):
        self.t, self.segments = 0.0, segments    # [(until_s, q), ...]

    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += dt

    def state(self):
        for until, q in self.segments:
            if self.t < until:
                return SimpleNamespace(q=np.asarray(q, float), tcp=fk(q))
        return SimpleNamespace(q=np.asarray(self.segments[-1][1], float), tcp=fk(self.segments[-1][1]))


def test_drag_source_takes_each_held_pose_once():
    a, b = [0, .1, 0], [0, .3, 0]
    script = _Script([(.3, [0, 0, 0]), (.32, [0, .05, 0]), (3.0, a), (3.1, [0, .2, 0]), (9.0, b)])
    cfg = options(drag_still_s=.5, drag_still_tol_rad=.003, drag_min_change_rad=.06, drag_timeout_s=12)
    source = auto.DragSource(script, cfg, clock=script.clock, sleep=script.sleep)
    first = source.next()
    assert first['drag'] and np.allclose(first['q_rad'], a) and script.t < 1.5
    source.accept(first['q_rad'])
    second = source.next()                   # waits out the rest of pose a, then takes b
    assert np.allclose(second['q_rad'], b) and script.t > 3.0
    source.accept(second['q_rad'])
    assert source.next() is None             # b is held until the timeout: nothing new


def test_drag_capture_toggles_freedrive_and_never_commands_motion(monkeypatch):
    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: {'board_jitter_px': .1})

    class Dragged(Robot):
        def __init__(self):
            super().__init__()
            self.modes, self.prepared = [], 0
            self.script = _Script([(1.0, [0, .1, 0]), (2.0, [0, .3, 0]), (99, [0, .5, 0])])

        def state(self):
            return self.script.state()

        def freedrive(self, enabled):
            self.modes.append(enabled)
            return True

        def prepare_motion(self):
            self.prepared += 1
            return True

    robot = Dragged()
    cfg = options(drag=True, drag_still_s=.4, drag_timeout_s=20)
    plan = dict(source='drag', stations=[], walker=None,
                drag=auto.DragSource(robot, cfg, clock=robot.script.clock, sleep=robot.script.sleep),
                start_q=None, abort_on_miss=False, max_joint_error_rad=None)
    views, failure = auto.run_stations(robot, Camera(), session(), cfg, plan, 3)
    assert failure is None and len(views) == 3
    assert [round(v['target_q_rad'][1], 2) for v in views] == [.1, .3, .5]
    assert robot.modes == [True, False] and robot.prepared == 2 and robot.moves == []


def test_drag_keeps_the_captured_pose_and_drops_a_repeat(monkeypatch):
    # The first capture settles only after the operator has moved on to pose .3; the
    # station that then fires at .3 would repeat that view and must be dropped.
    captured = iter([[0, .3, 0], [0, .3, 0], [0, .5, 0]])
    monkeypatch.setattr(auto, 'capture_station',
                        lambda *a, **k: {'board_jitter_px': .1, 'actual_q_rad': next(captured)})

    class Dragged(Robot):
        def __init__(self):
            super().__init__()
            self.script = _Script([(1.0, [0, .1, 0]), (2.0, [0, .3, 0]), (99, [0, .5, 0])])

        def state(self):
            return self.script.state()

        def freedrive(self, enabled):
            return True

    robot = Dragged()
    cfg = options(drag=True, drag_still_s=.4, drag_timeout_s=20)
    plan = dict(source='drag', stations=[], walker=None,
                drag=auto.DragSource(robot, cfg, clock=robot.script.clock, sleep=robot.script.sleep),
                start_q=None, abort_on_miss=False, max_joint_error_rad=None)
    views, failure = auto.run_stations(robot, Camera(), session(), cfg, plan, 2)
    assert failure is None
    assert [v['target_q_rad'][1] for v in views] == [.3, .5]


def test_guard_refusal_skips_a_sweep_station_but_stops_a_fixed_plan(monkeypatch):
    from robot_toolkit.errors import SafetyViolation
    monkeypatch.setattr(auto, 'capture_station', lambda *a, **k: {'board_jitter_px': .1})

    class Guarded(Robot):
        def move_j(self, q, **kwargs):
            if q[1] == pytest.approx(.02):
                raise SafetyViolation('TCP outside workspace')
            return super().move_j(q, **kwargs)

    stations = [[0, .01, 0], [0, .02, 0], [0, .03, 0]]
    robot = Guarded()
    views, failure = auto.run_stations(robot, Camera(), session(), options(),
                                       run(stations, False), 2)
    assert failure is None and [v['view_id'] for v in views] == ['s0', 's2']
    views, failure = auto.run_stations(Guarded(), Camera(), session(), options(),
                                       run(stations, True), 2)
    assert 'outside workspace' in failure and len(views) == 1
