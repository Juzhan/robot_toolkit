"""The combined URDF a station serves to its clients."""

import numpy as np
import pytest

from robot_toolkit.agent.remote import RemoteStation, build_server
from robot_toolkit.agent.station import Station
from robot_toolkit.agent.station_client import StationClient, model_joints, save_model
from robot_toolkit.gripper.robotiq import RobotiqConfig, RobotiqGripper
from robot_toolkit.robot.ur_rtde import UrRtdeRobot

from .station_support import make_station

yourdfpy = pytest.importorskip('yourdfpy')


@pytest.fixture
def station():
    station = Station.from_task('ur5e_agent', mock=True)
    station.gripper = RobotiqGripper(RobotiqConfig(backend='mock'))   # a mock task builds no 2F-85
    return station


def _pose(urdf, model, q, width, link):
    robot = yourdfpy.URDF.load(str(urdf))
    joints = model_joints(model, q, width)
    robot.update_cfg({name: value for name, value in joints.items() if name in robot.actuated_joint_names})
    return robot, robot.get_transform(link, 'world')


def test_the_downloaded_model_matches_the_stations_kinematics(station, tmp_path):
    station.T_world_base[:3, 3] = [0.1, -0.2, 0.3]
    server = build_server(station, 'secret')
    host, port = server.start()
    try:
        with StationClient(f'http://{host}:{port}', token='secret') as client:
            model = client.robot_model()
            urdf = client.save_model(tmp_path / 'a')
        remote = RemoteStation(f'http://{host}:{port}', token='secret')
        assert remote.save_model(tmp_path / 'b').read_text() == urdf.read_text()
        remote.close()
    finally:
        server.stop()
    q = [0.6, -2.1, 1.7, -1.4, -1.6, -0.2]
    robot, control = _pose(urdf, model, q, 0.04, model['frames']['control'])
    arm = UrRtdeRobot(station.robot.inner.config, mock=False)       # the real backend's kinematics
    np.testing.assert_allclose(control, station._control_from_tcp(arm.forward_kinematics(q)), atol=1e-6)
    camera = robot.get_transform(model['frames']['cameras']['wrist_camera'], model['frames']['tcp'])
    np.testing.assert_allclose(camera, station.calibrations['wrist_camera'].tcp_camera, atol=1e-6)


@pytest.mark.parametrize('width', [0.0, 0.03, 0.085])
def test_the_fingers_stand_at_the_measured_width(station, tmp_path, width):
    model = station.robot_model()
    urdf = save_model(model, station.model_file, tmp_path)
    robot, tool = _pose(urdf, model, np.zeros(6), width, 'tool0')
    tips = {}
    for side in ('left', 'right'):
        mesh = yourdfpy.URDF.load(str(urdf)).scene.geometry[f'gripper_meshes_{side}_finger_tip.stl']
        T = np.linalg.inv(tool) @ robot.get_transform(f'robotiq_85_{side}_finger_tip_link', 'world')
        tips[side] = mesh.vertices @ T[:3, :3].T + T[:3, 3]
    assert tips['left'][:, 0].min() - tips['right'][:, 0].max() == pytest.approx(width, abs=0.0015)
    if width == 0.0:                                                # touch test: 176.8 mm out of the flange
        assert tips['left'][:, 2].max() == pytest.approx(0.1768, abs=0.0015)


def test_only_listed_files_are_served_and_written(station, tmp_path):
    with pytest.raises(ValueError):
        station.model_file('../../pyproject.toml')
    model = {'urdf': '<robot/>', 'files': {'../escape.stl': {'sha256': ''}}}
    with pytest.raises(ValueError, match='leave'):
        save_model(model, lambda name: b'x', tmp_path / 'model')
    assert not (tmp_path / 'escape.stl').exists()


def test_a_robot_without_a_urdf_says_so():
    from robot_toolkit.errors import NotSupported

    station = make_station()
    with pytest.raises(NotSupported):
        station.robot_model()
    station.close()
