"""The standalone station client (stdlib + NumPy) against a served mock station."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.agent.remote import build_server

from .station_support import make_station

SOURCE = Path(__file__).resolve().parents[1] / 'agent' / 'station_client.py'


@pytest.fixture
def client():
    spec = importlib.util.spec_from_file_location('standalone_station_client', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    station = make_station()
    server = build_server(station, 'token')
    host, port = server.start('127.0.0.1', 0)
    remote = module.StationClient(f'http://{host}:{port}', token='token')
    yield module, remote, station
    remote.close()
    server.stop()
    station.close()


def test_the_file_needs_no_robot_toolkit_import():
    text = SOURCE.read_text(encoding='utf-8')
    assert not [line for line in text.splitlines()
                if line.startswith(('import ', 'from ')) and 'robot_toolkit' in line]


def test_standalone_client_observes_moves_and_reuses_one_connection(client):
    module, remote, _ = client
    assert remote.describe()['cameras']
    state = remote.read()
    connection = remote._connection
    frames = remote.capture(['scene'])
    assert frames['scene']['rgb'].dtype == np.uint8 and frames['scene']['depth_m'].dtype == np.float32
    assert remote._connection is connection                   # kept alive across calls
    target = np.asarray(state['T_world_control'], float).copy()
    target[0, 3] += 0.02
    receipt = remote.move_pose(target, gripper=0.0)
    assert receipt['accepted'] and receipt['outcome'] == 'completed'
    with pytest.raises(module.StationError) as refused:
        remote.servo_target(joints=state['q'])
    assert refused.value.kind == 'Rejected'
    remote.servo_start(rate_hz=50.0, max_speed_rad_s=0.5)
    sample = remote.servo_target(joints=remote.read()['q'])
    assert set(sample) >= {'q', 'position_m', 'tracking_rad', 'holding', 'active'} and sample['active']
    assert remote.servo_stop()['reason'] == 'stopped'
    assert 'predicates' in remote.task('catalogue')
