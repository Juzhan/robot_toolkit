"""The robot-station skill's CLI against a served mock station (no devices)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from robot_toolkit.agent.remote import build_server

from .station_support import make_station

SCRIPT = Path(__file__).resolve().parents[1] / 'skills' / 'robot-station' / 'scripts' / 'station_cli.py'


@pytest.fixture
def cli(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location('station_cli', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    station = make_station()
    server = build_server(station, 'token')
    host, port = server.start('127.0.0.1', 0)
    monkeypatch.setenv('ROBOT_STATION_URL', f'http://{host}:{port}')
    monkeypatch.setenv('ROBOT_STATION_TOKEN', 'token')

    def run(*argv):
        assert module.main(list(argv)) == 0
        return json.loads(capsys.readouterr().out)

    yield run, module, station
    server.stop()
    station.close()


def test_the_skill_cli_observes_moves_and_refuses_unconfirmed_motion(cli, tmp_path):
    run, module, station = cli
    assert run('describe')['cameras']
    start = run('state')['control_position_m']
    saved = run('capture', '--out', str(tmp_path))
    assert Path(saved['scene']['depth_m']).is_file() and np.asarray(saved['scene']['K']).shape == (3, 3)
    with pytest.raises(SystemExit, match='--yes'):
        module.main(['move', '--delta', '0.02', '0', '0'])
    receipt = run('move', '--delta', '0.02', '0', '0', '--gripper', 'close', '--yes')
    assert receipt['accepted'] and receipt['outcome'] == 'completed'
    assert receipt['state']['control_position_m'][0] == pytest.approx(start[0] + 0.02, abs=2e-3)
    assert station.gripper_command == 0.0
    assert 'predicates' in run('catalogue')
