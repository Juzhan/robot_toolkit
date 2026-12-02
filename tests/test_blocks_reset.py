"""Reset spreads blocks by pick and place only, retrying a missed grasp from a fresh look."""

from types import SimpleNamespace

import numpy as np
import pytest

from robot_toolkit.agent import blocks


def _block(x, y, top):
    return {'top_center_world_m': [x, y, top], 'robust_z_range_m': [0.0, top],
            'footprint_short_m': 0.04, 'footprint_long_m': 0.04}


class _Station:
    def __init__(self):
        self.width = blocks.GRIPPER_MAX_M

    def read(self):
        return SimpleNamespace(gripper_width=self.width)

    def workspace_bounds(self):
        return [0.0, -0.5, 0.0], [1.0, 0.5, 0.5]


@pytest.fixture
def scene(monkeypatch):
    # Red stacked on green, blue far apart.
    layout = {'red': (0.3, 0.0, 0.08), 'green': (0.3, 0.0, 0.04), 'blue': (0.5, 0.2, 0.04)}
    log = {'picks': [], 'misses': {'red': 1}}
    station = _Station()

    def pick(station_, args, block, start, name, neighbours=()):
        log['picks'].append(name)
        if log['misses'].get(name, 0):
            log['misses'][name] -= 1
            raise blocks.Refused('closed at 0.0 m: not gripping')
        return {'name': name}

    def place(station_, args, xy, surface_z, held, *, precise=True):
        layout[held['name']] = (*xy, 0.04)

    spots = iter([(0.6, -0.2), (0.15, 0.25)])
    monkeypatch.setattr(blocks, 'look_external',
                        lambda *a, **k: {n: _block(*layout[n]) for n in blocks.BLOCKS})
    monkeypatch.setattr(blocks, 'pick', pick)
    monkeypatch.setattr(blocks, 'place', place)
    monkeypatch.setattr(blocks, 'free_spot', lambda *a, **k: np.array(next(spots)))
    monkeypatch.setattr(blocks, 'move', lambda *a, **k: None)
    return station, log


def test_a_stack_is_picked_apart_top_down_and_a_missed_grasp_is_retried(scene):
    station, log = scene
    args = SimpleNamespace()
    assert blocks.spread(station, args, np.eye(4), np.eye(4)) == 0
    assert log['picks'] == ['red', 'red']           # the top block, again after one miss
    assert not hasattr(blocks, 'push_over')


def test_a_failure_while_possibly_holding_stops_the_reset(scene):
    station, log = scene
    station.width = 0.0                             # fingers closed: the block may be held
    with pytest.raises(blocks.Refused):
        blocks.spread(station, SimpleNamespace(), np.eye(4), np.eye(4))
    assert log['picks'] == ['red']


def test_a_block_that_keeps_failing_is_left_for_its_crowded_neighbour(scene):
    station, log = scene
    log['misses']['red'] = 5
    assert blocks.spread(station, SimpleNamespace(), np.eye(4), np.eye(4), attempts=2) == 0
    assert log['picks'] == ['red', 'red', 'green']  # the block below moves out instead


def test_the_reset_ends_unfinished_when_every_crowded_block_keeps_failing(scene):
    station, log = scene
    log['misses'].update(red=5, green=5)
    assert blocks.spread(station, SimpleNamespace(), np.eye(4), np.eye(4), attempts=2) == 1
    assert log['picks'] == ['red', 'red', 'green', 'green']


def test_a_reset_hands_over_at_the_station_home_or_stays_parked():
    homed = []
    station = SimpleNamespace(home_joints=[0.0] * 6,
                              home=lambda gripper=None: homed.append(gripper) or SimpleNamespace(accepted=True))
    blocks.hand_over(station)
    assert homed == [1.0]
    blocks.hand_over(SimpleNamespace(home_joints=None, home=lambda gripper=None: homed.append('moved')))
    assert homed == [1.0]
