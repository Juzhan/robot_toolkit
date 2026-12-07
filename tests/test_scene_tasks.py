"""Declarative scene tasks: validation and three-valued goal evaluation (no devices)."""

import pytest

from robot_toolkit.agent import scene_tasks


def _block(x, y, bottom, top):
    return {'ok': True, 'point_world_m': [x, y, top], 'top_center_world_m': [x, y, top],
            'robust_z_range_m': [bottom, top], 'spread_m': 0.01, 'depth_mad_m': 0.001, 'plane_ok': True}


TOLERANCES = scene_tasks.DEFAULT_TOLERANCES
TOWER = {'all': [{'on': ['green', 'blue']}, {'on': ['red', 'green']}]}


def test_every_packaged_task_loads():
    names = scene_tasks.task_names()
    assert {'stack_red_on_green', 'stack_green_on_blue', 'stack_three_red_green_blue'} <= set(names)
    for name in names:
        task = scene_tasks.load_task(name)
        assert task['instruction'] and task['objects'] and task['goal']


@pytest.mark.parametrize('task, message', [
    ({'instruction': 'x', 'objects': {'a': {'query': 'a'}}, 'goal': {'on': ['a', 'b']}}, 'undeclared'),
    ({'instruction': 'x', 'objects': {'a': {'query': 'a'}, 'b': {'query': 'b'}},
      'goal': {'beside': ['a', 'b']}}, 'unknown goal operator'),
    ({'instruction': 'x', 'objects': {'a': {'query': 'a'}, 'b': {'query': 'b'}},
      'goal': {'near': ['a', 'b']}}, 'distance'),
    ({'instruction': 'x', 'objects': {'a': {'query': 'a'}},
      'goal': {'in_region': ['a', {'lower_m': [0.3, 0], 'upper_m': [0.2, 0.1]}]}}, 'lower < upper'),
    ({'instruction': 'x', 'objects': {'a': {}}, 'goal': {'not': {'on': ['a', 'a']}}}, 'query'),
    ({'instruction': '', 'objects': {'a': {'query': 'a'}}, 'goal': {'on': ['a', 'a']}}, 'instruction'),
])
def test_invalid_tasks_are_rejected(task, message):
    with pytest.raises(ValueError, match=message):
        scene_tasks.validate_task(task)


def test_unknown_task_names_list_the_available_ones():
    with pytest.raises(ValueError, match='available'):
        scene_tasks.load_task('stack_nothing')
    with pytest.raises(ValueError, match='invalid'):
        scene_tasks.load_task('../tasks/piper_agent')


def test_a_three_block_tower_is_judged_from_both_layers():
    blue, green, red = _block(0.3, 0.0, 0.0, 0.05), _block(0.305, 0.0, 0.05, 0.10), _block(0.31, 0.0, 0.10, 0.15)
    verdict = scene_tasks.evaluate(TOWER, {'red': red, 'green': green, 'blue': blue}, TOLERANCES)
    assert verdict['decided'] and verdict['success']
    off = _block(0.40, 0.0, 0.0, 0.05)        # red set down beside the tower
    verdict = scene_tasks.evaluate(TOWER, {'red': off, 'green': green, 'blue': blue}, TOLERANCES)
    assert verdict['decided'] and verdict['success'] is False
    assert [part['success'] for part in verdict['parts']] == [True, False]


def test_an_unseen_object_leaves_the_goal_undecided_unless_another_part_already_failed():
    blue, green = _block(0.3, 0.0, 0.0, 0.05), _block(0.305, 0.0, 0.05, 0.10)
    hidden = {'ok': False, 'reason': 'not_detected'}
    verdict = scene_tasks.evaluate(TOWER, {'red': hidden, 'green': green, 'blue': blue}, TOLERANCES)
    assert verdict['decided'] is False and verdict['success'] is None
    assert verdict['parts'][1]['object'] == 'red'
    apart = _block(0.5, 0.0, 0.0, 0.05)
    verdict = scene_tasks.evaluate(TOWER, {'red': hidden, 'green': apart, 'blue': blue}, TOLERANCES)
    assert verdict['decided'] and verdict['success'] is False
    negated = scene_tasks.evaluate({'not': {'on': ['red', 'green']}}, {'red': hidden, 'green': green}, TOLERANCES)
    assert negated['decided'] is False


class _Frame:
    t, rgb, depth_m, K, T_world_optical = 1.0, None, None, None, None


class _Station:
    def camera_for(self, role):
        return f'{role}_camera'

    def capture_fresh(self, names):
        return {names[0]: _Frame()}

    def workspace_bounds(self):
        return None


def test_a_hidden_support_is_measured_from_its_last_confident_anchor(monkeypatch):
    from robot_toolkit.perception import color_object

    red, green = _block(0.305, 0.0, 0.05, 0.10), _block(0.3, 0.0, 0.0, 0.05)
    monkeypatch.setattr(color_object, 'localize_scene', lambda *args, **kwargs: {'objects': {
        'red': red, 'green': {'ok': False, 'reason': 'not_detected'}, 'blue': {'ok': False}}})
    task = scene_tasks.load_task('stack_red_on_green')
    segment = lambda frame, camera, names: {}
    result = scene_tasks.goal_verdict(_Station(), task, segment)
    assert result['verdict']['decided'] is False
    result = scene_tasks.goal_verdict(_Station(), task, segment, anchors={'green': green})
    assert result['verdict']['success'] is True
    assert result['objects']['green']['reason'] == 'anchor_last_seen'


def test_locate_reports_the_footprint_orientation(monkeypatch):
    from robot_toolkit.perception import color_object

    red = dict(_block(0.3, 0.0, 0.0, 0.05), footprint_yaw_rad=0.3, footprint_short_m=0.05,
               footprint_long_m=0.05, footprint_fill=0.95)
    monkeypatch.setattr(color_object, 'localize_scene', lambda *args, **kwargs: {'objects': {
        'red': red, 'green': {'ok': False, 'reason': 'not_detected'}, 'blue': _block(0.4, 0.0, 0.0, 0.05)}})
    found = scene_tasks.locate(_Station(), scene_tasks.load_task('stack_red_on_green'),
                               lambda frame, camera, names: {})['objects']
    assert found['red']['footprint'] == {'yaw_rad': 0.3, 'short_m': 0.05, 'long_m': 0.05, 'fill': 0.95}
    assert 'footprint' not in found['blue'] and found['green'] == {'seen': False, 'reason': 'not_detected'}


def test_container_proximity_region_and_lift_predicates():
    bowl = {**_block(0.40, 0.00, 0.0, 0.06), 'spread_m': 0.12, 'footprint_long_m': 0.14}
    inside, outside = _block(0.42, 0.02, 0.01, 0.05), _block(0.55, 0.0, 0.0, 0.04)
    above = _block(0.40, 0.0, 0.07, 0.11)                     # resting on the rim, not in it
    region = {'lower_m': [0.3, -0.1], 'upper_m': [0.5, 0.1]}
    cases = [({'in': ['a', 'bowl']}, inside, True), ({'in': ['a', 'bowl']}, outside, False),
             ({'in': ['a', 'bowl']}, above, False), ({'near': ['a', 'bowl', 0.05]}, inside, True),
             ({'near': ['a', 'bowl', 0.05]}, outside, False), ({'in_region': ['a', region]}, inside, True),
             ({'in_region': ['a', region]}, outside, False), ({'lifted': ['a', 0.05]}, above, True),
             ({'lifted': ['a', 0.05]}, inside, False)]
    for goal, a, expected in cases:
        verdict = scene_tasks.evaluate(goal, {'a': a, 'bowl': bowl}, TOLERANCES)
        assert verdict['decided'] and verdict['success'] is expected, (goal, verdict)
    unseen = scene_tasks.evaluate({'in': ['a', 'bowl']}, {'a': {'ok': False}, 'bowl': bowl}, TOLERANCES)
    assert not unseen['decided'] and unseen['object'] == 'a'


def test_an_inline_task_is_validated_and_identified_by_its_content():
    task = {'instruction': 'put the red block near the blue one',
            'objects': {'red': {'query': 'red cube'}, 'blue': {'query': 'blue cube'}},
            'goal': {'near': ['red', 'blue', 0.06]}}
    identity, spec = scene_tasks.resolve_task(task)
    assert identity.startswith('inline-') and spec['goal'] == task['goal']
    assert scene_tasks.resolve_task(dict(task))[0] == identity
    assert scene_tasks.resolve_task({**task, 'instruction': 'other'})[0] != identity
    assert scene_tasks.resolve_task('stack_red_on_green')[0] == 'stack_red_on_green'
    with pytest.raises(ValueError, match='undeclared'):
        scene_tasks.resolve_task({**task, 'goal': {'near': ['red', 'green', 0.06]}})
    catalogue = scene_tasks.catalogue()
    assert {'on', 'in', 'near', 'in_region', 'lifted'} <= set(catalogue['predicates'])
    assert set(catalogue['objects']) >= {'red', 'green', 'blue'} and 'stack_red_on_green' in catalogue['tasks']
