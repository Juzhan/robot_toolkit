"""Synthetic checks for the colour-object localizer; no camera or robot needed."""

import numpy as np
import pytest

from robot_toolkit.perception.color_object import (GREEN_HSV_RANGES, RED_HSV_RANGES,
                                                   footprint_yaw_rad, judge_in_box,
                                                   judge_stack, localize_color_object,
                                                   within_box)

# Roughly a D435 colour stream at 640x480; f = 600 keeps the numbers readable.
WIDTH, HEIGHT = 640, 480
K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])


def _red_frame(box=(300, 339, 220, 259), depth=0.6):
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    left, right, top, bottom = box
    rgb[top:bottom + 1, left:right + 1] = (200, 20, 20)
    depth_m = np.full((HEIGHT, WIDTH), depth, dtype=np.float32)
    return rgb, depth_m


def test_localizes_one_red_component_in_camera_and_world_frames():
    rgb, depth_m = _red_frame()
    result = localize_color_object(rgb, depth_m, K, np.eye(4))
    assert result['ok'] and result['reason'] == 'detected'
    assert result['pixels_used'] == 1600
    assert result['depth_m'] == pytest.approx(0.6)
    # A 40x40 patch centred on the optical axis, 0.6 m away.
    assert result['point_world_m'][0] == pytest.approx(0.0, abs=0.01)
    assert result['point_world_m'][1] == pytest.approx(0.0, abs=0.01)
    assert result['point_world_m'][2] == pytest.approx(0.6, abs=1e-6)
    # The spread is the visible extent: 95th percentile radius of a 40 px patch.
    assert result['spread_m'] == pytest.approx(0.028, abs=0.01)
    # 40 px at f 600 over 0.6 m is 4 cm across.
    assert result['aabb_size_m'][0] == pytest.approx(0.040, abs=0.005)


def test_applies_the_camera_to_world_transform():
    rgb, depth_m = _red_frame()
    transform = np.eye(4)
    transform[:3, 3] = [0.3, -0.2, 0.5]
    result = localize_color_object(rgb, depth_m, K, transform)
    assert result['point_world_m'] == pytest.approx([0.3, -0.2, 1.1], abs=0.02)


def test_rejects_missing_ambiguous_and_clipped_components():
    empty = localize_color_object(np.zeros((HEIGHT, WIDTH, 3), np.uint8),
                                  np.full((HEIGHT, WIDTH), 0.6, np.float32), K, np.eye(4))
    assert (empty['ok'], empty['reason']) == (False, 'no_color')

    rgb, depth_m = _red_frame()
    rgb[40:80, 40:80] = (200, 20, 20)
    two = localize_color_object(rgb, depth_m, K, np.eye(4))
    assert (two['ok'], two['reason']) == (False, 'ambiguous')
    assert two['components'] == 2

    clipped_rgb, clipped_depth = _red_frame(box=(0, 39, 220, 259))
    clipped = localize_color_object(clipped_rgb, clipped_depth, K, np.eye(4))
    assert (clipped['ok'], clipped['reason']) == (False, 'clipped')


def test_rejects_missing_depth_and_reports_mask_ranges():
    rgb, _ = _red_frame()
    blind = localize_color_object(rgb, np.zeros((HEIGHT, WIDTH), np.float32), K, np.eye(4))
    assert (blind['ok'], blind['reason']) == (False, 'no_depth')

    # The default red ranges cover both hue ends a saturated red can land on.
    assert len(RED_HSV_RANGES) == 2
    assert RED_HSV_RANGES[0][0][0] == 0 and RED_HSV_RANGES[1][1][0] == 179


def test_ignores_small_specks_but_keeps_the_largest_blob():
    rgb, depth_m = _red_frame()
    rgb[420:426, 40:58] = (210, 25, 25)      # 108-px reflection speck
    result = localize_color_object(rgb, depth_m, K, np.eye(4))
    assert result['ok'] and result['reason'] == 'detected'
    assert result['ignored_components'] == 1
    assert result['runner_up_ratio'] < 0.25
    assert result['area_px'] == 1600


def test_region_of_interest_rejects_background_objects_of_the_same_colour():
    rgb, depth_m = _red_frame()
    # A same-colour object 1.2 m away would otherwise win as a second component.
    rgb[10:60, 560:620] = (200, 20, 20)
    depth_m[10:60, 560:620] = 1.2
    without = localize_color_object(rgb, depth_m, K, np.eye(4))
    assert (without['ok'], without['reason']) == (False, 'ambiguous')

    picked = localize_color_object(rgb, depth_m, K, np.eye(4),
                                   roi_lower_m=[-0.10, -0.10, 0.30],
                                   roi_upper_m=[0.10, 0.10, 0.90])
    assert picked['ok'] and picked['area_px'] == 1600
    assert picked['point_world_m'] == pytest.approx([0.0, 0.0, 0.6], abs=0.02)

    missed = localize_color_object(rgb, depth_m, K, np.eye(4),
                                   roi_lower_m=[0.80, 0.80, 0.0],
                                   roi_upper_m=[0.90, 0.90, 0.30])
    assert (missed['ok'], missed['reason']) == (False, 'outside_roi')


def test_within_box_is_inclusive_and_tolerance_aware():
    assert within_box([0.1, 0.0, 0.2], [0.0, -0.1, 0.1], [0.2, 0.1, 0.3])
    assert not within_box([0.21, 0.0, 0.2], [0.0, -0.1, 0.1], [0.2, 0.1, 0.3])
    assert within_box([0.21, 0.0, 0.2], [0.0, -0.1, 0.1], [0.2, 0.1, 0.3],
                      tolerance_m=0.02)
    with pytest.raises(ValueError):
        within_box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])


def _estimate(**overrides):
    base = {'ok': True, 'reason': 'detected', 'point_world_m': [0.24, 0.02, 0.03],
            'spread_m': 0.04, 'depth_mad_m': 0.01, 'plane_ok': True}
    base.update(overrides)
    return base


def test_judge_in_box_is_tri_state_and_gates_noise():
    inside = judge_in_box(_estimate(), [0.20, -0.05, 0.0], [0.30, 0.10, 0.06])
    assert inside['decided'] and inside['success'] and inside['distance_m'] == 0.0

    outside = judge_in_box(_estimate(), [0.30, -0.05, 0.0], [0.40, 0.10, 0.06])
    assert outside['decided'] and not outside['success']
    assert outside['distance_m'] == pytest.approx(0.06, abs=1e-6)

    noisy = judge_in_box(_estimate(spread_m=0.2), [0.20, -0.05, 0.0], [0.30, 0.10, 0.06])
    assert (noisy['decided'], noisy['success'], noisy['reason']) == (False, None, 'quality_gate')
    assert noisy['gates'] == ['mask_spread']

    blind = judge_in_box({'ok': False, 'reason': 'no_color'},
                         [0.20, -0.05, 0.0], [0.30, 0.10, 0.06])
    assert (blind['decided'], blind['success'], blind['detail']) == (False, None, 'no_color')


def _stack_estimate(point, z_range):
    return {'ok': True, 'reason': 'detected', 'point_world_m': point,
            'spread_m': 0.04, 'depth_mad_m': 0.01, 'plane_ok': True,
            'robust_z_range_m': z_range}


def test_judge_stack_accepts_a_released_block_above_the_green_one():
    green = _stack_estimate([0.34, 0.09, 0.020], [0.000, 0.030])
    red = _stack_estimate([0.35, 0.10, 0.052], [0.031, 0.061])
    verdict = judge_stack(red, green)
    assert verdict['decided'] and verdict['success']
    assert verdict['reason'] == 'stacked'
    assert verdict['xy_distance_m'] == pytest.approx(0.0141, abs=1e-3)
    assert verdict['vertical_gap_m'] == pytest.approx(0.001, abs=1e-6)


def test_judge_stack_rejects_side_by_side_and_high_blocks():
    green = _stack_estimate([0.34, 0.09, 0.020], [0.000, 0.030])
    beside = judge_stack(_stack_estimate([0.44, 0.09, 0.020], [0.000, 0.030]), green)
    assert beside['decided'] and not beside['success']
    assert beside['xy_distance_m'] == pytest.approx(0.10, abs=1e-6)

    high = judge_stack(_stack_estimate([0.34, 0.09, 0.120], [0.100, 0.130]), green)
    assert high['decided'] and not high['success']
    assert high['vertical_gap_m'] == pytest.approx(0.07, abs=1e-6)

    missing = judge_stack(_stack_estimate([0.34, 0.09, 0.02], [0.0, 0.03]),
                          {'ok': False, 'reason': 'no_color'})
    assert (missing['decided'], missing['success'], missing['detail']) == (
        False, None, 'no_color')
    assert missing['object'] == 'green'


def _rotated_rectangle(yaw_deg, size=(0.030, 0.024), centre=(0.4, 0.1)):
    angle = np.radians(yaw_deg)
    grid_x, grid_y = np.meshgrid(np.linspace(-size[0] / 2, size[0] / 2, 24),
                                 np.linspace(-size[1] / 2, size[1] / 2, 24))
    local = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return local @ turn.T + np.asarray(centre, float)


def test_footprint_yaw_finds_the_rectangle_that_a_gripper_can_close_across():
    # A square repeats every 90 deg, so compare modulo a quarter turn.
    for yaw_deg in (0.0, 19.6, -30.0, 72.0):
        yaw, short, long, fill = footprint_yaw_rad(_rotated_rectangle(yaw_deg))
        assert yaw == pytest.approx(np.radians(yaw_deg), abs=np.radians(1.0)) or \
            abs(((np.degrees(yaw) - yaw_deg) % 90.0 + 45.0) % 90.0 - 45.0) <= 1.0
        assert -np.pi / 4 <= yaw < np.pi / 4
        assert 0.0 < short <= long
        assert (short, long) == pytest.approx((0.024, 0.030), abs=0.0015)
        # A filled rectangle covers essentially all of its own outline.
        assert fill > 0.9


def test_footprint_rejects_a_fragment_of_a_face():
    rectangle = _rotated_rectangle(0.0)
    # Keep one thin strip: a block behind the arm reads like this (14 x 43 mm measured),
    # and the angle it produces is meaningless.
    strip = rectangle[rectangle[:, 1] > np.median(rectangle[:, 1]) + 0.008]
    _, short, long, fill = footprint_yaw_rad(strip)
    # A fragment does not even fill the rectangle fitted to it (the fit tilts to hug the
    # sparse points) and it is strongly elongated; a whole face does neither.
    assert fill < 0.5
    assert short / long < 0.45
    whole = _rotated_rectangle(0.0)
    _, short, long, fill = footprint_yaw_rad(whole)
    assert fill > 0.9
    assert short / long > 0.7


def test_footprint_yaw_needs_a_real_outline():
    with pytest.raises(ValueError):
        footprint_yaw_rad(np.zeros((4, 2)))


def test_localizer_reports_the_footprint_heading_it_measured():
    rgb, depth_m = _red_frame()
    result = localize_color_object(rgb, depth_m, K, np.eye(4))
    assert result['ok']
    # An axis-aligned square pillar, so the heading is 0 or a quarter turn away from it.
    assert result['footprint_yaw_rad'] == pytest.approx(0.0, abs=np.radians(1.0))
    assert result['footprint_short_m'] == pytest.approx(result['footprint_long_m'],
                                                        abs=0.002)


def test_red_range_keeps_skin_and_brown_furniture_out():
    import cv2

    def hsv_rgb(hue, saturation, value):
        patch = np.uint8([[[hue, saturation, value]]])
        return tuple(int(v) for v in cv2.cvtColor(patch, cv2.COLOR_HSV2RGB)[0, 0])

    rgb, depth_m = _red_frame()
    # A hand and a brown desk both measure hue 8-12 at S 70-145; the red plastic block is
    # hue <= 3 at S >= 200. The wide band used to hand a forearm to the localiser.
    rgb[60:120, 60:120] = hsv_rgb(9, 78, 140)
    rgb[300:360, 400:460] = hsv_rgb(10, 130, 90)
    result = localize_color_object(rgb, depth_m, K, np.eye(4))
    assert result['ok'] and result['reason'] == 'detected'
    # Only the block is left: one 40x40 component, still centred on the optical axis.
    assert result['area_px'] == 1600
    assert result['point_world_m'][0] == pytest.approx(0.0, abs=0.01)


def test_top_face_normal_recovers_a_tilted_face_next_to_its_side():
    from robot_toolkit.perception.color_object import top_face_normal

    grid = np.stack(np.meshgrid(np.linspace(-0.02, 0.02, 30), np.linspace(-0.02, 0.02, 30)),
                    -1).reshape(-1, 2)
    tilt = np.radians(20.0)
    top = np.column_stack([grid[:, 0] * np.cos(tilt), grid[:, 1], 0.05 + grid[:, 0] * np.sin(tilt)])
    side = np.column_stack([np.full(300, 0.02 * np.cos(tilt)), np.linspace(-0.02, 0.02, 300),
                            np.linspace(0.01, 0.05, 300)])
    normal, fraction = top_face_normal(np.vstack([top, side]))
    assert np.degrees(np.arccos(normal[2])) == pytest.approx(20.0, abs=1.0)
    assert fraction > 0.6
