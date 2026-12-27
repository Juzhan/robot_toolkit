import json
import multiprocessing
import os
import threading

import numpy as np

from robot_toolkit.camera.depth_align import align_depth_to_color, run_aligner
from robot_toolkit.camera.shm import FrameReader, FrameRing


def calibration(depth_size=(16, 12), color_size=(16, 12), fx=40.0, fy=40.0,
                fx_color=None, fy_color=None, t=(0.0, 0.0, 0.0), distortion=None,
                depth_scale=0.001):
    dw, dh = depth_size
    cw, ch = color_size
    K_depth = [[fx, 0.0, (dw - 1) / 2.0], [0.0, fy, (dh - 1) / 2.0], [0.0, 0.0, 1.0]]
    K_color = [[fx if fx_color is None else fx_color, 0.0, (cw - 1) / 2.0],
               [0.0, fy if fy_color is None else fy_color, (ch - 1) / 2.0],
               [0.0, 0.0, 1.0]]
    T = np.eye(4)
    T[:3, 3] = t
    return {'K_depth': K_depth, 'K_color': K_color, 'T_color_depth': T.tolist(),
            'depth_scale': depth_scale, 'depth_size': [dw, dh], 'color_size': [cw, ch],
            'distortion_color': list(distortion or [0.0] * 5),
            'distortion_depth': [0.0] * 5}


def ring_name(tag='d'):
    return f'rtk_depth_{tag}_{os.getpid()}_{threading.get_ident() % 10000}'


def test_identity_calibration_returns_input_millimetres_and_zero_stays_zero():
    cal = calibration()
    raw = np.full((12, 16), 1500, np.uint16)
    raw[3:6, 4:9] = 750
    raw[0, 0] = 0
    raw[10, 15] = 0
    aligned = align_depth_to_color(raw, cal)
    assert aligned.shape == raw.shape and aligned.dtype == np.uint16
    assert np.array_equal(aligned, raw)


def test_pure_x_translation_shifts_the_flat_plane_by_fx_t_over_z():
    cal = calibration(t=(0.08, 0.0, 0.0))     # fx * t / z = 40 * 0.08 / 1.0 = 3.2 px
    raw = np.full((12, 16), 1000, np.uint16)
    aligned = align_depth_to_color(raw, cal)
    shift = int(round(40.0 * 0.08 / 1.0))
    assert np.all(aligned[:, shift:] == 1000)
    assert np.all(aligned[:, :shift] == 0)
    # integer shift for exact pixel mapping
    cal = calibration(t=(0.1, 0.0, 0.0))      # 40 * 0.1 / 1.0 = 4 px
    aligned = align_depth_to_color(raw, cal)
    assert np.array_equal(aligned[:, 4:], raw[:, :-4])
    assert np.all(aligned[:, :4] == 0)


def test_near_patch_wins_where_near_and_far_project_to_the_same_pixels():
    # 4 depth pixels per colour pixel: depth 32x24 -> colour 16x12
    cal = calibration(depth_size=(32, 24), color_size=(16, 12), fx=40.0, fy=40.0,
                      fx_color=20.0, fy_color=20.0)
    raw = np.full((24, 32), 2000, np.uint16)
    raw[10:14, 12:16] = 500
    raw[20:24, 28:32] = 0
    aligned = align_depth_to_color(raw, cal)
    assert aligned.shape == (12, 16)
    assert np.any(aligned == 500) and np.any(aligned == 2000)
    # every colour pixel touched by the near patch must report the near depth,
    # even where surrounding far depth pixels project to the same colour pixel.
    ys, xs = np.nonzero(aligned == 500)
    assert len(ys) > 0
    assert np.all(aligned[np.ix_(np.unique(ys), np.unique(xs))] == 500)
    assert np.all(aligned[10:12, 14:16] == 0)      # zero depth region stays zero


def test_distortion_changes_projection_only_when_nonzero():
    raw = np.full((24, 32), 1000, np.uint16)
    plain = align_depth_to_color(raw, calibration(depth_size=(32, 24), color_size=(32, 24)))
    warped = align_depth_to_color(raw, calibration(depth_size=(32, 24), color_size=(32, 24),
                                                   distortion=[0.4, 0.0, 0.0, 0.0, 0.0]))
    assert warped.shape == plain.shape
    assert not np.array_equal(warped, plain)


def test_spawned_run_aligner_between_two_rings():
    cal = calibration(t=(0.1, 0.0, 0.0))
    raw_ring = FrameRing(ring_name('raw'), 12, 16, channels=1, dtype=np.uint16)
    aligned_ring = FrameRing(ring_name('aligned'), 12, 16, channels=1, dtype=np.uint16)
    reader = FrameReader(aligned_ring.name)
    stop = multiprocessing.get_context('spawn').Event()
    process = multiprocessing.get_context('spawn').Process(
        target=run_aligner, args=(raw_ring.name, aligned_ring.name, cal, stop), daemon=True)
    try:
        process.start()
        raw = np.full((12, 16), 1000, np.uint16)
        raw[2, 3] = 0
        meta = {'frame_number': 7, 'capture_t': 1.5, 'host_time': 2.5}
        assert raw_ring.write(raw, meta)
        frame = reader.wait(0, timeout=15.0)
        assert frame is not None
        aligned, got_meta = frame
        expected = align_depth_to_color(raw, cal)
        assert aligned.shape == (12, 16) and aligned.dtype == np.uint16
        assert np.array_equal(aligned, expected)
        assert got_meta['frame_number'] == 7 and got_meta['capture_t'] == 1.5
        assert json.dumps(cal)                      # calibration stays JSON-serialisable
    finally:
        stop.set()
        process.join(timeout=5.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2.0)
        reader.close()
        raw_ring.close()
        aligned_ring.close()
