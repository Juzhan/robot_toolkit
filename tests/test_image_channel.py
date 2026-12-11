import os
import threading

import numpy as np

from robot_toolkit.camera.base import ThreadedCamera
from robot_toolkit.camera.shm import FrameReader, FrameRing


def ring_name():
    return f'rtk_test_{os.getpid()}_{threading.get_ident() % 10000}'


def test_reader_gets_the_newest_whole_frame_and_its_capture_time():
    ring = FrameRing(ring_name(), 4, 6, slots=3)
    reader = FrameReader(ring.name)
    try:
        assert reader.latest() is None and reader.shape == (4, 6, 3)
        for value in range(1, 6):           # wraps the 3-slot ring
            ring.write(np.full((4, 6, 3), value, np.uint8),
                       {'frame_number': 100 + value, 'capture_t': 10. + value, 'host_time': 20.})
        image, meta = reader.latest()
        assert np.all(image == 5) and meta == {'seq': 5, 'frame_number': 105, 'capture_t': 15.,
                                               'host_time': 20.}
        assert reader.latest(newer_than=5) is None
        image[...] = 0                      # a copy, not a view of the shared block
        assert np.all(reader.latest()[0] == 5)
        assert not ring.write(np.zeros((2, 2, 3), np.uint8)) and ring.skipped == 1
    finally:
        reader.close()
        ring.close()


def test_torn_slot_is_never_returned():
    ring = FrameRing(ring_name(), 2, 2, slots=2)
    reader = FrameReader(ring.name)
    try:
        ring.write(np.ones((2, 2, 3), np.uint8))
        meta, _ = ring._views(2 % ring.slots)
        meta[0] = 2                         # writer started seq 2 in its slot but not finished
        ring._header[6] = 2
        assert reader.latest() is None
    finally:
        reader.close()
        ring.close()


def test_camera_sinks_receive_frames_and_a_failing_sink_is_contained():
    camera = ThreadedCamera('wrist')
    seen = []
    camera.sinks += [lambda rgb, meta: seen.append(meta['frame_number']),
                     lambda rgb, meta: 1 / 0]
    camera._publish(np.zeros((2, 2, 3), np.uint8), None, {'frame_number': 7})
    assert seen == [7] and 'ZeroDivisionError' in camera.sink_error
    assert camera.read().rgb is not None


def test_station_mirrors_cameras_into_shared_memory():
    from .station_support import make_station

    station = make_station()
    camera = station.cameras['wrist']
    camera.sinks = []                       # MockCamera has no publisher thread; act as one
    try:
        channels = station._open_image_channels(ring_name())
        assert list(channels) == ['wrist']
        reader = FrameReader(channels['wrist']['name'])
        try:
            for sink in camera.sinks:
                sink(np.full((camera.height, camera.width, 3), 9, np.uint8),
                     {'frame_number': 3, 'capture_t': 1.5})
            image, meta = reader.latest()
            assert np.all(image == 9) and meta['capture_t'] == 1.5
        finally:
            reader.close()
    finally:
        station.close()
    assert station.image_channels() == {} and camera.sinks == []
