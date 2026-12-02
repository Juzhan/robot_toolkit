"""Offline tests for the agent-facing HTTP RPC transport and codec."""

from __future__ import annotations

import numpy as np
import pytest

from robot_toolkit.agent_rpc import RpcError, RpcServer, make_client, wait_for_ready
from robot_toolkit.agent_rpc.codec import dumps, loads


def _served(**handlers):
    server = RpcServer()
    for name, handler in handlers.items():
        server.register(name, handler)
    host, port = server.start()
    client = make_client(f'http://{host}:{port}')
    wait_for_ready(client, timeout_s=5.0)
    return server, client


def test_codec_roundtrip_numpy_and_dataclasses():
    from robot_toolkit.gripper.base import GripperState

    value = {
        'image': np.arange(6, dtype=np.uint8).reshape(2, 3),
        'scalar': np.float32(1.5),
        'nested': [np.int32(2), {'x': np.array([1.0, 2.0])}],
        'gripper': GripperState(width=0.04, target=0.04),
    }
    restored = loads(dumps(value))
    assert restored['image'].dtype == np.uint8
    np.testing.assert_array_equal(restored['image'], value['image'])
    assert restored['scalar'] == np.float32(1.5)
    assert restored['nested'][0] == 2
    np.testing.assert_array_equal(restored['nested'][1]['x'], [1.0, 2.0])
    assert restored['gripper']['width'] == 0.04


def test_http_envelope_roundtrip_and_shutdown():
    moved = []

    def move(delta_xyz):
        moved.append(delta_xyz)
        return {'ok': True, 'applied': np.asarray(delta_xyz, dtype=np.float32)}

    server, client = _served(move=move, image=lambda: np.zeros((8, 8, 3), dtype=np.uint8))
    try:
        assert client.call('image').shape == (8, 8, 3)
        result = client.call('move', kwargs={'delta_xyz': [0.01, 0.0, 0.0]})
        np.testing.assert_allclose(result['applied'], [0.01, 0.0, 0.0])
        assert len(moved) == 1
    finally:
        client.close()
        server.stop()


def test_error_is_reported_as_rpc_error():
    def rejected():
        raise ValueError('motion rejected by test')

    server, client = _served(move=rejected)
    try:
        with pytest.raises(RpcError, match='motion rejected by test'):
            client.call('move')
    finally:
        client.close()
        server.stop()


def test_session_aware_client_registers_before_calls():
    server = RpcServer(enable_sessions=True)
    server.register('env.get_env_meta', lambda: {'robot': 'session'})
    host, port = server.start()
    plain = make_client(f'http://{host}:{port}')
    with pytest.raises(RpcError, match='session required'):
        plain.call('env.get_env_meta')
    aware = make_client(f'http://{host}:{port}', enable_sessions=True)
    wait_for_ready(aware, timeout_s=5.0)
    assert aware.call('env.get_env_meta')['robot'] == 'session'
    aware.close()
    server.stop()
