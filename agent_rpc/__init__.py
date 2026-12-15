"""Agent-facing HTTP RPC transport: method registry, client and numpy-aware codec.

The served station (:mod:`robot_toolkit.agent.remote`) registers its methods on
:class:`RpcServer`; any robot or simulator can be exposed the same way.
"""

from .client import RpcClient, RpcError, make_client, parse_endpoint, wait_for_ready
from .server import HttpReply, RpcServer

__all__ = ['HttpReply', 'RpcClient', 'RpcError', 'RpcServer', 'make_client', 'parse_endpoint', 'wait_for_ready']
