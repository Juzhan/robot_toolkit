"""Agent-facing access to one robot station (see ``station.Station``)."""

from .options import AgentOptions
from .station import Receipt, Rejected, Station, StationFrame, StationState

__all__ = ['AgentOptions', 'Receipt', 'Rejected', 'RemoteStation', 'Station', 'StationFrame',
           'StationState']


def __getattr__(name):
    # Lazy, so ``python -m robot_toolkit.agent.remote`` does not import the module twice.
    if name == 'RemoteStation':
        from .remote import RemoteStation
        return RemoteStation
    raise AttributeError(name)
