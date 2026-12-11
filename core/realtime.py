"""Keep Python's cyclic garbage collector out of real-time loops.

A full collection pauses every thread of the process (25-50 ms measured by Flash
ALOHA in a 100 Hz recorder; it recurs at the same allocation counts). Processes
that stream commands or camera frames call ``pause_gc`` once streaming starts:
existing objects are frozen and automatic collection stays off. Cyclic garbage is
reclaimed only by ``collect_idle`` at points where nothing is streaming.
"""

from __future__ import annotations

import gc
import sys
import threading

_lock = threading.Lock()
_paused = False
_switch_interval = None
# While streaming, a thread holding the GIL in pure Python (e.g. an RPC computing FK)
# makes the servo thread wait up to the default 5 ms switch interval per hand-over.
STREAM_SWITCH_INTERVAL_S = 5e-4


def pause_gc() -> None:
    """Disable automatic collection for this process (idempotent, cheap to repeat).

    Also shortens the GIL switch interval until ``collect_idle(resume=True)``.
    """
    global _paused, _switch_interval
    with _lock:
        if not _paused:
            gc.freeze()        # constant time: no collection right before streaming
            _paused = True
            _switch_interval = sys.getswitchinterval()
            sys.setswitchinterval(min(_switch_interval, STREAM_SWITCH_INTERVAL_S))
        gc.disable()           # also undoes a library that re-enabled it


def collect_idle(resume: bool = False) -> int:
    """Collect cyclic garbage now (call only while nothing is streaming).

    With ``resume`` automatic collection and the GIL switch interval are restored.
    """
    global _paused, _switch_interval
    with _lock:
        gc.unfreeze()
        collected = gc.collect()
        if resume:
            _paused = False
            gc.enable()
            if _switch_interval is not None:
                sys.setswitchinterval(_switch_interval)
                _switch_interval = None
        else:
            gc.freeze()
        return collected


def gc_paused() -> bool:
    return _paused and not gc.isenabled()
