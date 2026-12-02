# agent_rpc

Standalone HTTP RPC transport for agent-facing robot environments: a method
registry with one business lock (`RpcServer`), a client (`make_client`,
`wait_for_ready`) and a numpy-aware codec. The served station
(`robot_toolkit.agent.remote`) registers its `station.*` and `task.*` methods on
it; robot control itself always goes through `agent.Station`.

## Wire format

```
POST /call
{"method": "station.state", "args": [], "kwargs": {}, "session_id": null}

200 {"ok": true, "result": ...}
200 {"ok": false, "error": "...", "traceback": "..."}
```

Numpy arrays are tagged as
`{"__ndarray__": "<base64>", "dtype": "...", "shape": [...]}`; numpy scalars use
`{"__npscalar__": ..., "dtype": "..."}`. `healthz` and `shutdown` are always
available. Sessions and a bearer token are optional.

The server serializes all business calls with one lock: one environment is one
physical resource, so concurrent motion calls are never correct. Handlers
registered `unlocked` (stop, state reads) run beside a call in progress.

```python
from robot_toolkit.agent_rpc import RpcServer, make_client, wait_for_ready

server = RpcServer(token='secret')
server.register('demo.echo', lambda value: value, readonly=True)
host, port = server.start('127.0.0.1', 0)

client = make_client(f'http://{host}:{port}', token='secret')
wait_for_ready(client)
assert client.call('demo.echo', args=(1,)) == 1
```

## Tests

`tests/test_agent_rpc.py` covers codec round-trips, HTTP envelopes, errors and
sessions; `tests/test_agent_remote.py` covers the served station.
