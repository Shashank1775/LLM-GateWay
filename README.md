# llm-gateway

A distributed, OpenAI-compatible gateway for LLM APIs: stateless gateways, a
semantic cache sharded across cache nodes with consistent hashing and
replication, a global rate limiter and request coalescing through Redis, and
retries, failover and circuit breakers in front of the model backends.

Two optional native pieces sit around it:

- **`edge/` (Go):** the front door. It sends every copy of a question to the
  same gateway, so bursts are merged in memory. It also health-checks the
  gateways, retries on another one when one dies, and streams answers through.
- **`native/walstore/` (C++17, pybind11):** a write-ahead log and snapshots,
  so a crashed cache node restarts with its entries instead of empty.

How it all works and why: [DESIGN.md](DESIGN.md). Measured numbers:
[results/results.md](results/results.md).

## Requirements

- Python 3.10+, plus `redis-server` on `PATH` (the cluster and the e2e tests start their own)
- Go 1.21+ for the edge
- A C++17 compiler for the WAL (macOS: `xcode-select --install`; Debian/Ubuntu: `apt install g++`)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Build

```bash
python scripts/build_native.py            # bin/edge and llmgw/native/walstore
python scripts/build_native.py edge       # just the Go edge
python scripts/build_native.py walstore   # just the C++ WAL extension
```

`scripts/cluster.py` also builds whichever piece is missing when the config needs it.

## Run

```bash
python scripts/cluster.py up              # redis, 3 cache nodes, 2 mock models, 3 gateways, the edge
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Authorization: Bearer sk-demo' -H 'Content-Type: application/json' \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"What is a write-ahead log?"}]}'

python scripts/cluster.py status
python scripts/cluster.py kill gw-2       # SIGKILL: the edge retries elsewhere
python scripts/cluster.py start gw-2
python scripts/cluster.py down
```

Send traffic to the edge at `http://127.0.0.1:8000`. Its own endpoints are
`/edge/health`, `/edge/status` and `/edge/metrics` (Prometheus text). The
gateways are still reachable directly on 8001–8003.

Configuration is one file, [config.yaml](config.yaml); anything not set there
falls back to [llmgw/config.py](llmgw/config.py). The relevant switches:

```yaml
edge:
  enabled: true          # start bin/edge in front of the gateways
  policy: hash           # hash | round_robin | least_conn
cache_node:
  durability:
    enabled: false       # true: cache nodes keep a WAL under .cluster/data/<node>/
    sync: interval       # always | interval | none (matters only for power loss)
```

## Test

```bash
go vet ./edge/... && go test ./edge/...         # the edge (go.work at the root points at edge/)
pytest -q                                            # everything Python, incl. the WAL
```

The WAL tests skip themselves if the extension isn't built, and the e2e tests
need `redis-server`.

## Benchmarks

```bash
python -m bench.experiments                 # everything (~13 minutes)
python -m bench.experiments edge            # edge: burst routing, gateway crash, added latency
python -m bench.experiments wal             # WAL: append cost and recovery time (no cluster needed)
python -m bench.experiments wal_drill       # cache-node crash with the WAL off vs on
python -m bench.experiments report          # rebuild results/results.md from saved JSON
```
