# Build spec: a Go edge proxy and a C++ write-ahead log for llm-gateway

Put this file at the root of the `llm-gateway` repo. It adds two components, each in the language a real
system would use for that job:

1. **`edge/` (Go):** the front door. Clients send everything to one address. The edge sends every copy of
   the same question to the same gateway, so bursts get merged in that gateway's memory instead of
   through Redis. It also health-checks the gateways, retries on another gateway when one dies, and
   streams answers through as they arrive.
2. **`native/walstore` (C++17, pybind11):** a write-ahead log and snapshots for the cache nodes. Today a
   node that crashes comes back empty and has to be refilled by read repair. With the log, it comes back
   with its cached answers.

## Ground rules

- Read `README.md`, `DESIGN.md`, `config.yaml`, `llmgw/config.py`, `scripts/cluster.py`,
  `llmgw/cache_node/store.py`, `llmgw/cache_node/app.py`, `bench/experiments.py`, `bench/loadgen.py` and
  `bench/timeline.py` before writing code. Match the existing style: short modules, and comments that
  explain *why*, written so I can explain every decision in an interview.
- **Keep everything local.** Do not add a git remote, push, or publish anything.
- The existing tests must keep passing (`pytest -q`). Gateway behavior must not change; both new pieces
  are opt-in through config.
- The Go code uses only the standard library. The C++ code uses only the standard library plus
  pybind11 (header-only). No other dependencies.
- Report benchmark numbers honestly. If something doesn't help, say so in the results and in DESIGN.md.
- Work milestone by milestone (bottom of this file). After each one, run the tests, show me the output
  and a short summary, then wait for my go-ahead.

---

## Part 1: Go edge proxy (`edge/`)

### Layout

```
edge/go.mod        module llmgw/edge, go 1.24 (or whatever Go is installed)
edge/main.go       flags, server, graceful shutdown on SIGINT/SIGTERM
edge/ring.go       consistent-hash ring over the gateways
edge/key.go        "same question" route key
edge/proxy.go      Gateway, Config, Proxy: routing, forwarding, retries, streaming, health checks
edge/metrics.go    Prometheus text metrics, written by hand
edge/edge_test.go  tests
```

Build output goes to `bin/edge` (add `bin/` to `.gitignore`).

### Flags

`-listen 127.0.0.1:8000`, `-gateways gw-1=http://127.0.0.1:8001,gw-2=...`,
`-policy hash|round_robin|least_conn` (default `hash`), `-retries 2`, `-vnodes 64`,
`-health-interval 500ms`, `-fail-after 2`, `-rise-after 2`.

### Behavior

- **Route key:** applies to `POST .../chat/completions`. Parse `model` and `messages` from the body.
  Message `content` can be a string or a list of `{type, text}` parts. Hash this with sha256 and take the
  first 8 bytes: the API key (from `Authorization: Bearer` or `x-api-key`), the model, and every message's
  role plus its lowercased, whitespace-collapsed text. It only needs to be close to the gateway's cache
  key, not identical. If two equal questions get different keys, Redis coalescing still merges them,
  just with more round trips. Document that.
- **Ring:** each gateway gets `vnodes` points at `hash64(id + "#" + i)`. `Order(key)` returns every
  gateway once: the owner first, then the rest clockwise. Removing a gateway moves only the keys it
  owned.
- **Policies:**
  - `hash` uses the ring order. Requests with no question to hash fall back to round robin.
  - `round_robin` rotates through the gateways.
  - `least_conn` sorts by in-flight requests, breaking ties by rotation.
  - In every policy, healthy gateways come first and unhealthy ones stay at the end as a last resort.
- **Forwarding:**
  - Read the body once (cap 8 MB, return 413 over that) so the same bytes can be retried.
  - Copy headers minus hop-by-hop ones and append `X-Forwarded-For`.
  - Use a shared `http.Transport`: 500 ms dial timeout, keep-alives on, 120 s response-header timeout,
    compression off.
- **Retries:**
  - Only when a gateway gave no response at all (transport error before headers), up to `-retries`
    other gateways.
  - Never retry once headers have been sent to the client.
  - Pass gateway 5xx responses through unchanged; the gateways share backends, so another one won't do
    better.
  - If the client disconnects, stop and don't retry.
  - If every gateway fails, return 502 in the gateways' error shape:
    `{"error":{"message":...,"type":"edge_error"}}`.
- **Health:**
  - Every interval, check `GET /health` on all gateways in parallel.
  - Take a gateway out after `fail-after` consecutive failures. Put it back after `rise-after`
    consecutive passes.
  - A refused connection on a proxied request takes the gateway out immediately (the process is gone).
    Other request errors count toward `fail-after`.
  - Log every state change.
- **Streaming:** copy the response in 32 KB reads and flush after each, so server-sent-event tokens
  are never held back.
- **Response headers added:** `X-Edge-Gateway`, `X-Edge-Attempts`, `X-Edge-Route`.
- **Endpoints:**
  - `/edge/health` (ok plus how many gateways are up)
  - `/edge/status` (JSON: policy and each gateway's up state and in-flight count)
  - `/edge/metrics`, Prometheus text:
    - `edge_requests_total{gateway,code}`
    - `edge_upstream_errors_total{gateway}`
    - `edge_retries_total`, `edge_client_gone_total`, `edge_midstream_errors_total`
    - `edge_gateway_up{gateway}`, `edge_inflight{gateway}`
    - `edge_request_seconds` histogram

### Go tests (`go test ./...` must pass, and `go vet` must be clean)

1. The ring returns each gateway exactly once, in a stable order for the same key.
2. Removing one of 3 gateways moves only that gateway's keys (check 10,000 keys). It should own roughly
   a third of them.
3. The route key ignores case and spacing, treats both content shapes the same, and differs across API
   keys and models. Non-JSON input gets no key.
4. With `hash`: 30 questions × 5 copies each. Every copy of a question lands on the same gateway, and
   the 30 questions spread over at least 2 gateways.
5. Dead gateway (closed `httptest` server): every request still gets 200, none are answered by the
   dead one, it gets taken out, and retries > 0.
6. All gateways down returns 502.
7. Streaming: an upstream sends one SSE event, sleeps 300 ms, then sends another. The client reads the
   first event in under 200 ms through the edge.
8. Health checks: one failed check keeps the gateway in, two take it out, one pass keeps it out, two
   bring it back.

---

## Part 2: C++ write-ahead log (`native/walstore/`)

### Files on disk (one directory per cache node: `<durability.dir>/<node_id>/`)

- `wal-<gen>.log` and `snapshot-<gen>.bin`. Each starts with an 8-byte magic (`LGWAL001` or `LGSNP001`)
  plus the generation as a u64.
- Every record, in both kinds of file: `[u32 length][u32 crc32(payload)][payload]`, little-endian. Use
  table-based CRC32 (IEEE) written in the file itself; no zlib.

### Python API (pybind11 module `llmgw.native.walstore`)

```python
wal = walstore.Wal(dir, sync="interval", sync_interval_ms=10)   # sync: "always" | "interval" | "none"
records: list[bytes] = wal.recover()   # newest snapshot's records, then its log's records
wal.append(payload: bytes)             # one write(2) per record, before it returns
wal.sync()                             # fsync now
wal.checkpoint(records: list[bytes])   # snapshot the given live state and start a fresh log
wal.stats() -> dict                    # appends, bytes, syncs, generation, log_bytes, recovered_records,
                                       # torn_bytes_dropped, last_recovery_ms, last_checkpoint_ms
wal.close()
```

- **Sync modes:**
  - `always` fsyncs every append. On macOS use `fcntl(F_FULLFSYNC)`, since plain fsync doesn't reach the
    disk there.
  - `interval` runs a background thread that fsyncs every N ms if anything was written (group commit).
  - `none` leaves flushing to the OS.
  - Document the key point: in **all** modes a killed process loses nothing, because `write(2)` already
    put the bytes in the OS page cache. The modes only differ for power loss or kernel crashes. This is a
    cache, so losing the last few milliseconds of entries on power loss is an acceptable trade.
- **Recovery:**
  1. Pick the highest generation that has a complete snapshot. If none exists, use the highest log
     generation, or start at 0.
  2. Read the snapshot, then that generation's log, record by record.
  3. At the first short or checksum-failed record, stop, **truncate the file there**, and count the
     dropped bytes. That record is a torn write from a crash.
  4. Delete older generations and any `*.tmp` files.
  5. Open the log for appending.
- **Checkpoint:**
  1. Write `snapshot-<gen+1>.tmp`, fsync it, rename it to `.bin`, then fsync the directory.
  2. Create `wal-<gen+1>.log` and fsync the directory again.
  3. Switch appends to the new log, then delete the old log and snapshot.
  4. A crash at any step must recover to a consistent state. Explain why in comments.
- **Concurrency:** a mutex around file state. Release the GIL during file IO and fsync. Stop the sync
  thread cleanly on `close()` and in the destructor.
- **Build:** `scripts/build_native.py` builds `bin/edge` (`go build`) and the extension with
  `pybind11.setup_helpers` (`Pybind11Extension`, C++17, -O2) into `llmgw/native/`. It must work on Linux
  and macOS. Add `pybind11` to `requirements.txt` and `llmgw/native/__init__.py`.

### Cache node integration

- **`llmgw/config.py` DEFAULTS:** add `cache_node.durability = {enabled: false, dir: ".cluster/data",
  sync: "interval", sync_interval_ms: 10, checkpoint_mb: 64}`.
- **`llmgw/cache_node/durable.py`, `Journal`:**
  - Encodes an entry as `u32 header_len + JSON header {ns, k, q, g, exp, r} + raw float32 vector bytes`.
  - `recover(store)`: replays records with logging switched off. It skips entries whose `exp` has
    passed, and returns `{recovered, skipped_expired, recovery_ms}`.
  - `log_put(entry)` appends; when `log_bytes` passes `checkpoint_mb`, it checkpoints all live entries.
  - `close()` checkpoints on a clean shutdown.
- **`Store`:** add an optional `journal` attribute, called after a successful `put()`. Also add an
  optional `expires_at=` argument to `put()` so a replay restores the original expiry. Only puts are
  logged:
  - Replacements are handled by replaying in order.
  - LRU evictions happen again naturally during replay.
  - Expiry is checked at replay time.
- **`app.py`:** if durability is enabled, recover before serving, attach the journal, and close it on
  shutdown. Add the durability stats to `/stats`. If it's enabled but the extension isn't built, exit
  with a clear message telling the user to run `scripts/build_native.py`.
- **Document these trade-offs in DESIGN.md:**
  - A node that comes back can serve an older answer for a question that was re-answered while it was
    down. Both are real model answers, and the TTL bounds how stale it can be.
  - The LRU order isn't persisted.
  - A checkpoint blocks the node's event loop while it runs; measure for how long.

### Tests (`tests/test_walstore.py`, `tests/test_durable.py`)

- Append then recover returns the same records, in order.
- Torn tail: cut the log mid-record. Recovery returns the good prefix, truncates the file, and reports
  the dropped bytes. New appends after that recover correctly.
- Flip one byte in a middle record: recovery stops before it.
- Checkpoint, then more appends: recovery returns the snapshot records followed by the new log records.
  A leftover `.tmp` snapshot is ignored and deleted.
- A child process appends N records, prints "done", and is SIGKILLed. Recovering finds exactly N.
- Journal plus Store: put entries with vectors, then a fresh Store recovers them. Exact **and** semantic
  lookups hit, and expired entries are skipped.

---

## Part 3: Wiring it into the cluster

- **`config.yaml`:** add `edge: {enabled: true, listen: 127.0.0.1:8000, policy: hash, retries: 2,
  health_interval_ms: 500, fail_after: 2, rise_after: 2}`. Mirror it in DEFAULTS with `enabled: false`.
  Add `cache_node.durability` with `enabled: false`, so the published results stay reproducible.
- **`scripts/cluster.py`:**
  - Add an `edge` process spec: `bin/edge` with flags built from the config. Its `-gateways` list must
    match the gateways actually started (`up --gateways N`). Health URL: `/edge/health`.
  - Start it after the gateways are healthy.
  - Add an `edge_url()` helper, and include the edge in `status`.
  - If `bin/edge` or the extension is missing, build it via `scripts/build_native.py`, or fail with a
    clear message if Go or a compiler isn't installed.
- **`bench/experiments.py` `cluster_with`:** point `cache_node.durability.dir` at `<workdir>/data` so each
  experiment starts clean.

---

## Part 4: Experiments (save JSON in `results/` and add sections to `results.md` via `report`)

**`exp_edge`:**

1. **Burst:** 200 requests at once (10 new questions × 20 copies), the same items as `exp_coalescing`,
   sent through the edge. Run it once with `policy: hash` and once with `round_robin`. Report:
   - model calls (backend `/stats`)
   - **Redis commands used by the burst**: diff of `INFO commandstats` before and after
   - p50 and p99 latency
   - the `x-cache` outcome counts and errors

   Expected: hash routing keeps each question on one gateway, so followers wait in memory instead of
   polling Redis. Fewer Redis commands and lower follower latency, same model calls. Report whatever
   actually happens.
2. **Gateway crash through the edge:** 30 req/s for 45 s through the edge only. SIGKILL gw-2 at 15 s and
   restart it at 30 s. Report:
   - errors (target: 0)
   - `edge_retries_total`
   - p99 before, during and after the crash
3. **Overhead:** warm the cache, then send 2,000 exact-hit requests at concurrency 8. Run once straight
   to the gateways and once through the edge, and report the added p50 and p99.

**`exp_wal`:**

1. **Append throughput:** append about 2 KB records (the size of a real entry) in each sync mode.
   Report appends per second and p99 append latency.
2. **Recovery time:** 10k, 50k and 100k entries. Time the C++ `recover()` and the Python rebuild
   (decode plus index insert) separately.
3. **Restart drill:** run the `bench/timeline.py` scenario with durability off and then on. Report:
   - read repairs after the restart
   - share served from cache in the 30–45 s window
   - entries cache-b recovered, and its recovery time

   Save as `results/timeline_cache_crash_wal.json`.

---

## Part 5: Docs

- **README:** how to build (`python scripts/build_native.py`), run (`python scripts/cluster.py up`, then
  send traffic to `http://127.0.0.1:8000`), and test (`go test ./edge/...`, `pytest -q`).
- **DESIGN.md:** two new sections, "The Go edge" and "The C++ write-ahead log". Each covers:
  - why this language for this job (goroutines and cheap concurrent connections for a network proxy;
    memory-layout control and no GC pauses for a storage engine)
  - how it works
  - its failure behavior and trade-offs
  - the measured numbers

## Milestones (stop after each one, show test output, and wait for my OK)

1. Go edge plus its tests.
2. Edge wiring in config and cluster, plus `exp_edge`.
3. C++ `walstore` plus the build script plus `tests/test_walstore.py`.
4. `Journal` and cache-node integration plus `tests/test_durable.py`.
5. `exp_wal` plus the timeline run with the WAL on.
6. Docs, `results.md`, and a full run: `go vet`, `go test`, `pytest -q`.

**Done means:** all tests pass, both experiments write real numbers to `results/`, README and DESIGN.md
explain both components, and nothing has left this machine.
