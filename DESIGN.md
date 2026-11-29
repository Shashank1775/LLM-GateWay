# Distributed LLM Gateway: how it works and why

## Summary

Apps that call large language models pay for every call, wait a second or more
for each answer, and break when the model provider has an outage. This project
is a gateway that sits between apps and model APIs and fixes all three as a
distributed system. It runs as several identical **stateless gateway** processes behind a load
balancer. They share a **semantic cache** that is **sharded** across cache nodes
with **consistent hashing** and **replicated** for failover. They coordinate
through Redis for two things only: a **global rate limiter** and **request
coalescing** leases. Backends are called with **retries, failover and circuit
breakers**. Every one of those parts was crashed on purpose in tests and
benchmarks, and clients saw zero errors.

---

## 1. Elevator pitches

**30 seconds.** "I built a distributed LLM gateway. Several gateway nodes share
a semantic cache that's sharded with consistent hashing and replicated, so a
cache node can crash without losing answers. A global rate limiter and request
coalescing run through Redis, so 50 identical questions turn into one model
call. On a replayed workload it answered about 79% of requests without calling
the model. In failure drills, killing a cache node, a gateway, the primary
model or Redis caused zero client errors."

**2 minutes.** Walk through the life of a request (section 3), then name the
three distributed-systems problems and how each is solved:
1. **Where does an answer live?** Consistent hashing places each namespace on a primary and a replica.
2. **What if a node dies?** Health checks drop it from the ring, the replica takes over, and read repair refills the node when it returns.
3. **How do independent gateways agree on shared limits and avoid duplicate work?** Atomic operations in Redis: a Lua token bucket and leases.

---

## 2. Architecture

```
                         clients (OpenAI SDK, curl, ...)
                                      |
          Go edge (bin/edge: same question -> same gateway)  or  NGINX (least_conn)
                 +--------------------+--------------------+
             gateway 1            gateway 2            gateway 3        stateless, identical
                 |   auth -> rate limit -> keys -> cache -> coalesce -> model
                 |
     +-----------+--- consistent-hash ring (128 virtual nodes each) ---+
     |                         |                                       |
  cache-a                   cache-b                                 cache-c
  (exact + FAISS per        (each namespace on a primary            in-memory,
   namespace, LRU, TTL)      + the next node as replica)            single-threaded
                 |
               Redis   coordination only: rate-limit buckets, coalescing leases
                 |
     model backends: primary -> fallback (retries, backoff, circuit breakers)
```

| Component | Holds state? | Scales by | If it dies |
|---|---|---|---|
| Gateway | No | adding gateways behind the LB | LB retries the request on another gateway |
| Cache node | Yes (answers, in memory) | adding nodes; the ring moves ~1/N of namespaces | replica serves; read repair refills it later |
| Redis | Tiny, short-lived (buckets, leases) | one instance (it only does coordination) | gateways fall back: local rate limits, no coalescing |
| Model backend | n/a | the provider's problem | circuit opens, traffic goes to the fallback |

**Why split it this way?** The gateways do the CPU work (auth, embedding,
routing), so making them stateless means you scale them by just adding more.
Shared data has to live somewhere; it lives in cache nodes, where it can be
partitioned. Redis is used only where several gateways must agree at the same
moment (a shared counter, a single owner). That is small, fast data, and losing
it costs efficiency, never correctness.

---

## 3. The life of one request

`POST /v1/chat/completions`, OpenAI-compatible, so any OpenAI SDK works by changing its base URL.

1. **Auth.** `Authorization: Bearer <key>` maps to a **tenant**. Unknown key: `401`.
2. **Rate limit.** One atomic Lua call in Redis checks the tenant's token
   bucket. Out of tokens: `429` with `Retry-After`.
3. **Cache keys.** The request becomes a **namespace** and an **exact key**
   (section 4). The last user message is embedded into a vector. Requests that
   must not be cached (tools, `n>1`, high temperature) skip steps 4 and 5.
4. **Cache lookup.** The ring gives `[primary, replica]` for the namespace. The
   gateway asks the primary: exact key first, then nearest neighbor with
   cosine ≥ threshold and the same numbers. Primary down or empty: ask the
   replica. A replica hit copies the entry back to the primary (read repair).
   A hit returns in milliseconds with `x-cache: hit-exact` or `hit-semantic`.
5. **Coalescing.** On a miss, check whether someone is already asking this
   exact question. On this gateway: wait on the in-memory future. On another
   gateway: try to take the Redis lease, and wait for the leader's result if
   someone else holds it.
6. **Model call.** The leader calls the highest-priority backend whose circuit
   is closed, with retries (exponential backoff with jitter) and failover.
7. **Respond, then store.** The client gets the answer. In the background, the
   answer is written to the primary and replica, published to waiting followers
   through Redis, and the lease is released.

Response headers tell you what happened: `x-cache` (`hit-exact`, `hit-semantic`,
`coalesced`, `miss`, `bypass`, `uncacheable`), `x-cache-similarity`,
`x-cache-node`, `x-backend`, `x-gateway`, `x-request-id`.

---

## 4. Cache keys: what must match before two questions share an answer

**Namespace** = hash of everything that must match **exactly**:
- **tenant**, so one customer never receives another's cached answer (isolation)
- **model** and **sampling parameters** (temperature, max_tokens, top_p, response_format)
- the **whole conversation before the last message** (system prompt + history)
- a **salt**: `cache_version | embedder name | embedding dimension`. Bumping
  `cache_version`, or changing the embedder, changes every namespace, so old
  vectors are never compared with new ones and old entries simply age out.

**Exact key** = hash(namespace + the normalized last user message). Normalizing
(lowercase, Unicode NFKC, collapsed whitespace) means "How do I X?" and
"how do I  x?" hit exactly.

Only the **last user message** is compared semantically. Comparing whole
conversations semantically would let a "yes" in one chat match a "yes" in a
totally different chat.

**Not cached:** tool or function calls, `n > 1`, a last message that isn't
from the user, and temperature above `max_cacheable_temperature` (default 1.0;
a missing temperature counts as OpenAI's default of 1.0).
`Cache-Control: no-cache` skips the lookup and coalescing (a fresh answer, still
stored). `no-store` skips storing.

Namespaces are also the **unit of sharding**. All of one namespace's entries sit
on the same node, so a semantic search only ever touches one node and one small
index.

---

## 5. The semantic cache

**Embedding.** The question becomes a unit-length vector, so cosine similarity
is just a dot product. Two providers:
- `sentence-transformers` / **all-MiniLM-L6-v2** (384 dimensions): a real
  semantic model; "How can I reverse a list in Python" lands near "Python:
  reverse a list".
- `hashing` (512 dimensions): words, character trigrams and word pairs,
  hashed with blake2b into signed buckets. No download and deterministic. It
  catches rewordings that share words but not synonyms. The tests and the
  benchmarks here use it because this environment couldn't download models.

Each gateway keeps a 20k-entry LRU of embeddings, so popular questions are
embedded once. The heavy model runs on a single worker thread so the event loop
never blocks.

**Lookup on a cache node:** exact dict first (cheapest and always right), then
the **4 nearest neighbors** in the namespace's FAISS index. Accept the first one
that clears the threshold, matches the number guard, and hasn't expired.

**The threshold is chosen with data, not guessed.** `bench/threshold_sweep.py`
takes labeled pairs (duplicate or not; Quora Question Pairs for real runs) and
prints precision and recall at every threshold. A wrong hit gives a user
someone else's answer, so pick the lowest threshold that keeps precision above
your target. With the hashing embedder on the synthetic pairs, 0.94 still had
14 false hits in 4,000 pairs, and 0.96 had none at the same recall, so the
benchmarks use 0.96.

**Number guard.** Embeddings barely notice numbers: "convert 5 km to miles" and
"convert 50 km to miles" are nearly identical vectors. A semantic hit is only
accepted when both questions contain exactly the same numbers. This came from a
bug found while testing: "question number 1" was answering "question number 10".

**Known weakness:** entity swaps. "Reverse a list in **Python**" vs "in
**Java**" share almost every word. The threshold is what protects against them,
and the benchmark measures it: 0 wrong answers across 272 semantic hits.
Stronger fixes would be a cross-encoder re-check for borderline scores, or
keyword guards for a domain's important entities.

**Why FAISS IndexFlatIP (exact search)?** Each namespace's index is small, and
exact search is a few dozen microseconds there. An approximate index (HNSW, IVF)
only pays off past roughly 100k entries per namespace. FAISS is pinned to
one OpenMP thread. Its default extra threads only spun and stole CPU, and that
cut semantic-mode throughput by about 20% until it was fixed.

**Eviction:** a global LRU per node (`max_entries`, default 200k), plus a TTL
(default 1 hour) checked on every read and swept every 30 s.

---

## 6. Sharding: consistent hashing

Every cache node is hashed onto a ring 128 times (**virtual nodes**). A namespace
is hashed onto the same ring. Walking clockwise, the first node is its
**primary** and the next *different* node is its **replica**.

**Why not `hash(key) % N`?** Changing N remaps almost everything, so every
cached answer would land on the "wrong" node and turn into a miss. With the
ring, only keys next to the changed node's points move.

| Measured (100k namespaces) | |
|---|---|
| Moved when adding a 4th node, consistent hashing | **28.5%** (ideal 25%) |
| Moved when adding a 4th node, `hash % N` | **75.3%** |
| Busiest node vs average, 1 virtual node each | 2.17x |
| Busiest node vs average, 128 virtual nodes each | 1.04x |

**Why virtual nodes?** With one point per node, the gaps between points are
random, so one node can own twice its share. Many points per node even out
the gaps.

**Stable hashing matters.** Python's built-in `hash()` is randomized per
process, so two gateways would place the same key differently. Everything goes
through blake2b instead. The ring is then a **pure function of the member
list**: every gateway computes the same placement independently, with no
coordination.

---

## 7. Replication, failure detection and read repair

**Replication factor 2.** Every write goes to the primary and the replica in
parallel. By default the writes are in the **background**, after the client
already has its answer, so cache writes never add latency. `write_mode: inline`
waits for them instead (read-your-writes, slightly slower misses).

**Failure detection, two signals:**
- **active:** every gateway calls `GET /health` on every cache node every second
- **passive:** a failed lookup or write counts as a failed check, so under traffic a crashed node is noticed immediately

A node leaves the ring after `fail_after = 2` failures in a row and rejoins
after `rise_after = 2` successes, so one flaky check can't make it flap.

**Promotion for free.** When the primary leaves the ring, the first node
clockwise from each of its keys is exactly the key's old replica, which already
holds the data. No data moves at the moment of failure.

**Read repair.** A restarted node comes back empty. Reads try it first, miss,
then hit the replica, and the gateway copies the entry back to the node in the
background. Hot entries heal themselves with no separate resync job. In the
crash drill, 108 entries were repaired this way.

**No consensus protocol, on purpose.** Each gateway decides membership on its
own, so for a second or two two gateways can disagree. For a *cache* the worst
case is a miss (one extra model call) or an entry written to an extra node,
never a wrong answer. Raft or Paxos would add complexity and latency for a
guarantee a cache doesn't need. Section 12 covers the consistency model.

---

## 8. Request coalescing ("single flight")

**Problem.** Fifty users ask the same brand-new question at once. All fifty miss
the cache, and without coalescing the model is called fifty times (a
"thundering herd"). That costs money and floods the backend's queue.

**Two levels:**
1. **In-process:** the first request for a key on a gateway creates a future;
   later duplicates on that gateway just await it. Only one request per gateway
   ever talks to Redis, however big the burst. (The first version polled Redis
   from every waiting request; a 500-request burst then overloaded the event
   loops.)
2. **Across gateways:** `SET lease:<key> <token> NX PX 3000`. `NX` makes this
   atomic: exactly one gateway wins.

**The leader** first checks `result:<key>`, in case a leader finished
milliseconds ago before its cache write landed. Then it calls the model, writes
`result:<key>` (kept 15 s), and deletes its lease with a **compare-and-delete**
Lua script (only if the lease still holds its token). That way a slow leader
whose lease expired can't delete a new leader's lease.

**Followers** poll `result:<key>` and the lease together in one `MULTI`
transaction, backing off from 20 ms to 100 ms. If the result is there, return
it. If the lease is gone with no result, the leader failed, so take over.

**Short, renewed leases.** The lease lasts 3 s, and the leader renews it every
1 s with a compare-and-`PEXPIRE` script. A slow model call keeps its lease; a
crashed leader stops renewing and its lease lapses within 3 s. *The failure
drill found this:* with the original single 30-second lease, killing a gateway
left followers on other gateways waiting 30 s. With 3 s leases, the requests
caught in the crash waited 3.7 s at p99 instead of 30.7 s.

**Measured:** 200 simultaneous requests (10 new questions × 20 copies) needed
200 model calls without coalescing and **10** with it, and p99 dropped from 3.6 s
to 1.8 s.

---

## 9. Global rate limiting

**The requirement:** "50 requests/s per API key" must hold across *all* gateways.
Otherwise adding gateways would quietly raise everyone's quota.

**Default: an exact token bucket in Redis.** One Lua script reads the bucket,
refills it for the elapsed time, takes a token or computes `Retry-After`, and
writes it back. Redis runs scripts atomically, so two gateways can never both
spend the last token. The script uses **Redis's own clock (`TIME`)**, so clock
differences between gateway machines don't matter. Cost: one Redis round trip
(about 1 ms) per request.

**Alternative: `local_sync`.** Each gateway counts locally and pushes its count
to Redis every 250 ms. That's faster, with no Redis call on the request path,
but between syncs a gateway can't see what the others admitted, so the cluster
overshoots the limit.

| Measured (limit 50/s, 200/s offered across 3 gateways) | admitted per second | limiter cost (p50) |
|---|---|---|
| Redis token bucket | 54.8 (the 50-request burst spread over 10 s) | 0.46 ms |
| local_sync, 250 ms | 89.4 | 0.01 ms |
| local_sync, 1 s | 142.9 | 0.01 ms |

That's the trade-off in numbers. An exact global limit costs about half a
millisecond per request; skipping that round trip lets 1.8-2.9x the limit through.

**When Redis is unreachable:** `on_redis_failure` chooses the behavior.
- `local_share` (default): each gateway enforces `limit / number_of_gateways` alone. It keeps serving and stays roughly right.
- `allow`: stop limiting (fail open).
- `deny`: reject everything (fail closed).

---

## 10. Calling model backends

- **Priority order with failover.** Each attempt goes to the highest-priority
  backend whose circuit is closed and that hasn't failed this request yet.
- **What gets retried:** connection errors, timeouts, `429`, `5xx`. A `4xx` is
  the client's fault, so it's returned immediately and doesn't count against
  the backend.
- **Backoff with full jitter:** sleep a random time between 0 and
  `50 ms × 2^attempt` (capped at 1 s). The randomness stops every gateway from
  retrying in lockstep and hammering a backend that's recovering. There's an
  overall deadline of 90 s.
- **Circuit breaker:** after 5 failures in a row, *open*: reject instantly for
  the cooldown instead of waiting on timeouts from something that's down. Then
  *half-open*: one trial request; success closes the circuit, failure reopens
  it. In the drill, the primary failed and the fallback answered 131 requests.
  After the fix, one trial call moved traffic back.
- **Streaming:** a stream can only be retried before its first byte reaches the
  client. After that, a failure ends the stream with an error event.

---

## 11. Redis is a dependency, so it's guarded too

Every Redis call goes through a circuit breaker with a 0.5 s socket timeout.
After a failure it opens for 1 s: calls fail instantly, rate limiting falls back
to `local_share`, and coalescing switches off (each gateway calls the model
itself). Answers stay correct; only efficiency drops. In the Redis-crash drill,
494 rate-limit decisions were made locally and clients saw no errors.

**A real lesson from testing:** after Redis restarts, every pooled connection
is dead. Each stale connection failed once and kept re-tripping the breaker. The
fix is to reconnect once on a broken connection before counting it as a failure.

---

## 12. Consistency model (the CAP answer)

During a partition, this system chooses **availability over consistency** (AP).
That's right for a cache: a missing or stale entry costs one extra model call.
What it guarantees:
- **Never another tenant's answer:** isolation comes from the namespace, which is deterministic, not from replication.
- **Never an answer to a different question,** within the measured precision of the threshold and number guard.
- **Eventual consistency between replicas:** writes go to both nodes. A failed write is fixed by read repair on the next read, and anything else ages out by TTL.
- **Bounded staleness:** TTL. Changes to the model or prompt change the namespace.

Rate limits are exact while Redis is up and approximate while it's down.
Coalescing is best-effort: in rare races two leaders can run (a lease lapses
during a long Redis stall), and the cost is one duplicate call.

---

## 13. Failure modes

| What fails | What happens | Client sees | Measured |
|---|---|---|---|
| Cache node crash | dropped from the ring; the replica serves; read repair on return (or WAL replay, section 18) | nothing | 0 errors, 108 repairs |
| Gateway crash | in-flight requests are retried on another gateway (`proxy_next_upstream non_idempotent`); its leases lapse in ≤3 s | a few requests wait up to 3 s | 0 errors, 14 retried |
| Primary model down | circuit opens; fallback model; a half-open trial on recovery | slightly different latency | 0 errors, 131 fallback answers |
| Redis crash | local rate limits; no coalescing | nothing | 0 errors, 494 local decisions |
| Slow cache node | 0.5 s timeout, then the replica | +0.5 s on that request | n/a |
| Every backend down | `503` after retries (circuits open, so it fails fast) | an error | n/a |

---

## 14. Decisions and trade-offs

| Decision | Why | Trade-off / alternative |
|---|---|---|
| Stateless gateways | scale and kill freely | shared state needs its own home (cache nodes, Redis) |
| Shard by namespace | isolation + a semantic search touches one node | a huge tenant could make a hot shard (replicate hot namespaces, or split by question) |
| Consistent hashing, 128 virtual nodes | ~1/N moves on a membership change; even load | a bit more memory for the ring than modulo |
| Replication factor 2 | survives one node at a time | 2x memory; RF 3 to survive two |
| Gossip-free, independent failure detectors | simple, no extra infrastructure | brief disagreement between gateways (fine for a cache) |
| Read repair instead of resync | heals hot data automatically | cold data on a restarted node stays missing until TTL |
| Background cache writes | misses don't wait on the cache | a repeat within milliseconds may miss (`inline` mode fixes it) |
| Exact match before semantic | cheapest, always correct | none |
| Threshold from a precision/recall sweep | wrong hits are the costliest bug | conservative thresholds miss some paraphrases |
| Number guard | embeddings ignore numbers | none for questions without numbers |
| Redis only for coordination | small, atomic, fast | a single Redis; HA would be Sentinel/Cluster |
| Lua token bucket with Redis `TIME` | exact and atomic, no clock skew | one round trip per request (local_sync is the faster, looser option) |
| Short, renewed leases | crashed leaders are detected in ≤3 s | renewal traffic (one call per second per in-flight leader) |
| Full-jitter backoff + breakers | avoid retry storms; fail fast | a little extra latency on retries |
| Per-request JSONL + Prometheus | debuggable and measurable | log volume |

---

## 15. Limitations and what I'd do next

**Limits of the measurements:**
- The benchmarks used mock model backends on a single 2-CPU machine with the
  hashing embedder. Relative comparisons hold; absolute numbers will differ on
  real hardware and models.
- The Docker/NGINX setup is written and the Compose file validates, but it
  wasn't run in my environment (no Docker daemon). The local process cluster
  is what's tested.

**Limits of the design:**
- Membership comes from a static config list. Next: discovery through
  Kubernetes DNS or etcd.
- Coalescing covers exact duplicates only, not simultaneous near-duplicates.
- Rate limits count requests, not tokens.
- Cache nodes are memory-only by default. The optional WAL (section 18) gives
  warm restarts, but its checkpoint pauses the node (about 1 s per 100k entries).

**Next steps:**
- an embedding service that batches requests from all gateways
- HNSW for large namespaces
- a cross-encoder re-check for borderline similarity scores
- hedged reads (ask primary and replica at once when latency matters)
- token-based limits

---

## 16. Questions you'll probably get (with answers)

**Why consistent hashing?** So adding or losing a cache node moves about 1/N of
the data instead of nearly all of it. Measured: 28.5% vs 75.3% when adding a
fourth node.

**What happens when a cache node dies?** Gateways notice within one health
interval, or immediately on a failed request. They drop it from the ring, and
its keys' replicas become primaries, already holding the data. When it returns
empty, read repair refills it from the replica.

**Sync or async replication?** Writes go to both replicas at once but in the
background, after the client has its answer. A failed replica write is repaired
on read. For a cache, losing a write only costs a future miss.

**How do you avoid serving a wrong cached answer?** Exact namespaces (tenant,
model, params, history), a threshold chosen from a precision/recall sweep, and
a number guard. Measured: 0 wrong answers in 272 semantic hits.

**How do you stop users seeing each other's data?** The tenant is part of the
namespace hash, and searches never leave a namespace. It's structural, not a
filter that could be forgotten.

**How do multiple gateways share one rate limit?** A token bucket in Redis,
updated by an atomic Lua script that uses Redis's clock. If Redis is down, each
gateway enforces its share of the limit locally.

**What if the coalescing leader crashes?** Its lease is short and only stays
alive while the leader renews it. Within 3 s the lease lapses, a follower sees
"lease gone, no result" and becomes the new leader.

**What's the CAP trade-off?** AP. Under a partition it keeps answering. Worst
case: a duplicate model call or a stale entry bounded by TTL, never another
tenant's data.

**Why not Redis for the cache too?** Semantic search needs a vector index next
to the data, and sharding it myself shows the distributed-systems work. In
production, Redis with vector search or a vector database would be reasonable.

**How would you scale to 10x?** Add gateways (stateless) and cache nodes (the
ring moves ~1/N). Batch embeddings. Use HNSW for big namespaces. Make Redis
highly available. Run on Kubernetes with autoscaling on CPU or queue depth.

**What broke while you were building it?** Three things, each found by a test or
benchmark:
- the 30 s lease left followers hanging after a gateway crash (fixed with short, renewed leases)
- stale Redis connections after a restart kept tripping the breaker (reconnect once)
- FAISS's OpenMP threads cost about 20% throughput (pinned to one thread)

---

## 17. The Go edge

**What it is.** One front-door process (`edge/`, built to `bin/edge`). Clients
send everything to `http://127.0.0.1:8000`; the edge forwards to a gateway,
retries on another if that gateway is dead, and streams the answer back.

**Why Go.** A proxy spends nearly all its time waiting on sockets. In Go each
connection is a plain blocking function on a goroutine (a few KB of stack),
and the runtime multiplexes them onto epoll/kqueue, so thousands of
concurrent streams cost little and the code reads top to bottom. `net/http`
is production grade, and the result is one static binary with no runtime to
install. It uses only the standard library.

**Why route by question.** Coalescing has two levels (section 8): copies on the
same gateway wait on an in-memory future; copies on *different* gateways each
take a Redis lease or poll for the leader's result. A round-robin load balancer
spreads 20 copies of a question over all 3 gateways, so all 3 talk to Redis.
The edge hashes the question and sends every copy to the same gateway, so the
whole burst is merged in that gateway's memory with one Redis lease.

**How it works.**
- *Route key:* sha256 (first 8 bytes) of the API key, the model, and each
  message's role and lowercased, whitespace-collapsed text. String content and
  `[{type, text}]` parts hash the same. It is deliberately only *close* to the
  gateway's cache key: no Unicode NFKC (not in Go's standard library) and no
  sampling params. A mismatch can't cause a wrong answer; two equal questions
  that land on different gateways are still merged by Redis coalescing, just
  with more round trips.
- *Ring:* 64 virtual nodes per gateway. `Order(key)` is the owner, then every
  other gateway clockwise. Health never rebuilds the ring; unhealthy gateways
  are moved to the back of the order. So a dead gateway's questions go to the
  next gateway clockwise and nobody else's move (tested: removing 1 of 3 moves
  only its ~34% of keys).
- *Policies:* `hash` (default; requests with nothing to hash fall back to round
  robin), `round_robin`, `least_conn` (fewest in-flight, ties rotated).
- *Streaming:* 32 KB reads, flushed after every read, so each SSE token leaves
  as soon as it arrives (tested: first event through the edge in 0.3 ms while
  the upstream was still sleeping).

**Failure behavior.**
- Retry only when a gateway gave *no* response (refused, reset, dial timeout),
  on up to 2 other gateways. Repeating an LLM request is safe (worst case one
  extra model call), the same trade NGINX's `proxy_next_upstream
  non_idempotent` makes.
- Never retry after headers reached the client. If a gateway dies mid-stream,
  the edge resets the client connection instead of ending the response
  cleanly, so a cut-off answer can't look complete.
- A gateway's 5xx is passed through: all gateways share the same backends,
  cache and Redis, so another gateway would fail the same way, and retrying
  multiplies load on something already failing.
- A client that hangs up cancels the gateway request (same context), and no
  retry follows.
- Health: `GET /health` on every gateway every 500 ms, in parallel; out after
  2 failures in a row, back after 2 passes. A *refused connection* on a real
  request takes a gateway out immediately (nothing is listening; the process
  is gone).
- All gateways failing gives `502` in the gateways' error shape
  (`"type": "edge_error"`).

**Trade-offs.**
- One more hop. It's a loopback/LAN hop plus a JSON parse of the body.
- Hash routing can be uneven: a single viral question all lands on one gateway.
  That is the point for a burst of identical misses (one model call), but a
  hot *cached* question then loads one gateway instead of three. `least_conn`
  is the policy for that workload.
- The edge itself is one process. In production you'd run two or more behind a
  TCP load balancer; they need no coordination, because the ring is a pure
  function of the gateway list.

**Measured.** Not yet on this machine: the cluster needs `redis-server`, which
wasn't installed here. `python -m bench.experiments edge` runs all three
measurements and adds them to `results/results.md`:
- burst through the edge: `hash` vs `round_robin` (model calls, Redis commands, p50/p99)
- gw-2 SIGKILLed for 15 s at 30 req/s: client errors, edge retries, p99 per phase
- latency the edge adds on 2,000 exact cache hits

The expected result is fewer Redis commands with `hash` and the same model
calls. If `hash` doesn't reduce Redis traffic, that belongs here too.

---

## 18. The C++ write-ahead log

**What it is.** `native/walstore/walstore.cpp`, a pybind11 extension
(`llmgw.native.walstore`) behind `cache_node.durability`. Off by default. When
on, every successful `put` is appended to a log, and a restarted cache node
replays it before it reports healthy, so it comes back with its entries
instead of empty.

**Why C++.** A storage engine needs exact control over the bytes on disk
(record layout, exactly when `write(2)` and `fsync` happen, what a torn tail
looks like) and no garbage-collector pause in the middle of an fsync or a
recovery. The Python side hands it opaque byte strings; the GIL is released
for all file IO and fsync. It uses only the C++ standard library, POSIX, and
pybind11 (header-only).

**Format.** Per node, `<dir>/<node id>/` holds `snapshot-<gen>.bin` (the full
state when generation *gen* began) and `wal-<gen>.log` (puts since then). Each
file starts with an 8-byte magic and the generation; every record is
`[u32 length][u32 crc32][payload]`, little-endian, with a table-driven CRC32
written in the file. A cache entry is `u32 header length + JSON {ns, k, q, g,
exp, r} + raw float32 vector`: the vector stays binary (2 KB at 512 dims,
not ~5 KB of JSON), and a record averages 2.6 KB.

**Only puts are logged.** Replaying puts in order reproduces everything else:
a later put for a key replaces the earlier one, evictions past `max_entries`
happen again, and each record carries its absolute expiry, so expired entries
are skipped at replay. `/admin/flush` writes an empty snapshot.

**Durability: process crash vs power loss.** `append()` is one `write(2)`
before it returns, so the record is in the OS page cache. If the *process*
is killed (SIGKILL, OOM, a bug), the kernel still holds those pages and writes
them out: **nothing is lost in any sync mode** (tested: a child appends 2,000
records with `sync: none`, is SIGKILLed, and all 2,000 come back). The sync
mode only matters when the *machine* loses power or the kernel crashes:
- `always`: fsync every append (on macOS `F_FULLFSYNC`, because plain fsync
  there stops at the drive's volatile cache).
- `interval` (default, 10 ms): a background thread fsyncs if anything was
  written. That's group commit: one fsync covers every append in the window.
  It fsyncs a `dup()` of the descriptor outside the lock, so appends don't wait
  for the disk.
- `none`: the OS flushes when it likes.

For a cache, losing the last 10 ms of entries on power loss costs a few extra
model calls, so `interval` is the default trade.

**Recovery.**
1. Take the newest snapshot that reads back clean, or else the newest log.
2. Read the snapshot, then that generation's log.
3. At the first short or checksum-failed record, stop and **truncate the file
   there**. That record is a torn write from a crash, and nothing after it can
   be trusted. (Header and payload go out in one `write`, so a crash leaves at
   most one partial record.)
4. Delete older generations and `*.tmp` files.
5. Reopen the log for appending.

**Checkpoint.** When the log passes `checkpoint_mb` (64 MB), and on clean
shutdown:
1. Write `snapshot-<gen+1>.tmp`, fsync it, rename it to `.bin`, fsync the
   directory.
2. Create `wal-<gen+1>.log`.
3. Switch appends to the new log and delete the old generation.

A crash at any point recovers to either the old generation or the new
snapshot, and both hold every entry. A half-written `.tmp` is ignored; a
renamed `.bin` was complete before its rename; a missing new log is created
empty. The mutex is held from start to switch, so no append can fall between
the snapshot and the new log. The snapshot is written least-recently-used
first, so a replay rebuilds the LRU order as of the last checkpoint.

**Trade-offs.**
- *Stale-but-real answers.* A node that comes back can serve an older answer
  for a question that was re-answered while it was down. Both are real model
  answers to that question, and the TTL bounds how stale it can be.
- *LRU order is approximate.* Hits since the last checkpoint aren't logged
  (logging reads would double the write traffic), so the restored LRU order is
  the order as of the last checkpoint plus puts since.
- *The checkpoint pauses the node.* It runs on the node's single event loop,
  because the snapshot must match the store exactly. It takes about **1.1 s at
  100k entries** (encode 0.43 s + write and fsync 0.64 s), and the node answers
  nothing during that time. At the default 64 MB threshold that happens roughly
  every 25k puts. The gateways' 0.5 s cache timeout sends lookups to the
  replica meanwhile, so clients see a slower answer, not an error. Fixes, in
  order of effort: write the snapshot from a consistent copy on a thread; fork
  and snapshot copy-on-write as Redis does; or incremental (per-namespace)
  checkpoints.
- *Recovery is dominated by Python.* At 100k entries C++ reads and verifies
  252 MB in 0.68 s (bytewise CRC ~370 MB/s; slicing-by-8 would be ~4x faster),
  but the Python rebuild (JSON decode, dicts, FAISS inserts) takes 1.2 s.
  Batch-adding vectors per namespace is the next speedup.

**Measured** (`results/wal.json`, this Mac, 2.6 KB records):

| sync mode | appends per s | p99 append | fsyncs |
|---|---|---|---|
| none | 115,285 | 12.5 us | 0 of 20,000 |
| interval (10 ms) | 89,538 | 12.8 us | 13 of 20,000 |
| always (F_FULLFSYNC) | 341 | 4.0 ms | 2,000 of 2,000 |

| entries | on disk | C++ read + verify | Python rebuild | checkpoint pause |
|---|---|---|---|---|
| 10,000 | 25 MB | 69 ms | 81 ms | 114 ms |
| 50,000 | 126 MB | 333 ms | 536 ms | 548 ms |
| 100,000 | 252 MB | 676 ms | 1,213 ms | 1,075 ms |

`always` is ~260x slower than `interval` for no gain against process crashes;
that's the clearest reason the default is `interval`.

The restart drill (`python -m bench.experiments wal_drill`, cache-b SIGKILLed
at 15 s, restarted at 30 s, durability off vs on) needs the full cluster and
hasn't been run on this machine yet. It writes
`results/timeline_cache_crash_wal.json` and a results.md section: read repairs
after the restart, share served from cache at 30–45 s, and how many entries
cache-b recovered and how fast.

---

## Glossary

- **Stateless service:** keeps nothing between requests; any instance can serve any request.
- **Sharding:** splitting data across nodes so each holds a part.
- **Consistent hashing:** placing keys and nodes on the same hash ring so membership changes move few keys.
- **Virtual nodes:** many ring positions per physical node, to even out load.
- **Replication factor:** how many nodes hold each piece of data.
- **Read repair:** fixing a stale or missing copy when a read notices it.
- **Circuit breaker:** stops calling something that keeps failing, then tests it with one request.
- **Exponential backoff with jitter:** retry waits that grow and are randomized, to avoid synchronized retry storms.
- **Lease:** a lock with an expiry time, so a crashed holder can't block others forever.
- **Single flight / request coalescing:** many identical concurrent requests share one execution.
- **Token bucket:** a rate limiter that refills at a steady rate and allows short bursts.
- **Cosine similarity:** how closely two vectors point the same way (1.0 = identical direction).
- **Precision / recall:** of the hits we served, how many were right / of the hits we could have served, how many we caught.
- **p50 / p99:** the latency that 50% / 99% of requests beat.
- **Write-ahead log (WAL):** an append-only file of changes, written before they're relied on, replayed after a crash.
- **Torn write:** a record only partly on disk because the crash came mid-write; detected by length and checksum.
- **Group commit:** one fsync covering many appends, trading a few ms of power-loss exposure for throughput.
- **Snapshot / checkpoint:** the full state written once, so recovery replays a snapshot plus a short log instead of all history.
