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
                        load balancer (NGINX, least_conn)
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
| Cache node crash | dropped from the ring; the replica serves; read repair on return | nothing | 0 errors, 108 repairs |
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
- Cache nodes are memory-only (no warm restart).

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
