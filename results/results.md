# Results

Measured on the local cluster (every service a separate process) with mock model backends (~400 ms + 8 ms/token) and the hashing embedder (threshold 0.96). Re-run `python -m bench.experiments` on your own machine for your own numbers.

## Caching (3,000 requests, Zipf-popular questions, 48 concurrent clients)

| setup | model calls | served without the model | p50 | p95 | wrong answers |
|---|---|---|---|---|---|
| no cache | 3000 | 0.0% | 706 ms | 800 ms | 0 |
| exact only | 734 | 75.5% | 44 ms | 835 ms | 0 |
| exact + semantic | 640 | 78.7% | 65 ms | 863 ms | 0 |

## Coalescing (200 simultaneous requests: 10 new questions x 20 copies)

| coalescing | model calls | p50 | p99 |
|---|---|---|---|
| off | 200 | 2421 ms | 3592 ms |
| on | 10 | 1423 ms | 1848 ms |

## Failure drills (30 req/s; broken at 15 s, fixed at 30 s)

| scenario | client errors | p99 before | p99 during | p99 after | served from cache during | notes |
|---|---|---|---|---|---|---|
| cache node crash (cache-b) | 0 | 809 ms | 811 ms | 792 ms | 73% | 108 read repairs |
| gateway crash (gw-2) | 0 | 3747 ms | 813 ms | 798 ms | 73% | 14 requests retried on another gateway |
| primary model down | 0 | 802 ms | 827 ms | 803 ms | 73% | 131 answers from fallback model |
| redis crash | 0 | 800 ms | 810 ms | 791 ms | 73% | 494 rate-limit decisions made locally |

p99 is high for any request the model answers (~0.7 s); cache hits are ~7 ms at the median. The gateway-crash "p99 before" row includes requests still in flight at the crash: they waited up to 3 s for the dead gateway's coalescing lease to lapse (30.7 s with the original 30 s lease).

## Global rate limiting (limit 50/s, offered 200/s across 3 gateways)

| strategy | admitted per s | overshoot | limiter p50 | limiter p99 |
|---|---|---|---|---|
| redis token bucket | 54.8 | -0.2% | 0.455 ms | 2.868 ms |
| local_sync, 250 ms | 89.4 | +62.8% | 0.01 ms | 0.037 ms |
| local_sync, 1 s | 142.9 | +160.3% | 0.009 ms | 0.042 ms |

## Scaling out gateways (warm cache, 64 clients, 2-CPU machine)

| gateways | throughput | p50 | p99 |
|---|---|---|---|
| 1 gateway | 223.3 req/s | 196 ms | 1288 ms |
| 2 gateways | 195.1 req/s | 222 ms | 1468 ms |
| 3 gateways | 236.0 req/s | 193 ms | 1083 ms |

On 2 CPUs every process (gateways, cache nodes, Redis, the load generator) shares the same cores, so adding gateways can't add throughput here. Run it on a multi-core machine (or several machines) to see gateway scaling.

## Consistent hashing

| virtual nodes per node | busiest node vs average | quietest vs average |
|---|---|---|
| 1 | 2.17x | 0.25x |
| 8 | 1.23x | 0.77x |
| 32 | 1.27x | 0.85x |
| 128 | 1.04x | 0.92x |
| 256 | 1.00x | 1.00x |

Adding a 4th cache node moves **28.5%** of namespaces with the ring (ideal 25%) vs **75.3%** with `hash % N`.

## C++ write-ahead log (cache-node durability)

### Append cost (~2,633-byte records, the size of a real entry)

| sync mode | appends per s | p50 | p99 | fsyncs |
|---|---|---|---|---|
| none | 115,285 | 8.7 us | 12.5 us | 0 of 20,000 appends |
| interval | 89,538 | 8.8 us | 12.8 us | 13 of 20,000 appends |
| always | 341 | 2998.9 us | 3998.5 us | 2,000 of 2,000 appends |

### Recovery time and checkpoint pause

| entries | log size | C++ read + verify | Python rebuild | total | checkpoint pause |
|---|---|---|---|---|---|
| 10,000 | 25.2 MB | 69 ms | 81 ms | 150 ms | 114 ms |
| 50,000 | 125.9 MB | 333 ms | 536 ms | 869 ms | 548 ms |
| 100,000 | 251.9 MB | 676 ms | 1213 ms | 1888 ms | 1075 ms |
