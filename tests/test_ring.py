import random
import statistics

from llmgw.gateway.ring import HashRing


def keys(n=30_000, seed=0):
    rng = random.Random(seed)
    return [f"ns-{rng.getrandbits(64):x}" for _ in range(n)]


def test_same_placement_in_every_process():
    # Two rings built independently (like two gateways) must agree exactly.
    a = HashRing(["n1", "n2", "n3"], 128)
    b = HashRing(["n3", "n1", "n2"], 128)
    assert all(a.lookup(k, 2) == b.lookup(k, 2) for k in keys(2000))


def test_replicas_are_distinct_nodes():
    ring = HashRing(["n1", "n2", "n3"], 64)
    for k in keys(2000):
        placement = ring.lookup(k, 2)
        assert len(placement) == 2 and placement[0] != placement[1]


def test_virtual_nodes_balance_load():
    ring = HashRing(["n1", "n2", "n3"], 128)
    counts = {n: 0 for n in ring.nodes}
    for k in keys():
        counts[ring.lookup(k)[0]] += 1
    mean = statistics.mean(counts.values())
    assert max(abs(c - mean) / mean for c in counts.values()) < 0.10


def test_adding_a_node_moves_about_one_quarter():
    before = HashRing(["n1", "n2", "n3"], 128)
    after = HashRing(["n1", "n2", "n3", "n4"], 128)
    ks = keys()
    moved = sum(before.lookup(k)[0] != after.lookup(k)[0] for k in ks) / len(ks)
    assert 0.20 < moved < 0.30  # ideal is 1/4; hash(key) % N would move ~3/4
    # and everything that moved went to the new node
    assert all(after.lookup(k)[0] == "n4" for k in ks if before.lookup(k)[0] != after.lookup(k)[0])


def test_removing_primary_promotes_its_replica():
    ring = HashRing(["n1", "n2", "n3"], 128)
    ks = keys(5000)
    before = {k: ring.lookup(k, 2) for k in ks}
    ring.remove("n2")
    for k, (primary, replica) in before.items():
        if primary == "n2":
            assert ring.lookup(k)[0] == replica  # the data is already there
        else:
            assert ring.lookup(k)[0] == primary  # untouched


def test_lookup_never_returns_more_nodes_than_exist():
    ring = HashRing(["only"], 16)
    assert ring.lookup("x", 3) == ["only"]
    assert HashRing([], 16).lookup("x", 2) == []
