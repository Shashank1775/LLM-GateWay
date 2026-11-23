"""Consistent hashing with virtual nodes.

Each cache node is hashed onto a ring many times ("virtual nodes"). A namespace
is hashed onto the same ring; walking clockwise, the first node is its primary
and the next *different* node is its replica.

Why this instead of hash(key) % N:
* Adding or removing a node only moves the keys next to that node's points
  (about 1/N of them), instead of reshuffling almost everything.
* Virtual nodes spread each node's share across the ring, so load stays even.
* When a node dies, the first node clockwise from each of its keys is exactly
  the key's old replica, so the replica becomes the new primary with no data
  movement.

The ring is a pure function of the node list. Every gateway computes it on its
own and gets the same placement without talking to anyone.
"""
from __future__ import annotations

import bisect
from collections.abc import Iterable

from ..common.hashing import h64


class HashRing:
    def __init__(self, nodes: Iterable[str] = (), virtual_nodes: int = 128):
        self.virtual_nodes = virtual_nodes
        self._nodes: set[str] = set(nodes)
        self._points: list[int] = []
        self._owners: list[str] = []
        self._rebuild()

    def _rebuild(self) -> None:
        points = sorted(
            (h64(f"{node}#{i}"), node) for node in self._nodes for i in range(self.virtual_nodes)
        )
        self._points = [p for p, _ in points]
        self._owners = [n for _, n in points]

    @property
    def nodes(self) -> set[str]:
        return set(self._nodes)

    def add(self, node: str) -> None:
        if node not in self._nodes:
            self._nodes.add(node)
            self._rebuild()

    def remove(self, node: str) -> None:
        if node in self._nodes:
            self._nodes.discard(node)
            self._rebuild()

    def lookup(self, key: str, n: int = 1) -> list[str]:
        """[primary, replica, ...]: the first n distinct nodes clockwise from key."""
        if not self._points:
            return []
        n = min(n, len(self._nodes))
        i = bisect.bisect_right(self._points, h64(key)) % len(self._points)
        out: list[str] = []
        while len(out) < n:
            node = self._owners[i]
            if node not in out:
                out.append(node)
            i = (i + 1) % len(self._points)
        return out
