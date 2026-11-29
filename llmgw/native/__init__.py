"""Native (C++) extensions, built by `python scripts/build_native.py`.

walstore: the write-ahead log behind cache-node durability. It is optional:
nothing imports it unless cache_node.durability.enabled is set, so a checkout
without a C++ compiler still runs everything else.
"""
