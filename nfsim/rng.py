"""Deterministic random streams.

Every stream is derived from the run seed plus a tuple of keys describing its
purpose, e.g. ``rng_for(seed, "subject", 3, "block", 1, 4)``. Using purpose
keys (rather than drawing from one shared generator) means that changing a
policy never shifts the noise a subject receives: block noise is common
across policies, which makes paired comparisons much tighter.
"""

from __future__ import annotations

import zlib

import numpy as np


def _key_to_int(key: object) -> int:
    if isinstance(key, (int, np.integer)):
        if key < 0:
            raise ValueError("negative keys are not supported")
        return int(key)
    return zlib.crc32(str(key).encode("utf-8"))


def seed_sequence(seed: int, *keys: object) -> np.random.SeedSequence:
    return np.random.SeedSequence(entropy=int(seed), spawn_key=tuple(_key_to_int(k) for k in keys))


def rng_for(seed: int, *keys: object) -> np.random.Generator:
    return np.random.default_rng(seed_sequence(seed, *keys))
