"""Policy registry."""

from __future__ import annotations

import numpy as np

from ..config import Config
from .base import ConstantPolicy, Policy

POLICY_NAMES = ("constant", "fixed", "auto70", "random", "oracle", "bo", "bo_flat", "random_penalty")


def make_policy(name: str, cfg: Config, rng: np.random.Generator, **kw) -> Policy:
    if name == "constant":
        return ConstantPolicy(cfg, rng, **kw)
    if name == "fixed":
        from .baselines import FixedThreshold

        return FixedThreshold(cfg, rng)
    if name == "auto70":
        from .baselines import Auto70

        return Auto70(cfg, rng)
    if name == "random":
        from .baselines import RandomSearch

        return RandomSearch(cfg, rng)
    if name == "random_penalty":
        from .baselines import RandomizedPenalty

        return RandomizedPenalty(cfg, rng)
    if name == "oracle":
        from .oracle import Oracle

        return Oracle(cfg, rng)
    if name in ("bo", "bo_flat"):
        from .bo import SafeContextualBO

        prior = None if name == "bo_flat" else kw.get("prior")
        if name == "bo" and prior is None:
            raise ValueError("policy 'bo' needs a population prior (train one with `nfsim train-prior`), or use 'bo_flat'")
        return SafeContextualBO(cfg, rng, prior=prior, name=name)
    raise KeyError(f"unknown policy {name!r}; choose from {POLICY_NAMES}")
