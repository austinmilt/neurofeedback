"""Policy registry."""

from __future__ import annotations

import numpy as np

from ..config import Config
from .base import ConstantPolicy, Policy


def make_policy(name: str, cfg: Config, rng: np.random.Generator, **kw) -> Policy:
    if name == "constant":
        return ConstantPolicy(cfg, rng, **kw)
    raise KeyError(f"unknown policy {name!r}")
