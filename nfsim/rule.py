"""Feedback rule parameters and their unit-cube encoding."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from .config import DefaultRule, RuleBounds

PARAM_NAMES = ("target_rate", "gain", "penalty_weight", "window", "intensity_visual", "intensity_audio")
LOG_PARAMS = ("gain", "window")


@dataclass(frozen=True)
class RuleParams:
    target_rate: float
    gain: float
    penalty_weight: float
    window: int
    intensity_visual: float
    intensity_audio: float
    # Inner-loop threshold adaptation. When False the threshold is fixed at
    # ``fixed_threshold_abs`` (absolute feature units).
    adapt: bool = True
    fixed_threshold_abs: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RuleParams":
        return cls(**d)

    @classmethod
    def default(cls, dr: DefaultRule) -> "RuleParams":
        return cls(
            target_rate=dr.target_rate,
            gain=dr.gain,
            penalty_weight=dr.penalty_weight,
            window=dr.window,
            intensity_visual=dr.intensity_visual,
            intensity_audio=dr.intensity_audio,
        )

    def replace(self, **kw: Any) -> "RuleParams":
        return dataclasses.replace(self, **kw)


class ParamSpace:
    """Maps rule parameters to and from [0, 1]^6."""

    names = PARAM_NAMES
    dim = len(PARAM_NAMES)

    def __init__(self, bounds: RuleBounds) -> None:
        self.bounds = bounds

    def decode(self, x: np.ndarray) -> RuleParams:
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        vals: dict[str, Any] = {}
        for i, name in enumerate(self.names):
            lo, hi = getattr(self.bounds, name)
            if name in LOG_PARAMS:
                v = float(np.exp(np.log(lo) + x[i] * (np.log(hi) - np.log(lo))))
            else:
                v = float(lo + x[i] * (hi - lo))
            vals[name] = v
        vals["window"] = int(round(vals["window"]))
        return RuleParams(**vals)

    def encode(self, rule: RuleParams) -> np.ndarray:
        out = np.empty(self.dim)
        for i, name in enumerate(self.names):
            lo, hi = getattr(self.bounds, name)
            v = float(getattr(rule, name))
            if name in LOG_PARAMS:
                out[i] = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
            else:
                out[i] = (v - lo) / (hi - lo)
        return np.clip(out, 0.0, 1.0)


def initial_threshold(target_rate: float) -> float:
    """Threshold (z units) giving ``target_rate`` reward on a N(0,1) feature."""
    return float(norm.ppf(1.0 - target_rate))
