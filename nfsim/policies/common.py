"""Helpers shared by policies. Observables only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc

from ..rule import RuleParams
from .base import ObservedBlock


@dataclass(frozen=True)
class FeedbackOutcome:
    """A completed feedback block bracketed by two probes."""

    index: int
    session: int
    rule: RuleParams
    before_probe: int  # history index of the probe before
    after_probe: int  # history index of the probe after
    before: float
    after: float
    rating_before: int
    rating_after: int
    artifact_rate: float
    reward_rate: float

    @property
    def increment(self) -> float:
        return self.after - self.before


def feedback_outcomes(history: list[ObservedBlock]) -> list[FeedbackOutcome]:
    out = []
    last_probe: int | None = None
    for i, b in enumerate(history):
        if b.type == "probe":
            last_probe = i
            continue
        if b.type != "feedback" or b.rule is None:
            continue
        if last_probe is None or history[last_probe].session != b.session:
            continue
        nxt = i + 1
        if nxt >= len(history) or history[nxt].type != "probe":
            continue
        out.append(
            FeedbackOutcome(
                index=i,
                session=b.session,
                rule=b.rule,
                before_probe=last_probe,
                after_probe=nxt,
                before=float(history[last_probe].probe_gain),
                after=float(history[nxt].probe_gain),
                rating_before=history[i - 1].rating,
                rating_after=b.rating,
                artifact_rate=b.artifact_rate,
                reward_rate=float(b.reward_rate or 0.0),
            )
        )
    return out


def latest_probe(history: list[ObservedBlock]) -> float | None:
    for b in reversed(history):
        if b.type == "probe":
            return float(b.probe_gain)
    return None


def latest_rating(history: list[ObservedBlock]) -> int:
    return history[-1].rating if history else 0


def sobol(n: int, dim: int, seed: int) -> np.ndarray:
    m = int(np.ceil(np.log2(max(2, n))))
    pts = qmc.Sobol(d=dim, scramble=True, seed=seed).random_base2(m)
    return pts[:n]
