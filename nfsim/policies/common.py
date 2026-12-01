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


# ---- features shared by the optimizer and the population prior ----

N_CTX_INC = 2  # fatigue rating, level relative to band centre
N_CTX_FAT = 1  # fatigue rating


def level_context(level: float, centre: float) -> float:
    """Latest probe relative to the band centre, mapped to [0, 1] (0.5 = centre)."""
    return float(np.clip((level - centre) / 4.0 + 0.5, 0.0, 1.0))


@dataclass
class OutcomeData:
    x: np.ndarray  # (n, 6) encoded rules
    rating_before: np.ndarray
    level_ctx: np.ndarray
    increment: np.ndarray
    d_rating: np.ndarray
    artifact_rate: np.ndarray
    before: list[int]
    after: list[int]

    @property
    def X_inc(self) -> np.ndarray:
        return np.column_stack([self.x, self.rating_before / 10.0, self.level_ctx])

    @property
    def X_fat(self) -> np.ndarray:
        return np.column_stack([self.x, self.rating_before / 10.0])

    def __len__(self) -> int:
        return len(self.increment)


def outcome_data(history: list[ObservedBlock], space) -> OutcomeData:
    outs = feedback_outcomes(history)
    if not outs:
        e = np.zeros(0)
        return OutcomeData(np.zeros((0, space.dim)), e, e, e, e, e, [], [])
    x = np.array([space.encode(o.rule) for o in outs])
    centre = np.array([0.5 * sum(history[o.index].band_z) for o in outs])
    return OutcomeData(
        x=x,
        rating_before=np.array([o.rating_before for o in outs], dtype=float),
        level_ctx=np.array([level_context(o.before, c) for o, c in zip(outs, centre)]),
        increment=np.array([o.increment for o in outs]),
        d_rating=np.array([o.rating_after - o.rating_before for o in outs], dtype=float),
        artifact_rate=np.array([o.artifact_rate for o in outs]),
        before=[o.before_probe for o in outs],
        after=[o.after_probe for o in outs],
    )
