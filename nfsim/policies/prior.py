"""Population (hierarchical) prior for the optimizer.

Fit once on a training cohort whose subjects are disjoint from any test
cohort. Each training subject is run with a random rule in every feedback
block (broad coverage of the rule space); the observable outcomes are pooled
and a Bayesian linear model on quadratic features is fitted for each of:
probe increment, fatigue-rating change and artifact rate. A new subject's GP
uses these as its mean and mean-uncertainty, so it starts at the population
estimate and personalises as its own data arrive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config
from ..gp import LinearPrior, fit_bayes_linear, quadratic_basis
from ..rule import ParamSpace
from .base import Decision, DecisionContext, ObservedBlock, Policy
from .common import N_CTX_FAT, N_CTX_INC, OutcomeData

N_RULE = ParamSpace.dim


class RandomEachBlock(Policy):
    """Training-cohort design: an independent random rule every block."""

    name = "random_each"

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        super().__init__(cfg, rng)
        self.space = ParamSpace(cfg.rule_bounds)

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        return Decision(self.space.decode(self.rng.uniform(size=self.space.dim)))


@dataclass
class PopulationPrior:
    increment: dict[str, Any]
    fatigue: dict[str, Any]
    artifact: dict[str, Any]
    meta: dict[str, Any]

    def linear(self, which: str) -> LinearPrior:
        d = getattr(self, which)
        n_ctx = N_CTX_INC if which == "increment" else (N_CTX_FAT if which == "fatigue" else 0)
        return LinearPrior(quadratic_basis(N_RULE, n_ctx), np.asarray(d["beta"]), np.asarray(d["cov"]))

    def residual_var(self, which: str) -> float:
        return float(getattr(self, which)["resid_var"])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__, indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PopulationPrior":
        return cls(**json.loads(Path(path).read_text()))


def _fit(Phi: np.ndarray, y: np.ndarray, ridge: float) -> dict[str, Any]:
    beta, cov, s2 = fit_bayes_linear(Phi, y, ridge)
    return {"beta": beta.tolist(), "cov": cov.tolist(), "resid_var": s2, "n": int(len(y))}


def fit_prior(datasets: list[OutcomeData], cfg: Config, meta: dict[str, Any] | None = None) -> PopulationPrior:
    ridge = cfg.optimizer.prior_ridge
    X_inc = np.vstack([d.X_inc for d in datasets])
    X_fat = np.vstack([d.X_fat for d in datasets])
    X_art = np.vstack([d.x for d in datasets])
    y_inc = np.concatenate([d.increment for d in datasets])
    y_fat = np.concatenate([d.d_rating for d in datasets])
    y_art = np.concatenate([d.artifact_rate for d in datasets])
    return PopulationPrior(
        increment=_fit(quadratic_basis(N_RULE, N_CTX_INC)(X_inc), y_inc, ridge),
        fatigue=_fit(quadratic_basis(N_RULE, N_CTX_FAT)(X_fat), y_fat, ridge),
        artifact=_fit(quadratic_basis(N_RULE, 0)(X_art), y_art, ridge),
        meta={"n_subjects": len(datasets), "config_digest": cfg.digest(), **(meta or {})},
    )
