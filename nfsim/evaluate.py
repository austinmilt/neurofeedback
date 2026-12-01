"""Evaluation harness: population-prior training and cohort comparisons.

This module drives simulations, so it is allowed to touch ground truth; the
optimizer modules are not.
"""

from __future__ import annotations

from .cli import subject_params_for
from .config import Config
from .policies.common import outcome_data
from .policies.prior import PopulationPrior, RandomEachBlock, fit_prior
from .rng import rng_for
from .rule import ParamSpace
from .session import run_subject


def train_prior(cfg: Config, seed: int, subject_ids: list[int], structure: str = "standard") -> PopulationPrior:
    """Run a training cohort with random rules and fit the population prior."""
    space = ParamSpace(cfg.rule_bounds)
    datasets = []
    for sid in subject_ids:
        params = subject_params_for(cfg, seed, sid, structure)
        pol = RandomEachBlock(cfg, rng_for(seed, "prior-policy", sid))
        res = run_subject(params, pol, cfg, seed, policy_name="random_each")
        datasets.append(outcome_data(res.blocks, space))
    return fit_prior(datasets, cfg, {"seed": seed, "subject_ids": list(subject_ids), "structure": structure})
