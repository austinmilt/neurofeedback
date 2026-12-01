"""Baseline policies: fixed threshold, auto-threshold at 70%, random search."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..config import Config
from ..rule import ParamSpace, RuleParams, initial_threshold
from .base import Decision, DecisionContext, ObservedBlock, Policy
from .common import feedback_outcomes


class FixedThreshold(Policy):
    """Threshold fixed in absolute units at the 70% point of the first
    session's rest baseline; never adapts."""

    name = "fixed"

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        super().__init__(cfg, rng)
        self.threshold_abs: float | None = None

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        base = RuleParams.default(self.cfg.default_rule)
        if self.threshold_abs is None:
            self.threshold_abs = ctx.baseline_mu + ctx.baseline_sd * initial_threshold(base.target_rate)
        return Decision(base.replace(adapt=False, fixed_threshold_abs=self.threshold_abs))


class Auto70(Policy):
    """Standard auto-threshold: adaptive threshold holding a 70% reward rate."""

    name = "auto70"

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        return Decision(RuleParams.default(self.cfg.default_rule).replace(target_rate=0.70))


class RandomSearch(Policy):
    """Random rules for the first fraction of feedback blocks, then the rule
    with the best mean observed probe increment."""

    name = "random"

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        super().__init__(cfg, rng)
        self.space = ParamSpace(cfg.rule_bounds)
        self.best: RuleParams | None = None

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        n_explore = int(round(self.cfg.optimizer.random_explore_fraction * ctx.n_slots_total))
        if ctx.global_slot < n_explore:
            x = self.rng.uniform(size=self.space.dim)
            return Decision(self.space.decode(x), {"phase": "explore"})
        if self.best is None:
            incs: dict[RuleParams, list[float]] = defaultdict(list)
            for o in feedback_outcomes(history):
                incs[o.rule].append(o.increment)
            if incs:
                self.best = max(incs, key=lambda r: float(np.mean(incs[r])))
            else:
                self.best = RuleParams.default(self.cfg.default_rule)
        return Decision(self.best, {"phase": "exploit"})


class RandomizedPenalty(Policy):
    """Identification design: default rule, penalty on or off at random per
    feedback block (probability 1/2). Used for the randomised penalty-effect
    estimate, not as a training policy."""

    name = "random_penalty"

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        on = bool(self.rng.uniform() < 0.5)
        rule = RuleParams.default(self.cfg.default_rule).replace(penalty_weight=1.0 if on else 0.0)
        return Decision(rule, {"penalty_on": on})
