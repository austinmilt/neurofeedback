"""Oracle baseline: knows the true subject parameters and current latent state.

Before each feedback block it simulates every candidate rule for one block on
a clone of the true subject (common random numbers across candidates) and
picks the rule that moves true skill furthest toward the band centre, subject
to the true fatigue and artifact limits. Greedy one-block look-ahead: a
strong reference, not a proven optimum.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..guard import ground_truth_access
from ..kernel import RuleState
from ..rng import rng_for
from ..rule import ParamSpace, RuleParams, initial_threshold
from .base import Decision, DecisionContext, ObservedBlock, Policy
from .common import sobol


class Oracle(Policy):
    name = "oracle"

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        super().__init__(cfg, rng)
        self.space = ParamSpace(cfg.rule_bounds)
        oc = cfg.optimizer
        pts = sobol(oc.oracle_candidates, self.space.dim, seed=int(rng.integers(2**31)))
        self.candidates = [self.space.decode(x) for x in pts]
        self.candidates.append(RuleParams.default(cfg.default_rule))
        self._subject = None
        self._seed = 0
        self._last: RuleParams | None = None

    def attach_ground_truth(self, subject, plan, seed: int) -> None:
        """Called by the runner before the run. The only policy with this hook."""
        self._subject = subject
        self._seed = seed

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        from ..session import simulate_feedback_block  # local import avoids a cycle

        assert self._subject is not None, "oracle needs attach_ground_truth"
        sim = self.cfg.sim
        lim = self.cfg.limits
        n = int(round(self.cfg.optimizer.oracle_sim_s / sim.dt))
        thr = None
        for b in reversed(history):
            if b.session != ctx.session:
                break
            if b.type == "feedback":
                thr = float(b.threshold_z[-1])
                break
        cands = list(self.candidates)
        if self._last is not None:
            cands.append(self._last)
        best, best_score, n_safe = None, -np.inf, 0
        with ground_truth_access():
            subj = self._subject
            p = subj.params
            centre = p.band_center
            S0 = subj.skill
            for rule in cands:
                clone = subj.clone()
                rs = RuleState(threshold=thr if thr is not None else initial_threshold(rule.target_rate))
                rng = rng_for(self._seed, "oracle", p.subject_id, ctx.global_slot)
                _, flags, _, summ = simulate_feedback_block(
                    clone, rule, rs, ctx.baseline_mu, ctx.baseline_sd, ctx.band_z, n, rng, sim
                )
                if 10 * summ.fatigue_end > lim.fatigue_rating or flags.mean() > lim.artifact_rate:
                    continue
                n_safe += 1
                score = abs(centre - S0) - abs(centre - summ.skill_end)
                if score > best_score:
                    best, best_score = rule, score
        self._last = best
        if best is None:
            return Decision(None, {"reason": "no candidate within true limits", "n_safe": 0})
        return Decision(best, {"oracle_progress": float(best_score), "n_safe": n_safe})
