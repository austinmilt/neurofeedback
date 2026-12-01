"""Safe contextual Bayesian optimisation of the feedback rule.

Per feedback block:
  1. Build three GPs from this subject's observable outcomes so far, each with
     the population prior as its mean (``bo``) or a weak constant prior
     (``bo_flat``):
       - probe increment  L(x, rating, level)   noise shared between increments
                                                that use the same probe
       - fatigue-rating change  (x, rating)
       - artifact rate  (x)
  2. Score candidates by expected distance to the band centre after the block,
     with an exploration bonus:  a(x) = -E|c* - level - L(x)| + beta sd(x).
  3. Keep only candidates whose fatigue and artifact upper confidence bounds
     are within limits; if none are, rest.

The probe-noise scale comes from the identification module (AR+noise fit to
the rest blocks seen so far), refined by marginal likelihood.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..config import Config
from ..gp import GP, LinearPrior, constant_basis, shared_probe_cov
from ..identify import SpontaneousEstimate, fit_spontaneous
from ..rule import ParamSpace, RuleParams
from .base import Decision, DecisionContext, ObservedBlock, Policy, SubjectInfo
from .common import latest_probe, level_context, outcome_data, sobol
from .prior import PopulationPrior

FLAT = {
    "increment": (0.0, 0.04),
    "fatigue": (0.5, 1.0),
    "artifact": (0.07, 0.002),
}


def expected_abs(mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """E|N(mu, sd^2)| (folded normal mean)."""
    sd = np.maximum(sd, 1e-9)
    return sd * np.sqrt(2 / np.pi) * np.exp(-(mu**2) / (2 * sd**2)) + mu * (1 - 2 * norm.cdf(-mu / sd))


class SafeContextualBO(Policy):
    def __init__(self, cfg: Config, rng: np.random.Generator, prior: PopulationPrior | None = None, name: str = "bo") -> None:
        super().__init__(cfg, rng)
        self.name = name
        self.prior = prior
        self.space = ParamSpace(cfg.rule_bounds)
        oc = cfg.optimizer
        self.base_candidates = sobol(oc.n_sobol, self.space.dim, seed=int(rng.integers(2**31)))
        self._spont: SpontaneousEstimate | None = None
        self._spont_session = -1

    def begin(self, info: SubjectInfo) -> None:
        super().begin(info)
        self._spont = None
        self._spont_session = -1

    # -- priors
    def _linear(self, which: str) -> LinearPrior:
        if self.prior is not None:
            return self.prior.linear(which)
        m, v = FLAT[which]
        return LinearPrior(constant_basis, np.array([m]), np.array([[v]]))

    def _probe_noise_grid(self, history: list[ObservedBlock], ctx: DecisionContext) -> tuple[float, ...]:
        oc = self.cfg.optimizer
        rests = [b for b in history if b.type == "rest" and b.action == "rest"]
        if not rests:
            return oc.noise_var_grid
        # Refit the spontaneous model in early sessions, then every third.
        if self._spont is None or (ctx.session != self._spont_session and (ctx.session < 3 or ctx.session % 3 == 0)):
            self._spont = fit_spontaneous(history, max_order=3)
            self._spont_session = ctx.session
        sim = self.cfg.sim
        n = int(round((sim.durations.probe - sim.probe_settle_s) / sim.dt))
        base = self._spont.mean_var(n) / ctx.baseline_sd**2
        return tuple(base * m for m in (0.6, 1.0, 1.7, 3.0))

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        oc = self.cfg.optimizer
        lim = self.cfg.limits
        data = outcome_data(history, self.space)
        rating = float(history[-1].rating) if history else 0.0
        centre = 0.5 * (ctx.band_z[0] + ctx.band_z[1])
        level = latest_probe(history)
        level = 0.0 if level is None else level
        lctx = level_context(level, centre)

        ls_rule = np.full(self.space.dim, oc.lengthscale)
        g_inc = GP(np.r_[ls_rule, oc.context_lengthscale, oc.context_lengthscale], self._linear("increment"),
                   oc.signal_var_grid, self._probe_noise_grid(history, ctx))
        g_fat = GP(np.r_[ls_rule, oc.context_lengthscale], self._linear("fatigue"), (0.1, 0.5, 2.0), (0.5, 1.0, 2.0))
        g_art = GP(ls_rule, self._linear("artifact"), (1e-4, 1e-3, 5e-3), (1e-4, 5e-4, 2e-3))
        if len(data):
            g_inc.fit(data.X_inc, data.increment, shared_probe_cov(data.before, data.after))
            g_fat.fit(data.X_fat, data.d_rating)
            g_art.fit(data.x, data.artifact_rate)

        # Candidates: global Sobol set plus local moves around the incumbent.
        cands = [self.base_candidates]
        if len(data):
            mu_seen, _ = g_inc.predict(np.column_stack([data.x, np.full(len(data), rating / 10), np.full(len(data), lctx)]))
            inc = data.x[int(np.argmax(mu_seen))]
            local = np.clip(inc + oc.local_sd * self.rng.standard_normal((oc.n_local, self.space.dim)), 0, 1)
            cands += [inc[None, :], local]
        C = np.vstack(cands)
        # Snap to representable rules (window is an integer).
        C = np.array([self.space.encode(self.space.decode(x)) for x in C])

        n = len(C)
        mu, sd = g_inc.predict(np.column_stack([C, np.full(n, rating / 10), np.full(n, lctx)]))
        mu_f, sd_f = g_fat.predict(np.column_stack([C, np.full(n, rating / 10)]))
        mu_a, sd_a = g_art.predict(C)
        fat_ucb = rating + mu_f + oc.beta_safety * sd_f
        art_ucb = mu_a + oc.beta_safety * sd_a
        safe = (fat_ucb <= lim.fatigue_rating) & (art_ucb <= lim.artifact_rate)
        n_safe = int(safe.sum())
        info = {
            "n_safe": n_safe,
            "noise_var": float(g_inc.s_n2),
            "signal_var": float(g_inc.s_f2),
            "level": float(level),
            "centre": float(centre),
        }
        if n_safe == 0:
            i = int(np.argmin(fat_ucb))
            info.update(reason="no candidate within fatigue/artifact limits", fatigue_ucb=float(fat_ucb[i]), artifact_ucb=float(art_ucb[i]))
            return Decision(None, info)
        score = -expected_abs(centre - level - mu, sd) + oc.beta * sd
        score[~safe] = -np.inf
        i = int(np.argmax(score))
        rule: RuleParams = self.space.decode(C[i])
        info.update(
            x=[float(v) for v in C[i]],
            pred_increment=float(mu[i]),
            pred_sd=float(sd[i]),
            fatigue_ucb=float(fat_ucb[i]),
            artifact_ucb=float(art_ucb[i]),
        )
        return Decision(rule, info)
