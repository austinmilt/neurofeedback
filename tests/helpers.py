"""Small helpers shared by tests: drive a subject block by block without the
session runner."""

from __future__ import annotations

import dataclasses

import numpy as np

from nfsim.config import Config
from nfsim.kernel import RuleState, run_kernel
from nfsim.rng import rng_for
from nfsim.subject import Subject, SubjectParams, sample_subject


def make_subject(seed: int = 0, cfg: Config | None = None, **overrides) -> tuple[Subject, Config]:
    cfg = cfg or Config()
    params = sample_subject(cfg.population, cfg.sim, rng_for(seed, "params"), subject_id=seed, learner=True)
    if overrides:
        params = dataclasses.replace(params, **overrides)
    return Subject(params, cfg.sim), cfg


def run_block(
    subj: Subject,
    cfg: Config,
    rng: np.random.Generator,
    kind: str,
    n: int = 900,
    rule: dict | None = None,
    rule_state: RuleState | None = None,
    replay: dict | None = None,
    mu: float | None = None,
    sd: float = 1.0,
):
    """Run one block. kind: rest | probe | feedback | yoked."""
    p = subj._p  # tests may look at ground truth
    effort = 0.0 if kind == "rest" else 1.0
    ol = subj.prepare_block(n, effort, rng)
    flags = ol.artifact > cfg.sim.artifact_threshold
    mode = {"rest": "none", "probe": "none", "feedback": "contingent", "yoked": "replay"}[kind]
    mu = p.mu0 if mu is None else mu
    band_hi_z = (p.mu0 + p.band_hi - mu) / sd
    out = run_kernel(
        ol.base_proj,
        flags,
        subj.channels,
        mu,
        sd,
        mode,
        rule=rule,
        rule_state=rule_state,
        replay=replay,
        band_hi_z=band_hi_z,
        theta_max=band_hi_z - cfg.sim.theta_band_margin,
    )
    if rule is not None:
        intens = (rule["intensity_visual"], rule["intensity_audio"])
    elif replay is not None:
        intens = replay["intensities"]
    else:
        intens = (0.0, 0.0)
    summ = subj.finish_block(kind, out.reward, out.penalty, out.u_visual, out.u_audio, intens, flags, rng)
    return ol, out, summ


GOOD_RULE = dict(target_rate=0.5, gain=2.0, penalty_weight=0.0, window=4, intensity_visual=0.8, intensity_audio=0.4)
