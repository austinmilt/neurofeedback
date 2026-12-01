import copy
import dataclasses

import numpy as np
import pytest

from helpers import GOOD_RULE, make_subject, run_block
from nfsim.config import Config, SimConfig
from nfsim.guard import LatentAccessError, ground_truth_access, policy_context
from nfsim.kernel import RuleState
from nfsim.rng import rng_for
from nfsim.subject import Subject, ar_stationary_var, sample_subject


def test_sampling_is_deterministic():
    cfg = Config()
    a = sample_subject(cfg.population, cfg.sim, rng_for(5, "p"), subject_id=5)
    b = sample_subject(cfg.population, cfg.sim, rng_for(5, "p"), subject_id=5)
    assert a == b


def test_population_has_nonlearner_minority_and_ranges():
    cfg = Config()
    subs = [sample_subject(cfg.population, cfg.sim, rng_for(0, "pop", i), subject_id=i) for i in range(400)]
    frac = np.mean([not s.learner for s in subs])
    assert 0.12 < frac < 0.28
    assert all(s.eta_R == 0 and s.eta_P == 0 for s in subs if not s.learner)
    pop = cfg.population
    for s in subs:
        assert pop.r_star[0] <= s.r_star <= pop.r_star[1]
        assert 1 <= len(s.ar_coefs) <= 4
        assert sum(s.ar_coefs) < 1.0
        assert all(np.diff(s.ar_coefs) <= 1e-12)  # dependence decays over lags


def test_spontaneous_signal_has_unit_variance():
    subj, cfg = make_subject(1, sigma_m=0.0, sigma_drift=0.0, sigma_session=0.0, kappa_blink=0.0)
    rng = rng_for(1, "t")
    subj.start_session(0, rng)
    xs = []
    for _ in range(20):
        ol, out, _ = run_block(subj, cfg, rng, "rest", 900)
        xs.append(ol.neural)
    sd = np.concatenate(xs).std()
    assert 0.9 < sd < 1.1
    # Theory check of the variance helper: AR(1) with a=0.5 -> 1/(1-0.25).
    assert ar_stationary_var([0.5]) == pytest.approx(1 / 0.75, rel=1e-6)


def test_no_feedback_produces_no_skill_growth():
    subj, cfg = make_subject(2)
    rng = rng_for(2, "t")
    for session in range(3):
        subj.start_session(session, rng)
        for _ in range(6):
            for kind in ("rest", "probe"):
                before = abs(subj._S)
                run_block(subj, cfg, rng, kind, 600)
                assert abs(subj._S) <= before + 1e-12


def _paired_learning(seed: int, n_blocks: int = 12):
    """Run contingent feedback on one clone and yoked replay of the same
    stimulus on another. Return skill change and mean facilitation."""
    subj, cfg = make_subject(seed, S0=0.0)
    rng0 = rng_for(seed, "s0")
    subj.start_session(0, rng0)
    yoked = subj.clone()
    mu = subj._p.mu0
    rs = RuleState(threshold=0.0)
    fac_c, fac_y = [], []
    for b in range(n_blocks):
        r1 = rng_for(seed, "blk", b)
        r2 = rng_for(seed, "yoked-blk", b)  # independent noise: replay is not contingent on it
        _, out, _ = run_block(subj, cfg, r1, "feedback", 900, rule=GOOD_RULE, rule_state=rs, mu=mu)
        replay = dict(
            u_visual=out.u_visual,
            u_audio=out.u_audio,
            reward=out.reward,
            penalty=out.penalty,
            intensities=(GOOD_RULE["intensity_visual"], GOOD_RULE["intensity_audio"]),
        )
        _, outy, _ = run_block(yoked, cfg, r2, "yoked", 900, replay=replay, mu=mu)
        fac_c.append(out.fac_proj.mean())
        fac_y.append(outy.fac_proj.mean())
    return subj._S, yoked._S, np.mean(fac_c), np.mean(fac_y)


def test_yoked_feedback_gives_facilitation_but_no_learning():
    gains_c, gains_y, facs = [], [], []
    for seed in range(8):
        S_c, S_y, f_c, f_y = _paired_learning(seed)
        gains_c.append(S_c)
        gains_y.append(S_y)
        facs.append(f_y)
    gains_c, gains_y = np.array(gains_c), np.array(gains_y)
    # Facilitation is present under yoked stimulation for subjects with a gain.
    assert np.mean(facs) > 0.1
    # Contingent feedback teaches; yoked does not.
    assert gains_c.mean() > 0.1
    assert np.abs(gains_y).mean() < 0.2 * gains_c.mean()


def test_fatigue_rises_with_intensity_and_recovers_with_rest():
    subj, cfg = make_subject(3)
    rng = rng_for(3, "t")
    subj.start_session(0, rng)
    rs = RuleState()
    lo = dict(GOOD_RULE, intensity_visual=0.1, intensity_audio=0.0)
    hi = dict(GOOD_RULE, intensity_visual=1.0, intensity_audio=1.0)
    a = subj.clone()
    b = subj.clone()
    for i in range(6):
        run_block(a, cfg, rng_for(3, i), "feedback", 900, rule=lo, rule_state=RuleState())
        run_block(b, cfg, rng_for(3, i), "feedback", 900, rule=hi, rule_state=RuleState())
    assert b._F > a._F + 0.05
    f_before = b._F
    run_block(b, cfg, rng_for(3, "rest"), "rest", 1200)
    assert b._F < f_before


def test_latent_guard_blocks_policy_reads():
    subj, _ = make_subject(4)
    _ = subj.skill  # fine outside a policy call
    with policy_context():
        for attr in ("skill", "fatigue", "shortcut_propensity", "params"):
            with pytest.raises(LatentAccessError):
                getattr(subj, attr)
        with ground_truth_access():
            _ = subj.skill


def test_multidimensional_signal():
    cfg = Config(sim=SimConfig(d=3))
    params = sample_subject(cfg.population, cfg.sim, rng_for(0, "p"), learner=True)
    subj = Subject(params, cfg.sim)
    rng = rng_for(0, "t")
    subj.start_session(0, rng)
    ol, out, _ = run_block(subj, cfg, rng, "feedback", 600, rule=GOOD_RULE, rule_state=RuleState())
    y = subj.full_signal(ol, out.fac_channels)
    assert y.shape == (600, 3)
    np.testing.assert_allclose(y @ subj.readout, out.feature, atol=1e-9)


def test_alt_structure_runs():
    cfg = Config()
    params = sample_subject(cfg.population, cfg.sim, rng_for(0, "p"), structure="alt", learner=True)
    subj = Subject(params, cfg.sim)
    rng = rng_for(0, "t")
    subj.start_session(0, rng)
    _, out, s = run_block(subj, cfg, rng, "feedback", 900, rule=GOOD_RULE, rule_state=RuleState())
    assert np.isfinite(out.feature).all()
    assert np.isfinite(s.skill_end)
