import dataclasses

import numpy as np
import pytest

from nfsim.cli import subject_params_for
from nfsim.config import load_config
from nfsim.identify import (
    blocks_from_log,
    fit_facilitation,
    fit_learning,
    fit_spontaneous,
    identify,
    naive_penalty_effect,
    randomized_penalty_effect,
    recovery_report,
    true_acf,
)
from nfsim.policies import make_policy
from nfsim.rng import rng_for
from nfsim.runlog import result_to_log
from nfsim.session import run_subject

ID_CFG = dict(sim=dict(n_sessions=10, id_random_every=1, yoked_every=1))


def run(params, policy="auto70", seed=0, **cfg_kw):
    cfg = load_config(**(cfg_kw or ID_CFG))
    return run_subject(params, make_policy(policy, cfg, rng_for(seed, "pol", policy)), cfg, seed), cfg


@pytest.mark.parametrize("sid", [0, 1, 3, 5])
def test_spontaneous_recovery(sid):
    cfg = load_config(**ID_CFG)
    p = subject_params_for(cfg, 0, sid)
    res, cfg = run(p)
    est = fit_spontaneous(res.blocks)
    acf_err = np.max(np.abs(est.acf(4)[1:] - true_acf(p.to_dict(), 4)[1:]))
    assert acf_err < 0.15
    assert est.sigma_noise == pytest.approx(p.sigma_m, rel=0.35)
    assert np.sqrt(est.signal_var) == pytest.approx(1.0, rel=0.2)


LONG_ID = dict(sim=dict(n_sessions=20, id_random_every=1, yoked_every=1, durations=dict(id_random=120.0)))


def test_facilitation_recovery_is_calibrated():
    """Facilitation is a small effect under persistent background activity,
    so the check is calibration: estimates fall within a few GLS standard
    errors of the truth, for subjects with and without facilitation."""
    zs, errs = [], []
    for gains in ([0.5, 0.3], [0.0, 0.0]):
        for sid in range(4):
            cfg = load_config(**LONG_ID)
            p = dataclasses.replace(subject_params_for(cfg, 0, sid), fac_gain=gains)
            res, cfg = run(p, **LONG_ID)
            f = fit_facilitation(res.blocks, cfg.sim.dt)
            for c in (0, 1):
                zs.append((f.gain[c] - gains[c]) / f.gain_se[c])
                errs.append(f.gain[c] - gains[c])
    zs = np.abs(zs)
    assert np.mean(zs) < 2.0
    assert np.max(zs) < 4.5
    assert np.median(np.abs(errs)) < 0.15


def test_learning_decomposition_separates_yoked_from_feedback():
    """In-session performance is inflated by facilitation; yoked blocks give no
    learning. Checked on a strong learner with strong facilitation."""
    cfg = load_config(**ID_CFG)
    p = dataclasses.replace(subject_params_for(cfg, 0, 3), fac_gain=[0.5, 0.3], learner=True, eta_R=1.2)
    res, cfg = run(p, policy="auto70", sim=dict(n_sessions=16, yoked_every=1))
    le = fit_learning(res.blocks)
    lo, hi = le.yoked_increment[1:]
    assert lo < 0 < hi
    # Facilitation shows up as in-session performance above adjacent probes.
    assert le.in_session_minus_probe[1] > 0.1


def test_naive_estimate_shows_regression_to_the_mean_randomized_does_not():
    """Subject with zero penalty learning rate (and no fatigue cost of
    penalties, so the true effect of penalising is exactly zero)."""
    cfg = load_config(sim=dict(n_sessions=30))
    p = dataclasses.replace(subject_params_for(cfg, 0, 1), learner=True, eta_R=0.6, eta_P=0.0, kappa_P=0.0)
    res, cfg = run(p, policy="random_penalty", sim=dict(n_sessions=30))
    naive = naive_penalty_effect(res.blocks, cfg.sim.dt)
    rand = randomized_penalty_effect(res.blocks)
    assert naive.n > 50 and naive.lo > 0.2  # "penalising low values works"
    assert rand.n > 100 and rand.lo < 0 < rand.hi  # correctly: no effect
    assert abs(rand.mean) < naive.mean / 3


def test_identify_from_log_matches_in_memory():
    cfg = load_config(sim=dict(n_sessions=3))
    p = subject_params_for(cfg, 0, 0)
    res, cfg = run(p, sim=dict(n_sessions=3))
    log = result_to_log(res)
    b2 = blocks_from_log(log)
    e1 = fit_learning(res.blocks)
    e2 = fit_learning(b2)
    assert e1.feedback_increment[0] == pytest.approx(e2.feedback_increment[0], abs=1e-3)
    est = identify(b2, cfg.sim.dt)
    rep = recovery_report(est, log["latent"]["params"], log["latent"]["blocks"], b2)
    assert "acf_max_abs_err" in rep and "fac_latency_s" in rep
