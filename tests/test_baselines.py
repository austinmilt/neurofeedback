import numpy as np

from nfsim.cli import subject_params_for
from nfsim.config import load_config
from nfsim.policies import make_policy
from nfsim.rng import rng_for
from nfsim.session import run_subject


def run(name, sid=0, n_sessions=3, seed=0):
    cfg = load_config(sim=dict(n_sessions=n_sessions))
    p = subject_params_for(cfg, seed, sid)
    return run_subject(p, make_policy(name, cfg, rng_for(seed, "pol", name, sid)), cfg, seed, policy_name=name), p


def test_fixed_threshold_is_constant_in_absolute_units():
    res, _ = run("fixed")
    fb = [b for b in res.blocks if b.type == "feedback"]
    abs_thr = [b.threshold_z[0] * b.baseline_sd + b.baseline_mu for b in fb]
    assert np.ptp(abs_thr) < 1e-9
    for b in fb:
        assert np.ptp(b.threshold_z) == 0


def test_auto70_holds_reward_rate():
    res, _ = run("auto70")
    rates = [b.reward_rate for b in res.blocks if b.type == "feedback"]
    assert abs(np.mean(rates) - 0.70) < 0.05


def test_random_search_explores_then_commits():
    res, _ = run("random", n_sessions=3)
    rules = [b.rule for b in res.blocks if b.type == "feedback"]
    n_explore = round(len(rules) / 3)
    assert len(set(rules[:n_explore])) == n_explore
    assert len(set(rules[n_explore:])) == 1


def test_oracle_beats_auto70_on_true_skill():
    gaps = []
    for sid in (0, 2, 3):
        o, p = run("oracle", sid=sid, n_sessions=3)
        a, _ = run("auto70", sid=sid, n_sessions=3)
        gaps.append(abs(p.band_center - a.final_skill()) - abs(p.band_center - o.final_skill()))
    assert np.mean(gaps) > 0
