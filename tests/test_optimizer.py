import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

import nfsim
from nfsim.cli import subject_params_for
from nfsim.config import load_config
from nfsim.gp import GP, LinearPrior, constant_basis, shared_probe_cov
from nfsim.guard import LatentAccessError
from nfsim.policies import make_policy
from nfsim.policies.base import Decision, Policy
from nfsim.policies.bo import SafeContextualBO, expected_abs
from nfsim.evaluate import train_prior
from nfsim.policies.prior import PopulationPrior
from nfsim.rng import rng_for
from nfsim.session import run_subject
from nfsim.subject import Subject

PKG = Path(nfsim.__file__).parent
OBSERVABLE_ONLY = ["policies/bo.py", "policies/baselines.py", "policies/prior.py", "policies/common.py", "policies/base.py", "gp.py", "identify.py"]
LATENT_ATTRS = {"_S", "_F", "_h", "_p", "skill", "fatigue", "shortcut_propensity", "params", "channels", "_pending", "_v", "_q"}


@pytest.fixture(scope="module")
def prior():
    cfg = load_config(sim=dict(n_sessions=4))
    return train_prior(cfg, 1000, list(range(8)))


# ------------------------------------------------------------ latent isolation


@pytest.mark.parametrize("rel", OBSERVABLE_ONLY)
def test_optimizer_code_does_not_reference_latent_state(rel):
    """Static check: no import of the subject module, no ground-truth hooks,
    no access to latent attribute names."""
    tree = ast.parse((PKG / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            assert "subject" not in mod.split("."), f"{rel} imports {mod}"
            assert not any(n.endswith("subject") or n == "Subject" for n in names), f"{rel} imports {names}"
            assert "ground_truth_access" not in names
        if isinstance(node, ast.Attribute):
            assert node.attr not in LATENT_ATTRS, f"{rel} reads .{node.attr}"
            assert node.attr not in ("latent_blocks", "latent_samples", "subject_params")
        if isinstance(node, ast.FunctionDef):
            assert node.name != "attach_ground_truth", f"{rel} defines a ground-truth hook"


def test_optimizer_never_reads_latent_at_runtime(prior, monkeypatch):
    """Dynamic check: record every read of a latent Subject attribute and the
    module of each frame on the call stack. None may come from optimizer code."""
    offending = []
    observable_mods = {f"nfsim.{p[:-3].replace('/', '.')}" for p in OBSERVABLE_ONLY}
    orig = Subject.__getattribute__

    def spy(self, name):
        if name in LATENT_ATTRS:
            f = sys._getframe(1)
            while f is not None:
                mod = f.f_globals.get("__name__", "")
                if mod in observable_mods:
                    offending.append((name, mod))
                f = f.f_back
        return orig(self, name)

    monkeypatch.setattr(Subject, "__getattribute__", spy)
    cfg = load_config(sim=dict(n_sessions=2))
    for name in ("bo", "bo_flat", "random", "auto70", "fixed"):
        pol = make_policy(name, cfg, rng_for(0, name), prior=prior)
        run_subject(subject_params_for(cfg, 0, 1), pol, cfg, 0)
    assert offending == []


def test_guard_raises_if_a_policy_reaches_for_the_subject():
    """Negative control: a policy that smuggles a subject reference in and
    reads latent skill is stopped by the runtime guard."""
    cfg = load_config(sim=dict(n_sessions=1))
    params = subject_params_for(cfg, 0, 0)
    leaked = Subject(params, cfg.sim)

    class Cheat(Policy):
        name = "cheat"

        def propose(self, history, ctx):
            _ = leaked.skill
            return Decision(None)

    with pytest.raises(LatentAccessError):
        run_subject(params, Cheat(cfg, None), cfg, 0)


def test_decisions_depend_only_on_observed_history(prior):
    cfg = load_config(sim=dict(n_sessions=2))
    res = run_subject(subject_params_for(cfg, 0, 2), make_policy("bo", cfg, rng_for(0, "a"), prior=prior), cfg, 0)
    trace_a = [r["rule"] for r in res.optimizer]
    res_b = run_subject(subject_params_for(cfg, 0, 2), make_policy("bo", cfg, rng_for(0, "a"), prior=prior), cfg, 0)
    assert trace_a == [r["rule"] for r in res_b.optimizer]


# ------------------------------------------------------------ GP pieces


def test_shared_probe_covariance():
    # increments P1-P0, P2-P1 (share P1), P4-P3 (independent)
    C = shared_probe_cov([0, 1, 3], [1, 2, 4])
    np.testing.assert_array_equal(C, [[2, -1, 0], [-1, 2, 0], [0, 0, 2]])


def test_gp_recovers_smooth_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(80, 2))
    f = lambda X: np.sin(3 * X[:, 0]) + X[:, 1] ** 2
    y = f(X) + 0.05 * rng.standard_normal(80)
    gp = GP(np.array([0.3, 0.3]), LinearPrior(constant_basis, np.zeros(1), np.eye(1)), (0.25, 1.0), (0.001, 0.0025, 0.01)).fit(X, y)
    Xt = rng.uniform(size=(50, 2))
    mu, sd = gp.predict(Xt)
    assert np.sqrt(np.mean((mu - f(Xt)) ** 2)) < 0.1
    assert np.mean(np.abs(mu - f(Xt)) < 3 * sd + 0.05) > 0.9


def test_expected_abs_matches_monte_carlo():
    rng = np.random.default_rng(1)
    for mu, sd in ((0.3, 0.2), (-1.0, 0.5), (0.0, 1.0)):
        mc = np.abs(rng.normal(mu, sd, 200_000)).mean()
        assert expected_abs(np.array([mu]), np.array([sd]))[0] == pytest.approx(mc, abs=5e-3)


def test_prior_roundtrip(prior, tmp_path):
    p = prior.save(tmp_path / "prior.json")
    q = PopulationPrior.load(p)
    X = np.random.default_rng(0).uniform(size=(5, 8))
    np.testing.assert_allclose(prior.linear("increment").mean(X), q.linear("increment").mean(X))


# ------------------------------------------------------------ behaviour


def test_bo_respects_fatigue_limit_by_resting(prior):
    cfg = load_config(sim=dict(n_sessions=2), limits=dict(fatigue_rating=0.5))
    res = run_subject(subject_params_for(cfg, 0, 0), make_policy("bo", cfg, rng_for(0, "x"), prior=prior), cfg, 0)
    actions = [r["action"] for r in res.optimizer]
    assert "rest" in actions
    for r in res.optimizer:
        if r["action"] == "feedback":
            assert r["fatigue_ucb"] <= 0.5


def test_bo_beats_auto70_on_true_band_distance(prior):
    cfg = load_config(sim=dict(n_sessions=5))
    gaps = []
    for sid in range(10_000, 10_006):
        p = subject_params_for(cfg, 0, sid)
        if not p.learner:
            continue
        bo = run_subject(p, make_policy("bo", cfg, rng_for(0, "bo", sid), prior=prior), cfg, 0)
        a70 = run_subject(p, make_policy("auto70", cfg, None), cfg, 0)
        gaps.append(abs(p.band_center - a70.final_skill()) - abs(p.band_center - bo.final_skill()))
    assert np.mean(gaps) > 0
