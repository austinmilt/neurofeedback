import numpy as np
import pytest

from nfsim.cli import subject_params_for
from nfsim.config import Config
from nfsim.policies.base import ConstantPolicy, Decision, Policy
from nfsim.rng import rng_for
from nfsim.runlog import dumps, read_log, result_to_log, write_log
from nfsim.session import run_subject, session_plan

SMALL = dict(sim=dict(n_sessions=2))


def small_cfg(**kw) -> Config:
    from nfsim.config import load_config

    return load_config(**{**SMALL, **kw})


def run(cfg, policy=None, seed=0, sid=0):
    params = subject_params_for(cfg, seed, sid)
    policy = policy or ConstantPolicy(cfg, rng_for(seed, "pol"))
    return run_subject(params, policy, cfg, seed)


def test_session_plan_structure():
    plan = session_plan(Config().sim)
    assert len(plan) == 10
    s0 = [b.type for b in plan[0]]
    assert s0[0] == "rest" and s0[1] == "probe" and s0[2] == "id_random" and s0[-1] == "rest"
    assert s0.count("feedback") == 6
    # Every feedback block is followed by a probe.
    for sess in plan:
        types = [b.type for b in sess]
        for i, t in enumerate(types):
            if t in ("feedback", "yoked"):
                assert types[i + 1] == "probe"
    assert "yoked" in [b.type for b in plan[1]]
    assert "yoked" not in [b.type for b in plan[0]]


def test_run_is_deterministic():
    cfg = small_cfg()
    a = dumps(result_to_log(run(cfg)))
    b = dumps(result_to_log(run(cfg)))
    assert a == b


def test_block_noise_is_common_across_policies():
    """Rest and opening probe blocks see identical signal regardless of policy."""
    cfg = small_cfg()
    a = run(cfg)
    other = ConstantPolicy(cfg, rng_for(0, "pol"), rule=ConstantPolicy(cfg, None).rule.replace(target_rate=0.3))
    b = run(cfg, policy=other)
    np.testing.assert_array_equal(a.blocks[0].feature, b.blocks[0].feature)
    np.testing.assert_array_equal(a.blocks[1].feature, b.blocks[1].feature)


def test_log_roundtrip(tmp_path):
    cfg = small_cfg()
    res = run(cfg)
    p = write_log(res, tmp_path / "r.nflog.json.gz")
    log = read_log(p)
    n = log["meta"]["n_samples"]
    for k, v in log["observed"].items():
        assert len(v) == n, k
    for k, v in log["latent"]["samples"].items():
        assert len(v) == n, k
    assert log["blocks"][-1]["stop"] == n
    types = {b["type"] for b in log["blocks"]}
    assert types == {"rest", "probe", "id_random", "feedback", "yoked"}
    yk = [b for b in log["blocks"] if b["type"] == "yoked"][0]
    assert log["blocks"][yk["yoked_source"]]["type"] == "feedback"
    # Bytes are deterministic too.
    p2 = write_log(run(cfg), tmp_path / "r2.nflog.json.gz")
    assert p.read_bytes() == p2.read_bytes()


def test_yoked_replays_source_stimulus():
    cfg = small_cfg()
    res = run(cfg)
    yk = [b for b in res.blocks if b.type == "yoked"][0]
    src = res.blocks[yk.yoked_source]
    m = len(yk.u_visual)
    np.testing.assert_array_equal(yk.u_visual, src.u_visual[:m])


class RestingPolicy(Policy):
    name = "rester"

    def propose(self, history, ctx):
        return Decision(None if ctx.slot % 2 else ConstantPolicy(self.cfg, None).rule)


def test_rest_action_replaces_feedback_slot():
    cfg = small_cfg()
    res = run(cfg, policy=RestingPolicy(cfg, None))
    rests = [b for b in res.blocks if b.action == "rest" and b.slot is not None]
    assert len(rests) == 6
    assert all(b.type == "rest" and b.reward.sum() == 0 for b in rests)


def test_no_reward_during_artifact_flags():
    cfg = small_cfg()
    res = run(cfg)
    for b in res.blocks:
        if b.type == "feedback":
            assert np.all(b.reward[b.flag] == 0)


def test_policies_receive_only_observables():
    seen = {}

    class Spy(Policy):
        name = "spy"

        def propose(self, history, ctx):
            seen["types"] = {type(h).__name__ for h in history}
            seen["fields"] = set(history[0].__dataclass_fields__)
            return Decision(ConstantPolicy(self.cfg, None).rule)

    cfg = small_cfg()
    run(cfg, policy=Spy(cfg, None))
    assert seen["types"] == {"ObservedBlock"}
    banned = {"skill", "fatigue", "shortcut", "neural", "facilitation", "params", "latent"}
    assert not any(b in f for f in seen["fields"] for b in banned)


def test_cli_simulate(tmp_path):
    from nfsim.cli import main

    out = tmp_path / "x.nflog.json.gz"
    assert main(["simulate", "--policy", "constant", "--subject", "1", "--out", str(out)]) == 0
    assert read_log(out)["meta"]["subject_id"] == 1
