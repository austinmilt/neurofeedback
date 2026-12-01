import base64
import gzip
import json
import re

import pytest

from nfsim.cli import main, subject_params_for
from nfsim.config import load_config
from nfsim.policies.base import ConstantPolicy
from nfsim.runlog import write_log
from nfsim.session import run_subject


def _payload(html: str) -> dict:
    m = re.search(r'<script id="payload" type="application/octet-stream">([^<]+)</script>', html)
    assert m, "payload missing"
    return json.loads(gzip.decompress(base64.b64decode(m.group(1))))


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    cfg = load_config(sim=dict(n_sessions=2))
    out = []
    for sid, tr in ((0, 0.7), (0, 0.4), (1, 0.7)):
        pol = ConstantPolicy(cfg, None)
        pol.rule = pol.rule.replace(target_rate=tr)
        res = run_subject(subject_params_for(cfg, 0, sid), pol, cfg, 0, policy_name=f"c{tr}")
        out.append(write_log(res, d / f"s{sid}_{tr}.nflog.json.gz"))
    return out


def test_single_replay_is_self_contained(logs, tmp_path):
    out = tmp_path / "r.html"
    assert main(["replay", str(logs[0]), "-o", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    # No external resources.
    assert not re.search(r'(src|href)="(https?:)?//', html)
    p = _payload(html)
    assert len(p["runs"]) == 1
    run = p["runs"][0]
    for k in ("fz", "sz", "th", "vis", "aud", "rew", "pen", "art", "flag", "skill_z", "fat"):
        assert len(run["s"][k]) == run["n"], k
    assert {b["type"] for b in run["blocks"]} >= {"rest", "feedback", "probe", "yoked", "id_random"}
    for needle in ("play", "speed", "scrub", "GROUND TRUTH", "Show ground truth"):
        assert needle in html


def test_compare_two_runs_same_subject(logs, tmp_path):
    out = tmp_path / "c.html"
    main(["replay", str(logs[0]), str(logs[1]), "-o", str(out)])
    p = _payload(out.read_text(encoding="utf-8"))
    assert [r["name"].split(" ")[0] for r in p["runs"]] == ["c0.7", "c0.4"]


def test_compare_rejects_different_subjects(logs, tmp_path):
    with pytest.raises(ValueError):
        main(["replay", str(logs[0]), str(logs[2]), "-o", str(tmp_path / "x.html")])
