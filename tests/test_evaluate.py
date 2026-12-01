import numpy as np
import pytest

from nfsim.config import load_config
from nfsim.evaluate import markdown_table, run_cohort, summarise, train_prior


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


@pytest.fixture(scope="module")
def small():
    cfg = load_config(sim=dict(n_sessions=2), evaluation=dict(bootstrap=200))
    prior = train_prior(cfg, 1000, [0, 1, 2])
    return cfg, prior


def test_cohort_is_deterministic_and_worker_independent(small):
    cfg, prior = small
    pols = ["auto70", "bo", "oracle"]
    a = run_cohort(cfg, [10_000, 10_001], [0], pols, prior, workers=1)
    b = run_cohort(cfg, [10_000, 10_001], [0], pols, prior, workers=2)
    assert _strip(a) == _strip(b)


def test_summary_has_cis_and_regret(small):
    cfg, prior = small
    rows = run_cohort(cfg, [10_000, 10_001, 10_002], [0, 1], ["auto70", "random", "oracle"], prior)
    s = summarise(rows, 200)
    assert s["n_subjects"] == 3
    reg = s["policies"]["oracle"]["regret"]
    assert reg == (0.0, 0.0, 0.0)
    for pol, res in s["policies"].items():
        m, lo, hi = res["band_dist_true"]
        assert lo <= m <= hi
    md = markdown_table(s, "t")
    assert "regret vs oracle" in md and "| auto70 |" in md


def test_robustness_cohort_runs_with_standard_prior(small):
    cfg, prior = small
    rows = run_cohort(cfg, [15_000], [0], ["bo"], prior, structure="alt")
    assert rows[0]["structure"] == "alt"
    assert np.isfinite(rows[0]["band_dist_true"])
