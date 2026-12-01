"""Evaluation harness: population-prior training and cohort comparisons.

This module drives simulations, so it is allowed to touch ground truth; the
optimizer modules are not.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cli import subject_params_for
from .config import Config
from .policies import make_policy
from .policies.common import outcome_data
from .policies.prior import PopulationPrior, RandomEachBlock, fit_prior
from .rng import rng_for
from .rule import ParamSpace
from .runlog import result_to_log, write_log
from .session import run_subject

COHORT_SEED = 0  # test-cohort subject parameters depend on (cohort seed, subject id) only
POLICY_ORDER = ("fixed", "auto70", "random", "bo_flat", "bo", "oracle")


def train_prior(cfg: Config, seed: int, subject_ids: list[int], structure: str = "standard") -> PopulationPrior:
    """Run a training cohort with random rules and fit the population prior."""
    space = ParamSpace(cfg.rule_bounds)
    datasets = []
    for sid in subject_ids:
        params = subject_params_for(cfg, seed, sid, structure)
        pol = RandomEachBlock(cfg, rng_for(seed, "prior-policy", sid))
        res = run_subject(params, pol, cfg, seed, policy_name="random_each")
        datasets.append(outcome_data(res.blocks, space))
    return fit_prior(datasets, cfg, {"seed": seed, "subject_ids": list(subject_ids), "structure": structure})


# ---------------------------------------------------------------- per-run metrics


@dataclass
class RunMetrics:
    policy: str
    subject_id: int
    seed: int
    structure: str
    learner: bool
    transfer_gain: float  # last-session probes minus first-session probes (z)
    band_dist_probe: float  # |last-session probe mean - band centre| (z)
    band_dist_true: float  # |true skill - band centre| / resting sd (z)
    true_skill_end: float  # z
    fatigue_minutes: float  # integral of true fatigue over the run
    mean_rating: float
    artifact_rate: float  # flagged fraction during feedback
    shortcut_fraction: float  # true shortcut fraction during feedback
    rest_actions: int
    seconds: float


def run_metrics(res, params, policy: str, seconds: float) -> RunMetrics:
    blocks = res.blocks
    lat = res.latent_blocks
    sessions = sorted({b.session for b in blocks})
    first = [b.probe_gain for b in blocks if b.type == "probe" and b.session == sessions[0]]
    last_blocks = [b for b in blocks if b.type == "probe" and b.session == sessions[-1]]
    last = [b.probe_gain for b in last_blocks]
    centre_z = 0.5 * sum(last_blocks[-1].band_z)
    sd_last = last_blocks[-1].baseline_sd
    fb = [b for b in blocks if b.type == "feedback"]
    dt_min = res.meta["dt"] / 60.0
    fatigue_minutes = float(
        sum(0.5 * (l["fatigue_start"] + l["fatigue_end"]) * (b.stop - b.start) * dt_min for l, b in zip(lat, blocks))
    )
    return RunMetrics(
        policy=policy,
        subject_id=params.subject_id,
        seed=res.meta["seed"],
        structure=params.structure,
        learner=params.learner,
        transfer_gain=float(np.mean(last) - np.mean(first)),
        band_dist_probe=float(abs(np.mean(last) - centre_z)),
        band_dist_true=float(abs(params.band_center - res.final_skill()) / sd_last),
        true_skill_end=float(res.final_skill() / sd_last),
        fatigue_minutes=fatigue_minutes,
        mean_rating=float(np.mean([b.rating for b in blocks])),
        artifact_rate=float(np.mean([b.artifact_rate for b in fb])) if fb else 0.0,
        shortcut_fraction=float(np.mean([lat[b.index]["shortcut_fraction"] for b in fb])) if fb else 0.0,
        rest_actions=sum(1 for b in blocks if b.action == "rest" and b.slot is not None),
        seconds=seconds,
    )


def _job(args: tuple) -> tuple[dict[str, Any], dict[str, Any] | None]:
    cfg, policy, sid, seed, structure, prior_dict, want_log = args
    params = subject_params_for(cfg, COHORT_SEED, sid, structure)
    prior = PopulationPrior(**prior_dict) if prior_dict else None
    pol = make_policy(policy, cfg, rng_for(seed, "policy", policy, sid), prior=prior)
    t = time.time()
    res = run_subject(params, pol, cfg, seed, policy_name=policy)
    m = run_metrics(res, params, policy, time.time() - t)
    return asdict(m), (result_to_log(res) if want_log else None)


def run_cohort(
    cfg: Config,
    subject_ids: list[int],
    seeds: list[int],
    policies: list[str],
    prior: PopulationPrior | None,
    structure: str = "standard",
    workers: int = 1,
    log_dir: Path | None = None,
    log_subjects: int = 2,
) -> list[dict[str, Any]]:
    """Run every policy on every (subject, seed). Results do not depend on
    ``workers``: each job is seeded by its own keys."""
    prior_dict = prior.__dict__ if prior is not None else None
    jobs = [
        (cfg, pol, sid, seed, structure, prior_dict, log_dir is not None and i < log_subjects and seed == seeds[0])
        for i, sid in enumerate(subject_ids)
        for seed in seeds
        for pol in policies
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            outs = list(ex.map(_job, jobs, chunksize=1))
    else:
        outs = [_job(j) for j in jobs]
    rows = []
    for job, (row, log) in zip(jobs, outs):
        rows.append(row)
        if log is not None:
            _, pol, sid, seed, *_ = job
            write_log(log, Path(log_dir) / f"{structure}_s{sid}_seed{seed}_{pol}.nflog.json.gz")
    return rows


# ---------------------------------------------------------------- statistics

METRICS = (
    "transfer_gain",
    "band_dist_probe",
    "band_dist_true",
    "true_skill_end",
    "fatigue_minutes",
    "mean_rating",
    "artifact_rate",
    "shortcut_fraction",
    "rest_actions",
)


def cluster_bootstrap(values: dict[int, list[float]], n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean with a 95% percentile CI, resampling subjects (a subject's seeds
    are averaged first, so seeds are not treated as independent subjects)."""
    per = np.array([np.mean(v) for v in values.values()])
    est = float(per.mean())
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    lo, hi = np.percentile(per[idx].mean(1), [2.5, 97.5])
    return est, float(lo), float(hi)


def summarise(rows: list[dict[str, Any]], n_boot: int, seed: int = 0, reference: str = "oracle") -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    present = {r["policy"] for r in rows}
    policies = [p for p in POLICY_ORDER if p in present] + sorted(present - set(POLICY_ORDER))
    by = {(r["policy"], r["subject_id"], r["seed"]): r for r in rows}
    subjects = sorted({r["subject_id"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    learners = sorted({r["subject_id"] for r in rows if r["learner"]})
    out: dict[str, Any] = {"n_subjects": len(subjects), "seeds": seeds, "n_learners": len(learners), "policies": {}}

    def paired(pol_a: str, pol_b: str, subset: list[int]) -> tuple[float, float, float]:
        vals = {s: [by[(pol_a, s, sd)]["band_dist_true"] - by[(pol_b, s, sd)]["band_dist_true"] for sd in seeds] for s in subset}
        return cluster_bootstrap(vals, n_boot, rng)

    for pol in policies:
        res: dict[str, Any] = {}
        for metric in METRICS:
            vals = {s: [by[(pol, s, sd)][metric] for sd in seeds] for s in subjects}
            res[metric] = cluster_bootstrap(vals, n_boot, rng)
        if reference in present:
            res["regret"] = paired(pol, reference, subjects)
            if learners:
                res["regret_learners"] = paired(pol, reference, learners)
        for other in ("auto70", "random"):
            if other in present and other != pol:
                res[f"improvement_vs_{other}"] = paired(other, pol, subjects)
        res["seconds_per_run"] = float(np.mean([by[(pol, s, sd)]["seconds"] for s in subjects for sd in seeds]))
        out["policies"][pol] = res
    return out


def _fmt(t: tuple[float, float, float], d: int = 2) -> str:
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def markdown_table(summary: dict[str, Any], title: str) -> str:
    cols = [
        ("transfer_gain", "transfer gain (z, higher better)", 2),
        ("band_dist_true", "true band distance (z, lower better)", 2),
        ("band_dist_probe", "probe band distance (z)", 2),
        ("regret", "regret vs oracle (z)", 2),
        ("regret_learners", "regret, learners only (z)", 2),
        ("fatigue_minutes", "fatigue-minutes", 1),
        ("artifact_rate", "artifact rate", 3),
        ("shortcut_fraction", "true shortcut fraction", 3),
    ]
    lines = [
        f"### {title}",
        "",
        f"{summary['n_subjects']} subjects ({summary['n_learners']} learners), seeds {summary['seeds']}; "
        "mean with 95% subject-cluster bootstrap CI.",
        "",
        "| policy | " + " | ".join(c[1] for c in cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for pol, res in summary["policies"].items():
        cells = [_fmt(res[k], d) if k in res else "n/a" for k, _, d in cols]
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    lines.append("")
    imp = [(p, r) for p, r in summary["policies"].items() if "improvement_vs_auto70" in r or "improvement_vs_random" in r]
    if imp:
        lines += [
            "Paired reduction in true band distance (z); positive means the row policy ends closer to the band than the comparator:",
            "",
            "| policy | vs auto70 | vs random |",
            "|---|---|---|",
        ]
        for p, r in imp:
            a = _fmt(r["improvement_vs_auto70"]) if "improvement_vs_auto70" in r else "n/a"
            b = _fmt(r["improvement_vs_random"]) if "improvement_vs_random" in r else "n/a"
            lines.append(f"| {p} | {a} | {b} |")
        lines.append("")
    return "\n".join(lines)


def evaluate(cfg: Config, out_dir: str | Path, workers: int = 1, quick: bool = False) -> dict[str, Any]:
    ev = cfg.evaluation
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_train, n_test, n_robust = (6, 6, 4) if quick else (ev.n_train, ev.n_test, ev.n_robust)
    seeds = list(ev.seeds[:1] if quick else ev.seeds)
    t0 = time.time()
    prior = train_prior(cfg, ev.train_seed, list(range(n_train)))
    prior.save(out_dir / "prior.json")
    test_ids = [ev.test_subject_offset + i for i in range(n_test)]
    robust_ids = [ev.test_subject_offset + 5000 + i for i in range(n_robust)]
    policies = list(ev.policies)
    rows = run_cohort(cfg, test_ids, seeds, policies, prior, "standard", workers, out_dir / "logs")
    rows_alt = run_cohort(cfg, robust_ids, seeds, policies, prior, "alt", workers, out_dir / "logs")
    summ = summarise(rows, ev.bootstrap)
    summ_alt = summarise(rows_alt, ev.bootstrap)
    result = {
        "config_digest": cfg.digest(),
        "config": cfg.to_dict(),
        "n_train": n_train,
        "standard": summ,
        "robustness_alt": summ_alt,
        "rows": rows,
        "rows_alt": rows_alt,
        "wall_seconds": time.time() - t0,
    }
    (out_dir / "evaluation.json").write_text(json.dumps(result, indent=1, default=float))
    md = [
        "# nfsim evaluation",
        "",
        f"Config digest `{cfg.digest()}`. Population prior trained on {n_train} subjects disjoint from both test cohorts. "
        f"Wall time {result['wall_seconds'] / 60:.1f} min.",
        "",
        markdown_table(summ, "Standard subjects (model family the optimizer was designed for)"),
        markdown_table(summ_alt, "Robustness: structurally different subjects (`alt`), same optimizer and prior"),
    ]
    (out_dir / "evaluation.md").write_text("\n".join(md), encoding="utf-8")
    return result
