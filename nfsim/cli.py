"""Command line: ``python -m nfsim <command> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config, load_config
from .rng import rng_for


def _cfg(args: argparse.Namespace) -> Config:
    return load_config(getattr(args, "config", None))


def subject_params_for(cfg: Config, seed: int, subject: int, structure: str = "standard"):
    """Deterministic subject draw shared by every command."""
    from .subject import sample_subject

    return sample_subject(cfg.population, cfg.sim, rng_for(seed, "params", subject, structure), subject_id=subject, structure=structure)


def cmd_simulate(args: argparse.Namespace) -> int:
    from .policies import make_policy
    from .runlog import write_log
    from .session import run_subject

    cfg = _cfg(args)
    params = subject_params_for(cfg, args.seed, args.subject, args.structure)
    kw = {}
    if args.prior:
        from .policies.prior import PopulationPrior

        kw["prior"] = PopulationPrior.load(args.prior)
    policy = make_policy(args.policy, cfg, rng_for(args.seed, "policy", args.policy, args.subject), **kw)
    res = run_subject(params, policy, cfg, args.seed, policy_name=args.policy)
    out = Path(args.out or f"runs/{args.policy}_s{args.subject}_seed{args.seed}.nflog.json.gz")
    write_log(res, out)
    probes = [b.probe_gain for b in res.probes()]
    print(f"wrote {out}  samples={res.meta['n_samples']}  first probe={probes[0]:+.2f}  last probe={probes[-1]:+.2f}")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from .replay import build_replay

    out = build_replay(args.logs, args.out)
    print(f"wrote {out}")
    return 0


def cmd_identify(args: argparse.Namespace) -> int:
    import json

    import numpy as np

    from .identify import blocks_from_log, identify, recovery_report
    from .runlog import read_log

    log = read_log(args.log)
    blocks = blocks_from_log(log)
    est = identify(blocks, log["meta"]["dt"])
    sp, f, le = est.spontaneous, est.facilitation, est.learning
    print(f"spontaneous: AR({sp.order}) coefs={np.round(sp.ar, 3).tolist()} signal sd={np.sqrt(sp.signal_var):.2f} noise sd={sp.sigma_noise:.2f}")
    if f is not None:
        for c, name in enumerate(("visual", "audio")):
            print(f"facilitation {name}: gain={f.gain[c]:+.2f} (se {f.gain_se[c]:.2f}) latency={f.latency_s(c):.2f}s K={f.K[c]:.2g}")
    fmt = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    print(f"probe increment per feedback block: {fmt(le.feedback_increment)} (n={le.n_feedback})")
    print(f"probe increment per yoked block:    {fmt(le.yoked_increment)} (n={le.n_yoked})")
    print(f"in-session minus probe (facilitation-inflated): {fmt(le.in_session_minus_probe)}")
    print(f"between-session change: {fmt(le.between_session_change)}")
    print(f"drift: within-session sd={est.drift.within_session_sd:.2f} across-session sd={est.drift.across_session_sd:.2f}")
    for name, e in (("naive", est.naive_penalty), ("randomised", est.randomized_penalty)):
        print(f"penalty effect ({name}): {e.mean:+.3f} [{e.lo:+.3f}, {e.hi:+.3f}] n={e.n}")
    if args.recovery:
        if "latent" not in log:
            print("log has no ground truth; cannot run recovery check")
            return 1
        rep = recovery_report(est, log["latent"]["params"], log["latent"]["blocks"], blocks)
        print("recovery vs ground truth:")
        print(json.dumps(rep, indent=2, default=float))
    return 0


def cmd_train_prior(args: argparse.Namespace) -> int:
    from .evaluate import train_prior

    cfg = _cfg(args)
    ev = cfg.evaluation
    n = args.n or ev.n_train
    prior = train_prior(cfg, ev.train_seed, list(range(n)), args.structure)
    out = prior.save(args.out)
    print(f"wrote {out} (trained on {n} subjects, seed {ev.train_seed})")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .evaluate import evaluate

    cfg = _cfg(args)
    res = evaluate(cfg, args.out, workers=args.workers, quick=args.quick)
    print((Path(args.out) / "evaluation.md").read_text(encoding="utf-8"))
    print(f"wrote {args.out}/evaluation.json, evaluation.md, prior.json, logs/  ({res['wall_seconds'] / 60:.1f} min)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="nfsim", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="run one subject under one policy and write a log")
    s.add_argument("--policy", default="auto70")
    s.add_argument("--subject", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--structure", default="standard", choices=["standard", "alt"])
    s.add_argument("--prior", help="population prior JSON (for bo)")
    s.add_argument("--config", help="TOML overrides")
    s.add_argument("--out")
    s.set_defaults(func=cmd_simulate)

    r = sub.add_parser("replay", help="turn one or two logs into a self-contained HTML replay")
    r.add_argument("logs", nargs="+", help="one log, or two logs of the same subject to compare")
    r.add_argument("-o", "--out", default="replay.html")
    r.set_defaults(func=cmd_replay)

    t = sub.add_parser("train-prior", help="fit the population prior on a training cohort")
    t.add_argument("--n", type=int, help="number of training subjects (default from config)")
    t.add_argument("--structure", default="standard", choices=["standard", "alt"])
    t.add_argument("--config", help="TOML overrides")
    t.add_argument("-o", "--out", default="results/prior.json")
    t.set_defaults(func=cmd_train_prior)

    e = sub.add_parser("evaluate", help="train the prior, run every policy on test and robustness cohorts, report CIs")
    e.add_argument("--out", default="results")
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--quick", action="store_true", help="tiny cohorts, for a smoke test")
    e.add_argument("--config", help="TOML overrides")
    e.set_defaults(func=cmd_evaluate)

    i = sub.add_parser("identify", help="estimate spontaneous, facilitation and learning components from a log")
    i.add_argument("log")
    i.add_argument("--recovery", action="store_true", help="compare estimates with the log's ground truth")
    i.set_defaults(func=cmd_identify)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
