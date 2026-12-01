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
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
