"""All configuration in one place.

Every tunable number in the package is defined here. A TOML file can override
any field (see ``load_config``); the full resolved configuration is written
into every run log.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BlockDurations:
    """Block lengths in seconds."""

    rest: float = 60.0
    rest_end: float = 30.0
    probe: float = 30.0
    feedback: float = 90.0
    id_random: float = 45.0
    yoked: float = 60.0


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.1
    d: int = 1
    # Read-out vector w (normalised). None means e_1.
    readout: tuple[float, ...] | None = None
    n_sessions: int = 10
    durations: BlockDurations = field(default_factory=BlockDurations)
    feedback_per_session: int = 6
    # id_random block in sessions where session % id_random_every == 0.
    id_random_every: int = 3
    # yoked block in sessions where session % yoked_every == 1, after this many
    # feedback blocks.
    yoked_every: int = 2
    yoked_after: int = 3
    probe_settle_s: float = 2.0
    # Contingency window used by the subject (seconds).
    credit_window_s: float = 0.5
    # Artifact flagging (observable channel, fixed rule).
    artifact_threshold: float = 2.5
    artifact_dilate: int = 1
    # Feedback display.
    b0: float = 0.3
    r_min: float = 0.25
    eta_theta: float = 0.01
    theta_min: float = -3.0
    theta_band_margin: float = 0.2
    penalty_offset: float = 1.0
    penalty_mode: str = "withdrawal"  # or "aversive"
    # id_random stimulus.
    id_levels: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    id_segment_s: tuple[float, float] = (1.0, 3.0)
    # Slow facilitation component of the "alt" structure (seconds).
    alt_slow_tau_s: float = 20.0


@dataclass(frozen=True)
class PopulationConfig:
    """Hyperprior over subject parameters. (lo, hi) means uniform unless the
    name is in ``log_uniform``."""

    ar_order: tuple[int, int] = (1, 4)
    phi_tot: tuple[float, float] = (0.70, 0.95)
    ar_decay: tuple[float, float] = (0.3, 0.7)
    rho_dim: tuple[float, float] = (0.0, 0.5)
    sigma_m: tuple[float, float] = (0.4, 1.0)
    tau_drift_s: tuple[float, float] = (60.0, 600.0)
    sigma_drift: tuple[float, float] = (0.05, 0.3)
    sigma_session: tuple[float, float] = (0.0, 0.3)
    fac_gain_visual: tuple[float, float] = (0.0, 0.5)
    fac_gain_audio: tuple[float, float] = (0.0, 0.35)
    fac_K: tuple[float, float] = (0.2, 1.0)
    fac_delay: tuple[int, int] = (1, 5)
    tau_f_s: tuple[float, float] = (0.3, 1.5)
    tau_v_s: tuple[float, float] = (1.0, 3.0)
    psi: tuple[float, float] = (0.0, 0.4)
    credit_lag_s: tuple[float, float] = (0.2, 0.8)
    eta_R: tuple[float, float] = (0.4, 1.5)
    eta_P_ratio: tuple[float, float] = (0.0, 0.6)
    nonlearner_fraction: float = 0.2
    r_star: tuple[float, float] = (0.25, 0.8)
    w_r: tuple[float, float] = (0.6, 1.4)
    I_half: tuple[float, float] = (0.15, 0.5)
    omega_visual: tuple[float, float] = (0.2, 0.8)
    S_max: tuple[float, float] = (2.0, 3.5)
    S0_sd: float = 0.05
    lambda_f: tuple[float, float] = (0.002, 0.01)
    lambda_s: tuple[float, float] = (0.03, 0.15)
    gamma: tuple[float, float] = (1.0, 3.0)
    kappa_F: tuple[float, float] = (0.06, 0.20)
    kappa_P: tuple[float, float] = (0.5, 2.0)
    kappa_e: tuple[float, float] = (0.005, 0.02)
    tau_rest_min: tuple[float, float] = (1.5, 5.0)
    tau_active_min: tuple[float, float] = (15.0, 30.0)
    rho_night: tuple[float, float] = (0.05, 0.2)
    sigma_rating: tuple[float, float] = (0.5, 1.2)
    h0: tuple[float, float] = (0.0, 0.15)
    eta_h: tuple[float, float] = (0.0, 1.0)
    lambda_h: tuple[float, float] = (0.02, 0.08)
    p_on: float = 0.03
    p_off: float = 0.08
    kappa_s: tuple[float, float] = (0.5, 1.5)
    alpha_s: tuple[float, float] = (0.8, 3.0)
    sigma_a: tuple[float, float] = (0.4, 0.8)
    blink_rate: tuple[float, float] = (0.05, 0.25)
    kappa_blink: tuple[float, float] = (0.0, 0.6)
    mu0_sd: float = 1.0
    band_lo: tuple[float, float] = (0.6, 1.2)
    band_width: float = 1.0
    log_uniform: tuple[str, ...] = ("tau_drift_s", "eta_R")
    # "alt" structure extras.
    alt_t_df: float = 3.0
    alt_slow_gain: tuple[float, float] = (0.1, 0.35)
    alt_habituation: tuple[float, float] = (0.002, 0.01)  # per minute of exposure
    alt_motivation_sd: float = 0.5


@dataclass(frozen=True)
class RuleBounds:
    target_rate: tuple[float, float] = (0.10, 0.90)
    gain: tuple[float, float] = (0.5, 5.0)  # log scale
    penalty_weight: tuple[float, float] = (0.0, 1.0)
    window: tuple[int, int] = (1, 20)  # samples, log scale
    intensity_visual: tuple[float, float] = (0.1, 1.0)
    intensity_audio: tuple[float, float] = (0.0, 1.0)


@dataclass(frozen=True)
class DefaultRule:
    """Rule used by the fixed / auto70 baselines."""

    target_rate: float = 0.70
    gain: float = 2.0
    penalty_weight: float = 0.0
    window: int = 5
    intensity_visual: float = 0.8
    intensity_audio: float = 0.5


@dataclass(frozen=True)
class Limits:
    fatigue_rating: float = 6.0
    artifact_rate: float = 0.15


@dataclass(frozen=True)
class OptimizerConfig:
    n_sobol: int = 384
    n_local: int = 64
    local_sd: float = 0.08
    beta: float = 1.0
    beta_safety: float = 1.0
    lengthscale: float = 0.4
    context_lengthscale: float = 0.5
    # Grids for per-subject marginal-likelihood choice of GP scales.
    signal_var_grid: tuple[float, ...] = (0.0025, 0.01, 0.04)
    noise_var_grid: tuple[float, ...] = (0.01, 0.03, 0.08)
    # Prior ridge for the population linear model.
    prior_ridge: float = 1.0
    # Random search baseline: fraction of feedback blocks spent exploring.
    random_explore_fraction: float = 1.0 / 3.0
    # Oracle.
    oracle_candidates: int = 48
    oracle_sim_s: float = 30.0


@dataclass(frozen=True)
class EvalConfig:
    n_train: int = 30
    n_test: int = 60
    seeds: tuple[int, ...] = (0, 1, 2)
    train_seed: int = 1000
    test_subject_offset: int = 10_000
    policies: tuple[str, ...] = ("fixed", "auto70", "random", "bo", "bo_flat", "oracle")
    bootstrap: int = 2000
    n_robust: int = 30


@dataclass(frozen=True)
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    rule_bounds: RuleBounds = field(default_factory=RuleBounds)
    default_rule: DefaultRule = field(default_factory=DefaultRule)
    limits: Limits = field(default_factory=Limits)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, default=list).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def _override(obj: Any, data: dict[str, Any]) -> Any:
    changes = {}
    for key, value in data.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown config key {key!r} for {type(obj).__name__}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            changes[key] = _override(current, value)
        elif isinstance(current, tuple) and isinstance(value, list):
            changes[key] = tuple(value)
        else:
            changes[key] = value
    return dataclasses.replace(obj, **changes)


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Default config, optionally overridden by a TOML file and keyword dicts."""
    cfg = Config()
    if path is not None:
        with open(path, "rb") as fh:
            cfg = _override(cfg, tomllib.load(fh))
    if overrides:
        cfg = _override(cfg, overrides)
    return cfg


def config_from_dict(data: dict[str, Any]) -> Config:
    return _override(Config(), data)
