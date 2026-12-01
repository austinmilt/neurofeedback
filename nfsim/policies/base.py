"""Policy interface.

A policy chooses the rule for each feedback block. It sees only observables:
``SubjectInfo`` (clinical target band, sampling settings) at the start and a
list of ``ObservedBlock`` records afterwards. It never receives the
``Subject`` object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import Config
from ..rule import RuleParams


@dataclass(frozen=True)
class SubjectInfo:
    """What a clinician would know before the first session."""

    subject_id: int
    band_abs: tuple[float, float]
    d: int
    dt: float
    n_sessions: int
    feedback_per_session: int


@dataclass(frozen=True)
class DecisionContext:
    session: int
    slot: int  # feedback slot index within the session
    global_slot: int  # feedback slot index over the whole run
    n_slots_total: int
    baseline_mu: float
    baseline_sd: float
    band_z: tuple[float, float]


@dataclass
class Decision:
    """A rule, or ``rule=None`` for a rest block."""

    rule: RuleParams | None
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def action(self) -> str:
        return "rest" if self.rule is None else "feedback"


@dataclass(frozen=True)
class ObservedBlock:
    """Everything a policy may know about a completed block."""

    index: int
    session: int
    type: str  # rest | feedback | probe | id_random | yoked
    slot: int | None
    start: int
    stop: int
    rule: RuleParams | None
    action: str
    yoked_source: int | None
    baseline_mu: float
    baseline_sd: float
    band_z: tuple[float, float]
    feature: np.ndarray
    feature_z: np.ndarray
    smoothed_z: np.ndarray
    threshold_z: np.ndarray
    reward: np.ndarray
    penalty: np.ndarray
    u_visual: np.ndarray
    u_audio: np.ndarray
    artifact: np.ndarray
    flag: np.ndarray
    rating: int
    probe_gain: float | None
    reward_rate: float | None
    artifact_rate: float


class Policy:
    name = "policy"

    def __init__(self, cfg: Config, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng

    def begin(self, info: SubjectInfo) -> None:
        self.info = info

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        raise NotImplementedError


class ConstantPolicy(Policy):
    """Uses one fixed rule (with adaptive threshold) for every block."""

    name = "constant"

    def __init__(self, cfg: Config, rng: np.random.Generator, rule: RuleParams | None = None) -> None:
        super().__init__(cfg, rng)
        self.rule = rule or RuleParams.default(cfg.default_rule)

    def propose(self, history: list[ObservedBlock], ctx: DecisionContext) -> Decision:
        return Decision(self.rule)
