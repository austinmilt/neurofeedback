"""Simulated subject: ground truth fast and slow dynamics.

See DESIGN.md section 2 for the equations. The subject never sees the rule;
it receives a stimulus stream and reward/penalty displays through the session
runner and the closed-loop kernel.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal as sps

from .config import PopulationConfig, SimConfig
from .guard import check_latent_access
from .kernel import ChannelState

CHANNELS = ("visual", "audio")


@dataclass
class SubjectParams:
    """True parameters of one subject. Never shown to policies."""

    subject_id: int
    structure: str  # "standard" or "alt"
    d: int
    w: list[float]
    mu0: float
    band_lo: float  # relative to mu0, in resting-SD units of the read-out
    band_hi: float
    # spontaneous
    ar_coefs: list[float]
    rho_dim: float
    sigma_eta: float
    sigma_m: float
    tau_drift_s: float
    sigma_drift: float
    sigma_session: float
    # facilitation (per channel, ordered as CHANNELS)
    fac_gain: list[float]
    fac_K: list[float]
    fac_delay: list[int]
    fac_dirs: list[list[float]]
    tau_f_s: float
    # volition and learning
    tau_v_s: float
    psi: float
    credit_lag_s: float
    learner: bool
    eta_R: float
    eta_P: float
    r_star: float
    w_r: float
    I_half: float
    omega: list[float]
    S_max: float
    S0: float
    lambda_f: float
    lambda_s: float
    gamma: float
    # fatigue
    kappa_F: float
    kappa_P: float
    kappa_e: float
    tau_rest_min: float
    tau_active_min: float
    rho_night: float
    sigma_rating: float
    # shortcut and artifacts
    h0: float
    eta_h: float
    lambda_h: float
    p_on: float
    p_off: float
    kappa_s: float
    alpha_s: float
    sigma_a: float
    blink_rate: float
    kappa_blink: float
    # "alt" structure extras (unused for "standard")
    alt_t_df: float = 0.0
    alt_slow_gain: list[float] = field(default_factory=lambda: [0.0, 0.0])
    alt_habituation: float = 0.0
    alt_motivation_sd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SubjectParams":
        return cls(**data)

    @property
    def band_center(self) -> float:
        return 0.5 * (self.band_lo + self.band_hi)


def ar_coefficients(order: int, phi_tot: float, decay: float) -> list[float]:
    weights = decay ** np.arange(order)
    return list(phi_tot * weights / weights.sum())


def ar_stationary_var(coefs: list[float], n: int = 4000) -> float:
    """Stationary variance of an AR process with unit innovation variance."""
    a = np.r_[1.0, -np.asarray(coefs)]
    impulse = np.zeros(n)
    impulse[0] = 1.0
    h = sps.lfilter([1.0], a, impulse)
    return float(np.sum(h**2))


def _u(rng: np.random.Generator, bounds: tuple[float, float], log: bool = False) -> float:
    lo, hi = bounds
    if log:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def sample_subject(
    pop: PopulationConfig,
    sim: SimConfig,
    rng: np.random.Generator,
    subject_id: int = 0,
    structure: str = "standard",
    learner: bool | None = None,
) -> SubjectParams:
    """Draw one subject from the population hyperprior."""
    log = set(pop.log_uniform)

    def u(name: str) -> float:
        return _u(rng, getattr(pop, name), name in log)

    d = sim.d
    w = np.zeros(d)
    if sim.readout is None:
        w[0] = 1.0
    else:
        w = _unit(np.asarray(sim.readout, dtype=float))
    order = int(rng.integers(pop.ar_order[0], pop.ar_order[1] + 1))
    coefs = ar_coefficients(order, u("phi_tot"), u("ar_decay"))
    sigma_eta = float(1.0 / np.sqrt(ar_stationary_var(coefs)))

    fac_dirs = []
    for _ in CHANNELS:
        if d == 1:
            fac_dirs.append([1.0])
        else:
            # Mostly along the read-out, partly elsewhere.
            v = w + 0.5 * rng.standard_normal(d)
            fac_dirs.append(list(_unit(v)))

    is_learner = bool(rng.uniform() >= pop.nonlearner_fraction) if learner is None else learner
    eta_R = u("eta_R")
    eta_P = eta_R * u("eta_P_ratio")
    if not is_learner:
        eta_R = 0.0
        eta_P = 0.0
    om_v = u("omega_visual")
    band_lo = u("band_lo")

    params = SubjectParams(
        subject_id=subject_id,
        structure=structure,
        d=d,
        w=list(w),
        mu0=float(rng.normal(0.0, pop.mu0_sd)),
        band_lo=band_lo,
        band_hi=band_lo + pop.band_width,
        ar_coefs=coefs,
        rho_dim=u("rho_dim"),
        sigma_eta=sigma_eta,
        sigma_m=u("sigma_m"),
        tau_drift_s=u("tau_drift_s"),
        sigma_drift=u("sigma_drift"),
        sigma_session=u("sigma_session"),
        fac_gain=[u("fac_gain_visual"), u("fac_gain_audio")],
        fac_K=[u("fac_K"), u("fac_K")],
        fac_delay=[int(rng.integers(pop.fac_delay[0], pop.fac_delay[1] + 1)) for _ in CHANNELS],
        fac_dirs=fac_dirs,
        tau_f_s=u("tau_f_s"),
        tau_v_s=u("tau_v_s"),
        psi=u("psi"),
        credit_lag_s=u("credit_lag_s"),
        learner=is_learner,
        eta_R=eta_R,
        eta_P=eta_P,
        r_star=u("r_star"),
        w_r=u("w_r"),
        I_half=u("I_half"),
        omega=[om_v, 1.0 - om_v],
        S_max=u("S_max"),
        S0=float(rng.normal(0.0, pop.S0_sd)),
        lambda_f=u("lambda_f"),
        lambda_s=u("lambda_s"),
        gamma=u("gamma"),
        kappa_F=u("kappa_F"),
        kappa_P=u("kappa_P"),
        kappa_e=u("kappa_e"),
        tau_rest_min=u("tau_rest_min"),
        tau_active_min=u("tau_active_min"),
        rho_night=u("rho_night"),
        sigma_rating=u("sigma_rating"),
        h0=u("h0"),
        eta_h=u("eta_h"),
        lambda_h=u("lambda_h"),
        p_on=pop.p_on,
        p_off=pop.p_off,
        kappa_s=u("kappa_s"),
        alpha_s=u("alpha_s"),
        sigma_a=u("sigma_a"),
        blink_rate=u("blink_rate"),
        kappa_blink=u("kappa_blink"),
    )
    if structure == "alt":
        params.alt_t_df = pop.alt_t_df
        params.alt_slow_gain = [u("alt_slow_gain"), u("alt_slow_gain")]
        params.alt_habituation = u("alt_habituation")
        params.alt_motivation_sd = pop.alt_motivation_sd
    elif structure != "standard":
        raise ValueError(f"unknown structure {structure!r}")
    return params


def logit(p: float) -> float:
    p = min(max(p, 1e-3), 1 - 1e-3)
    return float(np.log(p / (1 - p)))


@dataclass
class OpenLoop:
    """Feedback-independent components of a block, prepared before the loop."""

    n: int
    effort: float
    base_proj: np.ndarray  # read-out of everything except facilitation
    neural: np.ndarray  # w . (s + v)
    volitional: np.ndarray  # w . v
    drift: np.ndarray
    shortcut: np.ndarray  # q_t in {0, 1}
    artifact: np.ndarray  # observed artifact channel
    y_nofac: np.ndarray | None  # (n, d) full vector without facilitation, d > 1 only


@dataclass
class SlowSummary:
    skill_start: float
    skill_end: float
    fatigue_start: float
    fatigue_end: float
    shortcut_start: float
    shortcut_end: float
    contingency_reward: float
    contingency_penalty: float
    reward_rate: float
    learning_shape: float
    salience: float
    shortcut_fraction: float
    rating: int

    def latent_dict(self) -> dict[str, float]:
        d = dataclasses.asdict(self)
        d.pop("rating")
        return d


class Subject:
    """Stateful simulated subject.

    Public latent attributes (``skill``, ``fatigue``, ``shortcut_propensity``,
    ``params``) are guarded: reading them inside a policy call raises
    ``LatentAccessError``.
    """

    def __init__(self, params: SubjectParams, sim: SimConfig) -> None:
        self._p = params
        self.sim = sim
        dt = sim.dt
        self._w = np.asarray(params.w, dtype=float)
        self._S = float(params.S0)
        self._F = 0.0
        self._h = float(params.h0)
        self._m = len(params.ar_coefs)
        self._a = np.r_[1.0, -np.asarray(params.ar_coefs)]
        self._ar_hist = np.zeros((self._m, params.d))  # most recent first
        self._chol = np.linalg.cholesky(
            (1 - params.rho_dim) * np.eye(params.d) + params.rho_dim * np.ones((params.d, params.d))
        )
        self._drift = 0.0
        self._offset = 0.0
        self._v = np.zeros(params.d)
        self._q = 0
        self._exposure_min = 0.0
        self._motivation = 1.0
        self._session = -1
        self._lag = max(1, int(round(params.credit_lag_s / dt)))
        self._H = max(1, int(round(sim.credit_window_s / dt)))
        slow_gain = params.alt_slow_gain if params.structure == "alt" else [0.0, 0.0]
        self.channels = [
            ChannelState(
                delay=int(params.fac_delay[i]),
                a_fast=dt / params.tau_f_s,
                gain=float(params.fac_gain[i]),
                K=float(params.fac_K[i]),
                proj=float(np.dot(self._w, params.fac_dirs[i])),
                a_slow=dt / sim.alt_slow_tau_s,
                gain_slow=float(slow_gain[i]),
            )
            for i in range(len(CHANNELS))
        ]
        self._pending: OpenLoop | None = None

    # ----- guarded latent accessors -----
    @property
    def params(self) -> SubjectParams:
        check_latent_access("params")
        return self._p

    @property
    def skill(self) -> float:
        check_latent_access("skill")
        return self._S

    @property
    def fatigue(self) -> float:
        check_latent_access("fatigue")
        return self._F

    @property
    def shortcut_propensity(self) -> float:
        check_latent_access("shortcut_propensity")
        return self._h

    def clone(self) -> "Subject":
        return copy.deepcopy(self)

    @property
    def band_abs(self) -> tuple[float, float]:
        """Clinical target band in absolute read-out units (known to the rule)."""
        p = self._p
        return (p.mu0 + p.band_lo, p.mu0 + p.band_hi)

    @property
    def d(self) -> int:
        return self._p.d

    @property
    def readout(self) -> np.ndarray:
        return self._w.copy()

    # ----- session / block lifecycle -----
    def start_session(self, session: int, rng: np.random.Generator) -> None:
        p = self._p
        if self._session >= 0:
            self._S *= float(np.exp(-p.lambda_s))
            self._F *= p.rho_night
        self._session = session
        self._offset = float(rng.normal(0.0, p.sigma_session))
        self._drift = 0.0
        self._v[:] = 0.0
        self._q = 0
        if p.structure == "alt":
            self._motivation = float(np.exp(rng.normal(0.0, p.alt_motivation_sd)))
        # Burn in the AR state to its stationary distribution.
        self._ar_hist[:] = 0.0
        self._spontaneous(300, rng)
        for ch in self.channels:
            ch.z_fast = 0.0
            ch.z_slow = 0.0
            ch.buf = [0.0] * ch.delay
            ch.ptr = 0
        if p.structure == "alt":
            hab = float(np.exp(-p.alt_habituation * self._exposure_min))
            for i, ch in enumerate(self.channels):
                ch.gain = p.fac_gain[i] * hab
                ch.gain_slow = p.alt_slow_gain[i] * hab

    def _innovations(self, n: int, rng: np.random.Generator) -> np.ndarray:
        p = self._p
        if p.structure == "alt" and p.alt_t_df > 2:
            nu = p.alt_t_df
            z = rng.standard_t(nu, size=(n, p.d)) * np.sqrt((nu - 2) / nu)
        else:
            z = rng.standard_normal((n, p.d))
        return p.sigma_eta * (z @ self._chol.T)

    def _spontaneous(self, n: int, rng: np.random.Generator) -> np.ndarray:
        eta = self._innovations(n, rng)
        out = np.empty_like(eta)
        for j in range(self._p.d):
            zi = sps.lfiltic([1.0], self._a, self._ar_hist[:, j])
            out[:, j], _ = sps.lfilter([1.0], self._a, eta[:, j], zi=zi)
        hist = np.vstack([out[::-1], self._ar_hist])[: self._m]
        self._ar_hist = hist
        return out

    def prepare_block(self, n: int, effort: float, rng: np.random.Generator) -> OpenLoop:
        """Generate the feedback-independent part of the next ``n`` samples."""
        p = self._p
        dt = self.sim.dt
        s = self._spontaneous(n, rng)

        # Drift (OU along w) plus session offset.
        a = dt / p.tau_drift_s
        xi = rng.standard_normal(n) * p.sigma_drift * np.sqrt(2 * a)
        drift = np.empty(n)
        x = self._drift
        for t in range(n):
            x = x * (1 - a) + xi[t]
            drift[t] = x
        self._drift = x
        drift = drift + self._offset

        # Volition: first-order approach to e * S * (1 - psi F) along w.
        target = effort * self._S * (1.0 - p.psi * self._F)
        av = dt / p.tau_v_s
        v_proj0 = float(np.dot(self._w, self._v))
        decay = (1 - av) ** np.arange(1, n + 1)
        v_proj = target + (v_proj0 - target) * decay
        self._v = self._w * v_proj[-1]

        # Shortcut chain.
        q = np.zeros(n)
        if effort > 0:
            p_on = effort * self._h * p.p_on
            uu = rng.uniform(size=n)
            state = self._q
            for t in range(n):
                if state == 0:
                    state = 1 if uu[t] < p_on else 0
                else:
                    state = 0 if uu[t] < p.p_off else 1
                q[t] = state
            self._q = state
        else:
            rng.uniform(size=n)  # keep stream alignment independent of effort
            self._q = 0

        # Blinks.
        blink_art = np.zeros(n)
        n_blinks = rng.poisson(p.blink_rate * n * dt)
        starts = rng.integers(0, n, size=n_blinks)
        amps = rng.uniform(2.0, 5.0, size=n_blinks)
        for st, amp in zip(starts, amps):
            blink_art[st : st + 3] = np.maximum(blink_art[st : st + 3], amp)
        blink_feat = p.kappa_blink * blink_art / 3.5

        eps = rng.standard_normal((n, p.d)) * p.sigma_m
        art = np.abs(p.sigma_a * rng.standard_normal(n)) + p.alpha_s * q + blink_art

        w = self._w
        s_proj = s @ w
        eps_proj = eps @ w
        base = p.mu0 + s_proj + v_proj + drift + p.kappa_s * q + blink_feat + eps_proj
        y_nofac = None
        if p.d > 1:
            y_nofac = (
                p.mu0 * w
                + s
                + np.outer(v_proj, w)
                + np.outer(drift + p.kappa_s * q + blink_feat, w)
                + eps
            )
        ol = OpenLoop(
            n=n,
            effort=effort,
            base_proj=base,
            neural=s_proj + v_proj,
            volitional=v_proj,
            drift=drift,
            shortcut=q,
            artifact=art,
            y_nofac=y_nofac,
        )
        self._pending = ol
        return ol

    def full_signal(self, ol: OpenLoop, fac_channels: np.ndarray) -> np.ndarray | None:
        """Full d-dimensional observation (d > 1 only)."""
        if ol.y_nofac is None:
            return None
        dirs = np.asarray(self._p.fac_dirs)  # (n_channels, d)
        return ol.y_nofac + fac_channels @ dirs

    def finish_block(
        self,
        block_type: str,
        reward: np.ndarray,
        penalty: np.ndarray,
        u_visual: np.ndarray,
        u_audio: np.ndarray,
        intensities: tuple[float, float],
        flags: np.ndarray,
        rng: np.random.Generator,
    ) -> SlowSummary:
        """Slow (per block) update. Returns latent summary plus the observed rating."""
        assert self._pending is not None, "prepare_block must precede finish_block"
        ol = self._pending
        self._pending = None
        p = self._p
        sim = self.sim
        n = ol.n
        T = n * sim.dt / 60.0
        S0, F0, h0 = self._S, self._F, self._h

        # Contingency on own internally generated state.
        lag, H = self._lag, self._H
        kernel = np.ones(H) / H
        nbar_full = np.convolve(ol.neural, kernel, mode="full")[: n]  # mean of n[t-H+1..t]
        start = lag + H
        cR = cP = 0.0
        if n > start + 10:
            nbar = nbar_full[: n - lag]  # aligned so nbar[t - lag]
            r_seg = reward[lag:][H:]
            p_seg = penalty[lag:][H:]
            nb_seg = nbar[H:]
            cR = _corr(r_seg, nb_seg)
            cP = _corr(p_seg, -nb_seg)

        ok = ~flags
        reward_rate = float(np.mean(reward[ok] > 0)) if ok.any() else 0.0
        has_display = bool(np.any(reward > 0) or np.any(penalty > 0))
        om = np.asarray(p.omega)
        I_v, I_a = intensities
        if has_display:
            disp = om[0] * I_v * (sim.b0 + (1 - sim.b0) * reward) + om[1] * I_a * (sim.b0 + (1 - sim.b0) * reward)
            I_bar = float(np.mean(disp))
        else:
            I_bar = 0.0
        salience = I_bar / (I_bar + p.I_half) if I_bar > 0 else 0.0

        if p.structure == "alt":
            x = logit(max(reward_rate, 1e-3)) - (logit(p.r_star) - 1.0)
            shape = 1.0 / (1.0 + np.exp(-4.0 * x))
            if reward_rate > min(0.95, p.r_star + 0.15):
                shape *= 0.3
            eta_scale = self._motivation
        else:
            shape = float(np.exp(-((logit(reward_rate) - logit(p.r_star)) ** 2) / (2 * p.w_r**2))) if reward_rate > 0 else 0.0
            eta_scale = 1.0

        D = T * (1.0 - F0) ** p.gamma * salience * eta_scale * (p.eta_R * shape * cR + p.eta_P * cP)
        S = S0
        if D > 0:
            S += D * max(0.0, 1.0 - S / p.S_max)
        else:
            S += D
        S *= float(np.exp(-p.lambda_f * T))
        self._S = S

        # Fatigue.
        I_all = float(np.mean(om[0] * u_visual + om[1] * u_audio))
        p_bar = float(np.mean(penalty))
        F = F0 + T * (p.kappa_F * I_all * (1 + p.kappa_P * p_bar) + p.kappa_e * ol.effort) * (1 - F0)
        tau = p.tau_rest_min if block_type == "rest" else p.tau_active_min
        F *= float(np.exp(-T / tau))
        self._F = float(min(max(F, 0.0), 1.0))
        self._exposure_min += T * I_all

        # Shortcut propensity.
        q = ol.shortcut > 0
        adv = 0.0
        if q.sum() >= 5 and (~q).sum() >= 5:
            adv = float(np.mean(reward[q] > 0) - np.mean(reward[~q] > 0))
        h = h0 + T * (p.eta_h * max(adv, 0.0) * (1 - h0) - p.lambda_h * h0)
        self._h = float(min(max(h, 0.0), 1.0))

        rating = int(np.clip(np.round(10 * self._F + rng.normal(0.0, p.sigma_rating)), 0, 10))
        return SlowSummary(
            skill_start=S0,
            skill_end=self._S,
            fatigue_start=F0,
            fatigue_end=self._F,
            shortcut_start=h0,
            shortcut_end=self._h,
            contingency_reward=cR,
            contingency_penalty=cP,
            reward_rate=reward_rate,
            learning_shape=float(shape),
            salience=float(salience),
            shortcut_fraction=float(q.mean()),
            rating=rating,
        )


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    sa = a.std()
    sb = b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
