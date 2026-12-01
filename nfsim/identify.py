"""Identification of the spontaneous, facilitation and learning components.

Everything here uses observables only (``ObservedBlock`` records, or a run
log converted with ``blocks_from_log``). Ground truth enters only in
``recovery_report``, which compares estimates with the true parameters.

* Spontaneous: AR(m) + white measurement noise fitted to rest blocks with the
  Whittle (frequency-domain) likelihood; order by BIC.
* Facilitation: parametric fit of delayed, low-passed, saturating response to
  the randomised stimulus in ``id_random`` blocks.
* Learning: probe increments around contingent feedback blocks vs around
  yoked blocks; in-session performance minus adjacent probes as the
  facilitation-inflated part of in-session performance.
* Drift: changes in rest-block means within and across sessions.
* Regression to the mean: naive event-level before/after estimate of a
  penalty "effect" vs a block-randomised estimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, stats
from scipy import signal as sps

from .config import PopulationConfig
from .policies.base import ObservedBlock
from .rule import RuleParams

# ---------------------------------------------------------------- utilities


def blocks_from_log(log: dict[str, Any]) -> list[ObservedBlock]:
    """Rebuild observable block records from a run log (ignores ``latent``)."""
    obs = {k: np.asarray([np.nan if v is None else v for v in arr], dtype=float) for k, arr in log["observed"].items() if k != "y"}
    out = []
    for b in log["blocks"]:
        s = slice(b["start"], b["stop"])
        out.append(
            ObservedBlock(
                index=b["index"],
                session=b["session"],
                type=b["type"],
                slot=b["slot"],
                start=b["start"],
                stop=b["stop"],
                rule=None if b["rule"] is None else RuleParams.from_dict(b["rule"]),
                action=b["action"],
                yoked_source=b["yoked_source"],
                baseline_mu=b["baseline_mu"],
                baseline_sd=b["baseline_sd"],
                band_z=tuple(b["band_z"]),
                feature=obs["feature"][s],
                feature_z=obs["feature_z"][s],
                smoothed_z=obs["smoothed_z"][s],
                threshold_z=obs["threshold_z"][s],
                reward=obs["reward"][s],
                penalty=obs["penalty"][s],
                u_visual=obs["visual"][s],
                u_audio=obs["audio"][s],
                artifact=obs["artifact"][s],
                flag=obs["flag"][s] > 0,
                rating=b["rating"],
                probe_gain=b["probe_gain"],
                reward_rate=b["reward_rate"],
                artifact_rate=b["artifact_rate"],
            )
        )
    return out


def _interp_flagged(x: np.ndarray, flag: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    bad = flag | ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _mean_ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        m = float(x.mean()) if len(x) else float("nan")
        return m, float("nan"), float("nan")
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    h = float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * se)
    return m, m - h, m + h


# ---------------------------------------------------------------- spontaneous


def pacf_to_ar(kappa: np.ndarray) -> np.ndarray:
    """Levinson-Durbin: partial autocorrelations -> AR coefficients (stationary)."""
    a = np.zeros(0)
    for k, kp in enumerate(kappa):
        a = np.r_[a - kp * a[::-1], kp] if k else np.array([kp])
    return a


def ar_acf(a: np.ndarray, sigma_eta: float, nlags: int, n: int = 4000) -> np.ndarray:
    imp = np.zeros(n)
    imp[0] = 1.0
    h = sps.lfilter([1.0], np.r_[1.0, -np.asarray(a)], imp)
    return np.array([sigma_eta**2 * np.dot(h[: n - k], h[k:]) for k in range(nlags + 1)])


@dataclass
class SpontaneousEstimate:
    order: int
    ar: list[float]
    sigma_eta: float
    sigma_noise: float
    bic: dict[int, float]

    @property
    def signal_var(self) -> float:
        return float(ar_acf(np.asarray(self.ar), self.sigma_eta, 0)[0])

    def acf(self, nlags: int) -> np.ndarray:
        g = ar_acf(np.asarray(self.ar), self.sigma_eta, nlags)
        return g / g[0]

    def mean_var(self, n: int) -> float:
        """Variance of the mean of ``n`` observed samples."""
        g = ar_acf(np.asarray(self.ar), self.sigma_eta, n - 1)
        k = np.arange(n)
        w = np.where(k == 0, n, 2 * (n - k))
        return float((np.sum(w * g) + n * self.sigma_noise**2) / n**2)


def _periodograms(segments: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for x in segments:
        n = len(x)
        if n < 64:
            continue
        t = np.arange(n)
        x = x - np.polyval(np.polyfit(t, x, 1), t)  # remove mean and slow drift
        fx = np.fft.rfft(x)
        I = np.abs(fx) ** 2 / (2 * np.pi * n)
        w = 2 * np.pi * np.arange(len(fx)) / n
        sel = slice(1, len(fx) - (1 if n % 2 == 0 else 0))
        out.append((w[sel], I[sel]))
    return out


def _whittle_nll(theta: np.ndarray, m: int, pgs) -> float:
    kappa = 0.995 * np.tanh(theta[:m])
    a = pacf_to_ar(kappa)
    s_eta2 = np.exp(2 * theta[m])
    s_eps2 = np.exp(2 * theta[m + 1])
    nll = 0.0
    for w, I in pgs:
        z = np.exp(-1j * np.outer(w, np.arange(1, m + 1)))
        A = np.abs(1 - z @ a) ** 2
        S = (s_eta2 / A + s_eps2) / (2 * np.pi)
        nll += float(np.sum(np.log(S) + I / S))
    return nll


def fit_spontaneous(blocks: list[ObservedBlock], max_order: int = 4) -> SpontaneousEstimate:
    segs = [_interp_flagged(b.feature, b.flag) for b in blocks if b.type == "rest" and b.action == "rest"]
    pgs = _periodograms(segs)
    n_freq = sum(len(w) for w, _ in pgs)
    var0 = float(np.mean([np.var(s) for s in segs]))
    best: SpontaneousEstimate | None = None
    bics: dict[int, float] = {}
    fits = {}
    for m in range(1, max_order + 1):
        best_res = None
        for k0 in (0.5, 0.8, 0.95):
            th0 = np.r_[np.arctanh(k0), np.zeros(m - 1), 0.5 * np.log(var0 * 0.1), 0.5 * np.log(var0 * 0.3)]
            bounds = [(-4.0, 4.0)] * m + [(-7.0, 3.0), (-7.0, 3.0)]
            res = optimize.minimize(_whittle_nll, th0, args=(m, pgs), method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        bics[m] = 2 * best_res.fun + (m + 2) * np.log(n_freq)
        fits[m] = best_res.x
    m = min(bics, key=bics.get)
    th = fits[m]
    a = pacf_to_ar(0.995 * np.tanh(th[:m]))
    best = SpontaneousEstimate(order=m, ar=list(a), sigma_eta=float(np.exp(th[m])), sigma_noise=float(np.exp(th[m + 1])), bic=bics)
    return best


# ---------------------------------------------------------------- facilitation


@dataclass
class FacilitationEstimate:
    gain: list[float]  # response at full intensity, per channel (feature units)
    gain_se: list[float]  # GLS standard error given the chosen delay/tau/K
    K: list[float]
    delay: list[int]
    tau_s: float
    linear_gain: list[float]  # gain under a linear (no saturation) model
    r2: float
    n_samples: int
    dt: float = 0.1

    def latency_s(self, channel: int) -> float:
        """Mean latency of the step response (delay + time constant). Delay and
        time constant trade off at realistic SNR; their sum is identifiable."""
        return self.delay[channel] * self.dt + self.tau_s


def _lowpass(u: np.ndarray, delay: int, a: float, starts: list[int]) -> np.ndarray:
    """Delayed first-order low-pass of ``u``, restarted at each block start."""
    out = np.zeros_like(u)
    bounds = list(starts) + [len(u)]
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        seg = u[s0:s1]
        d = np.r_[np.zeros(delay), seg[: len(seg) - delay]]
        out[s0:s1] = sps.lfilter([a], [1, -(1 - a)], d)
    return out


def fit_facilitation(
    blocks: list[ObservedBlock],
    dt: float,
    spontaneous: SpontaneousEstimate | None = None,
    pop: PopulationConfig | None = None,
) -> FacilitationEstimate | None:
    """Frequency-domain generalised least squares.

    Each id_random block is Fourier transformed and every frequency is
    weighted by 1/S(w), where S is the AR(m)+white-noise spectrum fitted to
    the rest blocks. That is GLS for the persistent background activity; the
    DC bin is dropped, which removes per-block offsets and session drift
    levels. (Time-domain AR prewhitening is not enough here: it ignores the
    measurement noise and suppresses the low-frequency stimulus regressor.)

    Delay, time constant and saturation are chosen on grids restricted to the
    population ranges; unrestricted grids overfit badly at realistic SNR.
    """
    ids = [b for b in blocks if b.type == "id_random"]
    if not ids:
        return None
    if spontaneous is None:
        spontaneous = fit_spontaneous(blocks)
    ar = np.asarray(spontaneous.ar)
    y = np.concatenate([_interp_flagged(b.feature, b.flag) for b in ids])
    U = [np.concatenate([b.u_visual for b in ids]), np.concatenate([b.u_audio for b in ids])]
    starts = list(np.cumsum([0] + [len(b.feature) for b in ids[:-1]]))
    bounds = starts + [len(y)]
    weights = []
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        n = s1 - s0
        w = 2 * np.pi * np.arange(n // 2 + 1) / n
        A = np.abs(1 - np.exp(-1j * np.outer(w, np.arange(1, len(ar) + 1))) @ ar) ** 2
        S = spontaneous.sigma_eta**2 / A + spontaneous.sigma_noise**2
        keep = np.arange(1, n // 2 if n % 2 == 0 else n // 2 + 1)
        weights.append((keep, 1.0 / np.sqrt(S[keep] * n)))

    def W(x: np.ndarray) -> np.ndarray:
        """Weighted Fourier coefficients (real and imaginary parts stacked)."""
        out = []
        for (s0, s1), (keep, wt) in zip(zip(bounds[:-1], bounds[1:]), weights):
            f = np.fft.rfft(x[s0:s1])[keep] * wt
            out.append(np.r_[f.real, f.imag])
        return np.concatenate(out)

    yw = W(y)
    def resp(z: np.ndarray, K: float) -> np.ndarray:
        return (1 + K) * z / (K + z + 1e-12)

    pop = pop or PopulationConfig()
    taus = np.linspace(pop.tau_f_s[0], pop.tau_f_s[1], 7)
    Ks = np.r_[np.linspace(pop.fac_K[0], pop.fac_K[1], 5), 1e6]  # 1e6 ~ linear
    delays = range(pop.fac_delay[0], pop.fac_delay[1] + 1)
    best = (np.inf, None)
    lin_best = (np.inf, None)
    for tau in taus:
        a = dt / tau
        Zw = {(c, L): W(_lowpass(U[c], L, a, starts)) for c in (0, 1) for L in delays}
        # Linear model and delay choice per channel (channels independent).
        for Lv in delays:
            for La in delays:
                X = np.column_stack([Zw[(0, Lv)], Zw[(1, La)]])
                coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
                sse = float(np.sum((yw - X @ coef) ** 2))
                if sse < lin_best[0]:
                    lin_best = (sse, (tau, Lv, La, coef[-2:]))
    tau, Lv, La, lin = lin_best[1]
    a = dt / tau
    zv, za = _lowpass(U[0], Lv, a, starts), _lowpass(U[1], La, a, starts)
    for Kv in Ks:
        for Ka in Ks:
            X = np.column_stack([W(resp(zv, Kv)), W(resp(za, Ka))])
            coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
            sse = float(np.sum((yw - X @ coef) ** 2))
            if sse < best[0]:
                best = (sse, (Kv, Ka, coef[-2:], X))
    Kv, Ka, g, Xb = best[1]
    # GLS covariance; residual variance rescales for any spectrum misfit.
    s2 = best[0] / max(1, len(yw) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xb.T @ Xb)))
    resid_tot = float(np.sum(yw**2))
    return FacilitationEstimate(
        gain=[float(g[0]), float(g[1])],
        gain_se=[float(se[0]), float(se[1])],
        K=[float(Kv), float(Ka)],
        delay=[int(Lv), int(La)],
        tau_s=float(tau),
        linear_gain=[float(lin[0]), float(lin[1])],
        r2=float(1 - best[0] / resid_tot),
        n_samples=len(y),
        dt=dt,
    )


# ---------------------------------------------------------------- learning / drift


@dataclass
class LearningEstimate:
    feedback_increment: tuple[float, float, float]  # mean, lo, hi (z per block)
    yoked_increment: tuple[float, float, float]
    between_session_change: tuple[float, float, float]
    in_session_minus_probe: tuple[float, float, float]  # facilitation-inflated part
    n_feedback: int
    n_yoked: int


def _bracketed(blocks: list[ObservedBlock], kind: str) -> list[tuple[int, float]]:
    out = []
    for i, b in enumerate(blocks):
        if b.type != kind or (kind == "feedback" and b.rule is None):
            continue
        if i == 0 or i + 1 >= len(blocks):
            continue
        before, after = blocks[i - 1], blocks[i + 1]
        if before.type == "probe" and after.type == "probe" and before.session == b.session:
            out.append((i, after.probe_gain - before.probe_gain))
    return out


def fit_learning(blocks: list[ObservedBlock]) -> LearningEstimate:
    fb = _bracketed(blocks, "feedback")
    yk = _bracketed(blocks, "yoked")
    sessions = sorted({b.session for b in blocks})
    between = []
    for s0, s1 in zip(sessions[:-1], sessions[1:]):
        p0 = [b.probe_gain for b in blocks if b.session == s0 and b.type == "probe"]
        p1 = [b.probe_gain for b in blocks if b.session == s1 and b.type == "probe"]
        if p0 and p1:
            between.append(p1[0] - p0[-1])
    perf = []
    for i, _ in fb:
        b = blocks[i]
        ok = ~b.flag
        in_sess = float(np.mean(b.feature_z[ok]))
        perf.append(in_sess - 0.5 * (blocks[i - 1].probe_gain + blocks[i + 1].probe_gain))
    return LearningEstimate(
        feedback_increment=_mean_ci(np.array([v for _, v in fb])),
        yoked_increment=_mean_ci(np.array([v for _, v in yk])),
        between_session_change=_mean_ci(np.array(between)),
        in_session_minus_probe=_mean_ci(np.array(perf)),
        n_feedback=len(fb),
        n_yoked=len(yk),
    )


@dataclass
class DriftEstimate:
    within_session_sd: float  # SD of (closing rest mean - opening rest mean), feature units
    across_session_sd: float  # SD of opening rest means across sessions


def fit_drift(blocks: list[ObservedBlock]) -> DriftEstimate:
    sessions = sorted({b.session for b in blocks})
    opens, deltas = [], []
    for s in sessions:
        rests = [b for b in blocks if b.session == s and b.type == "rest" and b.action == "rest"]
        if not rests:
            continue
        m = [float(np.mean(b.feature[~b.flag])) for b in rests]
        opens.append(m[0])
        if len(m) > 1:
            deltas.append(m[-1] - m[0])
    return DriftEstimate(
        within_session_sd=float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
        across_session_sd=float(np.std(opens, ddof=1)) if len(opens) > 1 else float("nan"),
    )


# ---------------------------------------------------------------- regression to the mean


@dataclass
class EffectEstimate:
    mean: float
    lo: float
    hi: float
    n: int

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def naive_penalty_effect(blocks: list[ObservedBlock], dt: float, pre_s: float = 0.5, post_s: tuple[float, float] = (0.5, 2.5)) -> EffectEstimate:
    """Mean smoothed signal shortly after each penalty onset minus shortly
    before it. This is what an experimenter looking at "what happens after
    we penalise low values" would compute; it is biased by regression to the
    mean because penalties are triggered by low values."""
    pre = int(round(pre_s / dt))
    p0, p1 = (int(round(v / dt)) for v in post_s)
    diffs = []
    for b in blocks:
        if b.type != "feedback" or b.penalty.max() <= 0:
            continue
        on = np.flatnonzero((b.penalty[1:] > 0) & (b.penalty[:-1] == 0)) + 1
        z = b.smoothed_z
        for t in on:
            if t - pre < 0 or t + p1 > len(z):
                continue
            diffs.append(z[t + p0 : t + p1].mean() - z[t - pre : t].mean())
    m, lo, hi = _mean_ci(np.array(diffs))
    return EffectEstimate(m, lo, hi, len(diffs))


def randomized_penalty_effect(blocks: list[ObservedBlock]) -> EffectEstimate:
    """Difference in probe increments between feedback blocks randomised to
    penalty on vs off (Welch interval)."""
    on, off = [], []
    for i, v in _bracketed(blocks, "feedback"):
        (on if blocks[i].rule.penalty_weight > 0 else off).append(v)
    on, off = np.array(on), np.array(off)
    if len(on) < 2 or len(off) < 2:
        return EffectEstimate(float("nan"), float("nan"), float("nan"), len(on) + len(off))
    d = on.mean() - off.mean()
    v1, v2 = on.var(ddof=1) / len(on), off.var(ddof=1) / len(off)
    se = np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1**2 / (len(on) - 1) + v2**2 / (len(off) - 1))
    h = stats.t.ppf(0.975, df) * se
    return EffectEstimate(float(d), float(d - h), float(d + h), len(on) + len(off))


# ---------------------------------------------------------------- top level


@dataclass
class Identification:
    spontaneous: SpontaneousEstimate
    facilitation: FacilitationEstimate | None
    learning: LearningEstimate
    drift: DriftEstimate
    naive_penalty: EffectEstimate
    randomized_penalty: EffectEstimate
    extras: dict[str, Any] = field(default_factory=dict)


def identify(blocks: list[ObservedBlock], dt: float) -> Identification:
    sp = fit_spontaneous(blocks)
    return Identification(
        spontaneous=sp,
        facilitation=fit_facilitation(blocks, dt, sp),
        learning=fit_learning(blocks),
        drift=fit_drift(blocks),
        naive_penalty=naive_penalty_effect(blocks, dt),
        randomized_penalty=randomized_penalty_effect(blocks),
    )


def true_acf(params: dict[str, Any], nlags: int) -> np.ndarray:
    g = ar_acf(np.asarray(params["ar_coefs"]), params["sigma_eta"], nlags)
    return g / g[0]


def recovery_report(est: Identification, params: dict[str, Any], latent_blocks: list[dict[str, Any]], blocks: list[ObservedBlock]) -> dict[str, Any]:
    """Compare estimates with ground truth. Only for evaluation."""
    rep: dict[str, Any] = {}
    sp = est.spontaneous
    rep["acf_lag1_4"] = {"est": list(np.round(sp.acf(4)[1:], 3)), "true": list(np.round(true_acf(params, 4)[1:], 3))}
    rep["acf_max_abs_err"] = float(np.max(np.abs(sp.acf(4)[1:] - true_acf(params, 4)[1:])))
    rep["noise_sd"] = {"est": sp.sigma_noise, "true": params["sigma_m"]}
    rep["signal_sd"] = {"est": float(np.sqrt(sp.signal_var)), "true": 1.0}
    if est.facilitation is not None:
        f = est.facilitation
        rep["fac_gain"] = {"est": f.gain, "se": f.gain_se, "true": params["fac_gain"]}
        rep["fac_delay"] = {"est": f.delay, "true": params["fac_delay"]}
        rep["fac_tau_s"] = {"est": f.tau_s, "true": params["tau_f_s"]}
        dt = 0.1 if "dt" not in params else params["dt"]
        rep["fac_latency_s"] = {
            "est": [f.latency_s(c) for c in (0, 1)],
            "true": [params["fac_delay"][c] * dt + params["tau_f_s"] for c in (0, 1)],
        }
    sd = np.array([b.baseline_sd for b in blocks])
    fb_true = [
        (lb["skill_end"] - lb["skill_start"]) / sd[lb["index"]]
        for lb in latent_blocks
        if blocks[lb["index"]].type == "feedback" and blocks[lb["index"]].rule is not None
    ]
    yk_true = [(lb["skill_end"] - lb["skill_start"]) / sd[lb["index"]] for lb in latent_blocks if blocks[lb["index"]].type == "yoked"]
    rep["feedback_increment"] = {"est": est.learning.feedback_increment, "true_mean_skill_change_z": float(np.mean(fb_true)) if fb_true else None}
    rep["yoked_increment"] = {"est": est.learning.yoked_increment, "true_mean_skill_change_z": float(np.mean(yk_true)) if yk_true else None}
    rep["naive_penalty"] = vars(est.naive_penalty)
    rep["randomized_penalty"] = vars(est.randomized_penalty)
    rep["true_eta_P"] = params["eta_P"]
    return rep
