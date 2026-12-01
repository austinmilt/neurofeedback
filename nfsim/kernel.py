"""Per-sample closed-loop kernel.

Only facilitation depends on the feedback stimulus, and only the stimulus
depends on the observed signal, so everything else (spontaneous AR activity,
drift, volition, shortcut, blinks, measurement noise) is generated
vectorised by the subject before the block. This loop then closes the
signal -> rule -> stimulus -> facilitation -> signal loop sample by sample on
the scalar read-out. It uses plain Python floats for speed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ChannelState:
    """Facilitation state for one stimulus channel."""

    delay: int
    a_fast: float  # dt / tau_f
    gain: float  # F_c (already scaled by habituation)
    K: float
    proj: float  # w . b_c
    a_slow: float = 0.0
    gain_slow: float = 0.0
    z_fast: float = 0.0
    z_slow: float = 0.0
    buf: list[float] = field(default_factory=list)
    ptr: int = 0

    def __post_init__(self) -> None:
        if not self.buf:
            self.buf = [0.0] * self.delay


@dataclass
class RuleState:
    threshold: float = 0.0


@dataclass
class KernelOut:
    feature: np.ndarray
    z: np.ndarray
    zbar: np.ndarray
    threshold: np.ndarray
    reward: np.ndarray
    penalty: np.ndarray
    u_visual: np.ndarray
    u_audio: np.ndarray
    fac_proj: np.ndarray
    fac_channels: np.ndarray  # (n, n_channels) per-channel facilitation output


def run_kernel(
    base: np.ndarray,
    flags: np.ndarray,
    channels: list[ChannelState],
    mu: float,
    sd: float,
    mode: str,
    *,
    rule: dict | None = None,
    rule_state: RuleState | None = None,
    replay: dict | None = None,
    band_hi_z: float = np.inf,
    b0: float = 0.3,
    r_min: float = 0.25,
    eta_theta: float = 0.01,
    theta_min: float = -3.0,
    theta_max: float = np.inf,
    penalty_offset: float = 1.0,
    penalty_mode: str = "withdrawal",
) -> KernelOut:
    """Run one block.

    mode:
      "none"        no stimulus (rest, probe)
      "replay"      stimulus given by ``replay`` (yoked, id_random); its
                    reward/penalty arrays are passed through for display
      "contingent"  stimulus computed by the rule from the observed signal
    """
    n = len(base)
    base_l = base.tolist()
    flag_l = [bool(x) for x in flags]
    nch = len(channels)
    inv_sd = 1.0 / sd

    feat = [0.0] * n
    zs = [0.0] * n
    zbars = [0.0] * n
    thr = [0.0] * n
    rew = [0.0] * n
    pen = [0.0] * n
    uv = [0.0] * n
    ua = [0.0] * n
    facp = [0.0] * n
    facc = [[0.0] * n for _ in range(nch)]

    contingent = mode == "contingent"
    replay_mode = mode == "replay"
    if contingent:
        assert rule is not None and rule_state is not None
        target = float(rule["target_rate"])
        gain = float(rule["gain"])
        pw = float(rule["penalty_weight"])
        window = max(1, int(rule["window"]))
        I_v = float(rule["intensity_visual"])
        I_a = float(rule["intensity_audio"])
        theta = float(rule_state.threshold)
        win_buf = [0.0] * window
        win_sum = 0.0
        win_count = 0
        aversive = penalty_mode == "aversive"
    elif replay_mode:
        assert replay is not None
        rv = np.asarray(replay["u_visual"], dtype=float).tolist()
        ra = np.asarray(replay["u_audio"], dtype=float).tolist()
        rr = np.asarray(replay.get("reward", np.zeros(n)), dtype=float).tolist()
        rp = np.asarray(replay.get("penalty", np.zeros(n)), dtype=float).tolist()
        theta = float(rule_state.threshold) if rule_state is not None else float("nan")
    else:
        theta = float(rule_state.threshold) if rule_state is not None else float("nan")

    for t in range(n):
        # Facilitation from delayed stimulus.
        f_total = 0.0
        for ci in range(nch):
            ch = channels[ci]
            u_del = ch.buf[ch.ptr]
            ch.z_fast += ch.a_fast * (u_del - ch.z_fast)
            zf = ch.z_fast
            out = ch.gain * (1.0 + ch.K) * zf / (ch.K + zf) if zf > 0.0 else 0.0
            if ch.gain_slow:
                ch.z_slow += ch.a_slow * (u_del - ch.z_slow)
                out += ch.gain_slow * ch.z_slow
            facc[ci][t] = out
            f_total += ch.proj * out
        phi = base_l[t] + f_total
        z = (phi - mu) * inv_sd
        feat[t] = phi
        zs[t] = z
        facp[t] = f_total

        if contingent:
            if win_count < window:
                win_count += 1
            else:
                win_sum -= win_buf[t % window]
            win_buf[t % window] = z
            win_sum += z
            zb = win_sum / win_count
            zbars[t] = zb
            thr[t] = theta
            r = 0.0
            p = 0.0
            if not flag_l[t]:
                if theta <= zb <= band_hi_z:
                    r = r_min + gain * (zb - theta)
                    if r > 1.0:
                        r = 1.0
                elif pw > 0.0 and zb < theta - penalty_offset:
                    p = r_min + gain * (theta - penalty_offset - zb)
                    if p > 1.0:
                        p = 1.0
                    p *= pw
                theta += eta_theta * ((1.0 if r > 0.0 else 0.0) - target)
                if theta < theta_min:
                    theta = theta_min
                elif theta > theta_max:
                    theta = theta_max
            level = b0 + (1.0 - b0) * r
            if aversive:
                v = I_v * level
                a = I_a * level + p
            else:
                level -= b0 * p
                v = I_v * level
                a = I_a * level
            v = 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)
            a = 0.0 if a < 0.0 else (1.0 if a > 1.0 else a)
            rew[t] = r
            pen[t] = p
        elif replay_mode:
            v = rv[t]
            a = ra[t]
            rew[t] = rr[t]
            pen[t] = rp[t]
            zbars[t] = z
            thr[t] = theta
        else:
            v = 0.0
            a = 0.0
            zbars[t] = z
            thr[t] = theta
        uv[t] = v
        ua[t] = a
        # Push stimulus into each channel's delay line.
        for ci in range(nch):
            ch = channels[ci]
            ch.buf[ch.ptr] = v if ci == 0 else a
            ch.ptr = (ch.ptr + 1) % ch.delay

    if contingent:
        rule_state.threshold = theta

    return KernelOut(
        feature=np.asarray(feat),
        z=np.asarray(zs),
        zbar=np.asarray(zbars),
        threshold=np.asarray(thr),
        reward=np.asarray(rew),
        penalty=np.asarray(pen),
        u_visual=np.asarray(uv),
        u_audio=np.asarray(ua),
        fac_proj=np.asarray(facp),
        fac_channels=np.asarray(facc).T.reshape(n, nch),
    )
