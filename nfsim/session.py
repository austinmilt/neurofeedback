"""Session structure and the runner that drives a subject with a policy.

The runner is the only code that touches both the subject (ground truth) and
the policy. It hands the policy ``ObservedBlock`` records only, and every
policy call runs inside ``policy_context()`` so that any attempt to read
latent subject state raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import __version__
from .config import Config, SimConfig
from .guard import policy_context
from .kernel import RuleState, run_kernel
from .policies.base import Decision, DecisionContext, ObservedBlock, Policy, SubjectInfo
from .rng import rng_for
from .rule import RuleParams, initial_threshold
from .subject import Subject, SubjectParams

BLOCK_TYPES = ("rest", "feedback", "probe", "id_random", "yoked")
EFFORT = {"rest": 0.0, "feedback": 1.0, "probe": 1.0, "id_random": 0.0, "yoked": 1.0}


@dataclass(frozen=True)
class BlockSpec:
    session: int
    index_in_session: int
    type: str
    duration_s: float
    slot: int | None = None  # feedback slot within session
    global_slot: int | None = None


def session_plan(sim: SimConfig) -> list[list[BlockSpec]]:
    """Default block sequence for every session (DESIGN.md section 3)."""
    dur = sim.durations
    plan: list[list[BlockSpec]] = []
    gslot = 0
    for s in range(sim.n_sessions):
        items: list[tuple[str, float, int | None, int | None]] = [("rest", dur.rest, None, None), ("probe", dur.probe, None, None)]
        if sim.id_random_every > 0 and s % sim.id_random_every == 0:
            items.append(("id_random", dur.id_random, None, None))
        yoked_here = sim.yoked_every > 0 and s % sim.yoked_every == 1 % sim.yoked_every
        for k in range(sim.feedback_per_session):
            items.append(("feedback", dur.feedback, k, gslot))
            gslot += 1
            items.append(("probe", dur.probe, None, None))
            if yoked_here and k + 1 == sim.yoked_after:
                items.append(("yoked", dur.yoked, None, None))
                items.append(("probe", dur.probe, None, None))
        items.append(("rest", dur.rest_end, None, None))
        plan.append([BlockSpec(s, i, t, d, sl, gs) for i, (t, d, sl, gs) in enumerate(items)])
    return plan


def n_feedback_slots(sim: SimConfig) -> int:
    return sim.n_sessions * sim.feedback_per_session


def _dilate(flags: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return flags
    return np.convolve(flags.astype(float), np.ones(2 * k + 1), mode="same") > 0


def _id_random_stimulus(n: int, sim: SimConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    out = []
    lo, hi = sim.id_segment_s
    levels = np.asarray(sim.id_levels)
    for _ in range(2):
        u = np.empty(n)
        t = 0
        while t < n:
            seg = int(round(rng.uniform(lo, hi) / sim.dt))
            u[t : t + seg] = rng.choice(levels)
            t += seg
        out.append(u)
    return out[0], out[1]


def _kernel_kwargs(sim: SimConfig, band_z: tuple[float, float]) -> dict[str, Any]:
    return dict(
        band_hi_z=band_z[1],
        b0=sim.b0,
        r_min=sim.r_min,
        eta_theta=sim.eta_theta,
        theta_min=sim.theta_min,
        theta_max=band_z[1] - sim.theta_band_margin,
        penalty_offset=sim.penalty_offset,
        penalty_mode=sim.penalty_mode,
    )


def simulate_feedback_block(
    subject: Subject,
    rule: RuleParams,
    rule_state: RuleState,
    mu_hat: float,
    sd_hat: float,
    band_z: tuple[float, float],
    n: int,
    rng: np.random.Generator,
    sim: SimConfig,
):
    """One contingent feedback block, including the subject's slow update.

    Shared by the session runner and the oracle (which runs it on clones).
    Mutates ``subject`` and ``rule_state``.
    """
    ol = subject.prepare_block(n, EFFORT["feedback"], rng)
    flags = _dilate(ol.artifact > sim.artifact_threshold, sim.artifact_dilate)
    kw = _kernel_kwargs(sim, band_z)
    if not rule.adapt:
        assert rule.fixed_threshold_abs is not None
        rule_state.threshold = (rule.fixed_threshold_abs - mu_hat) / sd_hat
        kw["eta_theta"] = 0.0
    rule_state.threshold = min(rule_state.threshold, kw["theta_max"])
    out = run_kernel(ol.base_proj, flags, subject.channels, mu_hat, sd_hat, "contingent",
                     rule=rule.to_dict(), rule_state=rule_state, **kw)
    summ = subject.finish_block("feedback", out.reward, out.penalty, out.u_visual, out.u_audio,
                                (rule.intensity_visual, rule.intensity_audio), flags, rng)
    return ol, flags, out, summ


@dataclass
class RunResult:
    meta: dict[str, Any]
    config: dict[str, Any]
    subject_params: dict[str, Any]
    blocks: list[ObservedBlock]
    latent_blocks: list[dict[str, Any]]
    latent_samples: dict[str, np.ndarray]
    y_full: np.ndarray | None
    optimizer: list[dict[str, Any]] = field(default_factory=list)

    # Convenience accessors used by evaluation and tests.
    def probes(self) -> list[ObservedBlock]:
        return [b for b in self.blocks if b.type == "probe"]

    def final_skill(self) -> float:
        return float(self.latent_blocks[-1]["skill_end"])


def _block_seed_keys(subject_id: int, spec: BlockSpec) -> tuple:
    return ("subject", subject_id, "block", spec.session, spec.index_in_session)


def run_subject(
    params: SubjectParams,
    policy: Policy,
    cfg: Config,
    seed: int,
    *,
    policy_name: str | None = None,
    plan: list[list[BlockSpec]] | None = None,
) -> RunResult:
    """Run every session of the plan for one subject under ``policy``."""
    sim = cfg.sim
    subject = Subject(params, sim)
    plan = plan or session_plan(sim)
    band_abs = subject.band_abs
    info = SubjectInfo(
        subject_id=params.subject_id,
        band_abs=band_abs,
        d=params.d,
        dt=sim.dt,
        n_sessions=len(plan),
        feedback_per_session=sum(1 for b in plan[0] if b.type == "feedback"),
    )
    n_total_slots = sum(1 for sess in plan for b in sess if b.type == "feedback")
    if hasattr(policy, "attach_ground_truth"):
        policy.attach_ground_truth(subject, plan, seed)
    with policy_context():
        policy.begin(info)

    history: list[ObservedBlock] = []
    latent_blocks: list[dict[str, Any]] = []
    lat: dict[str, list[np.ndarray]] = {k: [] for k in ("neural", "facilitation", "volitional", "drift", "shortcut", "skill", "fatigue")}
    y_parts: list[np.ndarray] = []
    trace: list[dict[str, Any]] = []
    t0 = 0
    sid = params.subject_id

    for sess in plan:
        session = sess[0].session
        subject.start_session(session, rng_for(seed, "subject", sid, "session", session))
        mu_hat, sd_hat = 0.0, 1.0
        have_baseline = False
        rule_state: RuleState | None = None
        last_feedback: ObservedBlock | None = None
        last_intens = (0.0, 0.0)
        for spec in sess:
            rng = rng_for(seed, *_block_seed_keys(sid, spec))
            n = int(round(spec.duration_s / sim.dt))
            btype = spec.type
            rule: RuleParams | None = None
            decision: Decision | None = None
            band_z = ((band_abs[0] - mu_hat) / sd_hat, (band_abs[1] - mu_hat) / sd_hat)

            if btype == "feedback":
                ctx = DecisionContext(
                    session=session,
                    slot=spec.slot,
                    global_slot=spec.global_slot,
                    n_slots_total=n_total_slots,
                    baseline_mu=mu_hat,
                    baseline_sd=sd_hat,
                    band_z=band_z,
                )
                with policy_context():
                    decision = policy.propose(list(history), ctx)
                rule = decision.rule
                if rule is None:
                    btype = "rest"

            yoked_source = None
            intens = (0.0, 0.0)
            if btype == "feedback":
                assert rule is not None
                if rule_state is None:
                    rule_state = RuleState(threshold=initial_threshold(rule.target_rate))
                ol, flags, out, summ = simulate_feedback_block(subject, rule, rule_state, mu_hat, sd_hat, band_z, n, rng, sim)
                intens = (rule.intensity_visual, rule.intensity_audio)
            else:
                ol = subject.prepare_block(n, EFFORT[btype], rng)
                flags = _dilate(ol.artifact > sim.artifact_threshold, sim.artifact_dilate)
                kw = _kernel_kwargs(sim, band_z)
                if btype == "yoked" and last_feedback is not None:
                    src = last_feedback
                    m = min(n, len(src.u_visual))
                    replay = {k: np.r_[getattr(src, k)[:m], np.zeros(n - m)] for k in ("u_visual", "u_audio", "reward", "penalty")}
                    out = run_kernel(ol.base_proj, flags, subject.channels, mu_hat, sd_hat, "replay",
                                     replay=replay, rule_state=rule_state, **kw)
                    yoked_source = src.index
                    intens = last_intens
                elif btype == "id_random":
                    uv, ua = _id_random_stimulus(n, sim, rng_for(seed, "subject", sid, "idstim", session))
                    out = run_kernel(ol.base_proj, flags, subject.channels, mu_hat, sd_hat, "replay",
                                     replay={"u_visual": uv, "u_audio": ua}, rule_state=rule_state, **kw)
                else:
                    out = run_kernel(ol.base_proj, flags, subject.channels, mu_hat, sd_hat, "none",
                                     rule_state=rule_state, **kw)
                summ = subject.finish_block(btype, out.reward, out.penalty, out.u_visual, out.u_audio, intens, flags, rng)

            # Session baseline from the opening rest block (observables only).
            if btype == "rest" and not have_baseline:
                ok = ~flags
                mu_hat = float(out.feature[ok].mean())
                sd_hat = float(out.feature[ok].std())
                have_baseline = True
                out.z = (out.feature - mu_hat) / sd_hat
                out.zbar = out.z.copy()
                band_z = ((band_abs[0] - mu_hat) / sd_hat, (band_abs[1] - mu_hat) / sd_hat)

            settle = int(round(sim.probe_settle_s / sim.dt))
            probe_gain = float(out.z[settle:][~flags[settle:]].mean()) if btype == "probe" else None
            ok = ~flags
            reward_rate = float(np.mean(out.reward[ok] > 0)) if btype in ("feedback", "yoked") and ok.any() else None
            ob = ObservedBlock(
                index=len(history),
                session=session,
                type=btype,
                slot=spec.slot,
                start=t0,
                stop=t0 + n,
                rule=rule,
                action=("rest" if (spec.type == "feedback" and rule is None) else btype),
                yoked_source=yoked_source,
                baseline_mu=mu_hat,
                baseline_sd=sd_hat,
                band_z=band_z,
                feature=out.feature,
                feature_z=out.z,
                smoothed_z=out.zbar,
                threshold_z=out.threshold,
                reward=out.reward,
                penalty=out.penalty,
                u_visual=out.u_visual,
                u_audio=out.u_audio,
                artifact=ol.artifact,
                flag=flags,
                rating=summ.rating,
                probe_gain=probe_gain,
                reward_rate=reward_rate,
                artifact_rate=float(flags.mean()),
            )
            history.append(ob)
            if btype == "feedback":
                last_feedback = ob
                last_intens = intens
            if decision is not None:
                rec = {"block": ob.index, "session": session, "slot": spec.slot, "action": decision.action,
                       "rule": None if rule is None else rule.to_dict()}
                rec.update(decision.info)
                trace.append(rec)

            lb = summ.latent_dict()
            lb["index"] = ob.index
            latent_blocks.append(lb)
            lat["neural"].append(ol.neural)
            lat["facilitation"].append(out.fac_proj)
            lat["volitional"].append(ol.volitional)
            lat["drift"].append(ol.drift)
            lat["shortcut"].append(ol.shortcut)
            lat["skill"].append(np.linspace(summ.skill_start, summ.skill_end, n))
            lat["fatigue"].append(np.linspace(summ.fatigue_start, summ.fatigue_end, n))
            if params.d > 1:
                y_parts.append(subject.full_signal(ol, out.fac_channels))
            t0 += n

    meta = {
        "nfsim_version": __version__,
        "seed": seed,
        "subject_id": sid,
        "policy": policy_name or policy.name,
        "structure": params.structure,
        "dt": sim.dt,
        "d": params.d,
        "n_samples": t0,
        "band_abs": list(band_abs),
        "config_digest": cfg.digest(),
    }
    return RunResult(
        meta=meta,
        config=cfg.to_dict(),
        subject_params=params.to_dict(),
        blocks=history,
        latent_blocks=latent_blocks,
        latent_samples={k: np.concatenate(v) for k, v in lat.items()},
        y_full=np.concatenate(y_parts) if y_parts else None,
        optimizer=trace,
    )
