# nfsim design

Research sandbox for comparing closed-loop neurofeedback policies on simulated
subjects. Not clinical software.

## 1. Time scales and units

* Fast step `dt = 0.1 s` (10 Hz). Index `t`.
* Blocks last 15–120 s. Index `b`. Block duration in minutes is `T_b`.
* Sessions are sequences of blocks; subjects do several sessions (default 10).
* The signal `y_t ∈ R^d` (default `d = 1`). The feedback rule acts on a scalar
  feature `φ_t = wᵀ y_t` with a fixed unit read-out vector `w` (default `e_1`).
  Spontaneous neural activity is scaled so each dimension has stationary SD 1;
  all subject parameters below are in those units.
* The clinical target is a **band** `[μ0 + β_lo, μ0 + β_hi]` on `φ` (absolute
  feature units; `β` is measured in units of the spontaneous-activity SD). It
  is known to the rule (it is the treatment target); the rule converts it to
  z units with the session's observed rest baseline. The subject's skill
  relative to it is not known.

## 2. Simulated subject (ground truth)

### 2.1 Fast dynamics (per sample)

Spontaneous activity, AR(m) with lag weights decaying geometrically:

```
s_t = Σ_{k=1..m} a_k s_{t-k} + η_t,        η_t ~ N(0, σ_η² R)
a_k = φ_tot · λ^{k-1} / Σ_{j=1..m} λ^{j-1}
```

`R` is a correlation matrix across dimensions (off-diagonal `ρ_dim`), and `σ_η`
is solved so the stationary SD of each dimension is 1.

Slow drift (Ornstein–Uhlenbeck along `w`, re-drawn per session with an offset):

```
δ_t = δ_{t-1} (1 - dt/τ_d) + σ_d sqrt(2 dt/τ_d) ξ_t,     δ_{session start} ~ N(0, σ_sess²)
```

Facilitation, per stimulus channel `c ∈ {visual, audio}` with stimulus
intensity `u_{c,t} ∈ [0,1]`, delay `L_c` samples, a first-order low-pass and a
saturating (Michaelis–Menten) gain normalised so `z = 1` gives gain `F_c`:

```
z_{c,t} = z_{c,t-1} + (dt/τ_f) (u_{c,t-L_c} - z_{c,t-1})
f_t     = Σ_c b_c · F_c (1 + K_c) z_{c,t} / (K_c + z_{c,t})
```

`b_c` is a unit direction (equal to `w` when `d = 1`). Facilitation does not
depend on whether the stimulus was contingent on the signal.

Volitional control, expressed only while the subject is "trying" (`e_t = 1` in
feedback, yoked and probe blocks; `0` in rest and passive identification
blocks):

```
v_t = v_{t-1} + (dt/τ_v) (e_t · S · (1 - ψ F) · w - v_{t-1})
```

`S` is the latent skill (signed, in resting-SD units) and `F` the latent
fatigue.

Shortcut strategy (muscle tension / eye movement / drowsiness surrogate). A
two-state Markov chain `q_t ∈ {0,1}` active only while trying:

```
P(q_t = 1 | q_{t-1} = 0) = e_t · h · p_on,     P(q_t = 0 | q_{t-1} = 1) = p_off
```

`h ∈ [0,1]` is the latent shortcut propensity. Shortcut episodes add `κ_s` to
the feature and `α_s` to the artifact channel. Independent blink events
(Poisson, rate `r_blink`, 0.2 s, amplitude `A ~ U(2,5)`) add `A` to the
artifact channel and `κ_blink · A / 3.5` to the feature.

Observation, with white measurement noise:

```
y_t   = μ0 w + s_t + f_t + v_t + (δ_t + κ_s q_t + blink_t) w + ε_t,   ε_t ~ N(0, σ_m² I)
art_t = |σ_a ξ'_t| + α_s q_t + blink_art_t
```

The "internally generated neural state" used for learning is
`n_t = wᵀ(s_t + v_t)`; it excludes facilitation, drift, artifacts and noise.

### 2.2 Slow dynamics (per block)

Computed at the end of each block from that block's samples.

Contingency of reward `r_t` and penalty `p_t` on the subject's own recent
neural state, with subject-specific credit-assignment lag `ℓ` and a 0.5 s
window:

```
n̄_t  = mean(n_{t-ℓ-H .. t-ℓ})
C^R_b = corr(r_t, n̄_t)        C^P_b = corr(p_t, -n̄_t)
```

(0 when either series is constant.) Yoked or random stimulation is
independent of `n`, so `C ≈ 0` and no learning follows: this is the mechanism
that separates learning from facilitation, not a hand-coded switch.

Reward rate `r̄_b` = fraction of non-flagged samples with `r_t > 0`. Inverted U
in reward rate (Gaussian in logit space around a subject optimum `r*`):

```
G(r̄) = exp(-(logit r̄ - logit r*)² / (2 w_r²))
```

Salience of the reward display, with channel preference weights `ω_c`:

```
Ī_b = mean_t Σ_c ω_c I_c (b0 + (1 - b0) r_t)          σ_b = Ī_b / (Ī_b + I_half)
```

Skill update (signed contingency, so once the volitional level overshoots the
band, rewards become anti-correlated with `n` and skill is pulled back):

```
D_b  = T_b (1 - F_b)^γ σ_b [η_R G(r̄_b) C^R_b + η_P C^P_b]
S   ← S + D_b · (1 - S/S_max)   if D_b > 0
S   ← S + D_b                   otherwise
S   ← S · exp(-λ_f T_b)                       (within-session forgetting, every block)
S   ← S · exp(-λ_s)                           (between sessions)
```

Fatigue rises with display intensity and penalty, recovers with rest:

```
Ī^all_b = mean_t Σ_c ω_c u_{c,t}
F ← F + T_b (κ_F Ī^all_b (1 + κ_P p̄_b) + κ_e e_b) (1 - F)
F ← F · exp(-T_b / τ_rec(type))     τ_rec = τ_rest for rest blocks, τ_active otherwise
F ← F · ρ_night                     (between sessions)
```

Observed fatigue rating, after each block: `rating_b = clip(round(10 F + N(0, σ_r²)), 0, 10)`.

Shortcut propensity grows when shortcut samples are rewarded more than
non-shortcut samples (reward advantage `A_b`):

```
h ← h + T_b [η_h max(A_b, 0) (1 - h) - λ_h h],    clipped to [0, 1]
```

### 2.3 Parameter ranges (population hyperprior)

| parameter | meaning | distribution |
|---|---|---|
| `m` | AR order | uniform {1,…,4} |
| `φ_tot` | AR persistence | U(0.70, 0.95) |
| `λ` | lag decay | U(0.3, 0.7) |
| `ρ_dim` | cross-dim correlation | U(0, 0.5) |
| `σ_m` | measurement noise SD | U(0.4, 1.0) |
| `τ_d`, `σ_d` | drift time constant (s), SD | logU(60, 600), U(0.05, 0.3) |
| `σ_sess` | session offset SD | U(0.0, 0.3) |
| `F_vis`, `F_aud` | facilitation gain | U(0, 0.5), U(0, 0.35) |
| `K_c` | saturation constant | U(0.2, 1.0) |
| `L_c` | delay (samples) | uniform {1,…,5} |
| `τ_f` | facilitation time constant (s) | U(0.3, 1.5) |
| `τ_v` | volitional time constant (s) | U(1, 3) |
| `ψ` | fatigue suppression of expression | U(0, 0.4) |
| `ℓ` | credit-assignment lag (s) | U(0.2, 0.8) |
| `η_R` | reward learning rate (/min) | logU(0.4, 1.5); 0 for non-learners |
| `η_P` | penalty learning rate (/min) | `η_R · U(0, 0.6)`; 0 for non-learners |
| non-learner fraction | | 0.2 |
| `r*`, `w_r` | optimal reward rate, width (logit) | U(0.25, 0.8), U(0.6, 1.4) |
| `I_half` | salience half point | U(0.15, 0.5) |
| `ω_vis` | visual channel preference (`ω_aud = 1-ω_vis`) | U(0.2, 0.8) |
| `S_max` | skill ceiling | U(2.0, 3.5) |
| `S_0` | initial skill | N(0, 0.05²) |
| `λ_f`, `λ_s` | forgetting (/min, /session) | U(0.002, 0.01), U(0.03, 0.15) |
| `γ` | fatigue suppression of learning | U(1, 3) |
| `κ_F`, `κ_P`, `κ_e` | fatigue accrual | U(0.06, 0.20), U(0.5, 2.0), U(0.005, 0.02) |
| `τ_rest`, `τ_active` | recovery time constants (min) | U(1.5, 5), U(15, 30) |
| `ρ_night` | overnight fatigue carry-over | U(0.05, 0.2) |
| `σ_r` | rating noise | U(0.5, 1.2) |
| `h_0` | initial shortcut propensity | U(0, 0.15) |
| `η_h`, `λ_h` | shortcut growth, decay (/min) | U(0, 1.0), U(0.02, 0.08) |
| `p_on`, `p_off` | shortcut switching (/sample) | 0.03, 0.08 |
| `κ_s`, `α_s` | shortcut effect on feature, artifact | U(0.5, 1.5), U(0.8, 3.0) |
| `σ_a` | artifact channel noise | U(0.4, 0.8) |
| `r_blink`, `κ_blink` | blink rate (/s), feature leakage | U(0.05, 0.25), U(0, 0.6) |
| `μ0` | resting mean | N(0, 1) |
| band | `[β_lo, β_hi]` relative to `μ0` in resting SD | `β_lo ~ U(0.6, 1.2)`, width 1.0 |

Ranges are chosen so that, under a reasonable rule, a typical learner moves a
substantial fraction of the way to the band in 10 sessions, while a
measurement of a single block's effect has SNR well below 1, which is the
regime real neurofeedback lives in.

### 2.4 Structurally different subject (robustness run)

`SubjectParams.structure = "alt"` changes the model in ways the optimizer's
assumptions do not cover:

* Process noise is Student-t (ν = 3) instead of Gaussian.
* Facilitation has an extra slow component (time constant 20 s) that carries
  over into the following probe, so probes are contaminated by stimulation.
* Facilitation habituates with cumulative exposure.
* Learning is a sigmoid (not inverted U) in reward rate with a cliff above
  `r*`, and the learning rate itself varies by session (motivation, log-normal
  per session).

## 3. Session structure

Block types:

| type | stimulus | trying | purpose |
|---|---|---|---|
| `rest` | none | no | baseline mean/SD for normalisation, fatigue recovery, drift |
| `feedback` | contingent | yes | training |
| `probe` | none | yes | transfer measurement (no feedback) |
| `id_random` | random piecewise-constant intensity | no | facilitation identification |
| `yoked` | replay of an earlier feedback block | yes | facilitation without contingency |

Default session template (≈16 min):

```
rest 60 s, probe 30 s, [id_random 45 s every 3rd session],
6 × (feedback 90 s, probe 30 s)   with yoked 60 s + probe 30 s after feedback 3
                                  in every 2nd session,
rest 30 s
```

A policy may answer `REST` instead of a rule; the feedback slot then becomes a
rest block of the same length (no extra time is created).

Transfer gain of a probe (observable): mean of the normalised feature
`(φ - μ̂)/σ̂` over the probe after a 2 s settle, where `μ̂, σ̂` come from the
session's opening rest block.

## 4. Feedback rule

Parameters (box bounds; the optimizer works in the unit cube):

| param | range | scaling |
|---|---|---|
| `target_rate` | 0.10–0.90 | linear |
| `gain` | 0.5–5.0 | log |
| `penalty_weight` | 0–1 | linear |
| `window` | 1–20 samples (0.1–2 s) | log, rounded |
| `intensity_visual` | 0.1–1.0 | linear |
| `intensity_audio` | 0.0–1.0 | linear |

Per sample, with `z_t = (φ_t - μ̂)/σ̂`, `z̄_t` the moving average over `window`,
threshold `θ_t`, band `[β_lo, β_hi]` in z units and artifact flag `a_t`:

```
r_t = 0                                     if a_t or z̄_t < θ_t or z̄_t > β_hi
r_t = min(1, r_min + gain (z̄_t - θ_t))      otherwise
p_t = penalty_weight · min(1, r_min + gain (θ_t - 1 - z̄_t))   if not a_t and z̄_t < θ_t - 1, else 0
u_{c,t} = I_c · clip(b0 + (1 - b0) r_t - b0 p_t, 0, 1)      (penalty = reward withdrawal)
θ_{t+1} = clip(θ_t + η_θ (1[r_t > 0] - target_rate), -3, β_hi - 0.2)  if not a_t
```

`b0 = 0.3` (neutral display level), `r_min = 0.25`, `η_θ = 0.01`. The initial
threshold of a session is the normal quantile for `target_rate`; afterwards it
is carried from block to block. `penalty_mode = "aversive"` instead adds
penalty intensity on the audio channel. Artifact flag: `art_t > 2.5`
(configurable), dilated by ±1 sample. The fixed-threshold baseline sets
`η_θ = 0`.

## 5. Optimizer

**Safe contextual Bayesian optimisation with a hierarchical prior.**

* Decision per feedback block: `x ∈ [0,1]^6` (rule) or `REST`.
* Context: last fatigue rating (/10) and the latest probe gain.
* Objective model. Let `P_j` be the probes of a session. For a feedback block
  between probes `P_before`, `P_after`, the increment
  `Y_b = P_after - P_before = L(x_b, c_b) + e_after - e_before`. `L` is a GP,
  and the noise covariance `σ_e² A Aᵀ` (A = probe difference operator) handles
  the shared probes exactly.
* Hierarchical prior: `L_i(x, c) = m_pop(x, c) + δ_i(x, c)`, with `m_pop` a
  Bayesian linear model on quadratic features fit to pooled data from a
  training cohort (disjoint seeds), and `δ_i ~ GP(0, k)` (ARD squared
  exponential). Fatigue increment and artifact rate get the same structure.
  A new subject therefore starts at the population estimate and personalises
  as its own data arrive. Hyperparameters `σ_L², σ_e²` are chosen per subject
  by marginal likelihood over a small grid.
* Acquisition. The goal is to reach the band centre `c*`, not to maximise.
  With current level `ℓ` (latest probe) and posterior `L ~ N(μ, s²)`,
  `a(x) = -E|c* - ℓ - L(x)| + β s(x)`.
* Safety. Candidate `x` is admissible only if the upper confidence bounds of
  predicted fatigue rating and artifact rate are below their limits
  (defaults 6/10 and 0.15). If no candidate is admissible, the policy rests.
* Candidates: 384 Sobol points plus 64 perturbations of the incumbent.

**Identification module** (`nfsim.identify`), observables only:

* Spontaneous: AR(m) plus white measurement noise fitted to rest blocks by
  exact Kalman-filter likelihood, order chosen by BIC.
* Facilitation: parametric fit (delay, first-order low-pass, Michaelis–Menten
  saturation per channel) to the `id_random` blocks by frequency-domain GLS,
  weighting each Fourier bin by the inverse of the fitted AR+noise spectrum.
  Delay, time constant and saturation are searched on grids restricted to the
  population ranges. At realistic SNR the delay and time constant trade off,
  so the identifiable quantity reported is the step-response latency
  (delay + τ). Each gain carries a GLS standard error; recovery checks test
  calibration (truth within a few SE) rather than point accuracy.
* Learning: mean probe increment around contingent feedback blocks vs around
  yoked blocks, plus between-session forgetting.
* Drift: variance of rest-block means within and across sessions.
* Regression-to-the-mean demo: naive event-level before/after estimate of
  "penalty works" vs block-randomised estimate (penalty on/off assigned at
  random per block, compare probe increments).
* Parameter-recovery checks compare each estimate with ground truth on
  simulated subjects (tests + `nfsim identify --recovery`).

## 6. Baselines

* `fixed`: threshold fixed at the 70% normal quantile of the session baseline
  (no adaptation), default other parameters.
* `auto70`: adaptive threshold holding 70% reward rate, default parameters.
* `random`: random rules for the first third of feedback blocks, then the rule
  with the best observed mean increment.
* `oracle`: reads true parameters and true current state; before each block,
  simulates every candidate rule on a clone of the subject (common random
  numbers) and picks the one that moves true skill toward the band most,
  subject to true fatigue and artifact limits. It is a greedy one-block
  look-ahead, so it is a strong reference, not a proven optimum; regret can be
  negative for individual subjects.

## 7. Evaluation

`nfsim evaluate`: train the population prior on a training cohort, then run
every policy on the same test cohort and seeds (paired; block noise uses
common random numbers keyed by subject, session and block). Reported with
95% subject-cluster bootstrap CIs (seeds are averaged within subject first; policy
comparisons are paired on the same subject and seed). Defaults: prior trained
on 30 subjects, 60 test subjects × 3 seeds, 30 robustness subjects × 3 seeds:

* transfer gain (last session probes minus first session probes, observable)
* final band distance from probes and from true skill
* cumulative fatigue (true, and ratings)
* artifact rate (flags) and true shortcut fraction
* regret against the oracle (policy minus oracle final true band distance;
  lower is better)

The robustness run repeats this on `structure = "alt"` subjects with the
same, unchanged optimizer and prior.

## 8. Module layout

```
nfsim/
  config.py        all defaults (dataclasses); optional TOML override
  rng.py           deterministic seeding (SeedSequence keyed by purpose)
  subject.py       SubjectParams, population sampler, Subject (fast + slow)
  rule.py          RuleParams, parameter space encoding, closed-loop kernel
  session.py       block plan, runner, BlockRecord/ObservedBlock, latent guard
  runlog.py        log writer/reader
  replay.py        log(s) -> self-contained HTML
  replay_template.html
  identify.py      identification and recovery
  gp.py            GP with linear observation operators
  policies/
    base.py        Policy interface, Action
    baselines.py   fixed, auto70, random
    oracle.py      oracle
    bo.py          safe contextual BO
    prior.py       population prior fit / load (training runs live in evaluate.py)
  evaluate.py      cohort runs, metrics, CIs, robustness
  cli.py           `python -m nfsim ...`
tests/
```

**Latent isolation.** Policies are only ever passed `ObservedBlock` objects
(signal, threshold, feedback, artifact channel and flags, rating, probe gain,
the rule used). Latent values live in `LatentBlock` records that the runner
keeps separately. While a policy method runs, the runner sets a guard that
makes any read of the subject's latent attributes raise `LatentAccessError`.
The oracle is constructed with an explicit ground-truth handle instead.

## 9. Log format

One gzipped JSON file per run (`*.nflog.json.gz`):

```json
{
  "schema": "nfsim-log/1",
  "meta": {"seed": 0, "subject_id": 3, "policy": "bo", "dt": 0.1, "d": 1,
           "structure": "standard", "band_z": [lo, hi], "n_samples": N},
  "config": {...},
  "blocks": [{"index", "session", "type", "start", "stop", "rule" | null,
              "action", "yoked_source", "rating", "probe_gain",
              "reward_rate", "artifact_rate", "baseline_mu", "baseline_sd"}],
  "observed": {"feature", "feature_z", "smoothed_z", "threshold_z",
               "visual", "audio", "reward", "penalty", "artifact", "flag",
               "y" (d > 1 only)},
  "latent": {"params": {...},
             "blocks": [{"skill_start", "skill_end", "fatigue_start",
                         "fatigue_end", "shortcut_start", "shortcut_end",
                         "contingency_reward", "contingency_penalty"}],
             "samples": {"neural", "facilitation", "volitional", "drift",
                         "shortcut", "skill", "fatigue"}},
  "optimizer": [{"block", "action", "x", "predicted", "sd", "fatigue_ucb",
                 "artifact_ucb", "n_safe"}]
}
```

Sample arrays are aligned on one global sample index; `blocks[i].start/stop`
are sample indices. `latent` is written for evaluation and replay only.

## 10. Deviations from the brief

* **Learning mechanism.** The brief asks that contingent reward builds skill.
  Here contingency is computed, not declared: learning is driven by the
  correlation between feedback and the subject's own internally generated
  neural state. Yoked and random stimulation therefore produce no learning
  without special-casing, and noise, smoothing delay and artifacts all dilute
  learning in the same way they would in a real subject.
* **Band target.** Skill is signed and learning uses signed contingency, so a
  subject who overshoots the band is pulled back. The optimizer objective is
  distance to the band centre, not raw gain.
* **Optimizer type.** The brief allows safe BO *or* a contextual bandit; this
  is a contextual safe BO (context = fatigue rating, current level), which is
  a GP contextual bandit.
* **n-dimensional signals.** All subject dynamics are n-dimensional; the rule
  thresholds the scalar projection `wᵀy`. Multi-feature rules are out of scope.
* **Regression-to-the-mean check.** Implemented as event-level naive
  before/after vs block-level randomised assignment, because penalty learning
  acts on the slow (block) time scale.
* **Oracle.** Greedy one-block look-ahead by simulation, not a full dynamic
  programme (too expensive); documented as approximate.
* **Log format.** Gzipped JSON rather than HDF5, to avoid a dependency and to
  embed directly in the replay HTML.
