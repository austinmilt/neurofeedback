# nfsim: closed-loop neurofeedback simulation testbed

A research sandbox for comparing neurofeedback feedback policies on simulated
subjects before anything is tried on people. **Not clinical software.** It
contains:

* a ground-truth **simulated subject** in which spontaneous dynamics,
  stimulus-driven facilitation and learned self-regulation are separate
  mechanisms, plus fatigue, a rewarded shortcut strategy seen only through a
  noisy artifact channel, and a population generator with non-learners;
* a **session runner** (rest, feedback, transfer probes, randomised-stimulus
  and yoked identification blocks) that writes a complete, deterministic log;
* a **feedback rule** with an inner loop that holds a target reward rate;
* an **optimizer** (safe contextual Bayesian optimisation with a hierarchical
  population prior) that sees only observables, and an **identification
  module** that separates the three effects;
* **baselines** (fixed threshold, auto-threshold at 70%, random search, an
  oracle that knows the true parameters) and an **evaluation** harness with
  confidence intervals and a robustness run on structurally different subjects;
* a **replay viewer**: one self-contained HTML file per run (or per pair of
  runs) with playback.

Design detail, parameter ranges and the log format are in
[DESIGN.md](DESIGN.md). Results and limitations are in [RESULTS.md](RESULTS.md).
A plain-language overview is in [IDIOTS.md](IDIOTS.md), and all of it is
published as a website from `docs/` (see "Website" below).

## Install

Python 3.11+, numpy and scipy (pytest for the tests).

```sh
python -m venv .venv
.venv/Scripts/python -m pip install -e .[test]     # Windows
# .venv/bin/python -m pip install -e .[test]       # macOS / Linux
```

All commands below are `python -m nfsim <command>` (or `nfsim <command>` after
installing).

## The model in brief

Time step 0.1 s. The rule acts on the scalar read-out `φ = wᵀy` of an
`n`-dimensional signal `y` (default `n = 1`).

Fast dynamics (per sample):

```
s_t = Σ_k a_k s_{t-k} + η_t                       spontaneous AR(m), a_k ∝ λ^(k-1), Σ a_k < 1
z_{c,t} = z_{c,t-1} + (dt/τ_f)(u_{c,t-L_c} - z_{c,t-1})
f_t = Σ_c b_c F_c (1 + K_c) z_{c,t} / (K_c + z_{c,t})      delayed, saturating facilitation
v_t = v_{t-1} + (dt/τ_v)(e_t S (1 - ψF) w - v_{t-1})        volitional control (e_t = trying)
y_t = μ0 w + s_t + f_t + v_t + (drift_t + κ_s q_t + blink_t) w + ε_t
art_t = |σ_a ξ_t| + α_s q_t + blink_art_t                    artifact channel; q_t = shortcut state
```

Slow dynamics (per block of length `T` minutes), with `n_t = wᵀ(s_t + v_t)`
the subject's internally generated state and `n̄` its recent average at the
subject's credit-assignment lag:

```
C^R = corr(reward_t, n̄_t),   C^P = corr(penalty_t, -n̄_t)        contingency
G(r̄) = exp(-(logit r̄ - logit r*)² / 2w_r²)                      inverted U in reward rate
ΔS = T (1-F)^γ salience [η_R G(r̄) C^R + η_P C^P]  (× (1 - S/S_max) when positive)
S ← S e^(-λ_f T)  per block,  S ← S e^(-λ_s)  between sessions
F ← F + T (κ_F Ī (1 + κ_P p̄) + κ_e e)(1 - F),  then F ← F e^(-T/τ_rec)
rating = round(10 F + noise)                                     observed
h ← h + T [η_h max(reward advantage of shortcut, 0)(1-h) - λ_h h]
```

Because learning is driven by the correlation between feedback and the
subject's *own* state, yoked or random stimulation gives facilitation but no
learning without any special-casing. Skill is signed, so a subject who
overshoots the healthy band is pulled back. See DESIGN.md §2 for every
parameter and its population range.

The feedback rule (DESIGN.md §4): smoothed z-scored feature vs an adaptive
threshold that holds `target_rate`; graded reward with `gain`; penalty as
reward withdrawal scaled by `penalty_weight`; per-channel intensity; no reward
(and no threshold update) on artifact-flagged samples; no reward above the
band.

## Run a simulation

```sh
python -m nfsim simulate --policy auto70 --subject 3 --seed 0 --out runs/auto70_s3.nflog.json.gz
```

Policies: `fixed`, `auto70`, `random`, `oracle`, `bo` (needs `--prior`),
`bo_flat` (no population prior), `constant`, `random_penalty` (identification
design). `--structure alt` draws a structurally different subject.

To use the optimizer with its population prior:

```sh
python -m nfsim train-prior -o runs/prior.json
python -m nfsim simulate --policy bo --prior runs/prior.json --subject 3 --out runs/bo_s3.nflog.json.gz
```

Runs are fully deterministic given `--seed`: the same command writes
byte-identical logs. Block noise is keyed by (seed, subject, session, block),
so different policies on the same subject see the same noise where their
blocks coincide.

## Produce a replay

```sh
python -m nfsim replay runs/bo_s3.nflog.json.gz -o runs/bo_s3.html
python -m nfsim replay runs/auto70_s3.nflog.json.gz runs/bo_s3.nflog.json.gz -o runs/compare_s3.html
```

The HTML file is self-contained (no server, no network): open it in a browser.
Controls: play/pause (or space), speed, window width, a scrubber, a
whole-run overview strip (click to seek) and a ground-truth toggle. Panels
share one time axis:

1. observed signal (raw and smoothed z), target band, current threshold;
2. visual and audio feedback intensity with reward (top) and penalty (bottom) ticks;
3. artifact channel with flagged segments;
4. latent skill and fatigue, boxed and labelled **GROUND TRUTH (hidden from optimizer)**,
   with observed fatigue ratings overlaid;

with block types as shaded regions and a table of the rule parameters (and
the optimizer's predictions and safety bounds) for the current block. Two
logs of the same subject are shown side by side with a shared playhead. A
deep link such as `compare_s3.html#t=3600&win=session` opens at a given time
and window.

## Identification

```sh
python -m nfsim simulate --policy random_penalty --subject 3 --out runs/rp3.nflog.json.gz
python -m nfsim identify runs/rp3.nflog.json.gz --recovery
```

prints the AR+noise fit of the spontaneous signal, facilitation gain (with
standard error) and latency per channel, probe increments around feedback vs
yoked blocks, the facilitation-inflated part of in-session performance, drift,
and the naive vs block-randomised penalty-effect estimates; `--recovery`
compares each with the log's ground truth.

## Reproduce the evaluation

```sh
python -m nfsim evaluate --out results --workers 8
```

This trains the population prior on 30 training subjects, runs all six
policies on 60 test subjects × 3 seeds and on 30 structurally different
(`alt`) subjects × 3 seeds, and writes `results/evaluation.md` (tables with
95% subject-cluster bootstrap CIs), `results/evaluation.json` (every run's
metrics), `results/prior.json` and example logs in `results/logs/`. Results do
not depend on `--workers`. It takes a few minutes on a multi-core machine.
`--quick` runs a tiny version as a smoke test.

## Configuration

Every number lives in `nfsim/config.py`. Override any field with a TOML file
passed as `--config`:

```toml
[sim]
n_sessions = 6
d = 3                    # 3-dimensional signal

[limits]
fatigue_rating = 5.0

[evaluation]
n_test = 20
```

The resolved configuration and its digest are stored in every log.

## Tests

```sh
python -m pytest
```

Behavioural checks include: no feedback produces no skill growth; yoked
feedback produces facilitation but no learning; a naive before/after estimate
shows that penalising low values "works" on a subject with zero penalty
learning rate while the randomised estimate shows no effect; the optimizer
never reads latent state (static AST check, a runtime trace of every latent
attribute read, and a guard that raises if a policy reaches for the subject);
parameter recovery of the identification module; determinism of runs, logs
and cohort evaluation.

## Layout

```
nfsim/config.py        all configuration
nfsim/subject.py       simulated subject and population sampler
nfsim/kernel.py        per-sample closed loop
nfsim/session.py       block plan and runner
nfsim/runlog.py        log format
nfsim/replay.py        replay builder (+ replay_template.html)
nfsim/identify.py      identification and recovery
nfsim/gp.py            GP with hierarchical mean and structured noise
nfsim/policies/        baselines, oracle, optimizer, population prior
nfsim/evaluate.py      evaluation harness
tests/
```

## Website

`docs/` holds a static GitHub Pages site built from the Markdown files above
plus the example replay. Rebuild it after editing any of them:

```sh
python -m pip install -e .[site]     # adds the markdown package
python tools/build_site.py
```

To publish, in the GitHub repository settings choose Pages, then "Deploy from
a branch", then the branch and the `/docs` folder.

## License

[MIT No Attribution](LICENSE): use, copy, modify and redistribute freely, with
no conditions.
