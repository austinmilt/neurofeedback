# Results

Simulation results only; nothing here says anything about real subjects.
Full tables with every metric are in [results/evaluation.md](results/evaluation.md)
(reproduce with `python -m nfsim evaluate --out results --workers 8`, about 3
minutes on 16 cores). The numbers below come from that run: 60 test subjects
(46 learners) × 3 seeds, a population prior trained on 30 disjoint subjects,
and a robustness cohort of 30 structurally different subjects × 3 seeds.
Intervals are 95% subject-cluster bootstrap CIs. "Band distance" is
|true final skill − band centre| in resting-SD units (lower is better), and
regret is that distance minus the oracle's on the same subject and seed.

## What the optimizer beats

| policy | true band distance | regret vs oracle | fatigue-minutes |
|---|---|---|---|
| fixed threshold | 0.96 [0.91, 1.01] | 0.51 [0.42, 0.58] | 41.7 |
| auto-threshold 70% | 0.83 [0.78, 0.90] | 0.38 [0.31, 0.45] | 39.7 |
| random search | 0.62 [0.54, 0.71] | 0.17 [0.13, 0.21] | 30.2 |
| BO, no population prior | 0.66 [0.57, 0.75] | 0.21 [0.16, 0.25] | 28.6 |
| **BO with hierarchical prior** | **0.54 [0.45, 0.63]** | **0.09 [0.06, 0.11]** | **26.4** |
| oracle | 0.45 [0.36, 0.56] | 0 | 30.1 |

* **It beats every non-oracle baseline.** Paired against auto70 it ends
  0.29 [0.24, 0.35] SD closer to the band; against random search,
  0.08 [0.05, 0.12]. It closes about three quarters of the gap between auto70
  and the oracle, and does so with the least fatigue of any policy, without
  ever reading latent state.
* **The population prior is what makes it work.** Without it, BO is no
  better than random search (−0.04 [−0.08, 0.01]). With 60 blocks per
  subject and a per-block signal-to-noise ratio well below 1, a subject's
  own data alone cannot personalise six rule parameters. The prior supplies
  the population-level shape (moderate intensity, low audio, longer
  smoothing, target rate below 70%) and the subject's data refine it.
* **The ranking holds under misspecification.** On `alt` subjects (heavy-tailed
  noise, a slow facilitation component that leaks into probes, habituation,
  a cliff-shaped reward-rate curve, session-to-session motivation), using
  the prior trained on standard subjects, BO's regret is 0.08 [0.04, 0.12],
  and it beats auto70 by 0.32 [0.24, 0.40] and random search by
  0.12 [0.06, 0.18].
* **The standard 70% auto-threshold is a poor default in this model.** It
  over-rewards. Its reward rate exceeds most subjects' optimum, and its
  intensity tires subjects, which suppresses learning.

## What it does not beat, or does not do

* **The oracle.** BO is still 0.09 SD behind a greedy one-block oracle. The
  gap is largest for learners (0.11), because non-learners contribute zero
  regret for every policy.
* **Observable transfer gain does not separate the policies.** Last-session
  minus first-session probe gain is 0.30 (random), 0.31 (BO) and 0.32
  (oracle), with overlapping CIs. Probe noise is large (block-mean SD around
  0.3), and first-session probes are a noisy baseline. The policies differ
  clearly only on the ground-truth band distance and on the paired
  comparisons. A real study using only this observable would need many more
  subjects than this run has.
* **Shortcut control.** BO's true shortcut fraction (0.027 [0.017, 0.037]) is a
  little higher than the oracle's or random search's (about 0.022). Its
  artifact constraint is on flagged samples, and shortcuts that slip under
  the artifact threshold are invisible to it. At the default limit of 0.15
  the safety constraints almost never bind for BO (0.01 rest blocks per
  subject), because blinks alone flag about 6% of samples and the prior keeps
  intensity moderate. BO without a prior rests about twice per subject,
  because its fatigue bounds are wider.
* **Facilitation identification at the default dose.** In-session ID gives
  7.5 minutes of randomised stimulation per subject. Over 30 subjects the
  spontaneous model is recovered well (median max ACF error 0.07, median
  noise-SD error 2%). Facilitation gain is not: median absolute error is
  0.28, and only 72% of estimates fall within 2 reported SEs, so the SEs are
  about 1.5× too small because of model selection over delay, time constant
  and saturation. Delay and time constant are not separately identifiable;
  only their sum (latency) is reported. Recovery becomes calibrated with
  about 40 minutes of ID data (see `tests/test_identify.py`). The optimizer
  does not depend on these estimates. It uses only the spontaneous fit, to
  set its probe-noise scale.
* **Penalty learning is effectively undetectable.** The regression-to-the-mean
  demonstration works: the naive before/after penalty "effect" was positive
  for 30 of 30 subjects (mean +0.56 SD), while the block-randomised estimate
  averaged +0.015 and its CI covered zero for 93% of subjects. But 24 of
  those 30 subjects have a nonzero penalty learning rate. A randomised design of
  this size cannot detect it, so a CI that covers zero should be read as "no
  evidence", not as "no effect".

## Where the simulation is most likely unrealistic

1. **Learning rule.** Skill grows with the correlation between feedback and
   the subject's own neural state averaged over a 0.5 s window at a fixed
   lag. That makes long smoothing windows (up to 2 s) cheap: both BO and the
   oracle push the window toward its upper bound. In real operant
   conditioning, delayed and smeared feedback probably costs more than this.
   The model's preference for heavy smoothing is the result I would trust
   least.
2. **The reward-rate optimum is not where the parameter says.** The inverted
   U is centred at `r*`, but contingency (a point-biserial correlation) also
   depends on reward rate, and the band cap changes the achieved rate. The
   effective optimum therefore sits well below `r*`, and the chosen target
   rates of 0.3–0.5 reflect that interaction. The direction is plausible;
   the size is a modelling artefact.
3. **Fatigue is one scalar driven linearly by display intensity**, with
   a noisy 0–10 rating. Real fatigue, boredom and motivation interact, have
   long memories across days, and are not monotone in intensity. The `alt`
   model adds session-level motivation but nothing richer.
4. **Shortcuts** are one Markov process with a fixed signature in one
   artifact channel. Real artifacts (EMG, eye movement, drowsiness) have
   distinct spectra, sometimes look like the target feature, and can be
   learned in ways that do not show up in any single channel.
5. **Stationarity within a subject.** Apart from forgetting and the `alt`
   motivation term, the parameters that make learning work (learning rate,
   `r*`, salience preferences) never change. Real subjects change strategy,
   and that is when per-subject adaptation would matter most.
6. **The population is the training distribution.** The prior is trained
   and tested on draws from the same hyperprior. The `alt` run changes
   structure but not the parameter ranges. A real cohort whose optima lie
   outside the training population would erode the prior's advantage, which
   is the largest single contributor to BO's performance here.
7. **The oracle is greedy.** It plans one block ahead, so it does not trade
   present learning for lower future fatigue. A better oracle would make
   every policy's regret larger.

## Replay

`results/compare_s10000_auto70_vs_bo.html` puts auto70 and BO side by side on
the same subject. In later sessions BO runs low visual intensity with audio
off, a 2 s smoothing window and a 0.43 target rate. Its true skill sits near
the band edge (about 0.8 z) with fatigue below 0.2, while auto70 sits at
about 0.35 z with higher fatigue.
