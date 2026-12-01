# Teaching a brain to steer itself: choosing neurofeedback rules with a simulated patient

*A plain-language guide to this repository, written like a short journal
article. It assumes first-year calculus, a little probability, and some
programming, but no neuroscience or machine learning. Reading time: about 25
minutes.*

> **Everything here is simulated.** No real people or brain recordings were
> used, and nothing in this repository should be used to treat anyone. It is a
> sandbox for testing ideas before they get anywhere near a person.

---

## Abstract

In **neurofeedback**, a person watches a game that is driven by a measurement
of their own brain activity. When the measurement moves in a desired
direction, the game rewards them. Over many sessions some people learn to
control that measurement voluntarily. The technique depends on a **feedback
rule**: how hard it is to earn a reward, how bright and loud the rewards are,
whether "bad" moments are punished, and so on. These rules are usually fixed
by hand and are the same for everyone.

We asked whether an algorithm could instead *learn the best rule for each
person*, using only what can actually be measured during a session. Testing
that on real people is slow, expensive and risky, so we built a simulated
subject in which the true quantities, such as how much the person has really
learned or how tired they are, are known exactly. That lets us grade any
rule-choosing strategy against the truth.

Our algorithm is a cautious form of **Bayesian optimisation** that starts from
what worked for previous (simulated) people and adjusts to each new one. On 60
simulated subjects it brought people closer to the healthy target than the
standard clinical rule (by 0.29 units; the units are explained below) and
closer than random trial and error (by 0.08), while causing the least
fatigue. It got roughly three quarters of the way from the standard rule to an
all-knowing "oracle". The advantage held up when we deliberately changed how
the simulated brains work.

We also found two warnings. First, the measurements a real study would rely
on are so noisy that they could barely tell the strategies apart. Second, the
benefit came almost entirely from the knowledge borrowed from previous
subjects, not from tuning to the individual.

---

## 1. The problem

### 1.1 What neurofeedback is

Imagine a sensor that reads one number from your brain ten times per second,
for example the strength of a particular brain rhythm. Call it the
**signal**. You play a simple game. When the signal is high, a picture gets
brighter and a tone plays. Nobody tells you *how* to raise the signal; you
just try things and notice what earns the bright picture. That trial-and-error
learning from rewards is called **operant conditioning**, and it is how
animals learn to press levers for food.

The hope is that, after enough sessions, you can move the signal into a
**healthy band** on your own, *without* the game. That transferred ability is
the whole point. It is measured with **transfer probes**: short periods where
the game is switched off and you are asked to do whatever you learned.

### 1.2 Why it is hard: three effects mixed together

The signal you see during a session is the sum of three different things,
and they are easy to confuse:

1. **Spontaneous activity.** The brain signal wanders on its own. It has
   *inertia*: if it is high now, it will probably still be high a moment
   later, and that dependence fades over time. On top of this there is slow
   drift (the signal's baseline creeps up or down over minutes) and random
   noise.
2. **Facilitation.** The game's lights and sounds push the signal around
   directly, the way a sudden noise makes your heart jump. This happens
   whether or not the stimulus was earned. It arrives after a short delay and
   saturates: doubling the brightness does not double the effect.
3. **Learning.** Real skill: a slowly growing ability to steer the signal on
   purpose. This is the only one we actually care about.

Facilitation is the trap. Because the game's own rewards push the signal up,
a person can look great *during* a session without having learned anything.
That is why the goal is measured on the no-feedback probes, where
facilitation is absent.

### 1.3 Complications

* **Fatigue.** Intense, bright, loud feedback is tiring, and tired people
  learn less.
* **Shortcuts.** People can find cheats that raise the measured number
  without the intended brain state, such as tensing a muscle or moving their
  eyes. These show up, imperfectly, on a separate **artifact channel**. If
  cheating is rewarded, people do more of it.
* **People differ.** Some learn fast, some slowly, and some (here, about one
  in five) not at all. Each person has their own ideal reward rate, their
  own sensitivity to fatigue, and their own preference for visual vs sound
  feedback.
* **The target is a band, not "as high as possible."** Overshooting the
  healthy range is as bad as falling short.

### 1.4 The objective

> For each new person, choose the feedback rule block by block so that, at
> the end of training, their *unassisted* (probe) brain signal is as close as
> possible to the centre of the healthy band, while keeping fatigue and
> artifact (cheating) rates below safety limits.

The crucial constraint is that the algorithm may use **only what a real
clinic could measure**: the signal, the artifact channel, the rewards it gave,
and the person's own tiredness rating (0 to 10) after each block. It may never
peek at the simulation's hidden truth, such as how much skill the person
really has.

### 1.5 Major assumptions

* One brain measurement drives the game (the code also supports several, but
  the game uses one combination of them).
* Learning happens only when reward is **contingent**: it must actually
  follow the person's own brain state. Rewards that arrive at random teach
  nothing.
* Learning works best at a moderate reward rate. Too rare is discouraging, and
  too common is uninformative. This gives an "inverted U" shape with a
  different peak for each person.
* Fatigue builds with how intense the feedback is and fades with rest and
  overnight.
* Skill fades slowly (forgetting), within a day and between days.
* The population of people follows known ranges for all of these quantities
  (DESIGN.md §2.3 lists every one).

---

## 2. The solution: how the algorithm picks a rule

### 2.1 What a "rule" is

A rule has six adjustable knobs:

| knob | what it does | range |
|---|---|---|
| target reward rate | fraction of time the person should be rewarded; the reward threshold moves automatically to keep this rate | 10–90% |
| gain | how quickly the reward gets bigger as the signal rises above threshold | 0.5–5 |
| penalty weight | how much the display dims when the signal is well below threshold (0 = no penalty) | 0–1 |
| smoothing window | how many recent samples are averaged before comparing to the threshold | 0.1–2 seconds |
| visual intensity | brightness of the reward display | 0.1–1 |
| audio intensity | loudness of the reward sound | 0–1 |

Two rules are always on: no reward during moments flagged as artifacts (so
cheating is not paid), and no reward above the healthy band.

The **standard clinical rule** ("auto-threshold at 70%") fixes the target
rate at 70% and uses one default setting for every other knob, for everyone.

### 2.2 The core idea: learn a map from rule to progress

Every training block gives one noisy data point: "I used rule *x*, and the
person's probe score went up by *y*." If we could draw a map of *expected
improvement for every possible rule*, we would just pick the best spot on
the map. We cannot see the map, but we can estimate it from the data points
collected so far.

That estimating tool is a **Gaussian process (GP)**. You can think of a GP as
a very flexible curve-fitter that also says *how unsure it is* everywhere.
Near rules we have tried, it is fairly confident. Far from them, it admits
ignorance. Its one built-in assumption is smoothness: similar rules should
give similar results.

**Bayesian optimisation** uses that map plus its uncertainty to choose the
next rule. It balances two motives:

* *exploit*: try the rule the map currently thinks is best;
* *explore*: try a rule we are unsure about, because it might be better.

Our scoring formula is

```
score(rule) = −(expected distance from the band centre after this block)
              + β × (uncertainty about this rule)
```

The first term rewards rules predicted to move the person toward the target.
The second term, weighted by a constant β, rewards curiosity. Using "distance
to the band centre" instead of "how high" means that a person who is already
in the band is not pushed past it.

### 2.3 Three refinements that matter

**(a) Safety first.** We fit two more GP maps, one predicting how much the
tiredness rating will rise and one predicting the artifact rate. A rule is
allowed only if a *pessimistic* prediction (best guess plus a margin of
uncertainty) stays under the limits: a rating of 6/10 for fatigue and 15% for
artifacts. If no rule is safe, the algorithm gives the person a rest block
instead. That is why the method is called *safe* Bayesian optimisation.

**(b) Context.** The best rule depends on the person's current state, so the
map also takes as input their latest tiredness rating and their latest probe
score. This makes it a *contextual* optimiser.

**(c) Borrowing from previous people: the hierarchical prior.** A brand-new
person has no data, so their map would start out flat and useless. Instead we
first run 30 *training* subjects (separate from the ones we test on) with
random rules, pool their results, and fit a simple population-wide trend,
roughly "rules like this tend to help most people." Each new person's map
starts from that population trend and is then corrected by their own data.
Statisticians call this *hierarchical* because there are two levels: the
population and the individual. As we will see, this turned out to be the most
important ingredient.

### 2.4 Handling noisy measurements honestly

A probe score is a 30-second average of a jittery signal, and its random
error is about as large as a whole block's worth of real learning. Two
details keep the algorithm from fooling itself:

* Improvement is measured as (probe after the block) − (probe before it).
  Consecutive blocks share a probe, so their errors are linked; for example,
  a lucky high probe makes one block look good and the next look bad. The GP
  models that link explicitly instead of assuming independent errors.
* The size of the probe noise is estimated from the person's resting data by
  the identification module (Section 3.4), rather than guessed.

---

## 3. Methodology: the simulated patient and how we tested

### 3.1 Why simulate?

To grade a strategy, you need to know the right answer. In a real person you
can never see true skill, only noisy probes. In a simulation we write down
the "true" brain, so we can measure exactly how much each strategy helped.
The price is that the conclusions are only as good as the simulated brain
(Section 5).

### 3.2 The simulated subject

The subject is updated at two speeds.

**Fast (ten times per second).** The observed signal is a sum of parts:

```
observed = baseline + spontaneous + facilitation + voluntary control
           + drift + shortcut + blink leakage + measurement noise
```

* *Spontaneous* activity is an **autoregressive** process: each value is a
  weighted sum of the last few values plus a random kick. Weights shrink for
  older values, which is the "inertia that fades over time" from 1.2.
* *Facilitation* is the response to the game's lights and sounds after a
  delay of 0.1 to 0.5 seconds. It ramps up smoothly and saturates.
* *Voluntary control* equals the person's current skill (when they are
  trying), slightly reduced by fatigue.
* *Shortcut* episodes switch on and off at random. How often they happen
  depends on a hidden "cheating tendency". Each episode raises the signal and
  also the artifact channel.

**Slow (after each block of about a minute and a half).**

* **Learning.** Skill grows in proportion to the *correlation* between the
  rewards given and the person's own internal brain state shortly before
  each reward. This one design choice does a lot of work:
  * If rewards follow the brain (real feedback), the correlation is positive
    and skill grows.
  * If rewards are random or replayed from another session ("yoked"), the
    correlation is about zero and nothing is learned, even though
    facilitation still happens.
  * Rewards triggered by noise or cheating do not correlate with the true
    brain state, so they teach less.
  * If the person overshoots the band, rewards (which stop above the band)
    become *anti*-correlated with high brain states, and skill is pulled back
    down.

  The amount learned is then scaled by the inverted U in reward rate, by how
  noticeable the feedback is, and by (1 − fatigue) raised to a power. A little
  is forgotten after every block and more between sessions.
* **Fatigue** rises with feedback intensity and penalties and falls during
  rest and overnight. The person reports it as a noisy 0–10 rating; that
  rating is the only thing the algorithm sees.
* **Cheating tendency** grows if cheating is paid better than honest effort,
  and slowly decays otherwise.

**A population of subjects.** Every subject's 50-odd parameters are drawn at
random from ranges (DESIGN.md §2.3). One in five subjects is a non-learner.

### 3.3 Sessions

Each simulated person does 10 sessions of about 15 minutes each:

```
rest 60 s → probe 30 s → [random-stimulus test 45 s, every 3rd session] →
6 × (feedback 90 s → probe 30 s), with a yoked block + probe in every 2nd session →
rest 30 s
```

* **Rest** blocks give a baseline. The signal is measured relative to it, in
  "resting standard deviations", or **z units**: a value of 1 means one
  typical resting fluctuation above the resting average. All results below
  are in these units.
* **Probes** measure skill without feedback.
* **Random-stimulus** blocks flash lights and sounds at random. Since this
  has nothing to do with the brain, any response must be facilitation.
* **Yoked** blocks replay an earlier feedback block's lights and sounds. The
  person *thinks* it is feedback, but it is not linked to their brain, so it
  gives facilitation with no learning.

The algorithm's only decision is which rule to use in each of the 60 feedback
blocks (or whether to rest instead).

### 3.4 The identification module: untangling the three effects

Before trusting any measurement, we need to know which of the three effects
we are looking at. Using only observable data, the module estimates:

* **Spontaneous dynamics**, from rest blocks. It fits the autoregressive model
  plus measurement noise by working in the frequency domain (how much the
  signal wiggles at each speed) and picks how many past values to use with a
  standard penalty for complexity.
* **Facilitation**, from random-stimulus blocks: how big, how delayed and how
  saturating the response to lights and sounds is.
* **Learning**: average probe improvement around real feedback blocks
  compared with around yoked blocks.
* **Drift**: how much the resting baseline moves within and between sessions.

It also includes a teaching demonstration of a classic statistical trap,
**regression to the mean**. Suppose you penalise the person whenever the
signal dips low, and afterwards the signal goes back up. Did the penalty
work? Not necessarily: a signal that just hit an unusually low point will
tend to drift back up anyway. The module computes this naive "before/after"
estimate, and also a fair estimate in which penalties are switched on or off
*by coin flip* in each block and the two groups are compared.

### 3.5 The competitors (benchmarks)

| strategy | description |
|---|---|
| **fixed** | threshold set once in the first session and never moved; default knobs |
| **auto70** | the standard clinical rule: threshold adapts to keep a 70% reward rate; default knobs |
| **random** | random rules for the first third of blocks, then repeat the best one seen |
| **BO, no prior** | our optimiser, without the population knowledge |
| **BO** | our full optimiser |
| **oracle** | a cheater by design: it can see the true parameters and current state, tries every candidate rule on a copy of the simulated person, and picks the one that helps most in the next block. This is the "best realistic case" yardstick. |

### 3.6 Keeping the optimiser honest

Since the simulation contains hidden truth, we made sure the optimiser cannot
touch it, in three independent ways:

1. A **runtime guard**: any attempt by a strategy to read hidden values while
   choosing a rule raises an error. A test proves this guard catches a
   deliberately cheating strategy.
2. A **code scan** confirms that the optimiser's source files never mention
   the simulated subject or its hidden variables.
3. A **live trace** records every read of a hidden variable during a full
   run and checks that none came from optimiser code.

### 3.7 How we measured performance

* **Test subjects:** 60 new simulated people, none of whom were used to build
  the population prior. Each was run 3 times with different random noise
  ("seeds"), with every strategy facing exactly the same people and the same
  noise, so comparisons are like-for-like.
* **Main score: true band distance** = |true final skill − centre of the
  band|, in z units. Lower is better. It uses hidden truth, which is fine
  because grading happens *after* the run.
* **Regret** = a strategy's band distance minus the oracle's on the same
  person. Zero means as good as the oracle.
* **Confidence intervals** (the [low, high] ranges) come from the
  **bootstrap**: we re-sample the 60 subjects with replacement thousands of
  times and see how much the average moves. A 95% interval that excludes zero
  means the difference is very unlikely to be a fluke of which subjects we
  happened to draw.
* **Robustness test:** 30 more subjects from a *structurally different* brain
  model. That model has wilder noise, a slow facilitation component that
  leaks into the probes, habituation to the stimuli, a different shape for
  the reward-rate curve, and day-to-day mood swings. The optimiser and its
  population prior were *not* changed for this test.

---

## 4. Results

### 4.1 Main comparison

| strategy | true band distance (lower = better) | regret vs oracle | fatigue (minutes × level) |
|---|---|---|---|
| fixed | 0.96 [0.91, 1.01] | 0.51 | 41.7 |
| auto70 (standard) | 0.83 [0.78, 0.90] | 0.38 | 39.7 |
| random | 0.62 [0.54, 0.71] | 0.17 | 30.2 |
| BO, no prior | 0.66 [0.57, 0.75] | 0.21 | 28.6 |
| **BO** | **0.54 [0.45, 0.63]** | **0.09** | **26.4** |
| oracle | 0.45 [0.36, 0.56] | 0 | 30.1 |

Head-to-head on the same people and noise:

* BO vs the standard rule: BO ends **0.29 [0.24, 0.35]** closer to the band.
* BO vs random search: **0.08 [0.05, 0.12]** closer.
* BO without the prior vs random search: **−0.04 [−0.08, 0.01]**, which is no
  real difference.

**How to read this.** A typical person starts about 1 to 1.5 z units below
the band centre. The standard rule closes a modest part of that gap; BO
closes considerably more, gets within 0.09 of the oracle, and tires people
the least.

### 4.2 Robustness

On the structurally different brains, BO's regret was 0.08 [0.04, 0.12]. It
still beat the standard rule (by 0.32) and random search (by 0.12). The
optimiser's advantage did not depend on the simulated brain matching the
assumptions it was built with, at least for these particular changes.

### 4.3 What the optimiser learned to do

Compared with the standard rule, BO tended to choose a **lower target reward
rate** (around 30–50% instead of 70%), **gentler intensity**, often **no
sound**, and **longer smoothing**. The oracle made similar choices. In this
simulated world the standard rule over-rewards and over-stimulates, and the
resulting fatigue suppresses learning.

### 4.4 The identification module

* Spontaneous dynamics were recovered well: the noise level was typically
  within 2%.
* Facilitation was poorly recovered from the 7.5 minutes of random-stimulus
  data each person gets (typical error 0.28), and the module's own error bars
  were about 1.5 times too optimistic. It needed about 40 minutes of such
  data to become reliable. Delay and ramp-up time could not be told apart;
  only their sum could.
* **Regression to the mean, demonstrated:** the naive before/after analysis
  said "penalising low values works" for all 30 subjects tested (an average
  jump of +0.56). The coin-flip comparison gave +0.015, close to zero. But
  24 of those 30 subjects *did* truly learn a little from penalties, and the
  coin-flip study was too small to detect that. A result of "no detectable
  effect" is not the same as "no effect".

---

## 5. Caveats and conclusions

### 5.1 What we conclude

1. **Personalised, safety-constrained rule selection can beat a
   one-size-fits-all rule**, in this simulated world, by a clear margin and
   with less fatigue.
2. **Most of the gain came from pooling knowledge across people.** Tuning to
   an individual from scratch is nearly hopeless when each block's effect is
   smaller than the measurement noise. A good population starting point made
   the difference.
3. **Measure the right thing.** In-session performance is inflated by
   facilitation, and naive before/after comparisons are biased by regression
   to the mean. Probes and randomised comparisons are necessary, and they are
   expensive in data.

### 5.2 Caveats (read these before believing anything above)

* **The noisy-measurement problem is serious.** The score a real clinic could
  compute (probe gain from first to last session) was almost the same for
  random search, BO and the oracle: 0.30, 0.31 and 0.32. The differences in
  Section 4 are visible only because the simulation reveals the truth. A real
  trial would need many more people to see them.
* **The learning rule is our invention.** It makes long smoothing windows
  look cheap. In real learning, delayed or blurred feedback probably costs
  more. Of all the specific recommendations, "smooth heavily" is the one we
  trust least.
* **The "best reward rate" is partly an artefact.** The preference for low
  target rates comes partly from the correlation-based learning rule and
  partly from the stated inverted U. The direction is plausible; the exact
  numbers are not.
* **Fatigue is a single number** that depends simply on brightness and
  loudness. Real fatigue, boredom and motivation are far richer.
* **Cheating is simple.** Shortcuts have one signature in one channel. The
  optimiser actually allowed slightly more undetected cheating than the
  oracle did, because it can only control what it can see.
* **Training and test people come from the same population.** A real clinic
  whose patients differ from the training population would erode the main
  advantage.
* **The oracle only looks one block ahead**, so the true best possible
  strategy is somewhat better than our yardstick.

### 5.3 Bottom line

This is a useful *testbed*. It shows where an adaptive approach could help,
what data you would need, and which traps to avoid. It is **not** evidence
that any rule works on real people.

---

## 6. Where to go next

**Read, in this order:**

1. [RESULTS.md](RESULTS.md): the same findings, shorter and more technical.
2. [results/evaluation.md](results/evaluation.md): every number, with confidence intervals, for both
   subject populations.
3. [DESIGN.md](DESIGN.md): all the equations, every parameter range, the log format, and
   the list of deliberate departures from the original specification.
4. [README.md](README.md): how to install and run everything.

**See it happen.** Open [results/compare_s10000_auto70_vs_bo.html](results/compare_s10000_auto70_vs_bo.html) in a
browser. It replays one simulated person under the standard rule (left) and
under BO (right), on a shared timeline. Press Play, change the speed, or drag
the scrubber. The orange-boxed panels show the hidden truth (skill and
fatigue). Use the checkbox to hide them and see what the algorithm sees.

**Run it yourself** (after following the README's install step):

```sh
python -m nfsim simulate --policy auto70 --subject 3 --out runs/a.nflog.json.gz
python -m nfsim replay runs/a.nflog.json.gz -o runs/a.html
python -m nfsim identify runs/a.nflog.json.gz --recovery
python -m nfsim evaluate --out results --workers 8      # the full study, a few minutes
python -m pytest                                        # all checks
```

**Code map** (in `nfsim/`):

| if you want to understand... | open |
|---|---|
| the simulated brain | `subject.py` (slow updates in `finish_block`), `kernel.py` (the 10 Hz loop) |
| session structure | `session.py` |
| the optimiser | `policies/bo.py`, `gp.py`, `policies/prior.py` |
| the benchmarks | `policies/baselines.py`, `policies/oracle.py` |
| untangling the three effects | `identify.py` |
| how strategies are graded | `evaluate.py` |
| every tunable number | `config.py` |
| the behavioural checks | `tests/` (start with `test_subject.py`, then `test_identify.py`) |

**Background reading** (search these terms):

* *Operant conditioning* and *neurofeedback* for the core idea.
* *Autoregressive models*, chapter 1 of any time-series textbook.
* *Gaussian processes* and *Bayesian optimisation*: "A Tutorial on Bayesian
  Optimization" (Frazier, 2018) is approachable.
* *Safe Bayesian optimisation* (SafeOpt, Sui et al., 2015).
* *Hierarchical / multilevel models*, for the population prior.
* *Regression to the mean* and *randomised controlled trials*, for why the
  coin-flip comparison matters.
* *The bootstrap* (Efron), for the confidence intervals.
