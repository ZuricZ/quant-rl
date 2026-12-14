# Economic market: tasks that start from a research idea

Status: draft for the owner's review, 14 December 2026. Agreed in
conversation: research ideas as the task's starting point, a market built
from price formation (Way A), briefs written once by a frontier model,
parameters set by formula (no redrawing), the old transform and weight-path
machinery kept one level down, a cross-task metric against one-recipe
collapse. Marked "my call" below: choices the owner has not ruled on.

## Why

Every task today shares one prompt. Tasks differ in the data's shape and,
for three styles, in one fixed sentence ("The desk wants a momentum
alpha"). Underneath, the job is always the same: anonymous columns, find
which transform of which column carries signal, submit. Two problems:

1. **The skill we want is not exercised.** A quant's work starts from an
   idea, concrete or vague ("the street is slow to digest fundamental
   news"), and turns it into an alpha. The idea can be wrong. Nothing in the
   current tasks asks for that.
2. **The market is not how markets work.** The signal sits in one transform
   of one column at a time. On real data, signal comes from hidden economic
   drivers seen through several noisy, biased proxies, it is conditional and
   relative, it hides under factor moves, and it decays. Anonymous columns
   also make any economic idea meaningless: no story can attach to `x07`.

An agent trained on the current tasks learns "search transforms of columns".
We want it to learn "turn an idea into an alpha, after checking the idea
against the data".

## Goals

- **G1. Tasks start from an idea.** Each task's prompt carries a brief from
  the desk: an idea at one of three levels of vagueness, in one of several
  forms (a PM's note, a paper abstract, a market observation, a follow-up
  on an earlier attempt).
- **G2. Ideas can be right, partly right or wrong**, and their truth in a
  given market is known exactly, because the market is built to make it so.
- **G3. The market is a model of price formation.** Momentum, reversal,
  value, news drift and factor momentum come out of one mechanism each,
  stated below, not out of hand-written terms in the target.
- **G4. Columns have economic meaning.** Named, plausibly distributed
  columns (`analyst_revisions`, `book_to_price`, `volume`, ...) that observe
  the hidden drivers with lags, noise and biases.
- **G5. Realism is measured.** Each mechanism's IC and half-life, and the
  return and feature statistics, sit within ranges taken from real data
  (Yahoo prices and volume, SEC EDGAR fundamentals) and the literature.
- **G6. No single recipe wins.** A fixed alpha, however good, loses on a
  substantial share of tasks; research on each task is needed. Measured by
  the cross-task metric below.
- **G7. Calibrated like the realistic market.** Oracle median hidden net
  Sharpe 1.5 to 2.5 on the eval split.

## Non-goals

- Real data in tasks. Real data only sets the realism ranges; the agent
  never sees it.
- Intraday bars.
- Scoring idea-following in the reward. The reward stays hidden net Sharpe
  (tools taskset) and rank IC (no-tools taskset). Following a right idea
  pays through the data; following a wrong one does not.
- An LLM call per task, or an LLM that writes market parameters or code.
- Changing the tools, budgets or checks. Their calibration is re-run.
- Training runs. This builds the tasks.

## Anti-goals

- **A market the LLM writes.** It would invent mechanisms and magnitudes no
  market has. The LLM writes briefs only.
- **Ideas whose truth nobody knows.** Every brief is tied to a simulator
  mechanism whose strength in this market is set by code.
- **Briefs that give the answer away.** Only a concrete brief may name
  columns and windows; vague and middle briefs may not.
- **One recipe that wins everywhere** (G6).
- **Breaking what exists.** `CLASSIC` stays pinned by its fingerprint test,
  `REALISTIC` stays as is. The new market is a third named market.
- **Breaking causality.** The visible panel stays an exact prefix of the
  full one, every recursion causal, `redraw` keeps everything up to its
  cut, and drift shocks of the new parameters come from their own seed
  streams (spec, the exact checks; Decision 36).
- **Simulator knowledge in `quantenv/` outside `quantenv/sources/`.**

## Constraints

- CLAUDE.md: polars-only idioms, numpy only for the seeded RNG; Google
  docstrings; Python 3.12 annotations; no dead code.
- The checks take column names, not ground truth; the exact checks use
  `EvalData.innovation` and `EvalData.redraw`, which the new market must
  provide (the innovation is the target's idiosyncratic shock, below).
- Time limits (5 s + 4 s per million rows) are unchanged, so the panel size
  stays within the current task variation's caps (largest hidden panel about
  3.25M rows).
- Grading runs in the task image; generator changes need an image and
  environment version bump (spec, Decision 28).

## Approaches considered

**For the market.**

- **A. A price-formation model (chosen).** Hidden prices adjust partly to
  fair value; flows push prices away temporarily; factors have slowly
  moving expected returns. Momentum, reversal, value and factor momentum
  each come from one stated mechanism, and they interact as they do in
  markets (momentum from slow news, conditioned by attention). Costs: ICs
  are no longer set directly; they follow from parameters through closed
  forms, derived below.
- **B. More planted terms in today's target.** One hand-written term per
  story in $z$. Quick to calibrate, but the stories are unrelated formulas,
  and a model that understands markets gains nothing over one that searches
  transforms. Rejected by the owner as too simple.

**For the briefs.**

- **Frozen bank of model-written texts (chosen).** A frontier model writes
  texts per mechanism and level once, offline; they are checked and
  committed. Reproducible, reviewable, free at run time.
- **An LLM call per task.** More variety, but not reproducible, costs a call
  per training episode, and nobody reviews what the agent reads. Rejected.
- **Hand-written templates only.** Too few and too uniform; today's style
  sentences are this. Rejected.

**For matching ideas to markets.**

- **Set parameters by formula (chosen).** Each mechanism's IC is a closed
  form in its parameters; code picks the IC it wants and solves for the
  parameter. One draw per task.
- **Draw parameters, then redraw until the idea's truth matches.** Rejected
  by the owner: wasteful and indirect when the formula can be inverted.

## The market

Per asset $i$ and period $t$; daily bars. The universe has $N$ assets in
about 10 industries, each asset with a market capitalisation (log-normal,
persistent). Every mechanism below has its own seed stream, so the visible
panel stays a prefix and `redraw` can redraw the future of each.

### Mechanism 1: news priced slowly (news drift, momentum)

Fair value is a random walk driven by idiosyncratic news; the price of it
absorbs a share $a$ of each piece of news at once and the remaining share
$u = 1 - a$ at rate $\kappa$ per period:

$$V^\ast_{i,t} = V^\ast_{i,t-1} + \eta_{i,t}, \qquad \eta_{i,t} \sim \mathcal N(0, \sigma_\eta^2),$$

$$m_{i,t} = m_{i,t-1} + a\,\eta_{i,t} + \kappa_i\,\big(V^\ast_{i,t} - m_{i,t-1} - a\,\eta_{i,t}\big).$$

($V^\ast$, not $v$: $v_t$ stays the market volatility of today's layer 3.)
With the gap $g_{i,t} = V^\ast_{i,t} - m_{i,t}$ and $V^\ast_{i,t} - m_{i,t-1} = g_{i,t-1} + \eta_{i,t}$:

$$g_{i,t} = (1-\kappa_i)\,\big(g_{i,t-1} + u\,\eta_{i,t}\big), \qquad
\Delta m_{i,t+1} = \kappa_i\, g_{i,t} + (a + \kappa_i u)\,\eta_{i,t+1}.$$

The predictable part of the next return is $\kappa_i g_{i,t}$. $u < 0$ is
overreaction: news is overpriced and reverses (a wrong-direction market).
Attention sets $\kappa_i$: high attention, faster pricing, less drift
(mechanism 5).

### Mechanism 2: value (mispricing that closes slowly)

A second, independent gap with its own slow rate, $\kappa_V$ (half-life
months to years), and its own shocks: the same equations as mechanism 1 with
$(\kappa_V, u_V, \sigma_V)$. Valuation columns observe this gap with
industry and size offsets, so the raw level misleads and the industry- and
size-relative level predicts.

### Mechanism 3: flow pressure (short-term reversal)

Temporary pressure that decays fast:

$$q_{i,t} = \varphi\, q_{i,t-1} + \xi_{i,t}, \qquad \xi_{i,t} \sim \mathcal N(0, \sigma_{\xi,i}^2),$$

so returns carry $\Delta q$, and $\operatorname{Cov}(\Delta q_{t+1}, \Delta q_t) = -(1-\varphi)^2 \operatorname{Var} q < 0$:
a move caused by flow is undone. $\sigma_{\xi,i}$ rises with attention and
crowding.

### Mechanism 4: factors with persistent expected returns (factor and industry momentum)

Common factors (market, industries, size) with loadings $b_i$ (industry
membership, size exposure, market beta):

$$F_{k,t+1} = \mu_{k,t} + \epsilon_{k,t+1}, \qquad \mu_{k,t} = \psi\, \mu_{k,t-1} + \zeta_{k,t}.$$

At a fixed $t$ every asset sees the same $F$ but has its own loadings, so the
cross-sectionally predictable part is $b_i^\top \mu_t$. Its IC varies over
time with $\mu_t^\top \Sigma_b \mu_t$ ($\Sigma_b$: cross-sectional
covariance of the loadings), as factor momentum does. Neutralising against
industries removes factor noise and industry momentum together: a real
trade-off the agent has to decide on.

### Mechanism 5: attention (conditioning)

A per-asset level $A_i$, one of a few discrete levels, fixed over the
panel (my call: a level that switched over time would make every gap's
variance depend on the switching path, and the closed forms would need a
joint recursion; `volume` and `news_count` still move over time around the
level). It sets $\kappa_i$ (mechanism 1) and $\sigma_{\xi,i}$ (mechanism 3), so news
drift is stronger in low-attention stocks and reversal stronger in
high-attention ones. It carries no return of its own.

### Mechanism 6: crowding

A per-asset level $C_i$, discrete and fixed like attention (my call, same
reason). When it is extreme, flows are
larger (mechanism 3) and momentum in that asset is weaker. Its exact form is
left to the builder (below), under one requirement: its contribution to the
IC has a closed form, like the others.

### Return

$$r_{i,t+1} = \Delta m_{i,t+1} + \Delta m^V_{i,t+1} + \Delta q_{i,t+1} + b_i^\top F_{t+1} + e_{i,t+1},$$

scaled by the existing per-asset volatility $\sigma_i$ and market volatility
$v_t$ (spec, "How the market is built", layer 3). $e$ is Student $t_4$, as
today's noise. The target's idiosyncratic shock for the innovation check
(`EvalData.innovation`) is the sum of the idiosyncratic terms drawn at
$t+1$: $(a + \kappa u)\eta$, the value analogue, $\xi$ and $e$, divided by
its own per-asset standard deviation (my call). Attention makes that
variance differ across assets; scaled, the shocks are identically
distributed again, which the innovation check's null assumes (Decision 33).

### Columns: how the drivers are observed

Each task draws its columns from a catalogue (my call: real names, each with
a one-line description in the prompt's data section). Every column is a
transform of hidden states plus noise and offsets; the old transforms move
here:

| Column | Observes | How |
| --- | --- | --- |
| `analyst_revisions` | news, mechanism 1 | a smoothed, lagged change: an EMA of recent $\eta$ plus noise |
| `earnings_surprise` | news | $\eta$ summed since the last report, seen only on report dates (staggered quarterly per asset), else null |
| `guidance_change` | news | sparse events, like surprises, with another lag |
| `book_to_price`, `earnings_yield`, `cashflow_yield` | value gap, mechanism 2 | a level: gap plus industry and size offsets plus persistent firm noise; positive, skewed (an exponential map) |
| `volume`, `turnover` | attention and flows, mechanisms 3 and 5 | log-normal level from $A$, spikes with $\lvert\xi\rvert$ and $\lvert r \rvert$ |
| `news_count` | attention | a count driven by $A$ and $\lvert\eta\rvert$ |
| `short_interest`, `inst_ownership_change` | crowding, mechanism 6 | bounded level (short interest within 0 to 30%), matters at its extremes |
| `industry`, `market_cap` | the universe | categorical and level |
| clutter (`dividend_yield`, `leverage`, ...) | nothing | plausible marginals, correlated with the offsets, no signal |
| `ret` | everything | the realised return, as today |

Which columns exist, their reliabilities (noise), lags and names vary per
task. The weight-path machinery of Decision 36 (drift, decay, death, birth)
moves to the mechanisms: each mechanism's strength ($u$, $u_V$,
$\sigma_\xi$'s scale, $\sigma_\zeta$) follows a path, so a mechanism can
fade, die or appear inside the visible period.

## Closed forms: IC from parameters

### Why a time-series model gives a cross-sectional IC

The models are time series per asset; the IC is a correlation across assets
at one $t$. They connect because:

1. assets are independent copies of the same process (independent
   idiosyncratic shocks);
2. each asset starts in its stationary distribution ($g_{i,0}$ drawn from
   $\mathcal N(0, \operatorname{Var} g)$, and likewise for every state), so
   there is no warm-up bias;
3. so at every $t$ the pairs $(g_{i,t}, r_{i,t+1})$ over assets are
   independent draws from the stationary joint law, and the cross-sectional
   correlation estimates the stationary one, with standard error about
   $1/\sqrt N$ per period and $1/\sqrt{NT}$ for the mean over $T$ periods.

Where it bends:

- **Factors** add cross-sectional variance $F_{t+1}^\top \Sigma_b F_{t+1}$,
  different every period: variances are taken cross-sectionally, in
  expectation.
- **Heterogeneous assets** (attention-dependent $\kappa_i$): moments are
  averaged over assets,
  for the true predictable part $\kappa_i g_i$ the IC is
  $\rho = \sqrt{\mathbb E_i[\kappa_i^2 \operatorname{Var} g_i] / \mathbb E_i[\operatorname{Var} r_i]}$
  (not the IC of $g_i$ itself, which is lower when $\kappa$ varies); a
  finite sum, since attention takes a few levels.
- **Per-asset volatility** $\sigma_i$: every closed form is stated for
  returns divided by $\sigma_i$ (the standardised return $z$, as in today's
  layer 2). The oracle's predictor is scaled by $\sigma_i$ to match;
  unscaled, the IC shrinks by $\mathbb E[\sigma]/\sqrt{\mathbb E[\sigma^2]}$,
  about 0.92 at today's spread.
- **Time-varying strengths** (weight paths): $\operatorname{Var} g$ follows
  its own exact recursion, $\operatorname{Var} g_t = (1-\kappa)^2\big(\operatorname{Var} g_{t-1} + u_t^2 \sigma_\eta^2\big)$,
  so the IC is closed form per period.
- **Market volatility** $v_t$ scales all assets alike: no effect on the IC.
- **Ranks.** The Pearson IC maps to the rank IC by
  $\rho_s = \tfrac{6}{\pi}\arcsin(\rho/2)$ for Gaussians; fat tails move it
  slightly, so tests check it by simulation, as the realistic market's do.

### News drift

$$\operatorname{Var} g = \frac{(1-\kappa)^2 u^2 \sigma_\eta^2}{\kappa(2-\kappa)}, \qquad
(\rho^\star_N)^2 = \frac{\kappa^2 \operatorname{Var} g}{\operatorname{Var} r} = \frac{\kappa(1-\kappa)^2}{2-\kappa}\, u^2\, s_\eta,
\qquad s_\eta = \frac{\sigma_\eta^2}{\operatorname{Var} r}.$$

Small $\kappa$: $(\rho^\star_N)^2 \approx \tfrac{\kappa}{2} u^2 s_\eta$. Example: $\kappa = 0.02$ (half-life 35 days), $u = 0.15$, $s_\eta = 0.4$ give $\rho^\star_N \approx 0.009$.
Decay over horizon $h$: $\rho^\star_N (1-\kappa)^h$, half-life $\ln 2/\kappa$.

### Value, reversal, factor momentum

- Value: the news formula with $(\kappa_V, u_V, s_V)$.
- Reversal: the predictable part is $-(1-\varphi)\,q_t$, so
  $(\rho^\star_q)^2 = \dfrac{(1-\varphi)\,\sigma_\xi^2}{(1+\varphi)\operatorname{Var} r}$,
  with $\operatorname{Var} q = \sigma_\xi^2/(1-\varphi^2)$. A proxy built
  from past returns ($-\Delta q_t$ is only part of $r_t$) reaches less.
  $\sigma_\xi$ also sits in $\operatorname{Var} r$ (through
  $\operatorname{Var} \Delta q = 2\sigma_\xi^2/(1+\varphi)$), so its
  inversion solves a small equation, not a direct quotient.
- Factor momentum: the squared IC, per period, is
  $\mu_t^\top \Sigma_b \mu_t$ over the cross-sectional return variance,
  in expectation $\operatorname{tr}(\Sigma_\mu \Sigma_b)$ over it, with
  $\Sigma_\mu$ the stationary covariance of $\mu$ (each factor its own
  $\psi_k$, $\sigma_{\zeta,k}$). The mean per-period IC is not the square
  root of that ratio (Jensen: the IC is a square root of a time-varying
  quantity), so its target is set from a one-dimensional table computed by
  simulation of $\mu$ alone, cheap and exact enough.

### Several mechanisms and proxies

Mechanisms have independent shocks, so the oracle's squared IC is the sum,
$(\rho^\star)^2 = \sum_k (\rho^\star_k)^2$. A column $p = g + \nu$ with
reliability $R_p = \operatorname{Var} g/(\operatorname{Var} g + \sigma_\nu^2)$
reaches $\sqrt{R_p}\,\rho^\star_k$; several proxies of one gap combine by
the usual formula for averaged noisy measurements.

### Setting parameters: invert the formula

Code never draws and redraws. Per mechanism it draws a half-life (so
$\kappa$) from its realistic range, chooses the IC it wants, and solves.
For news drift:

$$u = \frac{\rho_N}{\sqrt{s_\eta\,\kappa(1-\kappa)^2/(2-\kappa)}}.$$

The other mechanisms solve the same way for $u_V$, $\sigma_\xi$ or
$\sigma_\zeta$. All other variances (news share, noise, factor noise) are
then set so returns have their realistic total variance and factor share.

**Feasibility.** $s_\eta$ is relative to $\operatorname{Var} r$, which
itself depends on $u$ through $a = 1 - u$, so the shares must fit: in
standardised units,
$(a + \kappa u)^2 s_\eta + \sum_k (\rho^\star_k)^2 + \dots \le 1$, with the
noise taking what is left. A draw that leaves no room for noise raises an
error naming the parameter, as the realistic market's `_noise_room` does;
ranges are set so it never happens in normal draws (a test covers it).

## Briefs

### The bank (offline, once)

- **What a brief is about:** one return mechanism (news drift, value,
  reversal, factor momentum), in one direction, optionally with a
  condition (news drift in low-attention names) and the columns it
  mentions. Attention and crowding carry no return of their own, so they
  appear only as conditions, never as a brief's mechanism (my call).
- **What its truth covers** (my call): the mechanism and its direction. A
  right idea's condition and, for concrete briefs, its columns are true in
  the market. A partly right idea is either a weak mechanism or a right
  mechanism with a wrong condition (the condition is off in this market).
  Windows in concrete briefs are within a factor of two of the mechanism's
  half-life. This is the only structure behind a text; code uses it to set
  the market and to measure the idea afterwards.
- **Levels:** vague (a theme: "the street is slow to digest fundamental
  news"), middle (the mechanism and the kind of evidence: "revisions and
  surprises tend to drift, especially in names nobody watches"), concrete
  (an implementation: "long recent upward revisions and positive surprises,
  scaled down where volume is high, industry-neutral").
- **Forms:** a PM's note, a paper abstract, a market observation, a
  follow-up on an earlier attempt that "didn't work" (my call: these four).
- **Slots** for this market's names (`{revision_column}`), filled at task
  time; texts never hardcode a column.
- **Writing:** a frontier model writes them from a description of each
  mechanism. Target at least 20 accepted texts per (mechanism, level).
- **Checks, before a text is accepted:**
  1. **It says what it should.** A second model reads the text and names
     the mechanism and direction from a fixed list; a miss rejects it.
  2. **It gives nothing away.** Vague and middle texts must not name a column
     slot together with a window or a formula; a check rejects them.
  3. **The owner reviews a sample.**
  4. **No near-duplicates.**
- **Split:** each accepted text belongs to train or eval, never both, so the
  eval tests phrasings the agent has not seen.
- **Storage:** a committed data file under `environments/` (both tasksets
  read it), shipped in the Hub environment (spec, Decision 28).

### Per task (code, no LLM)

1. **Pick the brief's mechanism, level and form, and the idea's truth here:**
   right 60%, partly right 20%, wrong 20% (my call). Eval tasks take fixed
   draws covering every (truth, level) cell.
2. **Set every mechanism's strength.**
   - The brief's mechanism: right, a solid IC (a column IC whose
     square is at least $\alpha = 0.5$ of the oracle's, so at least about
     0.71 of its IC); partly right, a small one
     (0.1 to 0.3 of it); wrong, zero or the opposite sign (equal odds).
   - The other mechanisms: drawn on or off and in strength so the oracle's
     total IC lands where the oracle's hidden net Sharpe is 1.5 to 2.5
     (G7). At least one other mechanism is on when the idea is wrong or
     partly right, so the market still pays for research.
   - Directions, horizons, conditions, which columns exist and how noisy
     they are: drawn from their ranges.
3. **Pick a brief** for that mechanism, level and form from the split's
   texts, and fill its slots with this market's column names.
4. **Simulate** the visible and hidden data.
5. **Serve and grade.** The prompt's Request section (today's style
   sentence) becomes a Brief section holding the text; the rules, the data
   description and the scoring stay code-written and exact. The grader
   scores on hidden data, as today.

Nothing is filtered at run time. Truth and realism are checked by tests and
a calibration script over many tasks (below): a mismatch there is a bug to
fix, not a task to drop.

## Realism

### Ranges from real data

A script downloads, once, daily prices and volume for a few hundred US
stocks (Yahoo, through `yfinance`) and annual and quarterly book equity and
earnings (SEC EDGAR XBRL). Only summary statistics are committed, not the
raw data (Yahoo's terms). Known biases: survivorship (current tickers
only) and adjustment quirks; acceptable for ranges. Ranges for analyst
revisions and short interest, which have no good free source, come from the
literature.

### What is checked

On every simulated market in the calibration run, against those ranges:

| Fact | Statistic |
| --- | --- |
| heavy tails | excess kurtosis of idiosyncratic daily returns |
| returns barely autocorrelated | $\lvert\operatorname{ACF}_r(1)\rvert$, pooled over assets |
| volatility clustering | $\operatorname{ACF}_{\lvert r\rvert}(h) > 0$, slowly decaying, $h = 1..20$ |
| factor share | cross-sectional $R^2$ of returns on market and industry factors |
| IC sizes | each mechanism's rank IC, and the oracle's, about 0.01 to 0.03 |
| half-lives | reversal days, news drift weeks, value months to years |
| volume | log-normal level, persistent, correlated with $\lvert r\rvert$ |
| valuations | positive, skewed, industry offsets |
| surprises | present only on report dates |

### Truth

Per task, the hidden panel cannot separate the verdicts: with an oracle IC
near 0.02 and a standard error near $1/\sqrt{NT} \approx 0.001$, right and
partly right sit a few standard errors apart. So truth is checked pooled
(my call): over the calibration run's tasks, the idea oracle's measured IC
regressed on the IC set in step 2 has slope 1 and intercept 0 within their
standard errors, per mechanism; and per verdict, the mean measured share of
the oracle's IC falls in the verdict's band.

## Two kinds of IC

Two oracles, kept apart (my call):

- **State IC:** what the hidden states ($g$, $q$, $\mu$) predict. Exact
  closed forms; used to set parameters.
- **Column IC:** what the visible columns can reach, the state IC
  attenuated by each proxy's reliability ($\sqrt{R_p}$, combined over a
  mechanism's columns). Also closed form. **Every target is a column IC:**
  the verdict shares ($\alpha$), the idea's truth, the oracle's level.

The agent only ever sees columns, so a mechanism whose columns are too
noisy is, for the task, as good as off; targeting column ICs keeps the
verdict honest about that.

## Baselines

- **Oracle:** the best use of the visible columns given the true mechanisms
  and parameters, as of the end of the visible period (written by the
  simulator as code, like `Transform.code` today). Its column IC is the
  target above.
- **Idea oracle:** only the brief's mechanism, true terms. Measures what the
  idea is worth in this market.
- **Literal follower:** the brief's first-mentioned column, raw, IC-weighted
  on training rows. The "read the brief, do the obvious" trap.
- **`ridge_template`, `transform_template`:** today's research baselines, for
  continuity.

Calibration targets (eval split): oracle median 1.5 to 2.5 (G7), a net
Sharpe target. Step 2 sets ICs; net Sharpe also depends on turnover, which
differs by mechanism (reversal turns over in days, value in years). So the
oracle's IC target per task comes from an IC-to-net-Sharpe table fitted
per mechanism mix by the calibration script (my call); literal
follower at most a third of the oracle's median; on right ideas, idea oracle
at least half the oracle's Sharpe.

## Metrics

Logged per episode, never in the reward:

- the idea's truth, level and form;
- `idea_ic`: rank IC of the submission's predictions against the idea
  oracle's;
- **cross-task gap (G6):** the submission is scored on $K$ sibling markets:
  the same columns, names and shapes, different mechanism draws (strengths,
  directions, which are on). An alpha that does about as well there as on
  its own market did not use this market's research. Gap = own-market net
  Sharpe minus the siblings' mean;
- code similarity of submissions across tasks, per model and checkpoint.

## Eval split

60 tasks (my call): 3 levels × 2 truths (right, wrong) × 10, partly-right
ideas only in training. Fixed draws by index, as today; briefs from the eval
texts only.

## Order of work

1. **The market and its calibration:** mechanisms 1 to 6, the column
   catalogue, closed forms with simulation tests, the realism script and
   ranges, the oracle. Shipped as `synthetic.ECONOMIC` behind the existing
   `market` option, with no briefs yet.
2. **The brief bank:** writing, checks, split, storage.
3. **The tasks:** the per-task flow, the Brief section in both tasksets'
   prompts, the eval split, the baselines, the metrics, calibration of the
   checks, image and environment bumps.

## Left to the builder

- Crowding's exact form (mechanism 6), under the closed-form requirement.
- The catalogue's exact columns beyond those named, their lags, smoothing
  and noise ranges.
- Numerical ranges (half-lives, shares, reliabilities), set from the
  realism script's output.
- The second model and the leak check's rules in the bank's checks.
- How $K$ sibling markets are drawn and how large $K$ is, within the time
  budget.
- Module layout inside `quantenv/sources/` (one module per mechanism is
  fine).

## Calls to check (mine, not the owner's)

- Real column names, each with a one-line description in the prompt.
- About 10 industries, plus size and market factors.
- Idea truth mix 60 / 20 / 20.
- Four brief forms.
- Attention in a few discrete levels, to keep moments finite sums.
- Eval split of 60, partly-right ideas in training only.
- The new market as a third named market, `economic`; `realistic` and
  `classic` unchanged.
- Attention and crowding as fixed per-asset levels, not time-varying.
- The innovation shock divided by its per-asset standard deviation.
- Every target a column IC (what the visible columns can reach), not a
  hidden-state IC.
- Truth checked pooled over the calibration run, not per task.
- The oracle's IC target per task from an IC-to-net-Sharpe table per
  mechanism mix.
- A brief's truth covers mechanism and direction; attention and crowding
  only as conditions; partly right includes a wrong condition.
