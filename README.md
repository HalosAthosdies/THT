# Review of `Planning.md` with `f(x) = -w.x`

Each finding gives the plan section, what is wrong, the proof or evidence, and what the code does instead.
Numbers come from `outputs/` (regenerate with the commands in README section 2).

Notation: `s = w.x > 0` (so `f = -s`), `u = e^{-st}`, `|L| = -L(a)`.

---

## 0. Useful exact simplification (new)

The formula is exactly

```
Z(x,t) = |L(a)| / s  *  (1 - a^2 u) / ((1 + a)(1 + a u)),      u = e^{-s t}
```

Two consequences drive almost everything below:

* **Scale collapse.** `s Z` is a function of `(a, s t)` only. Curves for different `x` are the same curve
  stretched by `1/(w.x)`. `w` only sets the clock, and `a` sets the shape and the overall size.
* **The slope does not depend on f.** `dZ/dt = |L| a u / (1 + a u)^2`. Neither `w` nor `x` appears in it (only through `u`).

Both are unit-tested (`tests/test_formula.py`).

---

## F1. Critical: the noise model in §6.1 is not a model of any event time

**Plan.** "Given the unit is event-free at `t`, `ln R = ln Z(x,t) + eps`, `eps ~ N(0, sigma^2)`", applied
independently at every check `t_i`.

**Proof that no event time `T` can satisfy this.** Write `G_t(r) = P(T > t + r | T > t)`. For any real `T`,
`G_t(r + q) = G_t(r) G_{t+r}(q)`. Differentiate in `q` at `q = 0`:
`G_t'(r) = -G_t(r) g_{t+r}(0)`, where `g_{t+r}(0)` is the residual density at 0, i.e. the hazard at `t + r`.
A lognormal residual has density 0 at `r = 0`, so `G_t' = 0` for all `r`, i.e. `T` never happens. Contradiction.
The same holds for log-logistic and Weibull (shape > 1) noise, the alternatives the plan suggests in §6.1 and §12.

**What the plan's model actually is.** A process in which each check resets the hazard to zero. The
probability of the event then depends on how often you look:

| equally spaced checks in [0, 2] (s=1, a=-0.7, sigma=0.6) | 1 | 4 | 8 | 16 | 64 |
|---|---|---|---|---|---|
| P(no event) under the plan's model | 0.178 | 0.397 | 0.794 | 0.980 | 1.000 |
| P(no event) under the coherent model (H2) | 0.123 | 0.123 | 0.123 | 0.123 | 0.123 |

(`outputs/schedule/schedule_study.md`, part A.) Checking a unit 64 times makes it immortal.

**Consequences.**
* §8 Step 0 ("sample event times consistent with the model") is impossible as written. There is no `T` to sample.
* Fitted to data from a real event time, the plan's model (M2) gives a `Z` that changes with the check
  frequency, pushes `a` to its bound and inflates `sigma`
  (`outputs/schedule/schedule_study.md`, part B; true mean remaining life at the reference point is 1.50):

  | mean check gap | M2: a | M2: sigma | M2: Z | H2: a | H2: Z |
  |---|---|---|---|---|---|
  | 0.2 | -1.000 (bound) | 1.69 | 1.46 | -0.79 | 1.50 |
  | 0.7 | -0.984 | 1.30 | 1.09 | -0.68 | 1.50 |
  | 2.0 | -0.938 | 0.98 | 1.05 | -0.76 | 1.50 |

* §9's `P(event within h) = Phi((ln h - ln Z)/sigma)` is only valid if nobody checks the unit before `t + h`.

**What the code does.** It keeps the plan's model (M1/M2/M3, simulator `truth_model = "pair"`) so you can
compare. It adds a **coherent hazard model (H1/H2)**: one latent `T` whose **mean residual life is `Z(x,t)`**.
The mean residual life determines a distribution uniquely through the hazard `h(t) = (1 + Z'(t)) / Z(t)`.
For this formula the cumulative hazard has a closed form (`rtm/formula.py: cumhaz`), so the likelihood is
exact and fast, and it supports time-varying `x` (piecewise constant between checks). Under H2, `sigma` disappears:
the formula alone fixes the whole distribution.

## F2. Critical: the formula is not a remaining time near `t = 0`, for every admissible `a` and any `f`

**Plan §3.5** notes that `T = t + Z` is not constant, then concludes that `Z` must be a median residual life.
That conclusion is also impossible near `t = 0`.

For **any** event time, the conditional law of `T` given `T > t` only moves to the right as `t` grows. Every
quantile and the mean of `T | T > t` are non-decreasing, so `d/dt (t + Z(t)) >= 0`, i.e. **`Z'(t) >= -1`** is
necessary for `Z` to be a mean, median or any quantile of remaining life.

From section 0, `Z'(0) = -|L| |a| / (1 + a)^2`. Numerically (`outputs/formula/formula_analysis.md`), the
largest value over all `a` in `(-1, -1/2)` is **-1.000001**, approached only as `a -> -1`:

| a | -0.9 | -0.8 | -0.75 | -0.7 | -0.6 | -0.55 |
|---|---|---|---|---|---|---|
| Z'(0) | -1.12 | -1.29 | -1.41 | -1.58 | -2.20 | -3.01 |
| window s*t_star | 0.006 | 0.030 | 0.054 | 0.090 | 0.238 | 0.411 |
| window / Z(0) | 2.6% | 5.2% | 6.5% | 7.8% | 10.1% | 10.8% |

So for `t < t_star = s_star(a) / (w.x)` the formula says the expected event time moves **earlier** as the unit
survives longer. This is independent of `f`, so it is not caused by the choice `f = -w.x`.

**What the code does.** The hazard is clipped at 0 inside the window. Then (proved in `rtm/formula.py`, tested
by numerical integration in `tests/test_formula.py::test_hazard_model_mean_residual_life_is_Z`):
* for `t >= t_star`: mean residual life = `Z(x, t)` **exactly**;
* for `t < t_star`: mean residual life = `t_star - t + Z(t_star)`, the closest coherent value.

The report states the window and what fraction of your pairs start inside it. In the synthetic run that is about 1%.

## F3. §6.3 "pseudo-likelihood" note is wrong in the opposite direction

The product over consecutive pairs of `P(status_{i+1} | event-free at t_i)` is, by the chain rule, the
**exact** likelihood of a unit's status sequence. It is not a pseudo-likelihood, provided the model describes a
real `T`. The actual problem is F1. The unit-level bootstrap is still kept (`rtm/bootstrap.py`) as protection
against misspecification.

## F4. §8 Step 1 "scale features" breaks `f(x) = -w.x`

`f = -w.x` has no intercept and needs `x > 0`. Standardising (subtracting the mean) makes `x` negative and
changes the model. Dividing by a positive constant only rescales `w`, and since the code optimises `ln w`, it
also does not help the optimiser. **No feature scaling is applied; do not centre `x`.** The same applies to
time: `t = 0` is a meaningful origin in the formula, so `t` must not be shifted (see question Q1).

## F5. §14 loss has vanishing gradients and `log(0)`

`Normal.cdf(z)` underflows to 0 or 1 in the tails. The `clamp(1e-6, 1-1e-6)` then sets the gradient to exactly 0,
so a poor initial guess can freeze training. **Fix:** compute `log p = log_ndtr(z)` and
`log(1-p) = log_ndtr(-z)` directly (`rtm/models.py`). The hazard model uses `log(1 - e^{-H})` evaluated stably.

## F6. §3.6 edge cases are mis-described

* `a -> -1` is not a 0/0 form. `L ~ -(1+a)^2`, so `Z(inf) s = |L|/(1+a) -> 0`: every remaining time collapses to 0.
* The real numerical problem there is **catastrophic cancellation** in `ln(-1-2a) - ln(a^2)`.
  **Fix:** with `e = 1 + a`, `L = log1p(-2e) - 2 log1p(-e)` (tested to 5 digits at `a = -1 + 1e-7`).

## F7. §7, §14: network, softplus and `f < 0` machinery no longer needed

With `f = -w.x` the model is `w` (`d` numbers) plus `a` (plus `sigma` for M-models). Parametrisation used:
`w = exp(omega)`, `a = -1 + eps + (1/2 - 2 eps) sigmoid(b)` (as in the plan), `sigma = exp(.)`.
It is fitted by multi-start L-BFGS with an exact objective, a numerical Hessian for standard errors (delta method),
a profile likelihood for `a`, and a unit bootstrap. Adam, early stopping and `best.pt` checkpoints are not needed.
§14 also had small bugs: `b` stays in the optimiser when `a` is fixed, the validation loss averages batch means
over unequal batches, and `best.pt` is written into the working directory.

## F8. Identifiability is weaker than §11 suggests, and needs late-entry data

From section 0, `a` is learned only from the **shape** of `Z` along natural time `s t`. That shape plays out over
`s t` from about 0 to 3. But a typical remaining time is shorter than that: `s Z(0) = 1.15` for `a = -0.7`, and
under 1 for `a < -0.72`. Units observed from `t = 0` mostly have the event before `Z` has changed much. To learn
`a` you need **units first observed at large `t`** (late entry) or many long survivors.

The report prints the quantiles of `s t` for your data and warns when they are too narrow.

Recovery study (`outputs/recovery/`, synthetic design `configs/synthetic.toml`, 8 replications each):

| truth / fitted | units | events | `w` RMSE (true 0.5) | `a` RMSE (true -0.7) | `sigma` RMSE (true 0.6) | median RMS rel. error of `Z(x,t)` |
|---|---|---|---|---|---|---|
| hazard / H2 | 500 | ~490 | 0.64 | 0.139 | - | 4.5% |
| hazard / H2 | 2000 | ~1950 | 0.15 | 0.049 | - | 2.5% |
| hazard / H2 | 8000 | ~7800 | 0.13 | 0.049 | - | 1.6% |
| pair / M2 | 500 | ~370 | 0.34 | 0.120 | 0.032 | 2.9% |
| pair / M2 | 2000 | ~1470 | 0.15 | 0.054 | 0.015 | 1.9% |
| pair / M2 | 8000 | ~5840 | 0.08 | 0.025 | 0.006 | 0.8% |

With about 500 events, `w` and `a` individually are barely identified (`w` RMSE larger than `w` itself). Plan for
**at least ~2000 events** with a spread of entry times like `configs/synthetic.toml` (first checks spread over
`[0, 6]`, `s t` from about 0.5 to 3.4), or fix `a`. Eight replications per cell give rough numbers only; raise
`--reps` for exact coverage figures.

Even when `a` and `w` individually are uncertain, `Z(x, t)` itself is recovered far more accurately
(last column), because the `a`-`w` trade-off largely cancels in `Z`.

## F9. §5.2 needs three explicit rules

* Units whose **first** check already shows the event are left-censored and carry no information about
  `Z(x, t >= t_first)`. They are dropped **and counted** in the report.
* Units that enter late (first check at `t > 0`) are fine and valuable (F8). Conditioning on survival to the
  first check handles left truncation exactly, **provided `t` is measured on the formula's clock** (Q1).
* With time-varying `x`, `x` at `t_i` is used on `(t_i, t_{i+1}]`. That is exact for H2 if `x` is piecewise
  constant between checks. Predictions assume `x` stays at its current value.

## F10. Smaller points

* §9 mean under log-logistic noise is infinite when `sigma >= 1`; the code returns `inf` there.
* §10.1 "C-index for interval-censored data" is not defined in the plan. The code reports pair-level AUC, NLL,
  Brier, ECE, Hosmer-Lemeshow, and observed/expected counts grouped by `t`, `dt`, each `x`, and `s t`.
* §12 B2 "AFT with x only" should be in **absolute** time if `t` is age-like; implemented as Weibull PH in `t`.
* §3.2, §3.3, §3.4 (sign of `L`, positivity for `a` in `(-1,-1/2)`, limits, ratio `1 - a`, monotonic decrease)
  are **correct** and unit-tested.

---

## 7. What you need to clarify or fill in

| # | question | where it goes | default if you do nothing |
|---|---|---|---|
| Q1 | What is `t`? It must be time on the formula's clock (`t = 0` where `e^{t f} = 1`, e.g. age or time since installation), **not** time since the first check. | your CSV `t` column | taken as given |
| Q2 | Is `Z` meant as the **mean** remaining time (H2, coherent) or a median with free noise `sigma` (M2, the plan's model, schedule-dependent)? | `model.main` | `H2` |
| Q3 | Is `a` known? | `model.a_fixed` | `"learn"` |
| Q4 | Is `x` one number or several? Which columns? | `data.features` | all numeric columns |
| Q5 | Does `x` change over time for a unit? | nothing, handled automatically | - |
| Q6 | How are checks scheduled? If they are triggered by suspicion of the event, all models are biased. | tell me; needs a check-process model | assumed non-informative |
| Q7 | Time unit and the horizons `h` you care about | `predict.horizons` | `[1.0]` |
| Q8 | Your file path and column names | `data.*` in `configs/default.toml` | `data/raw/data.csv`, `unit_id`, `t`, `status` |
| Q9 | Your design for the recovery study: check gaps, entry times, x spread, number of units | `[simulate]` in `configs/synthetic.toml` | synthetic example |
