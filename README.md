# Predicting Remaining Time Z(x, t) Without Observing Z

> **Goal:** Predict the **remaining time** `Z` until an event for a unit with covariates `x`
> at observation time `t`, using an assumed formula. `Z` is **never measured directly**.
> The model is trained from indirect observations (whether the event has happened at each
> check time) through a censored likelihood, and `Z` is then computed from the formula.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [The Assumed Model](#2-the-assumed-model)
3. [Mathematical Analysis](#3-mathematical-analysis)
4. [Key Insight: What Can and Cannot Be Learned](#4-key-insight-what-can-and-cannot-be-learned)
5. [Data Requirements](#5-data-requirements)
6. [Probabilistic Model and Likelihood](#6-probabilistic-model-and-likelihood)
7. [Parametrization and Constraints](#7-parametrization-and-constraints)
8. [Training Procedure](#8-training-procedure)
9. [Prediction (Inference)](#9-prediction-inference)
10. [Validation Without Ground Truth](#10-validation-without-ground-truth)
11. [Identifiability and Known Risks](#11-identifiability-and-known-risks)
12. [Baselines and Model Comparison](#12-baselines-and-model-comparison)
13. [Project Structure](#13-project-structure)
14. [Reference Implementation](#14-reference-implementation)
15. [Roadmap / Milestones](#15-roadmap--milestones)
16. [Open Questions](#16-open-questions)

---

## 1. Problem Statement

| Symbol | Meaning | Observed? |
|---|---|---|
| `x > 0` | Covariates / input features | ✅ Yes |
| `t ≥ 0` | Observation time (time since start) | ✅ Yes |
| `Z ≥ 0` | **Remaining time** until the event at time `t` | ❌ **Never** |
| `T` | Total time to event, from `t = 0` | ❌ Never (only bounded) |
| `δ` | Event status at a check (happened yes/no) | ✅ Yes (assumed) |
| `a` | Constant weight, **fixed** (`a < -1/2`, `a ≠ -1`) | Known |
| `f(x) < 0` | Unknown function of `x` | ❓ Learned |

For any `(x, t)` we want:

- the **predicted remaining time** `Z` (median),
- an **uncertainty interval** (e.g. 10%–90%),
- the **probability the event happens within a horizon** `h`.

---

## 2. The Assumed Model

$$
L(a) = \ln(-1-2a) - \ln(a^2)
$$

$$
Z(x,t) = \frac{L(a)}{f(x)\,\bigl(1 + a\,e^{t f(x)}\bigr)} \;+\; \frac{a\,L(a)}{f(x)\,(1+a)}
$$

Define the **total time to event**:

$$
T(x) = \frac{L(a)}{f(x)}
$$

Then

$$
Z(x,t) = T(x)\left[\frac{1}{1 + a\,e^{t f(x)}} + \frac{a}{1+a}\right]
$$

with boundary values

| `t` | `Z` |
|---|---|
| `t = 0` | `Z = T(x)` |
| `t = T(x)` | `Z = 0` (event happens) |

---

## 3. Mathematical Analysis

Verify every property here numerically in `notebooks/01_formula_analysis.ipynb` and in
`tests/test_formula.py`.

### 3.1 Domain of `a`

- `ln(-1 - 2a)` requires **`a < -1/2`**.
- `1/(1 + a)` requires **`a ≠ -1`**.
- Near `a = -1` both terms blow up and cancel, so numerics become unstable. Keep
  `|a + 1| > ε`.

### 3.2 Sign of `L` and `T`

`L > 0` would require `-1 - 2a > a²`, i.e. `(a + 1)² < 0`, which is impossible.
So **`L(a) < 0`**. With `f(x) < 0`, **`T(x) = L/f > 0`**. ✅

### 3.3 Proof that `Z(T) = 0`

At `t = T`, `t·f = L`, so `e^{tf} = e^L = (-1 - 2a)/a²`. Then

$$
1 + a e^{L} = 1 + \frac{-1-2a}{a} = -\frac{1+a}{a}
\quad\Rightarrow\quad
\frac{1}{1 + a e^{L}} = -\frac{a}{1+a}
$$

which cancels the second term exactly, so `Z(T) = 0`. ✅

### 3.4 The formula is one curve shape, stretched per unit

Substitute `u = t / T(x)` (fraction of life used). Then `t·f = u·L`, and

$$
Z(x,t) = T(x)\cdot h_a\!\left(\frac{t}{T(x)}\right),
\qquad
h_a(u) = \frac{1}{1 + a\,e^{uL(a)}} + \frac{a}{1+a}
$$

with `h_a(0) = 1` and `h_a(1) = 0`.

Consequences:

- **`f(x)` only sets the lifetime `T(x)`**, which stretches the time axis.
- **`a` only sets the curve shape `h_a`** between 1 and 0, the same for every unit.
- The literal clock remaining time would be `T − t`, i.e. `h(u) = 1 − u` (straight line).
  The formula is a **curved** version of this that matches it at both ends.

Plot `h_a(u)` for several `a` values against the line `1 − u` in the analysis notebook.

### 3.5 Monotonicity

$$
\frac{\partial Z}{\partial t} = -\frac{L\,a\,e^{tf}}{\bigl(1 + a e^{tf}\bigr)^2} < 0
\quad (\text{since } L<0,\ a<0)
$$

So `Z` **decreases strictly** from `T` to `0` on `[0, T]`.

Also, at fixed `t`, `Z` **increases with `T`**. This lets us map quantiles of `T` directly to
quantiles of `Z` (§9).

### 3.6 Validity range in `t`

- Use the formula only on **`0 ≤ t ≤ T(x)`**. For `t > T` the event has already happened;
  set `Z = 0`.
- For `a < -1` the denominator `1 + a e^{tf}` is zero at `t* = ln(-1/a)/f`. One can show
  `t* > T`, so the singularity lies **outside** the valid range. ✅
- For `-1 < a < -1/2` the denominator stays positive for all `t`.

### 3.7 Numerical edge cases

| Situation | Problem | Fix |
|---|---|---|
| `a → -1/2` | `L → -∞`, so `T → ∞` | Choose `a ≤ -0.5 - ε` |
| `a → -1` | Two terms blow up and cancel | Keep `|a + 1| > ε` |
| `f → 0⁻` | `T → ∞` | `f = -softplus(·) - ε` |
| `t > T` | `Z < 0` | Clamp: `Z = max(Z, 0)` |

---

## 4. Key Insight: What Can and Cannot Be Learned

**Observations:** at check times we only see whether the event has happened.

**Event happens at `t = T(x) = L(a)/f(x)`**, so observations depend on `x` **only through
`T(x)`**.

| Quantity | Learnable from event-status data? | Why |
|---|---|---|
| `T(x)` (lifetime) | ✅ Yes | Directly determines when events occur |
| `f(x)` | ✅ Yes, **given fixed `a`** | `f = L(a)/T` |
| `a` (curve shape) | ❌ **No** | Any change in `a` is absorbed by rescaling `f`; the shape `h_a` between start and event is never observed |
| `Z(x, t)` | ✅ Yes, **given `a`** | Computed from `T` and `h_a` |

**Strategy:**

1. Fix `a` from theory, experts or another experiment.
2. Learn `T(x)` from event-status data (a standard censored survival problem).
3. Compute `f(x) = L(a)/T(x)` and `Z(x, t) = T(x) · h_a(t/T(x))`.

The prediction of **when** the event happens is fully data-driven. The **shape** of `Z`
before the event is an assumption carried by `a`, so report sensitivity to `a` (§10.5).

---

## 5. Data Requirements

### 5.1 Expected format (long format, one row per check)

| unit_id | t (check time) | x_1 … x_k | status (0/1: event happened by t) |
|---|---|---|---|
| 001 | 1.0 | … | 0 |
| 001 | 3.0 | … | 0 |
| 001 | 5.0 | … | 1 |
| 002 | 2.0 | … | 0 |

### 5.2 Converting to one interval per unit

For each unit with fixed `x`:

| Situation | Information about `T` | Censoring type |
|---|---|---|
| Last check with status 0 is `t_L`, first with status 1 is `t_R` | `t_L < T ≤ t_R` | Interval |
| Event already happened at first check `t_R` | `0 < T ≤ t_R` | Left |
| Never happened, last check `t_L` | `T > t_L` | Right |
| Exact event time known (if ever) | `T = t_e` | Exact |

This **uses all checks** of a unit consistently and avoids double counting.

### 5.3 If `x` changes over time

The formula assumes one `f(x)` per unit. If `x` drifts:

- **Option 1 (simple):** use `x` at the start or the average `x`. Start here.
- **Option 2:** treat the unit as event-free at `t_i` and predict the remaining time
  with `x(t_i)` for the next interval (§6.4). The curve shape then matters, so `a` becomes
  **partly** identifiable. Test this with simulation before trusting it.

### 5.4 Data quality checklist

- [ ] Enough units with an observed bracket (left- or interval-censored), not only right-censored
- [ ] Wide spread of `x` values (needed to learn `f`)
- [ ] Check times not too sparse relative to typical `T` (narrow intervals mean more information)
- [ ] No status reversals (1 → 0) within a unit
- [ ] `x > 0` as assumed
- [ ] Check schedule not triggered by suspicion of the event (or record why checks happened)

---

## 6. Probabilistic Model and Likelihood

### 6.1 Noise model for the lifetime

Real units scatter around the formula, so:

$$
\ln T_{\text{true}} = \ln T(x) + \varepsilon,\qquad \varepsilon\sim\mathcal{N}(0,\sigma^2)
$$

`T(x)` is the **median lifetime**. Its CDF is

$$
F(s \mid x) = \Phi\!\left(\frac{\ln s - \ln T(x)}{\sigma}\right),
\qquad S = 1 - F
$$

Alternatives to compare in §12: log-logistic, Weibull (with median tied to `T(x)`).

### 6.2 Likelihood per unit

| Data | Likelihood term |
|---|---|
| Interval `t_L < T ≤ t_R` | `F(t_R) − F(t_L)` |
| Left `T ≤ t_R` | `F(t_R)` |
| Right `T > t_L` | `S(t_L)` |
| Exact `T = t_e` | density `p(t_e)` |

### 6.3 Loss

$$
\text{Loss} = -\sum_{\text{units}} \ln(\text{likelihood term}) + \lambda\,\text{Reg}
$$

Compute `F(t_R) − F(t_L)` with `log_ndtr` / a log-space difference for stability.

### 6.4 Extension for time-varying `x`

For consecutive checks `(t_i, t_{i+1})` with status 0 at `t_i`:

$$
P(\text{event by } t_{i+1}\mid \text{alive at } t_i)
= \Phi\!\left(\frac{\ln(t_{i+1}-t_i) - \ln Z(x(t_i), t_i)}{\sigma}\right)
$$

This uses the formula's `Z` directly, so the curve shape `h_a` enters the fit. It is a
pseudo-likelihood (pairs are not independent); use unit-level bootstrap for intervals.

### 6.5 Optional regularizers

| Regularizer | Purpose |
|---|---|
| Weight decay / smoothness on `f` | Avoid overfitting |
| Monotonicity of `T` in selected features (if known) | Domain knowledge |
| Prior on `σ` | Avoid σ → 0 (overconfident) or σ → ∞ |

---

## 7. Parametrization and Constraints

All constraints hold **by construction**:

| Quantity | Parametrization | Guarantees |
|---|---|---|
| `f(x)` | `-softplus(g_θ(x)) - ε` | `f < 0` |
| `T(x)` | `L(a) / f(x)` | `T > 0` |
| `a` | Fixed constant from config | `a < -1/2`, `a ≠ -1` |
| `σ` | `softplus(s) + ε` | `σ > 0` |

Practical tip: you may equivalently model `ln T(x) = g_θ(x)` directly and recover
`f = L(a)/T` afterwards. This is better conditioned and gives the same fit.

### Choices for `g_θ(x)`, from simple to flexible

1. **Linear:** `w·x + c`
2. **Log-linear:** `w·ln x + c` (natural since `x > 0`; gives a power law `T ∝ ∏ x_k^{w_k}`)
3. **GAM / splines:** one smooth function per feature
4. **Small MLP** (1–2 layers, 16–64 units). Only if 1–3 underfit.

---

## 8. Training Procedure

### Step 0. Synthetic recovery test (mandatory)

Since `Z` is never observed, simulation is the only way to verify the pipeline:

1. Choose true `a*`, `f*(x)`, `σ*`.
2. Sample `x`, then `T_true = T*(x)·e^{σ*·ε}`.
3. Generate check schedules similar to the real ones and record status.
4. Fit using status data only, with `a = a*`.
5. Check recovery of `T(x)`, `f(x)`, `σ`, and of `Z(x, t)` on a grid.
6. Repeat for realistic sample sizes and check spacings to learn **how much data is needed**.
7. Fit with a **wrong** `a` to see that the event-time fit is unchanged but `Z` curves change.
   This demonstrates §4 in practice.

### Step 1. Preprocess

- Build one censoring interval per unit (§5.2).
- Scale features (keep positivity if using `ln x`).
- Rescale time units so typical `T ≈ 1–10`.
- **Split by unit:** train / validation / test = 70 / 15 / 15.

### Step 2. Initialize

- `g`: bias so the initial median `T` matches a rough estimate from the data (e.g. the
  median of interval midpoints).
- `σ`: about 0.5–1.

### Step 3. Optimize

- Adam: lr `1e-3` for the network, `1e-2` for `σ`; full-batch or batch 256–1024.
- Early stopping on validation NLL.
- For linear or log-linear `g`, finish with L-BFGS.
- Several random seeds; compare results.

### Step 4. Diagnose

- Learned `σ`, and `f(x)` / `T(x)` versus each feature.
- `Z(x, t)` curves for several `x` values.
- Calibration plots (§10).

---

## 9. Prediction (Inference)

### 9.1 Point prediction at a new `(x, t)`

$$
\hat Z(x,t) = \max\Bigl(0,\; T(x)\,h_a\bigl(t / T(x)\bigr)\Bigr)
$$

### 9.2 Conditioning on "not yet happened"

If the unit is known to be event-free at `t`, its lifetime must exceed `t`. Use the
**truncated** lifetime distribution:

$$
\text{quantile}_q(T \mid T > t) = F^{-1}\bigl(F(t) + q\,(1 - F(t))\bigr)
$$

Because `Z` increases with `T` at fixed `t` (§3.5), map each lifetime quantile `T_q`
through the formula:

$$
Z_q(t) = T_q \cdot h_a(t / T_q)
$$

| Output | How |
|---|---|
| Median remaining time | `q = 0.5` |
| 80% interval | `q = 0.1` and `q = 0.9` |
| P(event within horizon `h`) | `(F(t + h) − F(t)) / (1 − F(t))` |

Note that P(event within `h`) is in **clock time** and does not depend on `a`.

### 9.3 Updating over time

At each new check where the event hasn't happened, recompute with the new `t` (and new `x`
if it changes). Intervals narrow as `t` grows.

### 9.4 Parameter uncertainty

Combine `σ` with unit-level bootstrap refits of `g` (§10.4) for honest intervals.

---

## 10. Validation Without Ground Truth

`Z` cannot be checked directly, but the **event probabilities** the model implies can be.

### 10.1 Discrimination
- **C-index** for interval-censored data: are units with shorter predicted `T` the ones
  whose events happen earlier?
- **AUC at fixed horizons**: predicted `F(t)` versus observed status at checks near `t`.

### 10.2 Calibration (most important)
- Bin held-out checks by predicted `F(t | x)`; compare with the observed event fraction.
- Reliability curve and expected calibration error (ECE).
- Check calibration across ranges of `x` and of `t`.

### 10.3 Proper scoring
- Held-out NLL and integrated Brier score. Use these to compare models (§12).

### 10.4 Parameter uncertainty
- Unit-level bootstrap (100–200 refits) for `σ`, `T(x)`, `f(x)` and `Z(x, t)`.

### 10.5 Sensitivity to `a`
- Recompute `Z(x, t)` for a plausible range of `a` values (refitting `f` each time).
- Event-time predictions should be identical; report how much `Z` curves move.
- If the spread matters for decisions, the value of `a` needs better justification.

### 10.6 Formula adequacy
- Compare the parametric `T(x)` against a flexible survival model (§12, B3). A large gap in
  held-out NLL means the dependence on `x` is mis-specified.
- Check the noise family by calibration at short versus long horizons.

---

## 11. Identifiability and Known Risks

| Risk | Why | Mitigation |
|---|---|---|
| `a` not identifiable | Observations depend only on `T = L(a)/f` | Fix `a`; report sensitivity (§10.5) |
| Meaning of `Z` | Formula curve ≠ `T − t` except at endpoints | Confirm `Z`'s scale (Open Question 1) |
| `σ` vs `f` | Wide noise can mimic other `T` shapes | Narrow check intervals; enough events |
| Mostly right-censored data | Little information on `T` | Longer follow-up; more units |
| Extrapolation in `x` | Flexible `g` unreliable outside data | Prefer log-linear `g`; report intervals |
| Informative checks | Checks triggered by suspicion bias `T` downward | Record reasons; model the check process |
| Time-varying `x` | Formula assumes one `f` per unit | §5.3 options; simulate first |
| Numerics near `a = -1`, `a = -1/2`, `f = 0` | Blow-ups | Constraints and ε (§3.7) |

---

## 12. Baselines and Model Comparison

| # | Model | Purpose |
|---|---|---|
| B0 | One lifetime distribution for all units (no `x`) | Sanity floor |
| B1 | Log-normal AFT, linear in `x` | Classic survival baseline |
| B2 | Weibull AFT | Noise-family check |
| B3 | Flexible survival model (e.g. neural AFT or interval-censored random forest) | Upper bound on fit |
| **M1** | **Formula model: `T(x) = L(a)/f(x)`, log-normal noise, fixed `a`** | Main model |
| M2 | M1 with log-logistic noise | Noise-family check |
| M3 | M1 with time-varying `x` via §6.4 | Only if `x` drifts |

**Remaining-time baselines** (same fitted `T(x)`, different curve):

| # | Remaining time | Note |
|---|---|---|
| Z-lin | `T(x) − t` | Literal clock time left |
| **Z-formula** | `T(x) · h_a(t / T(x))` | Your assumed curve |

These two cannot be separated with event-status data alone. Choose between them on domain
grounds, or with extra measurements that relate to `Z` before the event.

---

## 13. Project Structure

```
remaining-time-model/
├── README.md
├── configs/
│   └── default.yaml           # a, g type, noise family, lr, epochs, seeds
├── data/
│   ├── raw/
│   └── processed/             # one censoring interval per unit
├── src/
│   ├── data.py                # load, validate, build intervals, unit split
│   ├── formula.py             # L(a), h_a(u), T(x), Z(x, t), safe numerics
│   ├── model.py               # g-network, noise model, censored likelihood
│   ├── train.py               # training loop, early stopping, seeds
│   ├── predict.py             # conditional quantiles of Z, P(event within h)
│   ├── evaluate.py            # NLL, Brier, C-index, calibration
│   ├── bootstrap.py           # unit-level bootstrap
│   └── simulate.py            # synthetic data for recovery tests
├── notebooks/
│   ├── 01_formula_analysis.ipynb
│   ├── 02_synthetic_recovery.ipynb
│   ├── 03_real_data_fit.ipynb
│   └── 04_model_comparison.ipynb
└── tests/
    ├── test_formula.py
    └── test_likelihood.py
```

---

## 14. Reference Implementation

```python
# src/formula.py
import math
import torch

def L_of(a: float) -> float:
    assert a < -0.5 and abs(a + 1) > 1e-3, "need a < -1/2 and a != -1"
    return math.log(-1 - 2 * a) - math.log(a ** 2)        # L < 0

def h(u: torch.Tensor, a: float) -> torch.Tensor:
    """Normalized remaining-time curve: h(0) = 1, h(1) = 0."""
    L = L_of(a)
    return 1 / (1 + a * torch.exp(u * L)) + a / (1 + a)

def Z_from_T(T: torch.Tensor, t: torch.Tensor, a: float) -> torch.Tensor:
    u = (t / T).clamp(max=1.0)                              # event already past -> 0
    return (T * h(u, a)).clamp(min=0.0)

def f_from_T(T: torch.Tensor, a: float) -> torch.Tensor:
    return L_of(a) / T                                      # f < 0
```

```python
# src/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.special import log_ndtr
from torch.distributions import Normal
from .formula import Z_from_T

STD = Normal(0.0, 1.0)

class LifetimeModel(nn.Module):
    """ln T(x) = g(x); T is the median lifetime; f = L(a)/T."""
    def __init__(self, d_in, a, hidden=32):
        super().__init__()
        self.a = a
        self.g = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.s = nn.Parameter(torch.zeros(()))

    def sigma(self):
        return F.softplus(self.s) + 1e-4

    def log_T(self, x):
        return self.g(x).squeeze(-1)

    def _z(self, s, x):
        return (torch.log(s) - self.log_T(x)) / self.sigma()

    def nll(self, x, t_left, t_right):
        """Interval censoring: t_left may be 0 (left-censored),
        t_right may be inf (right-censored)."""
        lo = torch.where(t_left > 0, self._z(t_left.clamp(min=1e-12), x),
                         torch.full_like(t_left, -float("inf")))
        hi = torch.where(torch.isfinite(t_right), self._z(t_right, x),
                         torch.full_like(t_right, float("inf")))
        # log(Phi(hi) - Phi(lo)), computed stably
        log_hi, log_lo = log_ndtr(hi), log_ndtr(lo)
        ll = log_hi + torch.log1p(-torch.exp(log_lo - log_hi).clamp(max=1 - 1e-12))
        return -ll.mean()

    @torch.no_grad()
    def predict_Z(self, x, t, qs=(0.1, 0.5, 0.9)):
        """Quantiles of remaining time, given event-free at t."""
        logT, sig = self.log_T(x), self.sigma()
        Ft = STD.cdf((torch.log(t.clamp(min=1e-12)) - logT) / sig)
        out = {}
        for q in qs:
            p = (Ft + q * (1 - Ft)).clamp(1e-9, 1 - 1e-9)
            Tq = torch.exp(logT + sig * STD.icdf(p))
            out[q] = Z_from_T(Tq, t, self.a)
        return out

    @torch.no_grad()
    def p_event_within(self, x, t, h):
        logT, sig = self.log_T(x), self.sigma()
        F_ = lambda s: STD.cdf((torch.log(s.clamp(min=1e-12)) - logT) / sig)
        Ft = F_(t)
        return (F_(t + h) - Ft) / (1 - Ft).clamp(min=1e-9)
```

```python
# src/simulate.py (sketch)
import numpy as np

def simulate(n_units, a, true_logT, sigma, check_every=1.0, horizon=20.0, rng=None):
    rng = rng or np.random.default_rng(0)
    x = rng.uniform(0.5, 3.0, size=(n_units, 1))
    T = np.exp(true_logT(x).ravel() + sigma * rng.standard_normal(n_units))
    rows = []
    for i in range(n_units):
        t = rng.uniform(0, check_every)
        while t <= horizon:
            status = int(t >= T[i])
            rows.append((i, t, *x[i], status))
            if status:
                break
            t += check_every * rng.uniform(0.5, 1.5)
    return rows, T
```

```python
# tests/test_formula.py
import torch
from src.formula import h, Z_from_T

def test_endpoints():
    for a in (-0.6, -0.8, -1.5, -3.0):
        assert torch.allclose(h(torch.tensor([0.0]), a), torch.tensor([1.0]), atol=1e-6)
        assert torch.allclose(h(torch.tensor([1.0]), a), torch.tensor([0.0]), atol=1e-6)

def test_decreasing():
    u = torch.linspace(0, 1, 200)
    for a in (-0.6, -0.8, -1.5, -3.0):
        v = h(u, a)
        assert (v[1:] <= v[:-1] + 1e-7).all()

def test_Z_increases_with_T():
    t = torch.tensor(2.0)
    T = torch.linspace(2.1, 20, 50)
    z = Z_from_T(T, t, -0.7)
    assert (z[1:] >= z[:-1] - 1e-7).all()
```

---

## 15. Roadmap / Milestones

| Phase | Tasks | Done when |
|---|---|---|
| **1. Formula analysis** | Plot `h_a(u)` vs `1 − u`; unit tests | Tests pass; shape understood |
| **2. Choose `a`** | Theory, experts, or other experiments | Value and plausible range documented |
| **3. Simulator** | Realistic check schedules | Synthetic data resembles real data |
| **4. Recovery test** | Fit synthetic data, several sample sizes | `T(x)`, `σ` recovered; data size known |
| **5. Data pipeline** | Load, validate, build intervals, split by unit | Checklist §5.4 passed |
| **6. Baselines** | B0–B3 | Metrics table |
| **7. Main model** | M1 (and M2/M3 if needed) | Metrics + learned `T(x)`, `f(x)`, `σ` |
| **8. Validation** | Calibration, bootstrap, sensitivity to `a` | Report with plots |
| **9. Deployment** | `predict.py`: median `Z`, interval, P(event within `h`) | API/CLI returns predictions |

---

## 16. Open Questions

1. **What does `Z` measure?** Literal clock time left (then `T − t` is exact once `T` is known)
   or remaining time on another scale (effort, wear, weighted time)?
2. **Where does `a` come from,** and how uncertain is it?
3. **What exactly is observed?** Event flags at checks (assumed), exact event times sometimes,
   or other measurements related to `Z`? Any such measurement before the event would make `a`
   learnable.
4. **Does `x` change over time** within a unit?
5. **How are check times chosen?** Fixed schedule, random, or triggered?
6. **Typical time units, lifetimes and gaps between checks?**
