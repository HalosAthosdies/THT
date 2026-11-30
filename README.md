# Predicting Remaining Time Z(x, t) Without Observing Z

> **Goal:** Predict the **remaining time** `Z` until an event, given covariates `x` and the
> current observation time `t`, using an assumed formula. `Z` is **never measured directly**,
> so the model is trained from indirect observations (event status at check times) through a
> censored likelihood.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [The Assumed Model](#2-the-assumed-model)
3. [Mathematical Analysis of the Formula](#3-mathematical-analysis-of-the-formula)
4. [Key Insight: How to Learn Without Labels](#4-key-insight-how-to-learn-without-labels)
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
| `x > 0` | Covariates / input features (may change over time) | ✅ Yes |
| `t ≥ 0` | Observation time (when we check the unit) | ✅ Yes |
| `Z > 0` | **Remaining time** until the event, measured from `t` | ❌ **Never** |
| `T = t + Z` | Absolute event time | ❌ Never (only bounded) |
| `δ` | Event status at check time (happened yes/no) | ✅ Yes (assumed) |
| `a` | Constant weight in the formula | ❓ Known or learned |
| `f(x) < 0` | Unknown function of `x` | ❓ Learned |

We want a model that, for any new `(x, t)`, outputs:

- a **point prediction** of remaining time `Z` (median),
- an **uncertainty interval** (e.g. 10%–90%),
- the **probability the event happens within a horizon** `h`.

---

## 2. The Assumed Model

$$
Z(x,t) \;=\; \frac{L(a)}{f(x)\,\bigl(1 + a\,e^{t f(x)}\bigr)} \;-\; \frac{a\,L(a)}{f(x)\,(1+a)},
\qquad L(a) = \ln(-1-2a) - \ln(a^2)
$$

Equivalent compact form, with `K(x) = L(a) / f(x)`:

$$
Z(x,t) = K(x)\left[\frac{1}{1 + a\,e^{t f(x)}} - \frac{a}{1+a}\right]
$$

---

## 3. Mathematical Analysis of the Formula

These properties decide the constraints and tell us what the model **can** and **cannot**
express. Verify them numerically in `notebooks/01_formula_analysis.ipynb`.

### 3.1 Domain of `a`

- `ln(-1 - 2a)` requires **`a < -1/2`**.
- `1/(1 + a)` requires **`a ≠ -1`**.

### 3.2 Sign of `L(a)`

`L > 0` would require `-1 - 2a > a²`, i.e. `(a + 1)² < 0`, which is impossible.
Therefore **`L(a) < 0`** for every valid `a ≠ -1`.

Because `f(x) < 0`, **`K(x) = L / f > 0`**.

### 3.3 Safe range: `-1 < a < -1/2`

Since `f < 0`, `e^{t f}` decreases from 1 (at `t = 0`) to 0 (as `t → ∞`).
The denominator `1 + a e^{tf}` therefore moves from `1 + a` to `1`.

| Range of `a` | Behaviour |
|---|---|
| `-1 < a < -1/2` | Denominator always > 0, **Z > 0 for all t** ✅ |
| `a < -1` | Denominator hits 0 at `t* = ln(-1/a) / f` → **Z explodes and changes sign** ❌ |

**Decision:** restrict `a ∈ (-1, -1/2)` unless the singularity has a physical meaning.

### 3.4 Behaviour in `t`

| `t` | `Z(x, t)` |
|---|---|
| `t = 0` | `K (1 - a) / (1 + a)` |
| `t → ∞` | `K / (1 + a)` (floor) |

- `Z` is **monotonically decreasing** in `t` and levels off at a floor.
- The ratio `Z(0) / Z(∞) = 1 - a`, which lies in **(1.5, 2)** for the safe range.
  ⚠️ So the formula can only shrink remaining time by a factor of at most 2 over the whole
  life. Check that this matches reality.
- The **speed** of the decay is set by `|f(x)|`, with time constant `≈ 1 / |f(x)|`.
- `f(x)` controls **both** the scale (through `K = L/f`) **and** the decay speed.

### 3.5 Interpretation: remaining time is *expected*, not deterministic

If the event time `T` were deterministic, then `T = t + Z(t)` would be constant, which forces
`dZ/dt = -1`. The formula does **not** satisfy that in general. So `Z` must be interpreted as a
**typical (median) remaining time given that the event has not happened by `t`**, the same
idea as *mean/median residual life* in survival analysis. The statistical model below follows
this interpretation.

### 3.6 Numerical edge cases

| Situation | Problem | Fix |
|---|---|---|
| `a → -1/2` | `ln(-1 - 2a) → -∞`, so `K → ∞` | Keep `a ≤ -0.5 - ε` |
| `a → -1` | `L ≈ -(1+a)²` and `1/(1+a)` → 0/0 | Keep `a ≥ -1 + ε` |
| `f → 0⁻` | `K → ∞` | Use `f = -softplus(·) - ε` |
| Large `t·|f|` | `exp` underflows to 0 (harmless) | None needed |

---

## 4. Key Insight: How to Learn Without Labels

We never see `Z`, but we see **events (or non-events) at later check times**. Every check
says something about `Z`:

- "At time `t_i` it had **not** happened, at `t_{i+1}` it **had**"
  → remaining time from `t_i` was between 0 and `t_{i+1} - t_i`.
- "At `t_{i+1}` it **still had not** happened"
  → remaining time from `t_i` was greater than `t_{i+1} - t_i`.

The formula provides the *center* of a distribution for remaining time. We add a noise model,
write the probability of each observed outcome, and **maximize the likelihood**. This is
standard **interval-censored survival analysis** with a custom, formula-based model.

---

## 5. Data Requirements

### 5.1 Expected format (long format, one row per check)

| unit_id | t (check time) | x_1 … x_k (at time t) | status (0/1: event happened by t) |
|---|---|---|---|
| 001 | 0.0 | … | 0 |
| 001 | 2.5 | … | 0 |
| 001 | 5.0 | … | 1 |
| 002 | 0.0 | … | 0 |
| 002 | 3.0 | … | 0 |

### 5.2 Converting to training pairs

For each unit, build **consecutive pairs** `(t_i, t_{i+1})` where `status(t_i) = 0`:

| x (at t_i) | t_i | Δ = t_{i+1} − t_i | δ = status(t_{i+1}) |
|---|---|---|---|

- Stop after the first `δ = 1` (later rows carry no extra information).
- If `x` changes over time, use `x` at `t_i`. This naturally handles **time-varying `f(x)`**.

### 5.3 Data quality checklist

- [ ] Wide **spread of `t`** values (needed to separate `a` from `f`; see §11)
- [ ] Wide **spread of `x`** values (needed to learn `f`)
- [ ] Enough events (`δ = 1`); a rough rule is ≥ 10 events per learned parameter for simple `f`
- [ ] Reasonable gaps `Δ`: too large means little information, too small means few events per pair
- [ ] No status reversals (1 → 0) within a unit
- [ ] `x > 0` as assumed

### 5.4 If you have other kinds of observations

| Extra data | Likelihood term |
|---|---|
| Exact event time sometimes known | density `p(Z_obs | x, t)` |
| Only "not yet by end of study" | survival `S(Δ)` (right-censoring) |
| Proxy measurement `m = g(Z) + noise` | `p(m | g(Z(x, t)))` |

All of these can be **added to the same loss**.

---

## 6. Probabilistic Model and Likelihood

### 6.1 Noise model

Given the unit is event-free at `t`, the true remaining time `R` is:

$$
\ln R \;=\; \ln Z(x,t) + \varepsilon,\qquad \varepsilon \sim \mathcal{N}(0,\sigma^2)
$$

So `R ~ LogNormal(ln Z(x, t), σ²)` and **`Z(x, t)` is the median remaining time**.

Alternatives to test in §12: log-logistic, Weibull with scale tied to `Z`.

### 6.2 Probability of each observation

For a pair `(x, t_i, Δ, δ)`:

$$
p = P(R \le \Delta) = \Phi\!\left(\frac{\ln \Delta - \ln Z(x,t_i)}{\sigma}\right)
$$

$$
\mathcal{L} = \prod_{\text{pairs}} p^{\,\delta}(1-p)^{1-\delta}
$$

### 6.3 Loss

$$
\text{Loss} = -\sum \bigl[\delta \ln p + (1-\delta)\ln(1-p)\bigr] \;+\; \lambda\,\text{Reg}
$$

This is **binary cross-entropy** on `p`.

> **Note.** Pairs from the same unit are treated as conditionally independent. This is a
> *pseudo-likelihood*: fine for point estimates, but use **unit-level bootstrap** for
> confidence intervals (§10.4).

### 6.4 Optional regularizers

| Regularizer | Purpose |
|---|---|
| Smoothness of `f` (weight decay, or gradient penalty on `df/dx`) | Avoid overfitting `f` |
| Monotonicity of `f` in selected features (if known) | Physics/domain knowledge |
| Prior on `a`, e.g. Gaussian around an expert value | Stabilize identifiability |
| Prior on `σ` | Avoid σ → 0 (overconfidence) or σ → ∞ |

---

## 7. Parametrization and Constraints

All constraints are enforced **by construction**, so the optimizer runs unconstrained:

| Quantity | Parametrization | Guarantees |
|---|---|---|
| `f(x)` | `f(x) = -softplus(g_θ(x)) - ε` | `f < 0` |
| `a` | `a = -1 + ε + (0.5 - 2ε)·sigmoid(b)` | `a ∈ (-1+ε, -1/2-ε)` |
| `σ` | `σ = softplus(s) + ε` | `σ > 0` |

### Choices for `g_θ(x)`, from simple to flexible

1. **Linear:** `g(x) = w·x + c`. Interpretable; start here.
2. **Log-linear:** `g(x) = w·ln(x) + c`. Natural since `x > 0`.
3. **GAM / splines:** a per-feature smooth function. Interpretable and flexible.
4. **Small MLP** (1–2 layers, 16–64 units). Use only if 1–3 underfit.

If `a` is **known**, fix it. This removes the main identifiability problem.

---

## 8. Training Procedure

### Step 0. Synthetic recovery test (MANDATORY before real data)

Because `Z` is never observed, the **only** way to confirm the pipeline works is to simulate:

1. Choose true `a*`, `f*(x)`, `σ*`.
2. Generate units: sample `x`, sample event times consistent with the model, create check
   schedules similar to your real ones, record status.
3. Train on the simulated status data only.
4. Check that `a`, `f`, `σ` and `Z(x, t)` are **recovered**.
5. Repeat with your real check schedule and sample size to see **how much data you need**.

If recovery fails on synthetic data, it will fail on real data.

### Step 1. Preprocess

- Build pairs (§5.2).
- Scale features (keep `x > 0` if using `ln x`).
- Optionally rescale time units so that typical `Δ ≈ 1`.
- **Split by unit**, never by row: train / validation / test = 70 / 15 / 15.

### Step 2. Initialize

- `a`: expert value, or the middle of the range (≈ -0.75).
- `f`: initialize so the median `Z` roughly matches the median observed gap to event.
- `σ`: ≈ 1.

### Step 3. Optimize

- Adam, lr `1e-3` (net) and `1e-2` (scalars `a`, `σ`), batch 256–1024.
- Early stopping on validation negative log-likelihood (NLL).
- Optional fine-tune with L-BFGS for small parametric models.
- Run **several random seeds**. If `a` lands in different places across seeds, suspect an
  identifiability problem.

### Step 4. Diagnose

- Training curves (NLL, Brier score).
- Learned `a`, `σ` with bootstrap intervals.
- Plot learned `f(x)` against each feature.
- Plot `Z(x, t)` against `t` for several `x` values.

---

## 9. Prediction (Inference)

Given a unit with features `x` that is event-free at time `t`:

| Output | Formula |
|---|---|
| Median remaining time | `Z(x, t)` |
| q-quantile of remaining time | `Z(x, t) · exp(σ · Φ⁻¹(q))` |
| Mean remaining time | `Z(x, t) · exp(σ² / 2)` |
| P(event within horizon h) | `Φ((ln h − ln Z(x, t)) / σ)` |
| 80% interval | `[Z·e^{-1.2816σ}, Z·e^{1.2816σ}]` |

**Updating over time:** at each new check where the event still hasn't happened, recompute
using the new `t` and the current `x`. This is how "Z changes when `f(x)` and `t` change"
is handled.

**Parameter uncertainty:** combine the noise `σ` with bootstrap variation in `a`, `f`
(§10.4) for honest intervals.

---

## 10. Validation Without Ground Truth

We cannot compare predictions to true `Z`, so we validate the **probabilities the model
implies**, which *are* checkable against observed status.

### 10.1 Discrimination
- **AUC** of `p` versus `δ` on held-out pairs.
- **Concordance (C-index)** for interval-censored data: do units predicted to have shorter `Z`
  experience events earlier?

### 10.2 Calibration (most important)
- Bin held-out pairs by predicted `p`, then compare mean predicted `p` with observed event rate.
- Plot a reliability curve and compute the **expected calibration error (ECE)**.
- Check calibration separately across ranges of `t` and of `x`. This tests the
  *shape* of the formula.

### 10.3 Proper scoring
- Held-out **NLL** and **Brier score**. Use these to compare against baselines (§12).

### 10.4 Uncertainty of parameters
- **Unit-level bootstrap** (resample units, refit 100–200 times) → intervals for `a`, `σ`,
  `f(x)`, `Z(x, t)`.

### 10.5 Formula adequacy tests
- Fit a **flexible model** where `ln Z = NN(x, t)` without the formula. If it beats the formula
  by a large margin in held-out NLL, the formula is missing something.
- Check §3.4: does the data support a decrease in `Z` of at most a factor of 2 over `t`?
  Compare against the flexible model's learned `t`-dependence.
- Residual check: compute the predicted `p` for pairs grouped by `Δ`; systematic miscalibration
  in long or short `Δ` points to the wrong noise family.

---

## 11. Identifiability and Known Risks

| Risk | Why | Mitigation |
|---|---|---|
| `a` and `f` trade off | Both set the scale `K = L(a)/f` | Wide spread of `t`; fix `a` if known; prior on `a` |
| `σ` confounded with `f` | Wide noise can mimic a different scale | Enough events at varied `Δ` |
| Formula too rigid | `Z` only varies by factor `1 - a` ≤ 2 in `t` | Compare with flexible model (§10.5) |
| Extrapolation | No information on `Z` beyond the observed gaps | Report intervals; don't trust tails |
| Informative checks | If checks happen *because* the event is suspected | Model the check process or note bias |
| Few events | Weak signal | Simpler `f`; stronger priors; pool data |
| Pseudo-likelihood | Pairs not truly independent | Bootstrap by unit for intervals |
| Numerical blow-ups | Edges of `a` and `f` | Constraints and ε (§3.6, §7) |

---

## 12. Baselines and Model Comparison

Compare on held-out NLL, Brier score, C-index and calibration:

| # | Model | Purpose |
|---|---|---|
| B0 | Constant median remaining time (no `x`, no `t`) | Sanity floor |
| B1 | Logistic regression on `(x, t, ln Δ)` | Simple discriminative baseline |
| B2 | Weibull / log-normal AFT with `x` only | Classic survival model |
| B3 | Flexible `ln Z = NN(x, t)` | Upper bound on fit; tests the formula |
| **M1** | **Formula model, fixed `a`** | Main candidate |
| **M2** | **Formula model, learned `a`** | Main candidate |
| M3 | M2 with log-logistic noise | Noise-family check |

The formula is worth keeping if M1/M2 are **close to B3** while being more interpretable and
better at extrapolation.

---

## 13. Project Structure

```
remaining-time-model/
├── README.md
├── configs/
│   └── default.yaml           # a fixed/learned, f type, noise family, lr, etc.
├── data/
│   ├── raw/
│   └── processed/             # pair tables
├── src/
│   ├── data.py                # loading, validation, pair building, unit split
│   ├── formula.py             # Z(x, t; a, f), constraints, safe numerics
│   ├── model.py               # f-network, noise model, likelihood
│   ├── train.py               # training loop, early stopping, seeds
│   ├── predict.py             # median, quantiles, P(event within h)
│   ├── evaluate.py            # NLL, Brier, AUC, C-index, calibration
│   ├── bootstrap.py           # unit-level bootstrap
│   └── simulate.py            # synthetic data for recovery tests
├── notebooks/
│   ├── 01_formula_analysis.ipynb
│   ├── 02_synthetic_recovery.ipynb
│   ├── 03_real_data_fit.ipynb
│   └── 04_model_comparison.ipynb
└── tests/
    ├── test_formula.py        # sign, limits, monotonicity, edge cases
    └── test_likelihood.py
```

---

## 14. Reference Implementation

```python
# src/formula.py + src/model.py (condensed)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

EPS = 1e-4
STD = Normal(0.0, 1.0)

class RemainingTimeModel(nn.Module):
    def __init__(self, d_in, hidden=32, a_fixed=None):
        super().__init__()
        self.g = nn.Sequential(
            nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )
        self.a_fixed = a_fixed
        self.b = nn.Parameter(torch.zeros(()))   # used only if a is learned
        self.s = nn.Parameter(torch.zeros(()))   # sigma = softplus(s) + eps

    # ---- constrained parameters ----
    def a(self):
        if self.a_fixed is not None:
            return torch.tensor(self.a_fixed)
        return -1 + EPS + (0.5 - 2 * EPS) * torch.sigmoid(self.b)

    def sigma(self):
        return F.softplus(self.s) + EPS

    def f(self, x):
        return -F.softplus(self.g(x)).squeeze(-1) - EPS     # f < 0

    # ---- the assumed formula ----
    def Z(self, x, t):
        f, a = self.f(x), self.a()
        L = torch.log(-1 - 2 * a) - torch.log(a ** 2)        # L < 0
        K = L / f                                            # K > 0
        return K * (1 / (1 + a * torch.exp(t * f)) - a / (1 + a))

    # ---- likelihood ----
    def p_event_within(self, x, t, delta):
        z = self.Z(x, t)
        return STD.cdf((torch.log(delta) - torch.log(z)) / self.sigma())

    def loss(self, x, t, delta, event):
        p = self.p_event_within(x, t, delta).clamp(1e-6, 1 - 1e-6)
        return F.binary_cross_entropy(p, event.float())

    # ---- prediction ----
    @torch.no_grad()
    def predict(self, x, t, q=(0.1, 0.5, 0.9)):
        z = self.Z(x, t)
        s = self.sigma()
        return {qq: z * torch.exp(s * STD.icdf(torch.tensor(qq))) for qq in q}
```

```python
# src/train.py (condensed)
def train(model, train_loader, val_loader, epochs=500, patience=30):
    opt = torch.optim.Adam([
        {"params": model.g.parameters(), "lr": 1e-3},
        {"params": [model.b, model.s],  "lr": 1e-2},
    ])
    best, wait = float("inf"), 0
    for ep in range(epochs):
        model.train()
        for x, t, d, e in train_loader:
            opt.zero_grad()
            model.loss(x, t, d, e).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = sum(model.loss(*b).item() for b in val_loader) / len(val_loader)
        if val < best:
            best, wait = val, 0
            torch.save(model.state_dict(), "best.pt")
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(torch.load("best.pt"))
    return model
```

```python
# tests/test_formula.py (examples)
def test_Z_positive_and_decreasing():
    m = RemainingTimeModel(d_in=1, a_fixed=-0.7)
    x = torch.rand(100, 1) + 0.1
    t = torch.linspace(0, 50, 100)
    z = m.Z(x, t)
    assert (z > 0).all()
    z_t = m.Z(x[:1].repeat(100, 1), t)
    assert (z_t[1:] <= z_t[:-1] + 1e-6).all()

def test_limits():
    # Z(0) / Z(inf) == 1 - a
    m = RemainingTimeModel(d_in=1, a_fixed=-0.7)
    x = torch.ones(1, 1)
    ratio = m.Z(x, torch.tensor([0.0])) / m.Z(x, torch.tensor([1e6]))
    assert torch.allclose(ratio, torch.tensor([1.7]), atol=1e-3)
```

---

## 15. Roadmap / Milestones

| Phase | Tasks | Done when |
|---|---|---|
| **1. Formula analysis** | Verify §3 numerically; unit tests | All tests pass |
| **2. Simulator** | `simulate.py` with realistic check schedules | Synthetic data looks like real data |
| **3. Recovery test** | Fit on synthetic data at several sample sizes | `a`, `f`, `σ` recovered within tolerance |
| **4. Data pipeline** | Load, validate, build pairs, split by unit | Pair table + checklist §5.3 passed |
| **5. Baselines** | B0–B3 | Metrics table |
| **6. Formula fit** | M1, M2, M3 | Metrics + learned `a`, `f`, `σ` |
| **7. Validation** | Calibration, bootstrap, adequacy tests | Report with plots |
| **8. Deployment** | `predict.py`: median + interval + P(within h) | API/CLI returns predictions |

---

## 16. Open Questions

1. **What is observed exactly?** Event flag at each check (assumed), exact event times
   sometimes, or another measurement?
2. **Is `a` known** from theory/experts, or must it be learned?
3. **Does `x` change over time** for a unit, or is it fixed per unit?
4. **How are check times chosen?** Fixed schedule, random, or triggered by suspicion
   (risk of bias)?
5. **Is the singular regime `a < -1` ever physically meaningful?**
6. **Does the "factor ≤ 2 decrease over t"** (§3.4) match domain knowledge?
7. **Typical units for time** and typical gap between checks?
