# remaining-time-model

Predict the remaining time `Z(x, t)` until an event from the assumed formula

```
Z(x,t) = L(a) / (f(x) (1 + a e^{t f(x)}))  -  a L(a) / (f(x) (1 + a)),   L(a) = ln(-1-2a) - ln(a^2)
f(x)   = -w . x        (w >= 0, x > 0)
```

without ever observing `Z`: the parameters `w`, `a` (and `sigma` for the plan's noise model) are learned
by maximum likelihood from event status recorded at check times (interval-censored data).

Read **[FINDINGS.md](FINDINGS.md)** first. It lists what was wrong or missing in `Planning.md`, with proofs
and the numerical evidence produced by this code. Section 7 of that file lists **what you need to decide or fill in**.

---

## 1. Install

Python >= 3.11 (uses `tomllib`). Only four packages:

```powershell
pip install -r requirements.txt
```

No PyTorch is needed: with `f(x) = -w.x` the model has `d + 1` or `d + 2` parameters, so exact
maximum likelihood with L-BFGS plus a numerical Hessian is faster and more reliable than SGD.

All commands are run from this folder (`remaining-time-model/`).

## 2. Quick start (synthetic data, everything end to end)

```powershell
python -m unittest discover -s tests -t .
```

```powershell
python -m rtm fit --config configs/synthetic.toml
```

Open `outputs/synthetic/report.md`. Further studies:

```powershell
python -m rtm formula
```

```powershell
python -m rtm schedule
```

```powershell
python -m rtm recovery --truth hazard --sizes 500,2000,8000 --reps 8
```

## 3. Your real data in three steps

1. Save a long-format CSV, one row per check, e.g. `data/raw/data.csv`:

   | unit_id | t | x1 | status |
   |---|---|---|---|
   | 001 | 0.0 | 1.0 | 0 |
   | 001 | 2.5 | 1.2 | 0 |
   | 001 | 5.0 | 1.4 | 1 |

   - `t` is the **absolute** time on the formula's clock (the formula's `t = 0`), not time since the first check.
     Units may enter late (first check at `t > 0`); that is handled exactly by conditioning.
   - `status` = 1 if the event has happened by `t` (it must never go back to 0).
   - every feature column must be `> 0`. Several feature columns mean `f(x) = -(w1 x1 + w2 x2 + ...)`.
     Do not standardise or centre `x`; rescaling by a positive constant is harmless but unnecessary.

2. Edit `configs/default.toml`: `data.path`, column names, and if `a` is known set `model.a_fixed = -0.7` (for example).

3. Run

```powershell
python -m rtm fit --config configs/default.toml
```

   and read `outputs/real/report.md`.

Predict for new units (columns: the same feature names plus `t`):

```powershell
python -m rtm predict --model outputs/real/models/H2.json --input new_units.csv --output predictions.csv --bootstrap-thetas outputs/real/models/H2_bootstrap_thetas.npy
```

Output columns: `Z_formula`, `mean`, `q0.1`, `q0.5` (median), `q0.9`, `p_within_<h>` per horizon,
and 90% parameter-uncertainty bands for the median and the horizon probabilities when bootstrap draws are passed.

## 4. Models (`python -m rtm models`)

| id | model | notes |
|---|---|---|
| **H2** | coherent hazard model, `a` learned | **recommended**. One latent event time `T`; `Z` is its mean residual life; hazard `h = max(1 + dZ/dt, 0)/Z`. No `sigma`. |
| H1 | same, `a` fixed | set `model.a_fixed` |
| M2 | the plan's pair model, lognormal noise, `a` learned | `ln R = ln Z + N(0, sigma^2)` at every check; depends on the check schedule (FINDINGS F1) |
| M1 | M2 with `a` fixed | |
| M3 | M2 with log-logistic noise | |
| B0 | constant hazard | sanity floor |
| B1 | logistic regression on `(ln x, t, ln dt)` | |
| B2 | Weibull proportional hazards in absolute time with `ln x` | classic survival baseline |
| B3 | flexible cloglog hazard, cubic polynomial in `(ln x, ln(1+t), ln dt)` | formula-free upper bound |

`model.main` chooses which model gets the profile likelihood, bootstrap, plots and prediction grid.

## 5. Configuration reference (`configs/*.toml`)

| key | meaning |
|---|---|
| `data.source` | `"csv"` or `"simulate"` (uses the `[simulate]` table) |
| `data.path`, `unit_col`, `time_col`, `status_col` | input file and its columns |
| `data.features` | `"auto"` (all other numeric columns) or a list such as `["x1", "x2"]` |
| `data.on_reversal` | `"error"` or `"drop_unit"` for status going 1 -> 0 |
| `data.on_nonpositive_x` | `"error"` or `"drop_unit"` |
| `split.fractions`, `split.seed` | train / validation / test split **by unit** |
| `model.ids`, `model.main` | models to fit and the main one |
| `model.a_fixed` | `"learn"` or a number in `(-1, -0.5)`; a number also adds M1 and H1 |
| `model.ridge_flex` | ridge penalty of B3 |
| `fit.n_starts`, `fit.seed` | multi-start optimisation |
| `profile.enabled`, `profile.n_grid` | profile likelihood of `a` |
| `bootstrap.n`, `bootstrap.seed`, `bootstrap.n_starts` | unit-level bootstrap of the main model |
| `predict.quantiles`, `predict.horizons`, `predict.x_grid_quantiles` | prediction outputs |
| `output.dir` | where everything is written |
| `[simulate]` | `n_units`, `truth_model` (`"hazard"`/`"pair"`), `w`, `a`, `sigma`, `noise`, `x_log_mean`, `x_log_sd`, `x_drift`, `x_rw_sd` (time-varying x), `entry_max` (late entry), `gap_mean`, `gap_shape`, `follow_up`, `max_checks` |

To make the simulator look like your study, set `gap_mean`/`gap_shape` to your check gaps, `entry_max`
to the spread of first-check times, `x_log_mean`/`x_log_sd` to `ln x` of your units and `n_units` to your
sample size, then run `recovery` to see whether your design can identify `a` and `w`.

## 6. Outputs of `fit`

```
outputs/<run>/
  report.md               data checks, model comparison, parameters (SE, Wald, bootstrap, profile CI), calibration
  model_comparison.csv
  models/<id>.json        fitted parameters + covariance; input to `predict`
  models/<main>_bootstrap_thetas.npy
  bootstrap_params.csv
  prediction_grid.csv
  pairs.csv               the interval data actually used
  summary.json
  figures/  Z_curves.png  profile_a.png  reliability.png  bootstrap.png
  Z_recovery.csv          (synthetic runs only)
```

## 7. Layout

```
rtm/formula.py    Z, dZ/dt, incoherent window, closed-form cumulative hazard, mean residual life
rtm/models.py     PairModel (plan), HazardModel (coherent), baselines B0-B3
rtm/data.py       loading, validation, pair building, unit split, checklist
rtm/simulate.py   synthetic data for both data-generating processes
rtm/fit.py        multi-start MLE, Hessian SEs, profile likelihood
rtm/evaluate.py   NLL, Brier, AUC, ECE, Hosmer-Lemeshow, grouped calibration, Z recovery
rtm/bootstrap.py  unit-level bootstrap
rtm/predict.py    median, quantiles, mean, P(event within h), uncertainty bands
rtm/studies.py    formula analysis, recovery study, schedule study
rtm/pipeline.py   the `fit` command and report
tests/            30 unittest tests
```
