# Remaining time to banana chilling injury, Z(x, t): review of the plan and an end-to-end build

This folder puts into practice the plan "Predicting Remaining Time Z(x, t) Without Observing Z" for one problem: **how much longer bananas can stay at a chilling temperature before chilling injury (CI) appears**. It also checks whether the plan holds up.

- `x` is the storage temperature, plus covariates: ripening stage, growing season and cultivar group.
- `t` is the time already spent at that temperature.
- `Z` is the time left before injury appears.

Every number below comes from `python -m src.run_all`. Tables are in `results/tables/` and figures in `results/figures/`.

---

## 1. Summary

1. **The formula is mathematically correct.** Each property claimed in plan section 3 holds numerically for 15 values of `a`, to machine precision (`formula_property_checks.csv`, `tests/test_formula.py`).
   - The analysis found three things the plan does not mention:
     - **`a = -1` is the clock limit.** As `a` approaches -1, `h_a(u)` becomes `1 - u`, so `Z` becomes `T - t`. The plan treats `a = -1` only as a numerical hazard, but it is the "remaining time on the clock" case.
     - **Two shape families.** For `-1 < a < -1/2`, `Z` drops faster than the clock early on. For `a < -1`, `Z` drops slower than the clock early on and then collapses.
     - **Mirror symmetry.** `a` and `a' = a / (-1 - 2a)` produce mirror-image curves: `h_{a'}(u) = 1 - h_a(1 - u)`.
2. **`a` cannot be learned from chilling data, and the reason goes beyond the plan's argument.**
   - Constant temperature: all 10 values of `a` give exactly the same likelihood (`a_invariance_of_fit.csv`).
   - Changing temperature: `a` stays unidentifiable under every temperature-change rule that agrees with the data (section 6).
     - **Miner rule** (keep the fraction of tolerance already used): `a` drops out completely.
     - **Keep `Z` constant across the change:** this makes `a` learnable, and a simulation recovers it.
     - **Clock-age rule** (the rule implied by plan section 6.4): uses elapsed time regardless of temperature.
   - **Ruled out by the data:** the last two rules predict near-certain injury (P ≥ 0.998) for fruit given 4–8 h at 10 °C and then moved to 20 °C. The EFWCRC trials observed no injury in that case (`transfer_rule_falsification.csv`).
   - **Consequence:** `a` affects only what `Z` reports between the start and the event. It never changes when injury is predicted to happen.
3. **The plan's suggested parametrisation `f = -softplus(g) - ε` is not equivalent to modelling `ln T` directly.**
   - The fit then depends on `a`: the negative log-likelihood (NLL) ranges from 90.68 to 94.18, and log T shifts by up to 2.4. The reason is that the softplus-linear function class does not stay the same when `f` is rescaled.
   - Using `f = -exp(g)` makes the fit identical for every `a`, which is what plan section 7 intends.
4. **Data:** 74 units in the main set, plus 222 fruit-level observations.
   - **EFWCRC Appendix B:** 33 units from its trials.
   - **Literature:** 41 units from 14 sources.
   - **Fruit-level:** 222 per-fruit observations, each checked once (from the EFWCRC poster).
5. **Best model:** M2-power. It uses log-logistic noise, and median lifetime is a power law in (16.25 °C - temperature). It had the lowest leave-one-source-out (LOSO) NLL: 1.557, against 1.788 for a log-normal model linear in temperature.

   | Temperature | Median hours to injury, green Cavendish | 95% cluster-bootstrap interval |
   |---|---|---|
   | 5 °C | 3.4 h | 0.2–31 h |
   | 8 °C | 10 h | 1.1–52 h |
   | 10 °C | 27 h | 5–98 h |
   | 12 °C | 102 h | 46–283 h |
   | 13 °C | 261 h | 124–724 h |

   - The intervals are wide because the sources disagree with each other.
6. **The fruit-level data do not fit "every fruit has one finite lifetime".** A model where only some fruit are susceptible improves AIC by 14.7 and has better cross-validated calibration (expected calibration error, ECE, 0.037 against 0.051).
   - About 32% of fruit are susceptible at 12 °C and about 2% at 13 °C. Fruit that are not susceptible have no finite `T`, so `Z` is undefined for them. Plan section 2 does not cover this case.
7. **Real shipments:** applied to the logged 2022 Singapore export shipments, the model ranks them correctly.
   - Injury predicted: P(CI) is 1.00 and 0.94 for the two shipments that arrived chilled.
   - No injury predicted: P(CI) is 0.00 and 0.00 for the two that did not.
   - The match between loggers and shipments is assumed, from the dates and temperatures.

---

## 2. Review of the plan, section by section

| Plan section | Verdict | Evidence / change made |
|---|---|---|
| 2–3 Formula, domain, signs, `Z(T)=0`, monotonicity, singularity | Correct | `formula_property_checks.csv`, 11 tests. The singularity condition `t* > T` is equivalent to `a < -1`; checked. |
| 3.4 "one curve shape, stretched" | Correct; incomplete | Added: clock limit at `a -> -1`, two shape regimes, mirror identity, and size of the gap from the clock line (`formula_shape_by_a.csv`, fig 01). |
| 3.7 "keep \|a+1\| > ε" | Partly wrong framing | Near `a = -1` the curve becomes the clock line; the real problem is `f = L/T -> 0`. Modelling `ln T` removes the instability; `f` is only computed afterwards. |
| 4 What can be learned | Correct for fixed `x`; under-argued for changing `x` | Section 6 below shows `a` stays unidentifiable under every physically plausible rule. |
| 5.1–5.2 Long format and intervals | Correct | `data.build_units`, `checks_from_units`. Literature results like "injured within 72 h" become left-censored `(0, 72]`. |
| 5.3 / 6.4 Changing `x` | Under-specified | The plan never says what carries over when temperature changes. Section 6 tests three rules; the one implied by 6.4 contradicts the data. |
| 5.4 Checklist | Applied | `data_quality_checklist.csv`. 72% of units have a bracket; 2 of 38 trial series reverse (injured, then not injured at a longer exposure) because of noise in mean scores; check times are planned, not triggered. |
| 6.1 Log-normal noise | Acceptable, not best | Log-logistic noise generalises better across studies (table in section 5). |
| 6.1 One σ | Not enough | Group means, literature thresholds and single fruit have very different spread: σ about 0.5 (group), 1.1 (literature), 2.3 (fruit). One σ per data type is used. |
| 7 `f = -softplus(g) - ε` "equivalent" to `ln T = g` | **Not equivalent** | `a_invariance_of_fit.csv`: softplus makes the NLL depend on `a`; `f = -exp(g)` is invariant. |
| 7 Choice of g(x) | Refined | Plan option 2 is log-linear in `x`. For temperature, a threshold power law `ln T = c + k ln(Tb - temp)` fits better: AIC 201.4 against 210.6 for linear. `Tb` sits at its lower limit, 16.25 °C. |
| 8 Step 0 recovery test | Done; passes | Section 7. With 400 single-check fruit, the root-mean-square error (RMSE) of log T at 10 °C is 0.065. |
| 8 70/15/15 split | Not suitable here | 74 units from 21 sources is too few. Leave-one-source-out (LOSO) is used instead, which also tests whether results carry over between studies. |
| 9 Conditional quantiles of Z | Done | `conditional_remaining_time_examples.csv`. The event probability over a horizon does not depend on `a`, as the plan says; checked. |
| 10 Validation without ground truth | Done | LOSO NLL, Brier score, AUC, ECE, interval C-index; fruit-level 5-fold calibration; check on real shipments. |
| 11 Risks | Two risks added | (i) a susceptible fraction (cure) near the threshold; (ii) results do not carry well between studies because CI endpoints and cultivars differ. |
| 12 Baselines | Done; extended | B0–B3 plus power-law, Weibull and cure variants. |
| 16 Open question 3 | The key question | Only a measurement related to `Z` taken before injury shows up can identify `a`. Chlorophyll fluorescence (Zsom 2018: changes from day 3, visible symptoms from day 6) or electrolyte leakage (Chang 2022) are candidates. |

---

## 3. Data

| Set | Units | Source | Unit = |
|---|---|---|---|
| EFWCRC trial groups | 33 | Appendix B, sections 4.3–4.4 (6 seasonal trials + model trial) | trial × temperature; event = mean CI ≥ 0.5; exposure interval to first such score |
| Literature | 41 | 14 sources (below) | cultivar × temperature bracket |
| EFWCRC fruit (separate analysis) | 222 | Appendix B DPI poster, incidence points | one fruit checked once (current status) |

Censoring in the main set: interval 29, left 24, right 21 (`data_censoring_summary.csv`).

Literature sources (`data/raw/literature_units.csv`, citation in each row):

1. Morelli, Hess-Pierce & Kader 2003, *HortTechnology* 13:328. 'Grand Nain', 'Yangambi', 'Petite', 'Red Macabu' and a plantain at 5, 7.2 and 10 °C for 1–7 days.
2. Wardlaw & McGuire 1931: 'Gros Michel' at 10.6, 11.1 and 11.7 °C.
3. Young et al. 1932: Dwarf Cavendish at 7.2 °C.
4. Wardlaw & McGuire 1933: 13.3 °C for 18 days.
5. Wardlaw 1961: 11.7 °C for 18 days.
6. Mattei 1978: 12 °C.
7. Brecht, cited by the UC Davis postharvest guidelines and by Chang et al. 2022. Thresholds of 1 h at 10 °C, 5 h at 11.7 °C, 24 h at 12.2 °C and 72 h at 12.8 °C.
8. CSIRO *Food Research Quarterly* 1975: about 12 h at 10 °C.
9. NSW Agfact H6.2.6: 3 days at 8 °C and 45 minutes at 2 °C.
10. Chang, Sargent, Kim & Brecht 2022, *Front. Plant Sci.* 13:966789. Vascular browning first seen on day 4 at 5 °C, day 10 at 13 °C and day 19 at 14 °C.
11. Narayana et al. 2005, *Indian J. Hort.* 62:241. 'Pachanadan' at 10 and 15 °C.
12. Zsom et al. 2018, *Prog. Agric. Eng. Sci.* 14:147. Cavendish at 2.5, 5, 10 and 15 °C.
13. Promyou, Ketsa & van Doorn 2008, *Acta Hortic.* 879:393. 'Hom Thong' and 'Namwa' at 4 °C.
14. Ali et al. 2022, *Front. Plant Sci.* (PMC9298405). 'Basrai' at 7 °C.

Sources read but not used as units:
- Nguyen, Ketsa & van Doorn 2003: no onset times given.
- Forced-air precooling study (Berangan): the fruit never reached air temperature.
- Bugaud et al. 2016: looks at pre-harvest temperature only.
- The 1-MCP treatment arm of Chang 2022.

**Data limitations:**
- Literature endpoints differ: graying, browning, vascular browning or dulling.
- The Brecht thresholds are much more severe than every trial.
- Several literature values are secondary citations.

All of this goes into the literature σ and the LOSO evaluation instead of being hidden.

---

## 4. Main model: what was learned

M2-power: `ln T = 6.50 - 3.49 ln(16.25 - temp) + 0.35·ripened - 1.06·warm - 0.40·cool + 2.25·other cultivar - 3.03·unknown cultivar`, with time in days and log-logistic noise. The baseline is green Cavendish with season unknown.

- **Ripened fruit:** times are about 1.4× longer than for green fruit (e^0.35). This agrees with Appendix B: green fruit are slightly more sensitive.
- **Season:** fruit from the warm season have shorter times than fruit from the cool season (e^-0.66 ≈ 0.5×). This agrees with Appendix B: summer fruit are most at risk.
- **Non-Cavendish cultivars:** times are much longer (e^2.25 ≈ 9.5×), driven by the plantain and 'Red Macabu'.
- **σ:** 0.51 for group units (bootstrap interval 0.16–0.93) and 1.09 for literature units (0.48–2.95).

Figure 02 shows T(temp) with the 95% interval from the cluster bootstrap (200 resamples, resampling whole sources), drawn over every data bracket. `main_lifetime_curve.csv` lists, for each temperature from 2 to 16 °C:
- the median T,
- the hours until 10% of fruit are injured,
- the implied `f(x)` for every `a`.

**Model comparison** (`model_comparison.csv`, LOSO = refit with each source left out):

| Model | g(x) | Noise | AIC | LOSO NLL | NLL (EFW units) | NLL (literature units) | C-index |
|---|---|---|---|---|---|---|---|
| B0 | none | log-normal | 245.0 | 1.735 | 1.891 | 1.610 | 0.60 |
| B1 | linear | log-normal | 210.6 | 1.788 | 1.797 | 1.781 | 0.74 |
| B2 | linear | Weibull | 212.3 | 1.827 | 1.589 | 2.018 | 0.69 |
| B2b | linear | log-logistic | 210.3 | 1.677 | 1.537 | 1.790 | 0.73 |
| B3 | spline | log-normal | 200.9 | 2.136 | 2.594 | 1.768 | 0.79 |
| B3w | spline | Weibull | 191.9 | 2.022 | 1.360 | 2.554 | 0.80 |
| M1 | power law | log-normal | 201.4 | 1.744 | 1.879 | 1.635 | 0.78 |
| **M2** | **power law** | **log-logistic** | **200.5** | **1.557** | **1.446** | **1.646** | **0.78** |
| M1-Weibull | power law | Weibull | 198.8 | 1.571 | 1.326 | 1.768 | 0.73 |
| M1-cure | linear + cure | log-normal | 205.6 | 1.776 | 2.000 | 1.595 | 0.79 |

How to read this table:
- Splines win on AIC but lose on LOSO, so they overfit.
- An intercept-only model does about as well as some temperature models on literature units. That shows how much the studies disagree.
- **Calibration across sources is weak:** LOSO ECE is 0.22, and checks predicted at P < 0.1 are injured 36% of the time (`calibration_M2-power*.csv`, fig 08). Predictions for a new study, cultivar or injury definition should be treated as rough.

---

## 5. Z(x, t) for different a (the requested sensitivity analysis)

Because `T(x)` and every event probability are the same for all `a`, only the reported remaining time changes.

At 10 °C (median T = 26.5 h, `sensitivity_Z_to_a.csv`, fig 03):

| a | Z at t = T/4 | Z at t = T/2 | Z at t = 3T/4 |
|---|---|---|---|
| clock (T - t) | 19.9 h | 13.3 h | 6.6 h |
| -0.55 | 13.1 h | 6.4 h | 2.5 h |
| -0.7 | 17.4 h | 10.3 h | 4.6 h |
| -0.9 | 19.3 h | 12.5 h | 6.1 h |
| -1.1 | 20.3 h | 13.9 h | 7.1 h |
| -1.5 (default) | 21.5 h | 15.5 h | 8.5 h |
| -3 | 23.1 h | 18.3 h | 11.3 h |
| -5 | 23.9 h | 19.9 h | 13.1 h |

Over the plausible range, the reported remaining time at half-life varies by a factor of 3 (6.4 h to 19.9 h). The probability of injury in the next 24 h for fruit still uninjured after 12 h at 10 °C is 0.57 for every `a` (`conditional_remaining_time_examples.csv`).

**Recommendation:**
- Use P(event within horizon) and lifetime quantiles for decisions, because these do not depend on `a`.
- Report `Z` with `a` stated, or use the clock value `T - t`, until a measurement taken before injury appears can fix `a`.

`a_main = -1.5` in `configs/default.json` is only a choice made for illustration.

---

## 6. When temperature changes, which rule applies, and is a identifiable?

The plan does not say what carries over when `x` changes, so three rules were implemented (`predict.schedule_event_time`):

- **Miner:** the fraction of tolerance used, `u = Σ Δt / T(x_k)`, carries over. This is the standard cumulative chilling dose.
- **Z-conservation:** the absolute remaining time `Z` carries over. `a` affects the result.
- **Clock-age (plan section 6.4):** the new state is `u = t / T(x_new)`, using total elapsed time regardless of the temperature history.

**Identifiability (simulated, true a = -3, 300 fruit each)** (`a_profile_by_transfer_rule.csv`, fig 06):
- **Miner:** the profile likelihood over `a` is perfectly flat, both at constant temperature and with two-step schedules.
- **Z-conservation:** flat at constant temperature. With two-step schedules (cold then mild, or mild then cold) it has a clear shape and rules out `a > -1.5` at 95%. In principle, then, `a` can be learned from experiments where temperature changes order, but only if Z-conservation is the true rule.

**Checked against the EFWCRC data** (`transfer_rule_falsification.csv`). Fruit were given 4–96 h at 10 °C, then held at 20 °C for 7 days. The 4 h and 8 h treatments showed no injury.

| Exposure at 10 °C | Miner | Z-conservation (any a) | Clock-age | Observed mean CI (T1, T2) |
|---|---|---|---|---|
| 4 h | 0.000 | ≥ 0.998 | 1.000 | 0.00, 0.00 |
| 8 h | 0.009 | ≥ 0.998 | 1.000 | 0.00, 0.00 |
| 24 h | 0.42 | 1.000 | 1.000 | 0.00, 0.50 |
| 48 h | 0.88 | 1.000 | 1.000 | 0.50, 1.00 |
| 96 h | 0.99 | 1.000 | 1.000 | 1.40, 2.00 |

Only the Miner rule fits. Z-conservation keeps the absolute remaining time after rewarming, so it predicts injury after a few hours at 20 °C. The clock-age rule counts the 7 days the fruit spent at 14 °C beforehand as chilling time.

**Conclusion:** with the data available, `a` is not a parameter of the event process. It is a convention for presenting the result.

---

## 7. Simulation checks (plan section 8, Step 0)

Data were simulated to look like the EFWCRC design: fruit checked once each, temperatures 3–13 °C, exposures 4–648 h. True values were `c = 1.5`, `w = 0.5`, `σ = 0.6` (`sim_recovery_summary.csv`, fig 05).

| Fruit | RMSE c | RMSE w | RMSE σ | RMSE log T at 10 °C | RMSE of relative error in Z (10 °C, T/2) |
|---|---|---|---|---|---|
| 100 | 0.175 | 0.053 | 0.136 | 0.175 | 0.342 |
| 200 | 0.108 | 0.044 | 0.119 | 0.108 | 0.194 |
| 400 | 0.065 | 0.022 | 0.072 | 0.065 | 0.119 |
| 800 | 0.053 | 0.015 | 0.044 | 0.053 | 0.095 |

- **Repeated checks:** checking each fruit every day reaches the same accuracy with about a quarter as many fruit (RMSE log T = 0.025 with 400 fruit).
- **Sample size:** about 400 fruit checked once each are needed for Z to within ±12% when `a` is known.
- **Fitting with the wrong a** (`sim_wrong_a.csv`):
  - **What stays the same:** the NLL is identical (72.629) and T at 10 °C is the same (4.24 d).
  - **What changes:** Z at the true half-life ranges from 1.21 to 2.83 days, against a true value of 2.63.

---

## 8. Fruit-level analysis

From the 222 single-fruit checks (`fruit_level_models.csv`, fig 04):

| Model | AIC | 5-fold CV NLL | CV ECE | CV AUC |
|---|---|---|---|---|
| log-normal, one lifetime per fruit | 206.6 | 0.505 | 0.051 | 0.838 |
| log-normal + susceptible fraction (logistic in temperature) | 192.0 | 0.436 | 0.037 | 0.852 |

- **Susceptible fraction** (`fruit_vs_group_lifetimes.csv`): 100% at 3–7 °C, 99.5% at 10 °C, 90% at 11 °C, 32% at 12 °C, 2% at 13 °C.
- **Agreement with the main model:** at 7–12 °C, the median lifetime of susceptible fruit is close to the median from the group-level model (35 h against 27 h at 10 °C, 105 h against 102 h at 12 °C).
- **Where the plan's model falls short:** close to the threshold, the single-lifetime-per-unit model in the plan does not hold.

---

## 9. Applying the model: real shipments

Each consignment's daily mean temperatures (38 logged consignments) are fed through the Miner rule, assuming no chilling builds up at 16 °C or above (`consignment_predictions.csv`, fig 07).

| Logger | Lowest daily mean | Chill dose D | P(CI) | Observed in 2022 export notes |
|---|---|---|---|---|
| Singapore 2 | 3.4 °C | 80.5 | 1.00 | severe CI |
| Singapore 1 | 8.5 °C | 2.17 | 0.94 | mild–moderate CI |
| Singapore 3 | 13.1 °C | 0.12 | 0.00 | no CI (too ripe) |
| Singapore 4 | 14.9 °C | 0.01 | 0.00 | no CI |

- **Across all consignments:** 10 of the 38 cross P(CI) > 0.5, including Adelaide 1, Hong Kong 4, Sydney 3 and Sydney 11.
- **Comparison with the project's own decision support tool** (`dst_comparison.csv`): rankings mostly agree. The exception is "Coles Brisbane #1" (8.55 °C for 2.5 h). This model gives P = 0.04; the tool predicts a 21.8% rejection rate.
- **A flaw in that tool's model:** its published GLM has an interaction of -0.008·Temp·Time against a time effect of +0.101. Above 12.6 °C the predicted injury therefore falls as exposure time grows, which is not physically possible.

---

## 10. How to run

**Requirements:** Python 3.10 or later, with NumPy 2.x (`numpy.trapezoid` is used), SciPy, pandas, matplotlib, openpyxl and pytest. PyTorch is not needed: the model is fitted with SciPy optimisers. This is equivalent to the torch reference in plan section 14, because the parameter counts are small.

```
pip install numpy scipy pandas matplotlib openpyxl pytest
python -m pytest -q tests
python -m src.run_all
python -m src.run_all configs/default.json
```

A full run takes about 5 minutes on 2 CPU cores. Most of that time is the identifiability profiles under the Z-conservation rule.

```
configs/default.json          a grid, default a, bootstrap/simulation sizes
data/raw/                     EFWCRC workbook (from Appendix B) + literature_units.csv
data/processed/               units_main.csv, units_fruit.csv, checks_main.csv
src/formula.py                L(a), h_a, inverse, Z, singularity, shape metrics
src/data.py                   loading, interval construction, validation
src/model.py                  censored likelihood, 3 noise families, 4 g(x) forms, ln T and f parametrisations, cure model
src/predict.py                conditional Z quantiles, P(event within h), changing-temperature engine (miner / zcons / clock)
src/evaluate.py               NLL, Brier, AUC, calibration/ECE, interval C-index, leave-one-source-out
src/bootstrap.py              bootstrap that resamples whole sources
src/simulate.py               recovery tests, step-temperature designs, profile over a
src/run_all.py                the full pipeline
tests/                        20 tests (formula, likelihood, rules)
results/tables, results/figures, results/summary.json, results/run_log.txt
```

---

## 11. Limitations and next steps

- **Approximate inputs:** EFWCRC values read off charts are approximate (within 0.1–0.5 score units). The poster's fruit counts (n = 6) are inferred.
- **Overlapping data:** the fruit-level and group-level EFWCRC data probably come from the same trials. They are therefore analysed separately, never combined.
- **Threshold at the edge of its range:** `Tb` hits its lower limit (16.25 °C). Predictions above about 14 °C extrapolate from a few right-censored units, so treat them as "no meaningful chilling" rather than as precise hours.
- **Assumed shipment match:** the link between loggers and shipments is assumed. The four-shipment check is a sanity check, not a validation.
- **Next experiment:** to pin down `a`, measure a marker that tracks `Z` before symptoms appear (chlorophyll fluorescence Fv/Fm, electrolyte leakage), using step-temperature schedules in both orders, and fit `Z` to that marker. Without such a measurement, keep reporting results that do not depend on `a`.
