# Medical insurance cost: what a linear model gets wrong, and why

[![CI](https://github.com/rashidsami10000-afk/insurance-cost-regression/actions/workflows/ci.yml/badge.svg)](https://github.com/rashidsami10000-afk/insurance-cost-regression/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-live%20on%20Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://insurance-cost-regression-543.streamlit.app/)

> **Thesis.** The plain linear model here is not "wrong because cost is non-linear".
> It is wrong for one identifiable reason: **smoking changes the slope of cost on BMI by
> an order of magnitude** ($83 vs $1,473 per BMI point). Add that single interaction and
> a linear model matches gradient boosting to within 0.004 R². Everything else in this
> repo is evidence for that sentence.

| | |
|---|---|
| **Task** | Regression, target = annual medical charges (USD) |
| **Data** | 1,337 rows x 7 columns (Kaggle *Medical Cost Personal*, originally from Lantz, *Machine Learning with R*) |
| **Primary model** | OLS with one interaction: `charges ~ features + bmi * smoker` |
| **Honest score** | CV R² **0.834 ± 0.037**, MAE **$2,939**, RMSE **$4,867** (5-fold, dollars) |
| **Best score** | Histogram gradient boosting: CV R² 0.837 ± 0.032 — a 0.004 gain |
| **Point** | The interaction is worth +0.095 R²; the ensemble is worth +0.004 |

---

## 1. The question

What drives individual medical charges in this dataset, and how much of the apparent
non-linearity is a single interaction rather than genuine curvature everywhere?

That second clause is the project. "Which model wins" is uninteresting on 1,337 rows;
"why does the linear model fail, and can I name the reason" is the transferable skill.

## 2. The data

1,338 rows, 1 exact duplicate (dropped), no missing values. Seven columns: `age`, `sex`,
`bmi`, `children`, `smoker`, `region`, `charges`.

Two facts matter more than the rest:

- **`charges` is measured, not derived.** It is a billed amount, not a formula output.
  (This is the failure mode of the CO₂ project I reviewed before this one: there the
  target *was* `k(fuel type) x fuel consumption`, so a high R² meant "I rediscovered a
  unit conversion".)
- **`smoker` splits the data into two populations**, not one skewed population. See the
  two humps in `fig01` and the two clouds in `fig02`.

Full details, ranges and provenance: [`data/README.md`](data/README.md).

## 3. What the EDA showed

![charges vs BMI, split by smoking status](reports/figures/fig02_charges_vs_bmi.png)

Fitted slope of charges on BMI, ignoring everything else:

| Group | n | Slope of charges on BMI |
|---|---:|---:|
| non-smoker | 1,063 | **$83** per BMI point |
| smoker | 274 | **$1,473** per BMI point |

Same table as means, using the clinical obesity threshold:

| | BMI < 30 | BMI ≥ 30 | change |
|---|---:|---:|---:|
| non-smoker | $7,977 | $8,843 | **+$865** |
| smoker | $21,363 | $41,558 | **+$20,195** |

The interaction is not subtle. And the marginal correlation hides it completely:

| | corr(BMI, charges) |
|---|---:|
| all rows | **0.20** |
| non-smokers only | 0.08 |
| smokers only | **0.81** |

A global correlation of 0.20 says "BMI barely matters". That is an artefact of averaging
a group where the effect is ~0 with a group where it is dominant. This is the same
mistake as dropping a categorical variable because "the continuous one already explains
most of it".

![target distribution](reports/figures/fig01_target_distribution.png)

Also worth noting: the target is right-skewed (1.52) *and* bimodal, and a log transform
removes the skew (-0.09) while leaving the bimodality. That prefigured the log-target
result in section 5.

## 4. The experiment ladder

Every row uses the same 5 folds (shuffled, `random_state=42`). R² is computed on dollars
so the rows are comparable. MAE and RMSE are dollars on the original scale. No single
train/test split anywhere.

| Model | Features | CV R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Mean predictor (baseline) | 8 | -0.003 ± 0.003 | $9,093 | $12,080 |
| OLS, no interaction | 8 | 0.739 ± 0.049 | $4,210 | $6,105 |
| **OLS + `bmi × smoker`** | **9** | **0.834 ± 0.037** | **$2,939** | **$4,867** |
| OLS + `bmi × smoker` + `age × smoker` | 10 | 0.834 ± 0.037 | $2,941 | $4,869 |
| log(charges) OLS, no interaction | 8 | 0.490 ± 0.173 | $4,266 | $8,426 |
| log(charges) OLS + `bmi × smoker` | 9 | 0.435 ± 0.198 | $4,203 | $8,935 |
| log(charges) OLS + both interactions | 10 | 0.780 ± 0.044 | $2,884 | $5,631 |
| Random forest | 8 | 0.835 ± 0.028 | $2,701 | $4,860 |
| Histogram gradient boosting | 8 | 0.837 ± 0.032 | $2,809 | $4,826 |

![model comparison](reports/figures/fig09_model_comparison.png)

Four readings, in descending order of importance:

1. **The interaction is the whole story.** +0.095 R² from one term. Nothing else comes
   close.
2. **`age × smoker` is a null result, and it is reported as one.** -0.0001 R², $2 worse
   MAE. Keeping it would be fitting noise; the notebook shows it falling out of the
   coefficient table too (-$2.29 per year).
3. **Linear-with-interaction ≈ boosting.** 0.834 vs 0.837. The trees were not finding
   "non-linearity"; they were finding this one interaction on their own. Tell the
   linear model where to look and the advantage disappears.
4. **The metric picks the winner.** Random forest has the best MAE ($2,701), gradient
   boosting the best R² (0.837), and the interaction model is within one fold's noise of
   both. Reporting a single number would have hidden that.

The fold spread for the primary model is **0.787 to 0.886**. That range is the honest
uncertainty on this sample, and it is why no single split appears anywhere in this repo.

![out-of-fold predictions](reports/figures/fig10_actual_vs_predicted.png)

Pooled over all out-of-fold predictions the R² is 0.837, while the table reports 0.834 as
the *mean of the five fold scores*. Both are legitimate; pooling weights folds by their
variance, and "the" cross-validated R² of a model is not a single unique number. The mean
plus its spread is the version worth quoting.

## 5. Diagnostics: it is a specification error, not just low accuracy

![residuals vs fitted](reports/figures/fig07_residuals_vs_fitted.png)

Without the interaction, the residuals are **two offset bands**: non-smokers sit above
zero, smokers below, and the gap widens with BMI. That is a systematic error. More
capacity cannot fix a systematic error the features cannot express — which is exactly
why the random forest does not fix it either on this variable.

With the interaction the bands collapse:

| | residual SD | corr(\|residual\|, fitted) |
|---|---:|---:|
| OLS, no interaction | $6,044 | 0.50 |
| OLS + `bmi × smoker` | **$4,830** | **0.18** |

(Those are in-sample residual SDs from the two fits behind the plot; the cross-validated
RMSEs in section 4, $6,105 and $4,867, are the numbers to quote for out-of-sample error.)

What does *not* go away is heteroscedasticity: the spread still grows with the
prediction. A constant-variance linear model is the wrong tool for a prediction
interval here — see Limitations.

### The log-target trap

![target transform](reports/figures/fig11_target_transform.png)

Log-transforming a skewed target is the reflex, and on the log scale it looks fine:
R² 0.76-0.82. Scored in dollars it collapses: **R² 0.44-0.49**, RMSE above $8,400 —
worse than the plain OLS with no interaction at all.

This is not a bug. A log-target model minimises *relative* error, so it tolerates large
absolute misses on the expensive tail; squared error punishes exactly those. The model
and the metric have to agree with the decision. If the decision is in dollars, train and
report dollars — or train the log target and score something like median absolute
percentage error.

## 6. Reading the coefficients (and how not to)

Refit on raw units, the interaction model gives the table below. Standard errors are
heteroscedasticity-robust (HC3) because `fig07` shows the error variance growing with
the prediction; the iid versions are in `reports/coefficients_inference.csv` for
comparison.

| Term | Coefficient | 95% CI | p | Reading |
|---|---:|---|---:|---|
| `age` | +$264 | [243, 285] | <0.001 | per year, non-smokers |
| `bmi` | +$23 | [-21, 68] | 0.30 | per BMI point, **non-smokers: not significant** |
| `bmi_smoker` | +$1,443 | [1,318, 1,569] | <0.001 | *added* to the BMI slope for smokers |
| `age_smoker` | -$2 | [-52, 48] | 0.93 | indistinguishable from zero |
| `children` | +$516 | [313, 720] | <0.001 | per child |
| `sex_male` | -$499 | [-1,024, 27] | 0.06 | vs female; not significant at 5% |
| `smoker_yes` | **-$20,338** | [-24,377, -16,300] | <0.001 | smoker/non-smoker gap **at BMI = 0** |
| `region_northwest` | -$583 | [-1,379, 214] | 0.15 | vs northeast |
| `region_southeast` | -$1,209 | [-1,999, -419] | 0.003 | vs northeast |
| `region_southwest` | -$1,232 | [-1,962, -502] | <0.001 | vs northeast |
| `intercept` | -$2,236 | [-3,788, -685] | 0.005 | at BMI = 0, age = 0 — meaningless on its own |

The sharpest result is the null one: **for non-smokers the BMI slope is not
distinguishable from zero** (p = 0.30, and the interval [-$21, +$68] per BMI point
contains both "nothing" and "about $70"). BMI moves cost through smoking, not on its
own. That is the same claim as `fig02`, now with an interval around it.

Three traps worth naming:

- **A smoker's BMI slope is `bmi + bmi_smoker` = ~$1,467 per point**, not $1,443. Main
  effects in an interaction model are conditional effects, not average effects.
- **`smoker_yes = -$20,338` is not "smoking saves money".** It is the gap at BMI = 0, a
  point outside the data (minimum observed BMI is 15.96). Coefficients on an interaction
  are only interpretable together. A large, nonsensical intercept is a symptom of
  extrapolating to the origin, not evidence of a bug.
- **Significance is not predictive value.** `region` is individually significant
  (southeast p = 0.003, southwest p < 0.001) yet worth **+0.001 R²** across the whole
  model — measured, by refitting with and without `sex` and `region`. With 1,337 rows a
  $1,200 coefficient can be real and still not help a forecast.

Note also that the *unadjusted* non-smoker slope is $83 but the conditional one is $23:
once age and children are held fixed, BMI matters even less for non-smokers. The smoker
slope barely moves ($1,473 → $1,467), which is what a robust effect looks like.

## 7. What I got wrong first

1. **I fitted one global BMI coefficient and read the fan-shaped residuals as noise.**
   They are not noise; they are two groups with different slopes. The fix is one column,
   `bmi * (smoker == "yes")`, and it is worth +0.095 R².

2. **I trusted `corr(bmi, charges) = 0.20`.** It made BMI look like a minor variable. The
   conditional correlations are 0.08 and 0.81. A marginal correlation over a mixture
   describes neither component.

3. **My first fix was to log-transform the target** — the standard move for a skewed
   dependent variable. It improved R² *on the log scale* and made RMSE *in dollars*
   worse. I had switched the quantity being optimised without switching the quantity
   being reported, and briefly concluded the log model was better because R² went up.

4. **I assumed the interaction should be symmetric**: if smoking amplifies BMI, it
   probably amplifies age too. It does not. `age × smoker` changes CV R² by -0.0001 and
   its coefficient is -$2.29/year, i.e. nothing. Testing a plausible hypothesis and
   reporting the null was more useful than not testing it.

5. **I quoted in-sample MAE for the random forest (~$1,000) and nearly believed it.**
   That is memorisation, not accuracy. Its cross-validated MAE is $2,701. In-sample
   error for a tree ensemble is a measure of free parameters, not of quality.

6. **I expected `region` to matter**, because US healthcare spending varies enormously by
   state. It is individually significant ($1,200/year, p < 0.001) and worth **+0.001 R²**
   once measured against the interaction model — real, but not predictive at this sample
   size. That distinction between "the coefficient is not zero" and "the feature earns its
   place" was not obvious to me until I ran both versions.

## 8. Limitations

- **Observational data, not a causal model.** "Smokers incur $X more" is an association.
  Smoking correlates with unobserved factors (occupation, income, plan type); nothing
  here identifies a causal effect, and no coefficient should be read as the cost of
  smoking.
- **The data is very likely simulated**, generated for a textbook from US Census
  demographics. Absolute dollar values illustrate 2013-era US costs, not current prices.
- **1,337 rows means noisy scores.** Fold-to-fold spread is ±0.03-0.04 R² and the worst
  to best fold range is 0.787-0.886 for the primary model. Differences under ~0.01 are
  not evidence of anything.
- **Heteroscedastic residuals.** The error spread grows with the prediction, so a
  single RMSE understates uncertainty for expensive patients. Point estimates only; a
  quantile model (90th percentile) is the natural next step and is not done here.
- **Missing variables that plausibly dominate cost**: plan type, year, diagnoses,
  utilisation history, provider network. R² 0.83 is close to the ceiling for these seven
  columns, not for the problem.
- **`children` is treated as numeric.** Its effect is close to monotone here, but that
  is an assumption, not a check.
- **No hyperparameter tuning.** Deliberate: with 1,337 rows, tuning on CV would mostly fit
  the folds. The trees use library defaults, which is also why their numbers are a fair
  comparison rather than a straw man.

## 9. Reproduce

```bash
pip install -r requirements.txt

python -m src.train          # ~30 s: CV ladder, reports, figures, saved models
python -m src.predict --age 35 --bmi 31 --children 2 --smoker yes
pytest                       # 45 tests
streamlit run app.py         # interactive demo on localhost:8501
```

`python -m src.train` writes:

| Output | Contents |
|---|---|
| `reports/results.csv` / `.md` | the ladder, with fold spread |
| `reports/folds.csv` | per-fold metrics for every model |
| `reports/coefficients.csv` | raw-unit point estimates |
| `reports/coefficients_inference.csv` | the same coefficients with HC3 SEs, t, p and CIs |
| `reports/figures/*.png` | all eleven figures |
| `models/ols_interaction.joblib` | primary artifact: preprocessing + model |
| `models/hist_gradient_boosting.joblib` | comparison artifact |

The saved object is the **whole pipeline**, so it accepts the same raw columns as the
CSV. There is no separate preprocessing step to forget at inference time.

```
insurance-cost-regression/
├── app.py                      Streamlit demo (thin wrapper around src/predict.py)
├── .github/workflows/ci.yml    tests + a full reports rebuild on every push
├── data/raw/insurance.csv      unmodified source file
├── data/README.md              data card: source, ranges, quirks
├── notebooks/01_eda.ipynb      the two populations, executed with outputs
├── notebooks/02_models.ipynb   the ladder, coefficients, diagnostics
├── src/data.py                 load + clean (1,338 -> 1,337)
├── src/features.py             add_interactions(), model_frame()
├── src/train.py                pipeline factory, CV loop, reports, CLI
├── src/inference.py            OLS inference with HC3 robust standard errors
├── src/plots.py                all eleven figures
├── src/predict.py              single-row and scenario prediction
├── models/*.joblib             fitted pipelines
├── reports/                    results tables and figures
└── tests/                      data, features, model, inference and prediction tests
```

## 10. The app

```bash
streamlit run app.py
```

Three tabs: a live estimate with its error band, predicted cost vs BMI for smokers and
non-smokers at your chosen profile (the `fig02` cloud with the model's two lines drawn
through it), and the full experiment ladder. Every number in the UI is read from
`reports/` or the saved model — nothing is hard-coded, so the app cannot drift from the
analysis.

It is deployed on Streamlit Community Cloud:
**[insurance-cost-regression-543.streamlit.app](https://insurance-cost-regression-543.streamlit.app/)**.

## 11. What I would do next

- **Quantile regression** (`GradientBoostingRegressor(loss="quantile")`) and a coverage
  check: do the 90% intervals contain 90% of held-out patients? Heteroscedasticity makes
  this the most useful upgrade.
- **Partial dependence for BMI, split by smoker** — the model-based version of `fig02`,
  to confirm the two curves diverge exactly where the EDA says they do.
- **A cost-sensitive reframing.** Charges are a proxy for risk; a real pricing task needs
  the loss function (undercharging a high-risk member is not symmetric to overcharging a
  low-risk one), and that changes both the model and the metric.
- **A Streamlit form** around `src/predict.py`, the way the leaf-disease classifier was
  deployed — with an explicit "this is a toy, do not price policies with it" banner.

---

**Licence:** MIT (see `LICENSE`). **Data:** see `data/README.md` for provenance and
reuse caveats.
