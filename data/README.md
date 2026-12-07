# Data card

## Source

| | |
|---|---|
| File | `raw/insurance.csv` (54.3 KB, unmodified) |
| Rows | 1,338 raw, **1,337 after dropping 1 exact duplicate** |
| Columns | 7 |
| Retrieved from | <https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv> |
| Originally distributed with | Brett Lantz, *Machine Learning with R* (Packt) |
| Also published as | Kaggle "Medical Cost Personal Datasets" (`mirichoi0218`) |
| Licence | Public / educational use; no explicit licence attached to the upstream mirror. Check before commercial reuse. |

The file is committed as-is so the analysis is reproducible offline. `src/data.py`
drops the duplicate at load time; nothing else is altered, renamed or imputed.

## Columns

| Column | Type | Range in this file | Notes |
|---|---|---|---|
| `age` | int | 18–64 | years |
| `sex` | category | female 662 / male 675 | balanced |
| `bmi` | float | 15.96–53.13 | kg/m², one decimal place |
| `children` | int | 0–5 | number of dependants covered |
| `smoker` | category | no 1,063 / yes 274 | **the variable that matters** |
| `region` | category | northeast 324 / northwest 324 / southeast 364 / southwest 325 | US census regions |
| `charges` | float | 1,121.87–63,770.43 | USD per year, **measured**, not derived |

Summary of the cleaned data: mean charges $13,279, median $9,386, SD $12,110,
skew 1.52.

## What is wrong with it

- **One exact duplicate row.** Dropped. One row is 0.07% of the data, so it changes
  nothing, but duplicates distort counts and can leak across a random split, so it
  goes.
- **No missing values.** There is therefore no imputation pipeline in this project.
  Adding one would be cargo-culting.
- **`charges` is heavily right-skewed and bimodal** — the two populations are
  non-smokers and smokers, not a single skewed group. A log transform reduces the
  skew (1.52 → -0.09) but leaves the bimodality.
- **The data is almost certainly simulated.** It is widely reported to be
  generated for the book from US Census demographic statistics rather than drawn
  from real insurance claims. Treat absolute dollar amounts as illustrative of
  2013-era US costs, not as a current pricing table.
- **Observational, not experimental.** Nothing here identifies a causal effect of
  smoking or BMI on cost. Smokers differ from non-smokers in ways this file does
  not record.
- **No `year`, no plan type, no provider, no diagnosis.** Anything that would
  plausibly drive cost beyond demographics is missing, which caps achievable R².

## Reference values used in the report

| Quantity | Value |
|---|---|
| Median charges, non-smoker | $7,346 |
| Median charges, smoker | $34,456 |
| Mean charges, non-smoker, BMI < 30 | $7,977 |
| Mean charges, non-smoker, BMI ≥ 30 | $8,843 |
| Mean charges, smoker, BMI < 30 | $21,363 |
| Mean charges, smoker, BMI ≥ 30 | $41,558 |
| Slope of charges on BMI, non-smoker (bivariate) | $83 per BMI point |
| Slope of charges on BMI, smoker (bivariate) | $1,473 per BMI point |
