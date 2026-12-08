"""Streamlit demo for the insurance cost model.

    streamlit run app.py

The app is deliberately thin: every prediction goes through `src.predict`, so the
behaviour here is the same as the CLI and the tests.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.data import ROOT, load
from src.predict import bmi_curve, load_model, predict_cost

MODEL_PATH = ROOT / "models" / "ols_interaction.joblib"
RESULTS_PATH = ROOT / "reports" / "results.csv"

NON_SMOKER = "#3B6EA5"
SMOKER = "#B5443F"
SMOKE_SCALE = alt.Scale(domain=["no", "yes"], range=[NON_SMOKER, SMOKER])

st.set_page_config(
    page_title="Medical insurance cost | interaction effect",
    page_icon="🩺",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_metrics() -> dict[str, float] | None:
    """Read the cross-validated scores that `python -m src.train` wrote."""
    if not RESULTS_PATH.exists():
        return None
    results = pd.read_csv(RESULTS_PATH).set_index("key")
    row = results.loc["ols_bmi_smoker"]
    return {
        "r2": float(row["cv_r2"]),
        "r2_std": float(row["cv_r2_std"]),
        "mae": float(row["cv_mae"]),
        "rmse": float(row["cv_rmse"]),
    }


@st.cache_data(show_spinner=False)
def get_ladder() -> pd.DataFrame | None:
    if not RESULTS_PATH.exists():
        return None
    results = pd.read_csv(RESULTS_PATH)
    return results[["key", "label", "n_features", "cv_r2", "cv_r2_std", "cv_mae", "cv_rmse"]]


@st.cache_data(show_spinner=False)
def get_training_data() -> pd.DataFrame:
    return load()


@st.cache_data(show_spinner=False)
def get_coefficients() -> pd.Series | None:
    """The HC3 coefficient table written by `python -m src.train`."""
    path = ROOT / "reports" / "coefficients_inference.csv"
    if not path.exists():
        return None
    return pd.read_csv(path).set_index("term")


try:
    model = get_model()
except FileNotFoundError:
    st.error(
        "The trained model is missing. Run `python -m src.train` from the project "
        "root (it writes `models/ols_interaction.joblib`), then reload this page."
    )
    st.stop()

metrics = get_metrics()

# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Profile")
    age = st.slider("Age", 18, 64, 35)
    bmi = st.slider("BMI", 16.0, 53.0, 31.0, step=0.1)
    children = st.selectbox("Children covered", [0, 1, 2, 3, 4, 5], index=2)
    sex = st.selectbox("Sex", ["female", "male"])
    region = st.selectbox(
        "Region", ["northeast", "northwest", "southeast", "southwest"], index=2
    )
    smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)

    st.divider()
    st.caption(
        "The model is a linear regression with one interaction term, "
        "`bmi x smoker`. No other terms were tuned."
    )

profile = dict(age=age, bmi=bmi, children=children, sex=sex, region=region)
cost = predict_cost(model, smoker=smoker, **profile)
other = predict_cost(model, smoker="yes" if smoker == "no" else "no", **profile)

st.title("What drives medical charges?")
st.caption(
    f"1,337 rows · 7 columns · ordinary least squares with one interaction term"
    + (f" · 5-fold CV R² {metrics['r2']:.3f}" if metrics else "")
)

tab_estimate, tab_interaction, tab_about = st.tabs(
    ["Estimate", "The interaction", "About the model"]
)

with tab_estimate:
    left, middle, right = st.columns(3)
    left.metric("Predicted annual charges", f"${cost:,.0f}")
    middle.metric(
        "If smoker" if smoker == "no" else "If non-smoker",
        f"${other:,.0f}",
        delta=f"{other - cost:+,.0f}",
        delta_color="off",
        help="Same profile, opposite smoking status.",
    )
    if metrics:
        right.metric(
            "Typical error (CV RMSE)",
            f"±${metrics['rmse']:,.0f}",
            help=f"Mean absolute error ${metrics['mae']:,.0f} over the same folds.",
        )

    st.divider()
    st.subheader("Where this number comes from")

    coefs = get_coefficients()
    if coefs is not None:
        age_coef = coefs.loc["age", "estimate"]
        bmi_coef = coefs.loc["bmi", "estimate"]
        bmi_p = coefs.loc["bmi", "p_value"]
        inter_coef = coefs.loc["bmi_smoker", "estimate"]
        inter_p = coefs.loc["bmi_smoker", "p_value"]
        st.markdown(
            f"""
The model predicts **\\${cost:,.0f}** for a {age}-year-old {sex} {region} resident with
BMI {bmi:.1f}, {children} {'child' if children == 1 else 'children'} covered, and
smoker = **{smoker}**.

Two coefficients do almost all the work:

| Term | Effect |
|---|---|
| `age` | +\\${age_coef:,.0f} per year |
| `bmi` (non-smoker) | +\\${bmi_coef:,.0f} per BMI point, not distinguishable from zero (p = {bmi_p:.2f}) |
| `bmi x smoker` | **+\\${inter_coef:,.0f} per BMI point on top, for smokers** (p {"< 0.001" if inter_p < 0.001 else f"= {inter_p:.3f}"}) |

That is why the same BMI costs a smoker and a non-smoker wildly different amounts, and
why a model without the interaction is wrong rather than merely less accurate.
"""
        )
    else:
        st.markdown(
            f"The model predicts **\\${cost:,.0f}** for this profile. Run "
            "`python -m src.train` to regenerate the coefficient table."
        )
    if metrics:
        st.info(
            f"Held-out error: MAE \\${metrics['mae']:,.0f}, RMSE \\${metrics['rmse']:,.0f}, "
            f"R² {metrics['r2']:.3f} ± {metrics['r2_std']:.3f} across 5 folds. "
            "A point estimate with an error band that wide is a sanity check, not a quote.",
            icon="📉",
        )

with tab_interaction:
    st.subheader("Cost vs BMI, split by smoking status")
    st.caption(
        "Dots are the training rows; lines are the model at the profile you chose "
        "in the sidebar. The two lines are what the interaction term buys you."
    )

    curve = bmi_curve(model, age=age, children=children, sex=sex, region=region)
    raw = get_training_data()

    points = (
        alt.Chart(raw)
        .mark_circle(size=16, opacity=0.30)
        .encode(
            x=alt.X("bmi:Q", title="BMI"),
            y=alt.Y("charges:Q", title="annual charges (USD)"),
            color=alt.Color("smoker:N", scale=SMOKE_SCALE, title="smoker"),
            tooltip=[
                alt.Tooltip("bmi:Q", title="BMI", format=".1f"),
                alt.Tooltip("charges:Q", title="charges", format="$,.0f"),
                alt.Tooltip("smoker:N", title="smoker"),
            ],
        )
    )
    lines = (
        alt.Chart(curve)
        .mark_line(strokeWidth=3)
        .encode(
            x="bmi:Q",
            y=alt.Y("predicted:Q", title="annual charges (USD)"),
            color=alt.Color("smoker:N", scale=SMOKE_SCALE, title="smoker"),
            tooltip=[
                alt.Tooltip("bmi:Q", title="BMI", format=".1f"),
                alt.Tooltip("predicted:Q", title="predicted", format="$,.0f"),
                alt.Tooltip("smoker:N", title="smoker"),
            ],
        )
    )
    st.altair_chart((points + lines).properties(height=460), width="stretch")

    coefs = get_coefficients()
    if coefs is not None:
        slope_no = coefs.loc["bmi", "estimate"]
        slope_yes = slope_no + coefs.loc["bmi_smoker", "estimate"]
        marginal = float(raw["bmi"].corr(raw["charges"]))
        st.markdown(
            f"""
At this profile the model's BMI slope is about **\\${slope_no:,.0f} per point for
non-smokers** and **\\${slope_yes:,.0f} for smokers** — roughly {slope_yes / slope_no:.0f}x
steeper. The marginal correlation between BMI and cost is only {marginal:.2f}, which is
the trap: it averages a group where BMI barely matters with one where it dominates.
"""
        )
    else:
        st.markdown(
            "The two lines are the same model, evaluated for smoker and non-smoker. "
            "Their slopes differ by the `bmi x smoker` coefficient."
        )

with tab_about:
    st.subheader("The experiment ladder")
    ladder = get_ladder()
    if ladder is not None:
        st.dataframe(
            ladder.drop(columns="key").rename(
                columns={
                    "label": "model",
                    "n_features": "features",
                    "cv_r2": "CV R²",
                    "cv_r2_std": "± SD",
                    "cv_mae": "MAE",
                    "cv_rmse": "RMSE",
                }
            ),
            hide_index=True,
            column_config={
                "CV R²": st.column_config.NumberColumn(format="%.3f"),
                "± SD": st.column_config.NumberColumn(format="%.3f"),
                "MAE": st.column_config.NumberColumn(format="$%d"),
                "RMSE": st.column_config.NumberColumn(format="$%d"),
            },
        )
        by_key = ladder.set_index("key")
        interaction_gain = by_key.loc["ols_bmi_smoker", "cv_r2"] - by_key.loc["ols", "cv_r2"]
        tree_gain = by_key.loc["hist_gbm", "cv_r2"] - by_key.loc["ols_bmi_smoker", "cv_r2"]
        st.caption(
            f"Same 5 folds for every row. The interaction is worth +{interaction_gain:.3f} "
            f"R²; gradient boosting is worth a further +{tree_gain:.3f}."
        )
    else:
        st.info("Run `python -m src.train` to regenerate `reports/results.csv`.")

    st.markdown(
        """
### What this app is

A demonstration of a specification question: does one interaction explain the apparent
non-linearity in this dataset? It does, and a linear model with that term matches
gradient boosting to within 0.004 R².

### What it is not

- **Not causal.** These are observational records. "Smokers pay more" is an association.
- **Not a pricing tool.** The data is very likely simulated, from 2013-era US figures,
  and the held-out error is several thousand dollars.
- **Not complete.** No plan type, no diagnoses, no year — the variables that would
  actually dominate a real cost model.
"""
    )
    st.caption("Source, data card and full write-up: `README.md` in the repository.")
