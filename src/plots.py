"""All figures, generated from the same data and models the report describes.

Matplotlib only: one fewer dependency, and every figure is reproducible from a
script instead of living inside a notebook's memory.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from .data import CATEGORICAL, NUMERIC, ROOT, TARGET

FIG_DIR = ROOT / "reports" / "figures"

NON_SMOKER, SMOKER = "#3B6EA5", "#B5443F"
GREY = "#8C8C8C"
GRID = "#D9D9D9"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#BBBBBB",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _smoker_colors(df: pd.DataFrame) -> list[str]:
    return [SMOKER if s == "yes" else NON_SMOKER for s in df["smoker"]]


# --------------------------------------------------------------------------- #
# 1. Target distribution
# --------------------------------------------------------------------------- #
def plot_target_distribution(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    charges = df[TARGET]

    axes[0].hist(charges, bins=40, color=NON_SMOKER, edgecolor="white", linewidth=0.6)
    axes[0].axvline(charges.mean(), color=SMOKER, lw=1.6, label=f"mean ${charges.mean():,.0f}")
    axes[0].axvline(charges.median(), color="black", lw=1.4, ls="--", label=f"median ${charges.median():,.0f}")
    axes[0].set_title("charges are right-skewed")
    axes[0].set_xlabel("charges (USD)")
    axes[0].set_ylabel("count")
    axes[0].legend(loc="upper right")

    axes[1].hist(np.log1p(charges), bins=40, color=GREY, edgecolor="white", linewidth=0.6)
    axes[1].set_title(
        f"log(1 + charges): skew {charges.skew():.2f} -> "
        f"{np.log1p(charges).skew():.2f}, but the mixture stays"
    )
    axes[1].set_xlabel("log(1 + charges)")

    fig.suptitle(
        f"Target distribution, n = {len(df):,}    "
        "a transform cannot remove a second population",
        y=1.03,
        fontsize=10,
    )
    return _save(fig, "fig01_target_distribution.png")


# --------------------------------------------------------------------------- #
# 2. The money plot: two slopes, not one
# --------------------------------------------------------------------------- #
def plot_charges_vs_bmi(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    annotations = []
    for smoker, mask in [("no", df.smoker == "no"), ("yes", df.smoker == "yes")]:
        subset = df[mask]
        color = SMOKER if smoker == "yes" else NON_SMOKER
        ax.scatter(
            subset["bmi"],
            subset[TARGET],
            s=18,
            alpha=0.5,
            color=color,
            linewidths=0,
            label=f"smoker = {smoker} (n = {len(subset):,})",
        )
        slope, intercept = np.polyfit(subset["bmi"], subset[TARGET], 1)
        xs = np.linspace(df["bmi"].min(), df["bmi"].max(), 50)
        ax.plot(xs, slope * xs + intercept, color=color, lw=2.2)
        annotations.append((smoker, slope, color))

    ax.axvline(30, color=GREY, ls=":", lw=1.2, label="BMI 30 (obesity threshold)")

    text = "\n".join(
        f"smoker = {s:<3}  ${slope:,.0f} per BMI point" for s, slope, _ in annotations
    )
    ax.text(
        0.98,
        0.03,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": GRID},
    )

    ax.set_xlabel("BMI")
    ax.set_ylabel("charges (USD)")
    ax.set_title("One variable, two completely different slopes")
    ax.legend(loc="upper left")
    return _save(fig, "fig02_charges_vs_bmi.png")


# --------------------------------------------------------------------------- #
# 3. Main effect of smoking
# --------------------------------------------------------------------------- #
def plot_charges_by_smoker(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    groups = [df.loc[df.smoker == "no", TARGET], df.loc[df.smoker == "yes", TARGET]]

    bp = ax.boxplot(
        groups,
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "lw": 1.6},
        whiskerprops={"color": "#666666"},
        capprops={"color": "#666666"},
        boxprops={"edgecolor": "#666666"},
    )
    for patch, color in zip(bp["boxes"], [NON_SMOKER, SMOKER]):
        patch.set_facecolor(color)
        patch.set_alpha(0.25)

    rng = np.random.default_rng(0)
    for i, (group, color) in enumerate(zip(groups, [NON_SMOKER, SMOKER]), start=1):
        x = i + rng.normal(0, 0.06, size=len(group))
        ax.scatter(x, group, s=12, alpha=0.45, color=color, linewidths=0, zorder=3)
        ax.annotate(
            f"median ${group.median():,.0f}",
            xy=(i, group.median()),
            xytext=(i + 0.28, group.median()),
            fontsize=8.5,
            va="center",
            color="black",
        )

    ax.set_xticks([1, 2], [f"non-smoker\n(n = {len(groups[0]):,})", f"smoker\n(n = {len(groups[1]):,})"])
    ax.set_ylabel("charges (USD)")
    ax.set_title("Smokers pay ~3.8x more, and the spread is wider too")
    return _save(fig, "fig03_charges_by_smoker.png")


# --------------------------------------------------------------------------- #
# 4. Age: a real main effect, but no slope change
# --------------------------------------------------------------------------- #
def plot_charges_vs_age(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    slopes = {}
    for smoker in ["no", "yes"]:
        subset = df[df.smoker == smoker]
        color = SMOKER if smoker == "yes" else NON_SMOKER
        ax.scatter(subset["age"], subset[TARGET], s=16, alpha=0.45, color=color, linewidths=0, label=f"smoker = {smoker}")
        slope, intercept = np.polyfit(subset["age"], subset[TARGET], 1)
        slopes[smoker] = slope
        xs = np.linspace(df["age"].min(), df["age"].max(), 50)
        ax.plot(xs, slope * xs + intercept, color=color, lw=2.2)

    ax.text(
        0.02,
        0.98,
        f"age slope, smoker=no   ${slopes['no']:,.0f} / year\n"
        f"age slope, smoker=yes  ${slopes['yes']:,.0f} / year",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": GRID},
    )
    ax.set_xlabel("age (years)")
    ax.set_ylabel("charges (USD)")
    ax.set_title("Age shifts the level, not the slope")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.85))
    return _save(fig, "fig04_charges_vs_age.png")


# --------------------------------------------------------------------------- #
# 5. Marginal correlation hides the structure
# --------------------------------------------------------------------------- #
def plot_correlation(df: pd.DataFrame) -> Path:
    cols = NUMERIC + [TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(value) > 0.55 else "black",
            )

    marginal = df["bmi"].corr(df[TARGET])
    by_smoker = {
        s: df.loc[df.smoker == s, "bmi"].corr(df.loc[df.smoker == s, TARGET])
        for s in ["no", "yes"]
    }
    ax.set_title("corr(bmi, charges) looks weak -- and is misleading", pad=34)
    fig.text(
        0.02,
        0.94,
        f"marginal {marginal:.2f}   |   non-smoker {by_smoker['no']:.2f}   |   smoker {by_smoker['yes']:.2f}",
        fontsize=9,
        color="#333333",
    )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    return _save(fig, "fig05_correlation.png")


# --------------------------------------------------------------------------- #
# 6. Balance of the categorical columns
# --------------------------------------------------------------------------- #
def plot_categoricals(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    specs = [
        ("sex", ["female", "male"]),
        ("region", sorted(df["region"].unique())),
        ("children", [0, 1, 2, 3, 4, 5]),
    ]
    for ax, (col, order) in zip(axes, specs):
        counts = df[col].value_counts().reindex(order).fillna(0)
        bars = ax.bar([str(v) for v in order], counts.to_numpy(), color=GREY, edgecolor="white")
        for bar, value in zip(bars, counts.to_numpy()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + counts.max() * 0.02,
                f"{int(value)}",
                ha="center",
                fontsize=8,
            )
        ax.set_title(f"{col}")
        ax.set_ylabel("rows" if col == "sex" else "")
        ax.set_ylim(0, counts.max() * 1.16)
        ax.tick_params(axis="x", rotation=0 if col != "region" else 30)
    fig.suptitle("No category is rare enough to ignore or to over-interpret", y=1.02)
    return _save(fig, "fig06_categorical_balance.png")


# --------------------------------------------------------------------------- #
# 7 + 8. Residual diagnostics, before and after the interaction
# --------------------------------------------------------------------------- #
def _residuals(df: pd.DataFrame, model) -> tuple[np.ndarray, np.ndarray]:
    X = df[NUMERIC + CATEGORICAL]
    pred = model.predict(X)
    return df[TARGET].to_numpy() - pred, pred


def plot_residuals_vs_fitted(df: pd.DataFrame, models: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (key, title) in zip(
        axes,
        [
            ("ols", "OLS without interaction"),
            ("ols_bmi_smoker", "OLS with bmi x smoker"),
        ],
    ):
        resid, fitted = _residuals(df, models[key])
        colors = _smoker_colors(df)
        ax.scatter(fitted, resid, s=14, c=colors, alpha=0.5, linewidths=0)
        ax.axhline(0, color="black", lw=1.1)

        # binned median: shows whether the error has structure, not just spread
        order = np.argsort(fitted)
        bins = np.array_split(order, 24)
        bx = [fitted[b].mean() for b in bins]
        by = [np.median(resid[b]) for b in bins]
        ax.plot(bx, by, color="black", lw=1.8, label="binned median residual")

        corr = np.corrcoef(np.abs(resid), fitted)[0, 1]
        ax.set_title(f"{title}\ncorr(|residual|, fitted) = {corr:.2f}, SD = ${resid.std():,.0f}")
        ax.set_xlabel("fitted charges (USD)")
        ax.grid(True, alpha=0.5)
    axes[0].set_ylabel("residual (USD)")
    axes[0].legend(loc="upper left", fontsize=8)

    handles = [
        plt.Line2D([], [], marker="o", ls="", color=NON_SMOKER, label="non-smoker"),
        plt.Line2D([], [], marker="o", ls="", color=SMOKER, label="smoker"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("The fan-out by smoker is the misspecification, made visible", y=1.02)
    fig.tight_layout()
    return _save(fig, "fig07_residuals_vs_fitted.png")


def plot_residual_distribution(df: pd.DataFrame, models: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharex=True, sharey=True)
    for ax, (key, title) in zip(
        axes,
        [("ols", "OLS without interaction"), ("ols_bmi_smoker", "OLS with bmi x smoker")],
    ):
        resid, _ = _residuals(df, models[key])
        for smoker, color in [("no", NON_SMOKER), ("yes", SMOKER)]:
            mask = (df["smoker"] == smoker).to_numpy()
            ax.hist(
                resid[mask],
                bins=50,
                alpha=0.55,
                color=color,
                label=f"smoker = {smoker}",
                edgecolor="none",
            )
        ax.axvline(0, color="black", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("residual (USD)")
        ax.set_xlim(-25000, 25000)
    axes[0].set_ylabel("count")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Residuals by smoker: two offset curves become one", y=1.02)
    return _save(fig, "fig08_residual_distribution.png")


# --------------------------------------------------------------------------- #
# 9. The ladder
# --------------------------------------------------------------------------- #
def plot_model_comparison(summary: pd.DataFrame) -> Path:
    # The log-target rows are on a different metric scale; they get their own
    # figure (fig11) so they don't visually dominate this one.
    ladder = summary[~summary["log_target"]]
    order = ladder.iloc[::-1]
    colors = order["family"].map({"baseline": GREY, "linear": NON_SMOKER, "tree": "#3F8F5B"})

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.barh(
        order["label"],
        order["cv_r2"],
        xerr=order["cv_r2_std"],
        color=colors,
        height=0.62,
        error_kw={"ecolor": "#333333", "capsize": 3, "lw": 1},
    )
    for y, (value, std) in enumerate(zip(order["cv_r2"], order["cv_r2_std"])):
        ax.text(value + std + 0.015, y, f"{value:.3f}", va="center", fontsize=8.5)

    best = ladder.loc[ladder["cv_r2"].idxmax()]
    ax.axvline(best["cv_r2"], color="#333333", ls=":", lw=1.1)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("cross-validated R2 (dollars), 5 folds, error bars = 1 SD")
    ax.set_title("One interaction closes the gap to gradient boosting")
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig09_model_comparison.png")


# --------------------------------------------------------------------------- #
# 11. The same models scored on two scales
# --------------------------------------------------------------------------- #
def plot_target_transform(summary: pd.DataFrame) -> Path:
    log_rows = summary[summary["log_target"]].iloc[::-1]
    labels = [label.replace("log(charges) OLS", "log OLS") for label in log_rows["label"]]
    positions = np.arange(len(log_rows))

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    height = 0.36
    ax.barh(
        positions + height / 2,
        log_rows["cv_r2_log"],
        height=height,
        color=NON_SMOKER,
        label="R2 on log(1 + charges)",
    )
    ax.barh(
        positions - height / 2,
        log_rows["cv_r2"],
        height=height,
        color=SMOKER,
        label="R2 on dollars",
    )
    for pos, value in zip(positions, log_rows["cv_r2_log"]):
        ax.text(value + 0.01, pos + height / 2, f"{value:.3f}", va="center", fontsize=8.5)
    for pos, value in zip(positions, log_rows["cv_r2"]):
        ax.text(value + 0.01, pos - height / 2, f"{value:.3f}", va="center", fontsize=8.5)

    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("cross-validated R2")
    ax.set_title("A log target looks fine on the log scale and fails on dollars")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8)
    ax.grid(axis="y", visible=False)
    return _save(fig, "fig11_target_transform.png")


# --------------------------------------------------------------------------- #
# 10. Cross-validated predictions of the primary model
# --------------------------------------------------------------------------- #
def plot_actual_vs_predicted(df: pd.DataFrame, model) -> Path:
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET].to_numpy()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pred = cross_val_predict(model, X, y, cv=cv)

    mae = float(np.mean(np.abs(y - pred)))
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(pred, y, s=14, c=_smoker_colors(df), alpha=0.5, linewidths=0)
    lim = [0, max(y.max(), pred.max()) * 1.03]
    ax.plot(lim, lim, color="black", lw=1.1, ls="--", label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted charges (USD, out-of-fold)")
    ax.set_ylabel("actual charges (USD)")
    ax.set_title("OLS with bmi x smoker, 5-fold out-of-fold predictions")
    ax.text(
        0.03,
        0.97,
        f"pooled out-of-fold\nR2 {r2:.3f}\nMAE ${mae:,.0f}\nRMSE ${rmse:,.0f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": GRID},
    )
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "fig10_actual_vs_predicted.png")


def make_all(df: pd.DataFrame, models: dict, summary: pd.DataFrame) -> list[Path]:
    """Build every figure; returns the written paths."""
    paths = [
        plot_target_distribution(df),
        plot_charges_vs_bmi(df),
        plot_charges_by_smoker(df),
        plot_charges_vs_age(df),
        plot_correlation(df),
        plot_categoricals(df),
        plot_residuals_vs_fitted(df, models),
        plot_residual_distribution(df, models),
        plot_model_comparison(summary),
        plot_actual_vs_predicted(df, models["primary"]),
        plot_target_transform(summary),
    ]
    for path in paths:
        print(f"  wrote {path.relative_to(ROOT)}")
    return paths
