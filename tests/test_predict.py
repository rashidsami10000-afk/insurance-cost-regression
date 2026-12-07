"""Tests for the prediction helpers that the app and CLI both use."""

import numpy as np
import pandas as pd
import pytest

from src.data import CATEGORICAL, NUMERIC, load
from src.predict import DEFAULT_MODEL, bmi_curve, load_model, predict_cost, predict_many


@pytest.fixture(scope="module")
def df():
    return load()


@pytest.fixture(scope="module")
def model(df):
    """Fit in-memory: the tests must not depend on a previous training run."""
    from src.train import SPECS, build_pipeline

    fitted = build_pipeline(SPECS["ols_bmi_smoker"])
    fitted.fit(df[NUMERIC + CATEGORICAL], df["charges"])
    return fitted


def test_predict_many_matches_single_rows(model, df):
    frame = df[NUMERIC + CATEGORICAL].head(5)
    bulk = predict_many(model, frame)
    single = np.array(
        [
            predict_cost(
                model,
                age=row.age,
                bmi=row.bmi,
                children=row.children,
                sex=row.sex,
                smoker=row.smoker,
                region=row.region,
            )
            for row in frame.itertuples()
        ]
    )
    np.testing.assert_allclose(bulk, single)


def test_predict_many_rejects_missing_columns(model, df):
    with pytest.raises(ValueError, match="missing feature columns"):
        predict_many(model, df[["age", "bmi"]])


def test_bmi_curve_shape_and_columns(model):
    curve = bmi_curve(model, points=25)
    assert len(curve) == 50
    assert set(curve["smoker"]) == {"no", "yes"}
    assert {"bmi", "predicted"} <= set(curve.columns)
    assert np.isfinite(curve["predicted"]).all()


def test_bmi_curve_is_increasing_for_smokers(model):
    curve = bmi_curve(model, points=40)
    smokers = curve[curve.smoker == "yes"]
    assert smokers["predicted"].is_monotonic_increasing


def test_smoker_curve_is_steeper(model):
    curve = bmi_curve(model, points=40)
    slopes = {
        smoker: np.polyfit(group["bmi"], group["predicted"], 1)[0]
        for smoker, group in curve.groupby("smoker")
    }
    assert slopes["yes"] > 10 * slopes["no"]


def test_bmi_curve_respects_profile(model):
    younger = bmi_curve(model, age=25, points=10)
    older = bmi_curve(model, age=60, points=10)
    assert older["predicted"].mean() > younger["predicted"].mean()


def test_saved_artifact_exists(df):
    """The app loads this path; if training has run, it must be usable."""
    if not DEFAULT_MODEL.exists():
        pytest.skip("run `python -m src.train` to create the artifact")
    saved = load_model()
    row = df[NUMERIC + CATEGORICAL].head(1)
    assert np.isfinite(saved.predict(row)[0])
