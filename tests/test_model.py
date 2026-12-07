"""Tests for the model pipeline and the prediction API.

These are the only "does it work" tests worth having: the pipeline must accept
raw columns, survive a save/load round-trip, and beat the baseline it claims to
beat.
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, cross_val_score

from src.data import CATEGORICAL, NUMERIC, TARGET, load
from src.predict import predict_cost
from src.train import SPECS, build_pipeline


@pytest.fixture(scope="module")
def df():
    return load()


@pytest.fixture(scope="module")
def features(df):
    return df[NUMERIC + CATEGORICAL]


@pytest.fixture(scope="module")
def interaction_model(df):
    model = build_pipeline(SPECS["ols_bmi_smoker"])
    model.fit(df[NUMERIC + CATEGORICAL], df[TARGET])
    return model


def test_predictions_are_finite_and_positive(interaction_model, features):
    pred = interaction_model.predict(features)
    assert pred.shape == (len(features),)
    assert np.isfinite(pred).all()
    assert (pred > 0).all()


def test_pipeline_takes_raw_columns_only(interaction_model, features):
    """No bmi_smoker column supplied: the pipeline must create it itself."""
    assert "bmi_smoker" not in features.columns
    pred = interaction_model.predict(features.head(5))
    assert len(pred) == 5


def test_roundtrip_preserves_predictions(interaction_model, features, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(interaction_model, path)
    reloaded = joblib.load(path)
    np.testing.assert_allclose(
        reloaded.predict(features), interaction_model.predict(features)
    )


def test_unseen_category_does_not_crash(interaction_model):
    row = pd.DataFrame(
        [{"age": 30, "bmi": 25.0, "children": 0, "sex": "male", "smoker": "no", "region": "central"}]
    )
    with pytest.warns(UserWarning, match="unknown categories"):
        prediction = interaction_model.predict(row)
    assert np.isfinite(prediction[0])


def test_interaction_beats_no_interaction(df, features):
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    y = df[TARGET]
    plain = cross_val_score(build_pipeline(SPECS["ols"]), features, y, cv=cv, scoring="r2")
    with_interaction = cross_val_score(
        build_pipeline(SPECS["ols_bmi_smoker"]), features, y, cv=cv, scoring="r2"
    )
    assert with_interaction.mean() > plain.mean() + 0.05


def test_beats_mean_predictor(df, features):
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    y = df[TARGET]
    baseline = cross_val_score(
        build_pipeline(SPECS["baseline_mean"]), features, y, cv=cv, scoring="r2"
    ).mean()
    model = cross_val_score(
        build_pipeline(SPECS["ols_bmi_smoker"]), features, y, cv=cv, scoring="r2"
    ).mean()
    assert baseline < 0.05
    assert model > 0.7


def test_smoking_raises_the_prediction(interaction_model):
    common = dict(age=35, bmi=31.0, children=2, sex="female", region="southeast")
    non_smoker = predict_cost(interaction_model, smoker="no", **common)
    smoker = predict_cost(interaction_model, smoker="yes", **common)
    assert smoker > non_smoker + 10_000


def test_bmi_matters_more_for_smokers(interaction_model):
    base = dict(age=35, children=1, sex="male", region="northwest")
    low_bmi = dict(base, bmi=22.0)
    high_bmi = dict(base, bmi=38.0)

    smoker_gap = predict_cost(interaction_model, smoker="yes", **high_bmi) - predict_cost(
        interaction_model, smoker="yes", **low_bmi
    )
    non_smoker_gap = predict_cost(interaction_model, smoker="no", **high_bmi) - predict_cost(
        interaction_model, smoker="no", **low_bmi
    )
    assert smoker_gap > 10 * non_smoker_gap


def test_invalid_smoker_rejected(interaction_model):
    with pytest.raises(ValueError, match="smoker must be"):
        predict_cost(
            interaction_model,
            age=30,
            bmi=25.0,
            children=0,
            smoker="maybe",
        )
