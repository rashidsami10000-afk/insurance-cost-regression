"""Tests for the interaction features."""

import numpy as np
import pandas as pd
import pytest

from src.features import INTERACTION_COLUMNS, add_interactions, check_columns, model_frame


@pytest.fixture
def tiny():
    return pd.DataFrame(
        {
            "age": [40, 40],
            "bmi": [30.0, 30.0],
            "children": [1, 1],
            "sex": ["female", "male"],
            "smoker": ["no", "yes"],
            "region": ["southwest", "northwest"],
            "charges": [1000.0, 2000.0],
        }
    )


def test_interaction_is_zero_for_non_smoker(tiny):
    out = add_interactions(tiny)
    assert out.loc[0, "bmi_smoker"] == 0.0
    assert out.loc[0, "age_smoker"] == 0.0


def test_interaction_equals_base_for_smoker(tiny):
    out = add_interactions(tiny)
    assert out.loc[1, "bmi_smoker"] == pytest.approx(30.0)
    assert out.loc[1, "age_smoker"] == pytest.approx(40.0)


def test_does_not_mutate_input(tiny):
    before = tiny.copy()
    add_interactions(tiny)
    pd.testing.assert_frame_equal(tiny, before)


def test_idempotent(tiny):
    once = add_interactions(tiny)
    twice = add_interactions(once)
    pd.testing.assert_frame_equal(once, twice)


def test_only_requested_interactions(tiny):
    out = add_interactions(tiny, interactions=("bmi_smoker",))
    assert "bmi_smoker" in out.columns
    assert "age_smoker" not in out.columns


def test_unknown_interaction_raises(tiny):
    with pytest.raises(KeyError):
        add_interactions(tiny, interactions=("nope",))


def test_model_frame_excludes_target_and_has_expected_columns(tiny):
    frame = model_frame(tiny, with_interactions=True)
    assert "charges" not in frame.columns
    for col in INTERACTION_COLUMNS:
        assert col in frame.columns
    assert len(frame) == len(tiny)


def test_model_frame_without_interactions(tiny):
    frame = model_frame(tiny, with_interactions=False)
    assert "bmi_smoker" not in frame.columns


def test_interactions_are_finite(tiny):
    out = add_interactions(tiny)
    assert np.isfinite(out[INTERACTION_COLUMNS].to_numpy()).all()


def test_missing_columns_are_reported(tiny):
    with pytest.raises(ValueError, match="missing feature columns"):
        check_columns(tiny.drop(columns=["bmi"]))
