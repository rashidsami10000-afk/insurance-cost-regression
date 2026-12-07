"""Tests for loading and cleaning."""

import pandas as pd
import pytest

from src.data import CATEGORICAL, EXPECTED_COLUMNS, NUMERIC, TARGET, clean, load, load_raw


@pytest.fixture(scope="module")
def df():
    return load()


def test_raw_shape_matches_source():
    raw = load_raw()
    assert raw.shape == (1338, 7)
    assert list(raw.columns) == EXPECTED_COLUMNS


def test_duplicate_is_dropped():
    raw = load_raw()
    assert raw.duplicated().sum() == 1
    assert len(clean(raw)) == 1337


def test_clean_is_idempotent():
    df = load()
    assert len(clean(df)) == len(df)


def test_no_missing_values(df):
    assert df.isna().sum().sum() == 0


def test_target_is_positive(df):
    assert (df[TARGET] > 0).all()


def test_column_groups_are_disjoint_and_cover_features(df):
    assert set(NUMERIC).isdisjoint(CATEGORICAL)
    assert set(NUMERIC + CATEGORICAL + [TARGET]) == set(df.columns)


def test_category_values(df):
    assert set(df["smoker"]) == {"yes", "no"}
    assert set(df["sex"]) == {"female", "male"}
    assert df["region"].nunique() == 4


def test_ranges_are_plausible(df):
    assert df["age"].between(18, 64).all()
    assert df["bmi"].between(10, 70).all()
    assert df["children"].between(0, 5).all()


def test_clean_rejects_negative_target(df):
    broken = df.copy()
    broken.loc[0, TARGET] = -1.0
    with pytest.raises(ValueError, match="strictly positive"):
        clean(broken)


def test_index_is_reset(df):
    assert isinstance(df.index, pd.RangeIndex)
