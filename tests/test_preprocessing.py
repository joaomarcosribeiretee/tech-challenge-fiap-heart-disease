# -*- coding: utf-8 -*-
"""Testes unitários — src/preprocessing.py."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    clean_data,
    correlation_with_target,
    split_data,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def raw_sample() -> pd.DataFrame:
    """Dataset mínimo com 200 linhas únicas para que o split funcione."""
    rng = np.random.default_rng(42)
    n = 200
    rows = {
        "age":      rng.integers(30, 75, n).astype(str),
        "sex":      rng.integers(0, 2, n).astype(str),
        "cp":       rng.integers(0, 4, n).astype(str),
        "trestbps": rng.integers(90, 180, n).astype(str),
        "chol":     rng.integers(150, 400, n).astype(str),
        "fbs":      rng.integers(0, 2, n).astype(str),
        "restecg":  rng.integers(0, 3, n).astype(str),
        "thalach":  rng.integers(80, 200, n).astype(str),
        "exang":    rng.integers(0, 2, n).astype(str),
        "oldpeak":  rng.uniform(0, 6, n).round(1),
        "slope":    rng.integers(0, 3, n).astype(str),
        "ca":       rng.integers(0, 4, n).astype(str),
        "thal":     rng.integers(1, 4, n).astype(str),
        "target":   rng.integers(0, 2, n),
    }
    df = pd.DataFrame(rows)
    # Insere alguns '?' para testar o tratamento de ausentes
    for col in ("trestbps", "chol", "ca"):
        df.loc[rng.integers(0, n, 5), col] = "?"
    return df


@pytest.fixture
def clean_sample(raw_sample) -> pd.DataFrame:
    return clean_data(raw_sample)


# ── clean_data ─────────────────────────────────────────────────────────────────

class TestCleanData:
    def test_duplicates_removed(self):
        df_dup = pd.DataFrame([
            {"age": 50, "sex": 1, "cp": 1, "trestbps": "120", "chol": "200",
             "fbs": "0", "restecg": "0", "thalach": "150", "exang": "0",
             "oldpeak": 1.0, "slope": "1", "ca": "0", "thal": "2", "target": 1},
        ] * 10)
        assert len(clean_data(df_dup)) == 1

    def test_target_is_integer(self, clean_sample):
        assert clean_sample[TARGET_COLUMN].dtype in (int, np.int64, np.int32)

    def test_target_only_binary(self, clean_sample):
        assert set(clean_sample[TARGET_COLUMN].unique()).issubset({0, 1})

    def test_domain_invalid_codes_become_nan(self):
        df = pd.DataFrame([{
            "age": 50, "sex": 9, "cp": 1, "trestbps": "120", "chol": "200",
            "fbs": "0", "restecg": "0", "thalach": "150", "exang": "0",
            "oldpeak": 1.0, "slope": "1", "ca": "0", "thal": "2", "target": 1,
        }])
        assert clean_data(df)["sex"].isna().all()

    def test_physical_bounds_enforced(self):
        df = pd.DataFrame([{
            "age": 200, "sex": 1, "cp": 1, "trestbps": "120", "chol": "200",
            "fbs": "0", "restecg": "0", "thalach": "150", "exang": "0",
            "oldpeak": 1.0, "slope": "1", "ca": "0", "thal": "2", "target": 1,
        }])
        assert clean_data(df)["age"].isna().all()

    def test_rows_without_target_dropped(self):
        df = pd.DataFrame([{
            "age": 50, "sex": 1, "cp": 1, "trestbps": "120", "chol": "200",
            "fbs": "0", "restecg": "0", "thalach": "150", "exang": "0",
            "oldpeak": 1.0, "slope": "1", "ca": "0", "thal": "2", "target": "?",
        }])
        assert len(clean_data(df)) == 0

    def test_question_marks_handled(self, raw_sample):
        clean = clean_data(raw_sample)
        # sem '?' remanescente em nenhuma coluna string
        for col in clean.select_dtypes(include="object").columns:
            assert (clean[col] == "?").sum() == 0


# ── split_data ─────────────────────────────────────────────────────────────────

class TestSplitData:
    def test_proportions_approx(self, clean_sample):
        splits = split_data(clean_sample)
        n = len(clean_sample)
        assert abs(len(splits["X_train"]) / n - 0.70) < 0.05
        assert abs(len(splits["X_val"]) / n - 0.15) < 0.05
        assert abs(len(splits["X_test"]) / n - 0.15) < 0.05

    def test_no_overlap_between_splits(self, clean_sample):
        splits = split_data(clean_sample)
        train_idx = set(splits["X_train"].index)
        val_idx   = set(splits["X_val"].index)
        test_idx  = set(splits["X_test"].index)
        assert train_idx & val_idx  == set()
        assert train_idx & test_idx == set()
        assert val_idx   & test_idx == set()

    def test_stratification_preserves_ratio(self, clean_sample):
        splits = split_data(clean_sample)
        global_ratio = clean_sample[TARGET_COLUMN].mean()
        for key in ("y_train", "y_val", "y_test"):
            assert abs(splits[key].mean() - global_ratio) < 0.10

    def test_missing_target_raises(self, clean_sample):
        with pytest.raises(ValueError):
            split_data(clean_sample, target_column="nonexistent")


# ── build_preprocessor ────────────────────────────────────────────────────────

class TestBuildPreprocessor:
    def test_output_no_nan(self, clean_sample):
        splits = split_data(clean_sample)
        pre = build_preprocessor()
        pre.fit(splits["X_train"])
        X_t = pre.transform(splits["X_val"])
        assert not np.isnan(X_t).any()

    def test_ohe_expands_columns(self, clean_sample):
        splits = split_data(clean_sample)
        pre = build_preprocessor()
        pre.fit(splits["X_train"])
        X_t = pre.transform(splits["X_val"])
        assert X_t.shape[1] > len(NUMERIC_FEATURES)

    def test_fit_only_on_train(self, clean_sample):
        splits = split_data(clean_sample)
        pre = build_preprocessor()
        pre.fit(splits["X_train"])
        scaler = pre.named_transformers_["num"].named_steps["scaler"]
        assert all(not np.isnan(m) for m in scaler.mean_)


# ── correlation_with_target ───────────────────────────────────────────────────

class TestCorrelationWithTarget:
    def test_returns_series(self, clean_sample):
        assert isinstance(correlation_with_target(clean_sample), pd.Series)

    def test_target_not_in_result(self, clean_sample):
        assert TARGET_COLUMN not in correlation_with_target(clean_sample).index

    def test_values_in_range(self, clean_sample):
        corr = correlation_with_target(clean_sample).dropna()
        assert (corr.abs() <= 1.0 + 1e-9).all()
