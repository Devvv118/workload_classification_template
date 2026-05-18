"""
tests/unit/test_features.py

Unit tests for feature_engineering.features
"""

import numpy as np
import pandas as pd
import pytest

from feature_engineering.features import (
    compute_derived_features,
    prepare_feature_vector,
    validate_features,
    RAW_FEATURES,
    DERIVED_FEATURES,
    ALL_FEATURES,
)


SAMPLE_ROW = {
    "iops": 42855.0,
    "throughput_mbps": 147.8,
    "latency_us": 412.24,
    "read_ratio": 0.747,
    "block_size_kb": 4.0,
    "queue_depth": 26,
    "disk_util_pct": 67.62,
}


class TestComputeDerivedFeatures:
    def test_returns_dataframe(self):
        df = pd.DataFrame([SAMPLE_ROW])
        result = compute_derived_features(df)
        assert isinstance(result, pd.DataFrame)

    def test_all_derived_columns_added(self):
        df = pd.DataFrame([SAMPLE_ROW])
        result = compute_derived_features(df)
        for col in DERIVED_FEATURES:
            assert col in result.columns, f"Missing column: {col}"

    def test_original_columns_preserved(self):
        df = pd.DataFrame([SAMPLE_ROW])
        result = compute_derived_features(df)
        for col in RAW_FEATURES:
            assert col in result.columns

    def test_iops_per_queue_depth_correct(self):
        df = pd.DataFrame([SAMPLE_ROW])
        result = compute_derived_features(df)
        expected = SAMPLE_ROW["iops"] / (SAMPLE_ROW["queue_depth"] + 1e-9)
        assert abs(result["iops_per_queue_depth"].iloc[0] - expected) < 0.01

    def test_no_division_by_zero_with_zero_queue_depth(self):
        row = {**SAMPLE_ROW, "queue_depth": 0}
        df = pd.DataFrame([row])
        result = compute_derived_features(df)
        # Should not raise, should produce a finite value
        val = result["iops_per_queue_depth"].iloc[0]
        assert np.isfinite(val)

    def test_read_write_asymmetry_range(self):
        for rr in [0.0, 0.5, 1.0]:
            row = {**SAMPLE_ROW, "read_ratio": rr}
            df = pd.DataFrame([row])
            result = compute_derived_features(df)
            asym = result["read_write_asymmetry"].iloc[0]
            assert 0.0 <= asym <= 0.5, f"Asymmetry out of range for read_ratio={rr}"

    def test_multiple_rows(self):
        rows = [SAMPLE_ROW] * 100
        df = pd.DataFrame(rows)
        result = compute_derived_features(df)
        assert len(result) == 100
        assert result[DERIVED_FEATURES].isnull().sum().sum() == 0


class TestPrepareFeatureVector:
    def test_returns_dict(self):
        result = prepare_feature_vector(SAMPLE_ROW)
        assert isinstance(result, dict)

    def test_all_features_present(self):
        result = prepare_feature_vector(SAMPLE_ROW)
        for feat in ALL_FEATURES:
            assert feat in result, f"Missing feature: {feat}"

    def test_values_are_finite(self):
        result = prepare_feature_vector(SAMPLE_ROW)
        for k, v in result.items():
            assert np.isfinite(v), f"Non-finite value for feature {k}: {v}"


class TestValidateFeatures:
    def test_passes_for_valid_df(self):
        df = pd.DataFrame([SAMPLE_ROW])
        df = compute_derived_features(df)
        issues = validate_features(df, required=ALL_FEATURES)
        assert issues == []

    def test_detects_missing_column(self):
        df = pd.DataFrame([SAMPLE_ROW])
        df = compute_derived_features(df)
        df = df.drop(columns=["iops"])
        issues = validate_features(df, required=ALL_FEATURES)
        assert any("missing" in i for i in issues)

    def test_detects_all_null_column(self):
        df = pd.DataFrame([SAMPLE_ROW])
        df = compute_derived_features(df)
        df["iops"] = np.nan
        issues = validate_features(df, required=ALL_FEATURES)
        assert any("all_null" in i for i in issues)
