"""
Tests for exp/exp4_statistical_analysis.py.

Covers:
  - Wilcoxon signed-rank test implementation
  - p-value bounds (0 <= p <= 1)
  - One-sided direction (positive differences should yield small p-values)
  - Alignment on common dates
  - Edge cases: few observations, all-zero differences
"""
import numpy as np
import pandas as pd
import pytest

from exp.exp4_statistical_analysis import (
    wilcoxon_one_sided,
    run_wilcoxon_tests,
    generate_synthetic_study_returns,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def aligned_series():
    """Two aligned monthly return series with focal > comparator."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2010-01-31", periods=n, freq="ME")
    comparator = pd.Series(np.random.randn(n) * 0.01, index=dates)
    focal = comparator + 0.005  # focal always better
    return focal, comparator


@pytest.fixture
def synthetic_returns():
    return generate_synthetic_study_returns(n_months=120, seed=99)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestWilcoxonOneSided:
    def test_p_value_in_range(self, aligned_series):
        focal, comparator = aligned_series
        result = wilcoxon_one_sided(focal, comparator)
        p = result["p_value"]
        assert 0.0 <= p <= 1.0, f"p-value out of [0,1]: {p}"

    def test_positive_differences_small_p(self, aligned_series):
        """Consistently positive differences should give small p-value."""
        focal, comparator = aligned_series
        result = wilcoxon_one_sided(focal, comparator)
        assert result["p_value"] < 0.05, f"Expected small p-value for dominant focal, got {result['p_value']}"

    def test_negative_differences_large_p(self, aligned_series):
        """Focal worse than comparator → large p-value for H1 > 0."""
        focal, comparator = aligned_series
        result = wilcoxon_one_sided(comparator, focal)  # swap
        assert result["p_value"] > 0.5, f"Expected large p-value, got {result['p_value']}"

    def test_n_obs_correct(self, aligned_series):
        focal, comparator = aligned_series
        result = wilcoxon_one_sided(focal, comparator)
        assert result["n_obs"] == len(focal)

    def test_mean_diff_positive(self, aligned_series):
        focal, comparator = aligned_series
        result = wilcoxon_one_sided(focal, comparator)
        assert result["mean_diff"] > 0.0

    def test_insufficient_observations(self):
        """Fewer than 5 common observations → NaN p-value."""
        dates = pd.date_range("2010-01-31", periods=3, freq="ME")
        focal = pd.Series([0.01, 0.02, 0.03], index=dates)
        comp = pd.Series([0.005, 0.015, 0.025], index=dates)
        result = wilcoxon_one_sided(focal, comp)
        assert np.isnan(result["p_value"])

    def test_non_overlapping_dates(self):
        """No common dates → zero observations, NaN p-value."""
        dates1 = pd.date_range("2010-01-31", periods=10, freq="ME")
        dates2 = pd.date_range("2020-01-31", periods=10, freq="ME")
        focal = pd.Series(np.random.randn(10), index=dates1)
        comp = pd.Series(np.random.randn(10), index=dates2)
        result = wilcoxon_one_sided(focal, comp)
        assert result["n_obs"] == 0
        assert np.isnan(result["p_value"])

    def test_partial_overlap(self):
        """Only overlapping dates used."""
        dates_a = pd.date_range("2010-01-31", periods=20, freq="ME")
        dates_b = pd.date_range("2010-06-30", periods=20, freq="ME")
        focal = pd.Series(np.random.randn(20) * 0.01 + 0.005, index=dates_a)
        comp = pd.Series(np.random.randn(20) * 0.01, index=dates_b)
        result = wilcoxon_one_sided(focal, comp)
        common = dates_a.intersection(dates_b)
        assert result["n_obs"] == len(common) or result["n_obs"] <= len(common)


class TestRunWilcoxonTests:
    def test_output_shape(self, synthetic_returns):
        sigma_targets = [0.03, 0.06, 0.09, 0.12, 0.15]
        df = run_wilcoxon_tests(
            monthly_returns_df=synthetic_returns,
            focal_method="MGS",
            comparators=["GS", "HC"],
            sigma_targets=sigma_targets,
        )
        assert len(df) == 2 * len(sigma_targets)

    def test_columns_present(self, synthetic_returns):
        df = run_wilcoxon_tests(
            monthly_returns_df=synthetic_returns,
            focal_method="MGS",
            comparators=["GS"],
            sigma_targets=[0.09],
        )
        assert "p_value" in df.columns
        assert "n_obs" in df.columns
        assert "mean_diff" in df.columns
        assert "comparator" in df.columns

    def test_p_values_in_range(self, synthetic_returns):
        df = run_wilcoxon_tests(
            monthly_returns_df=synthetic_returns,
            focal_method="MGS",
            comparators=["GS", "HC"],
            sigma_targets=[0.06, 0.09, 0.12],
        )
        valid_p = df["p_value"].dropna()
        assert np.all(valid_p >= 0.0)
        assert np.all(valid_p <= 1.0)

    def test_missing_column_graceful(self):
        """Missing strategy columns → NaN p-value, no exception."""
        df = pd.DataFrame({
            "MGS_σ06": np.random.randn(50) * 0.01,
        }, index=pd.date_range("2010-01-31", periods=50, freq="ME"))
        result = run_wilcoxon_tests(
            monthly_returns_df=df,
            focal_method="MGS",
            comparators=["NONEXISTENT"],
            sigma_targets=[0.06],
        )
        assert len(result) == 1
        assert result["n_obs"].iloc[0] == 0


class TestGenerateSyntheticStudyReturns:
    def test_shape(self):
        df = generate_synthetic_study_returns(n_months=60)
        assert df.shape[0] == 60

    def test_columns(self):
        df = generate_synthetic_study_returns(n_months=60)
        assert "MGS_σ09" in df.columns
        assert "GS_σ06" in df.columns

    def test_mgs_outperforms(self):
        """By construction, MGS should outperform GS on average."""
        df = generate_synthetic_study_returns(n_months=200, seed=42)
        mgs_mean = df["MGS_σ09"].mean()
        gs_mean = df["GS_σ09"].mean()
        assert mgs_mean > gs_mean
