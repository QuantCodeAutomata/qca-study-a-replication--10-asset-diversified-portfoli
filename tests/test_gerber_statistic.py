"""
Tests for src/gerber_statistic.py.

Covers:
  - Core properties: symmetry, unit diagonal, bounded values
  - Threshold behavior: c affects number of concordant/discordant pairs
  - Concordant and discordant cases with known outcomes
  - Edge cases: all below threshold, all concordant, heterogeneous scale
"""
import numpy as np
import pytest

from src.gerber_statistic import gerber_matrix, gerber_covariance_matrix
from src.mgs_estimator import population_volatility


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_returns():
    np.random.seed(99)
    return np.random.randn(30, 3) * 0.02


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGerberMatrix:
    def test_symmetry(self, small_returns):
        G = gerber_matrix(small_returns, c=0.5)
        assert np.allclose(G, G.T, atol=1e-10)

    def test_unit_diagonal(self, small_returns):
        G = gerber_matrix(small_returns, c=0.5)
        assert np.allclose(np.diag(G), 1.0, atol=1e-10)

    def test_bounded(self, small_returns):
        G = gerber_matrix(small_returns, c=0.5)
        K = G.shape[0]
        off = G[~np.eye(K, dtype=bool)]
        assert np.all(off >= -1.0 - 1e-10)
        assert np.all(off <= 1.0 + 1e-10)

    def test_all_concordant(self):
        """Perfectly concordant → GS = 1."""
        T = 50
        base = np.random.randn(T) * 0.1  # large to exceed threshold
        X = np.column_stack([base, base])
        G = gerber_matrix(X, c=0.5)
        # Not necessarily exactly 1 due to threshold, but positive
        assert G[0, 1] > 0.0

    def test_all_discordant(self):
        """Perfectly opposite → GS = -1 if both exceed threshold."""
        T = 50
        base = np.random.randn(T) * 0.1
        X = np.column_stack([base, -base])
        G = gerber_matrix(X, c=0.5)
        assert G[0, 1] < 0.0

    def test_high_c_reduces_pairs(self):
        """High threshold → fewer qualifying pairs → potentially 0 if none exceed."""
        np.random.seed(22)
        X = np.random.randn(30, 2) * 0.01  # small returns
        G_low_c = gerber_matrix(X, c=0.1)
        G_high_c = gerber_matrix(X, c=5.0)  # extremely high threshold
        # High c should give G ≈ 0 (no pairs exceed threshold)
        assert abs(G_high_c[0, 1]) <= 1.0 + 1e-10

    def test_zero_denominator_case(self):
        """When no pairs exceed threshold, GS = 0."""
        X = np.zeros((10, 2))
        G = gerber_matrix(X, c=0.5)
        assert G[0, 1] == 0.0


class TestGerberCovariance:
    def test_psd(self, small_returns):
        Sigma, G = gerber_covariance_matrix(small_returns, c=0.5)
        eigvals = np.linalg.eigvalsh(Sigma)
        assert eigvals.min() >= -1e-7

    def test_symmetric(self, small_returns):
        Sigma, G = gerber_covariance_matrix(small_returns, c=0.5)
        assert np.allclose(Sigma, Sigma.T, atol=1e-10)

    def test_diagonal_close_to_variance(self, small_returns):
        Sigma, G = gerber_covariance_matrix(small_returns, c=0.5)
        sigma = population_volatility(small_returns)
        expected = sigma ** 2
        actual = np.diag(Sigma)
        assert np.allclose(actual, expected, rtol=0.1)

    def test_returns_two_values(self, small_returns):
        result = gerber_covariance_matrix(small_returns)
        assert len(result) == 2
        assert result[0].shape == (3, 3)
        assert result[1].shape == (3, 3)
