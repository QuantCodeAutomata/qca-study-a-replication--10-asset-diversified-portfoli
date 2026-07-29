"""
Tests for src/mgs_estimator.py.

Covers:
  - Core properties: symmetry, unit diagonal, bounded off-diagonal
  - Percentile transform: conventions, ties, edge cases
  - MGS kernel: weight values, Appendix B sanity checks
  - Zero-sign convention
  - Temporal decay: monotonicity, half-life property
  - Multi-signal aggregation: convex combination, properties
  - Covariance conversion: diagonal consistency
  - PSD repair: eigenvalue positivity, unit diagonal preservation
  - Appendix B benchmarks: corner=1.5, diagonal≈1.354, axis≈0.816
"""
import numpy as np
import pytest

from src.mgs_estimator import (
    percentile_transform,
    mgs_kernel_weight,
    mgs_pair,
    mgs_matrix,
    half_life_decay,
    multi_signal_mgs,
    mgs_to_covariance,
    mgs_covariance_matrix,
    population_volatility,
    repair_psd_correlation,
    repair_psd_covariance,
    appendix_b_weight,
    appendix_b_contribution,
    appendix_b_polar,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_returns():
    """Small synthetic return matrix (20x3)."""
    np.random.seed(42)
    return np.random.randn(20, 3) * 0.02


@pytest.fixture
def medium_returns():
    """Medium synthetic return matrix (60x5)."""
    np.random.seed(7)
    return np.random.randn(60, 5) * 0.015


# ---------------------------------------------------------------------------
# Percentile transform tests
# ---------------------------------------------------------------------------

class TestPercentileTransform:
    def test_output_shape(self, small_returns):
        u = percentile_transform(small_returns)
        assert u.shape == small_returns.shape

    def test_range(self, small_returns):
        u = percentile_transform(small_returns)
        assert np.all(u >= -0.5 - 1e-10)
        assert np.all(u <= 0.5 + 1e-10)

    def test_sum_near_zero(self, small_returns):
        """Sum of centered percentile ranks should be near 0."""
        u = percentile_transform(small_returns)
        # sum of ranks 1..T / T - 0.5 * T = (T+1)/2/T - 0.5 ≈ 0
        for k in range(small_returns.shape[1]):
            col_sum = u[:, k].sum()
            assert abs(col_sum) < 1.0, f"Column {k} sum {col_sum} too large"

    def test_ties_average_rank(self):
        """Duplicate values must receive average ranks."""
        X = np.array([[1.0, 2.0], [1.0, 3.0], [2.0, 1.0]])
        u = percentile_transform(X)
        # Column 0: values [1, 1, 2]; ranks [1.5, 1.5, 3]; centered = [0.5, 0.5, 1] / 3 - 0.5
        assert abs(u[0, 0] - u[1, 0]) < 1e-10, "Tied values should get equal centered ranks"

    def test_single_observation(self):
        """Single observation: rank=1, centered=1/1 - 0.5 = 0.5."""
        X = np.array([[3.14, -1.0]])
        u = percentile_transform(X)
        assert np.allclose(u, 0.5), f"Single obs should give u=0.5, got {u}"

    def test_constant_column(self):
        """All equal values → all average ranks tied → same centered value."""
        X = np.ones((10, 2))
        u = percentile_transform(X)
        assert np.allclose(u[:, 0], u[0, 0])
        assert np.allclose(u[:, 1], u[0, 1])


# ---------------------------------------------------------------------------
# MGS kernel weight tests
# ---------------------------------------------------------------------------

class TestMGSKernelWeight:
    def test_positive(self, small_returns):
        u = percentile_transform(small_returns)
        w = mgs_kernel_weight(u[:, 0], u[:, 1])
        assert np.all(w > 0), "Kernel weights must be strictly positive"

    def test_corner_weight(self):
        """Appendix B: w(0.5, 0.5) = 1.5 for n=gamma=1."""
        w = appendix_b_weight(0.5, 0.5, n=1.0, gamma=1.0)
        assert abs(w - 1.5) < 1e-10, f"Corner weight should be 1.5, got {w}"

    def test_corner_weight_n2(self):
        """w(0.5, 0.5) for n=2: denominator=1, same as n=1."""
        w = appendix_b_weight(0.5, 0.5, n=2.0, gamma=1.0)
        # |0.5 - 0.5|^2 = 0, so denominator = 1
        assert abs(w - 1.5) < 1e-10

    def test_gamma_scaling(self):
        """w with gamma=2 should equal w^2 compared to gamma=1."""
        w1 = appendix_b_weight(0.3, 0.2, n=1.0, gamma=1.0)
        w2 = appendix_b_weight(0.3, 0.2, n=1.0, gamma=2.0)
        assert abs(w2 - w1 ** 2) < 1e-10

    def test_symmetry(self):
        """w(u_i, u_j) = w(u_j, u_i)."""
        u_i = np.array([0.1, -0.3, 0.4])
        u_j = np.array([0.2, 0.1, -0.2])
        w_ij = mgs_kernel_weight(u_i, u_j)
        w_ji = mgs_kernel_weight(u_j, u_i)
        assert np.allclose(w_ij, w_ji)

    def test_appendix_b_diagonal(self):
        """Appendix B: w_diag(0.5) = (1 + 0.5/sqrt(2))^1 ≈ 1.354."""
        rho = 0.5
        w_diag = (1.0 + rho / np.sqrt(2.0)) ** 1.0
        result = appendix_b_polar(rho, np.pi / 4, n=1.0, gamma=1.0)
        assert abs(result["w_diag"] - w_diag) < 1e-10
        assert abs(w_diag - 1.3536) < 0.001

    def test_appendix_b_axis(self):
        """Appendix B: w_axis(0.5) = sqrt(1.5) / 1.5 ≈ 0.816 for n=gamma=1."""
        rho = 0.5
        w_axis = (np.sqrt(1.0 + rho) / (1.0 + rho ** 1)) ** 1.0
        result = appendix_b_polar(rho, 0.0, n=1.0, gamma=1.0)
        assert abs(result["w_axis"] - w_axis) < 1e-10
        assert abs(w_axis - 0.8165) < 0.001


# ---------------------------------------------------------------------------
# MGS pair tests
# ---------------------------------------------------------------------------

class TestMGSPair:
    def test_range(self):
        """MGS pair score must be in [-1, 1]."""
        np.random.seed(1)
        for _ in range(20):
            u_i = np.random.uniform(-0.5, 0.5, 30)
            u_j = np.random.uniform(-0.5, 0.5, 30)
            score = mgs_pair(u_i, u_j)
            assert -1.0 - 1e-10 <= score <= 1.0 + 1e-10

    def test_zero_sign_convention(self):
        """sign(0) = 0: zeros contribute to denominator but not numerator."""
        u_i = np.array([0.0, 0.3, -0.4, 0.2, -0.1])
        u_j = np.array([0.2, 0.1, -0.3, 0.0, 0.4])
        w = mgs_kernel_weight(u_i, u_j)
        signs = np.sign(u_i * u_j)

        assert signs[0] == 0.0
        assert signs[3] == 0.0

        expected = np.sum(signs * w) / np.sum(w)
        got = mgs_pair(u_i, u_j)
        assert abs(got - expected) < 1e-10

    def test_all_concordant(self):
        """All same-direction observations → positive MGS score."""
        u_i = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        u_j = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        score = mgs_pair(u_i, u_j)
        assert score > 0.0

    def test_all_discordant(self):
        """All opposite-direction observations → negative MGS score."""
        u_i = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        u_j = -u_i
        score = mgs_pair(u_i, u_j)
        assert score < 0.0

    def test_all_zeros(self):
        """All zeros → denominator positive, numerator = 0 → score = 0."""
        u_i = np.zeros(10)
        u_j = np.zeros(10)
        score = mgs_pair(u_i, u_j)
        assert score == 0.0

    def test_with_decay(self):
        """With decay, recent observations weighted more."""
        T = 20
        u_i = np.linspace(-0.5, 0.5, T)
        u_j = u_i.copy()
        # Uniform
        score_uniform = mgs_pair(u_i, u_j)
        # Decay: recent values (positive) weighted more
        decay = half_life_decay(T, half_life=5)
        score_decayed = mgs_pair(u_i, u_j, decay=decay)
        # Both should be positive (concordant), decayed may be different
        assert score_uniform > 0.0
        assert score_decayed > 0.0


# ---------------------------------------------------------------------------
# MGS matrix tests
# ---------------------------------------------------------------------------

class TestMGSMatrix:
    def test_symmetry(self, medium_returns):
        M = mgs_matrix(medium_returns)
        assert np.allclose(M, M.T, atol=1e-10), "MGS matrix must be symmetric"

    def test_unit_diagonal(self, medium_returns):
        M = mgs_matrix(medium_returns)
        assert np.allclose(np.diag(M), 1.0, atol=1e-10), "Diagonal must be 1.0"

    def test_off_diagonal_bounds(self, medium_returns):
        M = mgs_matrix(medium_returns)
        K = M.shape[0]
        off = M[~np.eye(K, dtype=bool)]
        assert np.all(off >= -1.0 - 1e-10)
        assert np.all(off <= 1.0 + 1e-10)

    def test_shape(self, medium_returns):
        T, K = medium_returns.shape
        M = mgs_matrix(medium_returns)
        assert M.shape == (K, K)

    def test_n_sensitivity(self, medium_returns):
        """Different n values should produce different matrices."""
        M1 = mgs_matrix(medium_returns, n=1)
        M5 = mgs_matrix(medium_returns, n=5)
        assert not np.allclose(M1, M5), "n=1 and n=5 should differ"

    def test_with_decay(self, medium_returns):
        M = mgs_matrix(medium_returns, n=1, gamma=1, half_life=12)
        assert np.allclose(M, M.T, atol=1e-10)
        assert np.allclose(np.diag(M), 1.0, atol=1e-10)

    def test_single_column(self):
        """Single asset: MGS matrix should be [[1.0]]."""
        X = np.random.randn(20, 1)
        M = mgs_matrix(X)
        assert M.shape == (1, 1)
        assert M[0, 0] == 1.0

    def test_extreme_values(self):
        """Should handle extreme outlier values gracefully."""
        X = np.random.randn(30, 4) * 0.01
        X[0, 0] = 100.0  # extreme outlier
        M = mgs_matrix(X)
        assert np.allclose(M, M.T, atol=1e-10)
        assert np.allclose(np.diag(M), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Temporal decay tests
# ---------------------------------------------------------------------------

class TestHalfLifeDecay:
    def test_monotone_increasing(self):
        d = half_life_decay(20, half_life=5)
        assert np.all(np.diff(d) > 0), "Decay must be monotone increasing"

    def test_most_recent_is_one(self):
        d = half_life_decay(20, half_life=5)
        assert abs(d[-1] - 1.0) < 1e-10

    def test_half_life_property(self):
        h = 6
        T = 24
        d = half_life_decay(T, half_life=h)
        ratio = d[-1] / d[-1 - h]
        assert abs(ratio - 2.0) < 0.01

    def test_length(self):
        d = half_life_decay(15, half_life=3)
        assert len(d) == 15

    def test_half_life_one(self):
        """Half-life of 1 → each period halves."""
        d = half_life_decay(10, half_life=1)
        ratio = d[-1] / d[-2]
        assert abs(ratio - 2.0) < 0.01


# ---------------------------------------------------------------------------
# Multi-signal MGS tests
# ---------------------------------------------------------------------------

class TestMultiSignalMGS:
    def test_convex_combination_properties(self):
        np.random.seed(2)
        T, K = 40, 4
        X1 = np.random.randn(T, K)
        X2 = np.random.randn(T, K)
        M = multi_signal_mgs(
            signal_dict={"a": X1, "b": X2},
            alpha_dict={"a": 0.5, "b": 0.5},
        )
        assert np.allclose(M, M.T, atol=1e-10)
        assert np.allclose(np.diag(M), 1.0, atol=1e-10)
        off = M[~np.eye(K, dtype=bool)]
        assert np.all(off >= -1.0 - 1e-10) and np.all(off <= 1.0 + 1e-10)

    def test_weights_sum_to_one(self):
        with pytest.raises(AssertionError):
            multi_signal_mgs(
                signal_dict={"a": np.random.randn(10, 2)},
                alpha_dict={"a": 0.7},  # doesn't sum to 1
            )

    def test_single_signal_equals_mgs_matrix(self):
        np.random.seed(3)
        X = np.random.randn(30, 4)
        M1 = mgs_matrix(X, n=1, gamma=1)
        M2 = multi_signal_mgs({"ret": X}, {"ret": 1.0})
        assert np.allclose(M1, M2, atol=1e-10)


# ---------------------------------------------------------------------------
# Covariance conversion tests
# ---------------------------------------------------------------------------

class TestCovarianceConversion:
    def test_diagonal_equals_population_variance(self, medium_returns):
        Sigma, M = mgs_covariance_matrix(medium_returns)
        sigma = population_volatility(medium_returns)
        expected_diag = sigma ** 2
        actual_diag = np.diag(Sigma)
        # Allow slight tolerance due to PSD repair
        assert np.allclose(actual_diag, expected_diag, rtol=0.05), (
            f"Diagonal mismatch:\nexpected: {expected_diag}\nactual:   {actual_diag}"
        )

    def test_covariance_psd(self, medium_returns):
        Sigma, M = mgs_covariance_matrix(medium_returns)
        eigvals = np.linalg.eigvalsh(Sigma)
        assert eigvals.min() >= -1e-7, f"Covariance not PSD: min eigenvalue {eigvals.min()}"

    def test_covariance_symmetric(self, medium_returns):
        Sigma, M = mgs_covariance_matrix(medium_returns)
        assert np.allclose(Sigma, Sigma.T, atol=1e-10)

    def test_population_volatility(self):
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        sigma = population_volatility(X)
        # Manual: col 0 = [1,3,5], mean=3, var=(4+0+4)/3=8/3
        expected_0 = np.sqrt((4 + 0 + 4) / 3)
        assert abs(sigma[0] - expected_0) < 1e-10


# ---------------------------------------------------------------------------
# PSD repair tests
# ---------------------------------------------------------------------------

class TestPSDRepair:
    def test_repairs_negative_eigenvalues(self):
        """Manually create a near-singular matrix and verify repair."""
        K = 5
        M = np.ones((K, K)) * 0.99
        np.fill_diagonal(M, 1.0)
        # This is almost rank-1 and may be near-singular
        M_rep = repair_psd_correlation(M)
        eigvals = np.linalg.eigvalsh(M_rep)
        assert eigvals.min() >= -1e-7

    def test_preserves_unit_diagonal(self):
        K = 4
        M = np.array([[1, 0.9, 0.8, 0.7],
                      [0.9, 1, 0.85, 0.75],
                      [0.8, 0.85, 1, 0.8],
                      [0.7, 0.75, 0.8, 1.0]])
        M_rep = repair_psd_correlation(M)
        assert np.allclose(np.diag(M_rep), 1.0, atol=1e-8)

    def test_symmetry_preserved(self):
        M = np.array([[1.0, 0.95], [0.95, 1.0]])
        M_rep = repair_psd_correlation(M)
        assert np.allclose(M_rep, M_rep.T, atol=1e-10)

    def test_already_psd_unchanged(self):
        """A well-conditioned PD matrix should not change much."""
        M = np.array([[1.0, 0.3], [0.3, 1.0]])
        M_rep = repair_psd_correlation(M)
        assert np.allclose(M, M_rep, atol=1e-8)


# ---------------------------------------------------------------------------
# Appendix B benchmark tests
# ---------------------------------------------------------------------------

class TestAppendixBBenchmarks:
    def test_corner_weight_1_5(self):
        """Paper: w(0.5, 0.5) = 1.5 for n=gamma=1."""
        w = appendix_b_weight(0.5, 0.5, n=1.0, gamma=1.0)
        assert abs(w - 1.5) < 1e-10, f"Expected 1.5, got {w}"

    def test_corner_weight_opposite(self):
        """w(-0.5, -0.5) = 1.5 (symmetric in absolute values)."""
        w = appendix_b_weight(-0.5, -0.5, n=1.0, gamma=1.0)
        assert abs(w - 1.5) < 1e-10

    def test_diagonal_weight_approx_1354(self):
        """Paper: w_diag(0.5) ≈ 1.354 for gamma=1."""
        result = appendix_b_polar(0.5, np.pi / 4, n=1.0, gamma=1.0)
        assert abs(result["w_diag"] - 1.3536) < 0.001

    def test_axis_weight_approx_0816(self):
        """Paper: w_axis(0.5) ≈ 0.816 for n=gamma=1."""
        result = appendix_b_polar(0.5, 0.0, n=1.0, gamma=1.0)
        assert abs(result["w_axis"] - 0.8165) < 0.001

    def test_contribution_at_corner(self):
        """c(0.5, 0.5) = sign(0.5 * 0.5) * 1.5 = 1.5."""
        c = appendix_b_contribution(0.5, 0.5, n=1.0, gamma=1.0)
        assert abs(c - 1.5) < 1e-10

    def test_contribution_at_off_diagonal_corner(self):
        """c(0.5, -0.5): sign = -1, weight = 1.5, contribution = -1.5."""
        c = appendix_b_contribution(0.5, -0.5, n=1.0, gamma=1.0)
        assert abs(c - (-1.5)) < 1e-10

    def test_contribution_at_zero(self):
        """c(0, 0.3): sign(0 * 0.3) = 0 → contribution = 0."""
        c = appendix_b_contribution(0.0, 0.3)
        assert c == 0.0

    def test_weight_symmetric_in_absolute_values(self):
        """w(u_i, u_j) depends only on |u_i|, |u_j|."""
        w1 = appendix_b_weight(0.3, -0.2, n=1.0, gamma=1.0)
        w2 = appendix_b_weight(-0.3, 0.2, n=1.0, gamma=1.0)
        w3 = appendix_b_weight(0.3, 0.2, n=1.0, gamma=1.0)
        assert abs(w1 - w2) < 1e-10
        assert abs(w1 - w3) < 1e-10


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_very_short_window(self):
        """T=3, K=2: should still compute without error."""
        X = np.array([[0.01, -0.02], [0.02, 0.01], [-0.01, 0.03]])
        M = mgs_matrix(X)
        assert M.shape == (2, 2)
        assert np.allclose(np.diag(M), 1.0)

    def test_large_matrix(self):
        """K=30 assets: verify properties hold."""
        np.random.seed(88)
        X = np.random.randn(100, 30) * 0.02
        M = mgs_matrix(X)
        assert np.allclose(M, M.T, atol=1e-10)
        assert np.allclose(np.diag(M), 1.0, atol=1e-10)

    def test_identical_assets(self):
        """Perfectly correlated assets → MGS score close to 1 (not exactly 1).

        Under the paper's sign(0)=0 convention, the median observation has
        u_s = rank/T - 0.5 = 0 when T is even (e.g. T=30, rank 15 → u=0).
        That observation contributes to the denominator but not the numerator,
        so the maximum attainable score is (total_weight - zero_weight) /
        total_weight < 1.  For T=30 with n=gamma=1 the score is ≈ 0.973.
        We verify the score is strongly positive rather than exactly 1.
        """
        np.random.seed(5)
        col = np.random.randn(30)
        X = np.column_stack([col, col])
        M = mgs_matrix(X)
        assert M[0, 1] > 0.95  # strongly positive, but not exactly 1 due to sign(0)=0

    def test_negatively_correlated_assets(self):
        """Perfectly anti-correlated → MGS score ≈ -1."""
        np.random.seed(5)
        col = np.random.randn(30)
        X = np.column_stack([col, -col])
        M = mgs_matrix(X)
        assert M[0, 1] < -0.5  # strong negative relationship
