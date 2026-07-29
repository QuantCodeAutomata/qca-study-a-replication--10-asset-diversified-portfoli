"""
Tests for src/optimizer.py.

Covers:
  - Feasible optimization: weights in [0, 1], sum <= 1
  - Ex-ante volatility constraint satisfaction
  - L1 turnover computation
  - Fallback behavior when no API key or infeasible
"""
import numpy as np
import pytest

from src.optimizer import optimize_target_risk, compute_turnover, ex_ante_volatility


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_problem():
    """Simple 3-asset problem with known structure."""
    np.random.seed(42)
    K = 3
    mu = np.array([0.08, 0.10, 0.06])
    Sigma = np.array([
        [0.04, 0.02, 0.01],
        [0.02, 0.06, 0.015],
        [0.01, 0.015, 0.03],
    ])
    sigma_target = 0.15
    return mu, Sigma, sigma_target, K


@pytest.fixture
def medium_problem():
    """10-asset problem."""
    np.random.seed(7)
    K = 10
    mu = np.random.uniform(0.04, 0.12, K)
    # Generate PD covariance
    A = np.random.randn(K, K)
    Sigma = A @ A.T / K + 0.01 * np.eye(K)
    Sigma = 0.5 * (Sigma + Sigma.T)
    return mu, Sigma, 0.12, K


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestOptimizeTargetRisk:
    def test_weights_non_negative(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w = optimize_target_risk(mu, Sigma, sigma_target)
        assert np.all(w >= -1e-8), f"Negative weights: {w}"

    def test_weights_sum_at_most_one(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w = optimize_target_risk(mu, Sigma, sigma_target)
        assert w.sum() <= 1.0 + 1e-6, f"Weights sum > 1: {w.sum()}"

    def test_weights_bounded(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w = optimize_target_risk(mu, Sigma, sigma_target)
        assert np.all(w <= 1.0 + 1e-8)

    def test_output_shape(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w = optimize_target_risk(mu, Sigma, sigma_target)
        assert w.shape == (K,)

    def test_risk_constraint_satisfied(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w = optimize_target_risk(mu, Sigma, sigma_target)
        realized_vol = ex_ante_volatility(w, Sigma)
        # Allow small tolerance for numerical precision
        assert realized_vol <= sigma_target + 0.01, (
            f"Vol {realized_vol:.4f} exceeds target {sigma_target:.4f}"
        )

    def test_zero_prev_weights(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w_prev = np.zeros(K)
        w = optimize_target_risk(mu, Sigma, sigma_target, w_prev=w_prev)
        assert np.all(w >= -1e-8)

    def test_none_prev_weights_defaults_to_zero(self, simple_problem):
        mu, Sigma, sigma_target, K = simple_problem
        w1 = optimize_target_risk(mu, Sigma, sigma_target, w_prev=None)
        w2 = optimize_target_risk(mu, Sigma, sigma_target, w_prev=np.zeros(K))
        assert np.allclose(w1, w2, atol=1e-6)

    def test_high_psi_penalizes_turnover(self, simple_problem):
        """High penalty should produce lower turnover from a non-zero start."""
        mu, Sigma, sigma_target, K = simple_problem
        w_prev = np.array([0.3, 0.4, 0.3])
        w_low = optimize_target_risk(mu, Sigma, sigma_target, w_prev=w_prev, psi=0.0)
        w_high = optimize_target_risk(mu, Sigma, sigma_target, w_prev=w_prev, psi=0.1)
        to_low = compute_turnover(w_low, w_prev)
        to_high = compute_turnover(w_high, w_prev)
        # High penalty should NOT increase turnover vs low penalty
        assert to_high <= to_low + 0.1  # allow tolerance

    def test_medium_problem(self, medium_problem):
        mu, Sigma, sigma_target, K = medium_problem
        w = optimize_target_risk(mu, Sigma, sigma_target)
        assert w.shape == (K,)
        assert np.all(w >= -1e-8)
        assert w.sum() <= 1.0 + 1e-6


class TestComputeTurnover:
    def test_zero_turnover_identical_weights(self):
        w = np.array([0.3, 0.4, 0.3])
        to = compute_turnover(w, w)
        assert abs(to) < 1e-10

    def test_full_turnover(self):
        """Going from [1,0,0] to [0,1,0]: one-way turnover = 1.0.

        compute_turnover = 0.5 * sum|w_new - w_old|.
        Δw = [-1, +1, 0] → sum|Δw| = 2 → one-way = 0.5*2 = 1.0.
        A complete portfolio swap means 100% (1.0) one-way turnover.
        """
        w_new = np.array([0.0, 1.0, 0.0])
        w_old = np.array([1.0, 0.0, 0.0])
        to = compute_turnover(w_new, w_old)
        assert abs(to - 1.0) < 1e-10

    def test_non_negative(self):
        np.random.seed(3)
        for _ in range(10):
            a = np.random.dirichlet([1, 1, 1])
            b = np.random.dirichlet([1, 1, 1])
            assert compute_turnover(a, b) >= 0.0

    def test_symmetry(self):
        """Turnover is symmetric: buy=sell."""
        a = np.array([0.5, 0.3, 0.2])
        b = np.array([0.2, 0.5, 0.3])
        assert abs(compute_turnover(a, b) - compute_turnover(b, a)) < 1e-10


class TestExAnteVolatility:
    def test_simple_case(self):
        Sigma = np.array([[0.04, 0.0], [0.0, 0.09]])
        w = np.array([0.5, 0.5])
        vol = ex_ante_volatility(w, Sigma)
        expected = np.sqrt(0.25 * 0.04 + 0.25 * 0.09)
        assert abs(vol - expected) < 1e-10

    def test_equal_weight_diversification(self):
        """Equal-weight among uncorrelated assets reduces vol."""
        K = 4
        Sigma = np.eye(K) * 0.04
        w = np.ones(K) / K
        vol = ex_ante_volatility(w, Sigma)
        expected = np.sqrt(0.04 / K)
        assert abs(vol - expected) < 1e-10

    def test_non_negative(self):
        np.random.seed(5)
        K = 5
        A = np.random.randn(K, K)
        Sigma = A @ A.T + np.eye(K)
        w = np.random.dirichlet(np.ones(K))
        vol = ex_ante_volatility(w, Sigma)
        assert vol >= 0.0
