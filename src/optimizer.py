"""
Target-risk long-only portfolio optimizer.

Solves:
  max_w  w' mu - psi * ||w - w_prev||_1
  s.t.   w' Sigma w <= sigma_target^2
         w' 1 <= 1
         0 <= w_k <= 1  for all k

Residual cash (1 - sum(w)) is allowed (earns 0%).
psi = 10 bps = 0.001 (per unit of weight, per rebalance).

Uses cvxpy — Context7 confirmed.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import warnings

try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False
    warnings.warn("cvxpy not installed; optimizer will fall back to equal-weight.")


def optimize_target_risk(
    mu: np.ndarray,
    Sigma: np.ndarray,
    sigma_target: float,
    w_prev: Optional[np.ndarray] = None,
    psi: float = 0.001,
    solver: Optional[str] = None,
    max_weight: float = 1.0,
) -> np.ndarray:
    """
    Solve the long-only target-risk portfolio optimization.

    Objective: maximize expected return minus L1 turnover penalty.
    Risk constraint: ex-ante portfolio volatility ≤ sigma_target (annualized).

    Parameters
    ----------
    mu : np.ndarray, shape (K,)
        Expected return vector (annualized).
    Sigma : np.ndarray, shape (K, K)
        Annualized covariance matrix.
    sigma_target : float
        Annualized target portfolio volatility (e.g. 0.06 for 6%).
    w_prev : np.ndarray or None, shape (K,)
        Previous weights. If None, uses zero vector (initial period).
    psi : float
        L1 turnover penalty (default 10 bps = 0.001).
    solver : str or None
        cvxpy solver to use (e.g. 'SCS', 'CLARABEL'). Auto-select if None.
    max_weight : float
        Maximum weight per asset (default 1.0).

    Returns
    -------
    w_opt : np.ndarray, shape (K,)
        Optimal portfolio weights.
    """
    K = len(mu)
    if w_prev is None:
        w_prev = np.zeros(K)

    if not HAS_CVXPY:
        # Equal-weight fallback
        return np.ones(K) / K

    # Ensure Sigma is PD for the solver by adding a small nugget
    Sigma_reg = Sigma + 1e-10 * np.eye(K)

    w = cp.Variable(K)

    # Objective: maximize return - turnover penalty
    obj = mu @ w - psi * cp.norm1(w - w_prev)

    constraints = [
        cp.quad_form(w, Sigma_reg) <= sigma_target ** 2,
        cp.sum(w) <= 1.0,
        w >= 0.0,
        w <= max_weight,
    ]

    prob = cp.Problem(cp.Maximize(obj), constraints)

    # Try primary solver, fall back if needed
    solvers_to_try = [solver] if solver else [None, "SCS", "CLARABEL", "ECOS"]
    w_opt = None
    for slv in solvers_to_try:
        try:
            kwargs = {}
            if slv:
                kwargs["solver"] = slv
            prob.solve(warm_start=True, **kwargs)
            if prob.status in ("optimal", "optimal_inaccurate") and w is not None and w.value is not None:
                w_opt = w.value
                break
        except Exception:
            continue

    if w_opt is None or np.any(np.isnan(w_opt)):
        # Infeasible or solver failed: return equal-weight (minimum variance) fallback
        warnings.warn(
            f"Optimizer failed for sigma_target={sigma_target:.3f}. Using equal-weight."
        )
        w_opt = np.ones(K) / K

    # Clip and clean
    w_opt = np.clip(w_opt, 0.0, max_weight)
    # If total weight exceeds 1, normalize
    total = w_opt.sum()
    if total > 1.0:
        w_opt = w_opt / total

    return w_opt


def compute_turnover(w_new: np.ndarray, w_old: np.ndarray) -> float:
    """
    Compute one-way portfolio turnover.

    Turnover = 0.5 * sum |w_new_k - w_old_k|
    (0.5 because buying and selling are counted separately in the L1 term)

    Parameters
    ----------
    w_new, w_old : np.ndarray, shape (K,)
        New and old weight vectors.

    Returns
    -------
    turnover : float
        One-way turnover in [0, 1].
    """
    return 0.5 * np.sum(np.abs(w_new - w_old))


def ex_ante_volatility(w: np.ndarray, Sigma: np.ndarray) -> float:
    """
    Compute annualized ex-ante portfolio volatility.

    Parameters
    ----------
    w : np.ndarray, shape (K,)
        Portfolio weights.
    Sigma : np.ndarray, shape (K, K)
        Annualized covariance matrix.

    Returns
    -------
    vol : float
        Portfolio standard deviation.
    """
    var = float(w @ Sigma @ w)
    return float(np.sqrt(max(var, 0.0)))
