"""
Modified Gerber Statistic (MGS) estimator.

Custom implementation — Context7 confirmed no library equivalent.
Based on paper methodology: rank-based, threshold-free, pairwise kernel weighting.

Key operations:
  1. Within-asset empirical percentile-rank transform (average ranks for ties)
  2. Center by 0.5 → u_i,s in [-0.5, 0.5]
  3. Pairwise MGS kernel:
       w_ij,s = (sqrt((1+|u_i|)(1+|u_j|)) / (1 + ||u_i|-|u_j||^n))^gamma
  4. MGS_ij = sum_s sign(u_i u_j) w_ij,s / sum_s w_ij,s   (sign(0)=0)
  5. Diagonal = 1; covariance via D @ M @ D scaling
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata


# ---------------------------------------------------------------------------
# Percentile-rank transform
# ---------------------------------------------------------------------------

def percentile_transform(window: np.ndarray, method: str = "average") -> np.ndarray:
    """
    Compute within-column empirical percentile ranks, centered at 0.

    Convention: rank / T  (ranks 1..T, divided by T), then subtract 0.5.
    This yields u in [-0.5 + 1/T, 0.5] for average ties.

    Parameters
    ----------
    window : np.ndarray, shape (T, K)
        Observation matrix: T observations, K assets.
    method : str
        Tie-breaking method for scipy.stats.rankdata. Default 'average'.

    Returns
    -------
    u : np.ndarray, shape (T, K)
        Centered percentile states in roughly [-0.5, 0.5].
    """
    T, K = window.shape
    u = np.empty_like(window, dtype=float)
    for k in range(K):
        col = window[:, k]
        ranks = rankdata(col, method=method)  # ranks in [1, T]
        u[:, k] = ranks / T - 0.5  # center
    return u


# ---------------------------------------------------------------------------
# MGS kernel
# ---------------------------------------------------------------------------

def mgs_kernel_weight(
    u_i: np.ndarray,
    u_j: np.ndarray,
    n: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """
    Compute the MGS kernel weight for each observation pair.

    w_ij,s = (sqrt((1+|u_i,s|)(1+|u_j,s|)) / (1 + ||u_i,s|-|u_j,s||^n))^gamma

    Parameters
    ----------
    u_i, u_j : np.ndarray, shape (T,)
        Centered percentile states for assets i and j.
    n : float
        Mismatch exponent (paper baseline = 1).
    gamma : float
        Contrast exponent (paper baseline = 1).

    Returns
    -------
    w : np.ndarray, shape (T,)
        Per-observation kernel weights (all positive).
    """
    abs_i = np.abs(u_i)
    abs_j = np.abs(u_j)
    numerator = np.sqrt((1.0 + abs_i) * (1.0 + abs_j))
    denominator = 1.0 + np.abs(abs_i - abs_j) ** n
    w = (numerator / denominator) ** gamma
    return w


# ---------------------------------------------------------------------------
# Pairwise MGS score
# ---------------------------------------------------------------------------

def mgs_pair(
    u_i: np.ndarray,
    u_j: np.ndarray,
    n: float = 1.0,
    gamma: float = 1.0,
    decay: Optional[np.ndarray] = None,
) -> float:
    """
    Compute the MGS score for one pair of assets.

    MGS_ij = sum_s [sign(u_i,s * u_j,s) * d_s * w_ij,s]
             / sum_s [d_s * w_ij,s]

    sign(0) = 0: zero-centered-rank observations contribute to denominator only.

    Parameters
    ----------
    u_i, u_j : np.ndarray, shape (T,)
        Centered percentile states.
    n, gamma : float
        Kernel parameters.
    decay : np.ndarray or None, shape (T,)
        Optional temporal decay weights. If None, uniform weights are used.

    Returns
    -------
    score : float
        MGS score in [-1, 1].
    """
    w = mgs_kernel_weight(u_i, u_j, n=n, gamma=gamma)
    if decay is not None:
        w = w * decay
    signs = np.sign(u_i * u_j)  # 0 when either is 0
    num = np.sum(signs * w)
    den = np.sum(w)
    if den == 0.0:
        return 0.0
    return float(np.clip(num / den, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Half-life temporal decay
# ---------------------------------------------------------------------------

def half_life_decay(T: int, half_life: float) -> np.ndarray:
    """
    Compute exponential decay weights for a window of T observations.

    Age a_s = T - s for s in {1,...,T} (oldest obs has highest age).
    decay d_s = 2^(-a_s / half_life).

    Parameters
    ----------
    T : int
        Number of observations (oldest first).
    half_life : float
        Half-life in number of periods.

    Returns
    -------
    d : np.ndarray, shape (T,)
        Decay weights with d[T-1] = 1.0 (most recent), d[0] smallest.
    """
    ages = np.arange(T - 1, -1, -1, dtype=float)  # T-1, T-2, ..., 0
    return 2.0 ** (-ages / half_life)


# ---------------------------------------------------------------------------
# Full MGS matrix
# ---------------------------------------------------------------------------

def mgs_matrix(
    X: np.ndarray,
    n: float = 1.0,
    gamma: float = 1.0,
    half_life: Optional[float] = None,
) -> np.ndarray:
    """
    Compute the (T x K) → (K x K) MGS correlation matrix.

    Parameters
    ----------
    X : np.ndarray, shape (T, K)
        Raw signal window (returns, divergence, etc.).
    n : float
        Mismatch exponent. Paper baseline = 1.
    gamma : float
        Contrast exponent. Paper baseline = 1.
    half_life : float or None
        Optional half-life for temporal decay.

    Returns
    -------
    M : np.ndarray, shape (K, K)
        Symmetric unit-diagonal MGS matrix with all off-diagonal in [-1, 1].
    """
    T, K = X.shape
    u = percentile_transform(X)  # (T, K) centered percentile states

    decay = None
    if half_life is not None:
        decay = half_life_decay(T, half_life)

    M = np.eye(K)
    for i in range(K):
        for j in range(i + 1, K):
            score = mgs_pair(u[:, i], u[:, j], n=n, gamma=gamma, decay=decay)
            M[i, j] = score
            M[j, i] = score

    # Enforce symmetry to floating-point precision
    M = 0.5 * (M + M.T)
    np.fill_diagonal(M, 1.0)
    return M


# ---------------------------------------------------------------------------
# Multi-signal MGS aggregation
# ---------------------------------------------------------------------------

def multi_signal_mgs(
    signal_dict: Dict[str, np.ndarray],
    alpha_dict: Dict[str, float],
    n: float = 1.0,
    gamma: float = 1.0,
    half_life: Optional[float] = None,
) -> np.ndarray:
    """
    Compute a convex combination of signal-specific MGS matrices.

    G_ij = sum_m alpha_m * G_ij^(m)   with alpha_m >= 0, sum_m alpha_m = 1.

    Parameters
    ----------
    signal_dict : dict
        Mapping signal_name → np.ndarray (T, K) observation window.
    alpha_dict : dict
        Mapping signal_name → float weight (must sum to 1).
    n, gamma, half_life : see mgs_matrix.

    Returns
    -------
    M_blended : np.ndarray, shape (K, K)
        Blended MGS matrix; symmetric, unit diagonal, off-diagonal in [-1,1].
    """
    # Validate weights
    total_alpha = sum(alpha_dict[k] for k in signal_dict)
    assert abs(total_alpha - 1.0) < 1e-8, f"Weights must sum to 1; got {total_alpha}"

    first_key = next(iter(signal_dict))
    K = signal_dict[first_key].shape[1]
    M_blended = np.zeros((K, K))

    for name, X in signal_dict.items():
        alpha = alpha_dict[name]
        if alpha == 0.0:
            continue
        M_m = mgs_matrix(X, n=n, gamma=gamma, half_life=half_life)
        M_blended += alpha * M_m

    # Enforce symmetry and unit diagonal
    M_blended = 0.5 * (M_blended + M_blended.T)
    np.fill_diagonal(M_blended, 1.0)
    return M_blended


# ---------------------------------------------------------------------------
# Covariance conversion
# ---------------------------------------------------------------------------

def population_volatility(returns: np.ndarray) -> np.ndarray:
    """
    Compute population standard deviation for each asset column.

    sigma_i^2 = T^(-1) * sum_s (r_i,s - mean(r_i))^2

    Parameters
    ----------
    returns : np.ndarray, shape (T, K)
        Raw return window.

    Returns
    -------
    sigma : np.ndarray, shape (K,)
        Population standard deviations.
    """
    T = returns.shape[0]
    mean_r = returns.mean(axis=0)
    var = np.mean((returns - mean_r) ** 2, axis=0)  # population variance (/ T)
    return np.sqrt(var)


def mgs_to_covariance(
    M: np.ndarray,
    returns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert an MGS correlation matrix to a covariance matrix.

    Sigma_MGS = D @ M @ D  where D = diag(sigma_1,...,sigma_K)
    and sigma_i is computed from population variance of returns.

    Parameters
    ----------
    M : np.ndarray, shape (K, K)
        Unit-diagonal MGS matrix.
    returns : np.ndarray, shape (T, K)
        Raw return window used to compute volatilities.

    Returns
    -------
    Sigma : np.ndarray, shape (K, K)
        Covariance matrix.
    sigma : np.ndarray, shape (K,)
        Per-asset population standard deviations (annualized scale NOT applied here).
    """
    sigma = population_volatility(returns)
    D = np.diag(sigma)
    Sigma = D @ M @ D
    # Enforce exact symmetry
    Sigma = 0.5 * (Sigma + Sigma.T)
    return Sigma, sigma


# ---------------------------------------------------------------------------
# PSD repair
# ---------------------------------------------------------------------------

def repair_psd_correlation(M: np.ndarray, min_eigenvalue: float = 1e-8) -> np.ndarray:
    """
    Eigenvalue-clip the correlation matrix to ensure PSD, preserving unit diagonal.

    Algorithm:
      1. Eigendecompose M = V diag(lambda) V^T
      2. Clip eigenvalues: lambda_clipped = max(lambda, min_eigenvalue)
      3. Reconstruct M_psd = V diag(lambda_clipped) V^T
      4. Renormalize diagonal to 1 via D^{-1/2} M_psd D^{-1/2}

    Parameters
    ----------
    M : np.ndarray, shape (K, K)
        Symmetric correlation matrix (unit diagonal before repair).
    min_eigenvalue : float
        Minimum allowed eigenvalue after clipping.

    Returns
    -------
    M_repaired : np.ndarray, shape (K, K)
        PSD matrix with unit diagonal and off-diagonal in [-1, 1].
    """
    M_sym = 0.5 * (M + M.T)
    eigenvalues, eigenvectors = np.linalg.eigh(M_sym)
    eigenvalues_clipped = np.maximum(eigenvalues, min_eigenvalue)
    M_psd = eigenvectors @ np.diag(eigenvalues_clipped) @ eigenvectors.T
    # Renormalize diagonal
    diag_sqrt = np.sqrt(np.diag(M_psd))
    diag_sqrt = np.where(diag_sqrt < 1e-12, 1.0, diag_sqrt)
    D_inv = np.diag(1.0 / diag_sqrt)
    M_repaired = D_inv @ M_psd @ D_inv
    np.fill_diagonal(M_repaired, 1.0)
    M_repaired = np.clip(M_repaired, -1.0, 1.0)
    np.fill_diagonal(M_repaired, 1.0)
    return M_repaired


def repair_psd_covariance(
    Sigma: np.ndarray, sigma: np.ndarray, min_eigenvalue: float = 1e-12
) -> np.ndarray:
    """
    Eigenvalue-clip a covariance matrix to PSD, preserving diagonal.

    Parameters
    ----------
    Sigma : np.ndarray, shape (K, K)
        Symmetric covariance matrix.
    sigma : np.ndarray, shape (K,)
        Target diagonal values (variances = sigma^2).
    min_eigenvalue : float
        Minimum allowed eigenvalue.

    Returns
    -------
    Sigma_repaired : np.ndarray, shape (K, K)
    """
    Sigma_sym = 0.5 * (Sigma + Sigma.T)
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma_sym)
    eigenvalues_clipped = np.maximum(eigenvalues, min_eigenvalue)
    Sigma_psd = eigenvectors @ np.diag(eigenvalues_clipped) @ eigenvectors.T
    # Restore exact diagonal (raw variances)
    target_diag = sigma ** 2
    D_current = np.sqrt(np.diag(Sigma_psd))
    D_current = np.where(D_current < 1e-16, 1.0, D_current)
    D_target = np.diag(sigma)
    D_scale = np.diag(sigma / D_current)
    Sigma_repaired = D_scale @ Sigma_psd @ D_scale
    np.fill_diagonal(Sigma_repaired, target_diag)
    return Sigma_repaired


# ---------------------------------------------------------------------------
# Full MGS covariance pipeline (correlation-then-scale)
# ---------------------------------------------------------------------------

def mgs_covariance_matrix(
    returns: np.ndarray,
    n: float = 1.0,
    gamma: float = 1.0,
    half_life: Optional[float] = None,
    repair_method: str = "correlation",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    End-to-end: raw return window → MGS covariance matrix.

    Steps:
      1. Compute MGS correlation matrix M from returns.
      2. If not PSD, repair M via eigenvalue clipping preserving unit diagonal.
      3. Convert to covariance: Sigma = D @ M @ D (D = diag of pop. stdevs).

    Parameters
    ----------
    returns : np.ndarray, shape (T, K)
        Raw return window.
    n, gamma, half_life : see mgs_matrix.
    repair_method : str
        'correlation' — repair M before scaling (recommended).

    Returns
    -------
    Sigma : np.ndarray, shape (K, K)
        PSD covariance matrix.
    M : np.ndarray, shape (K, K)
        Final unit-diagonal MGS matrix used.
    """
    M = mgs_matrix(returns, n=n, gamma=gamma, half_life=half_life)

    # Check PSD
    eigenvalues = np.linalg.eigvalsh(M)
    if eigenvalues.min() < 1e-8:
        M = repair_psd_correlation(M)

    Sigma, sigma = mgs_to_covariance(M, returns)

    # Final PSD check on covariance
    eig_cov = np.linalg.eigvalsh(Sigma)
    if eig_cov.min() < 0:
        Sigma = repair_psd_covariance(Sigma, sigma)

    return Sigma, M


# ---------------------------------------------------------------------------
# Appendix B diagnostic formulas
# ---------------------------------------------------------------------------

def appendix_b_weight(
    u_i: float,
    u_j: float,
    n: float = 1.0,
    gamma: float = 1.0,
) -> float:
    """
    Single-point MGS kernel weight. Used for Appendix B sanity checks.

    Parameters
    ----------
    u_i, u_j : float
        Scalar centered percentile states.
    n, gamma : float
        Kernel parameters.

    Returns
    -------
    w : float
        Kernel weight at (u_i, u_j).
    """
    numerator = np.sqrt((1.0 + abs(u_i)) * (1.0 + abs(u_j)))
    denominator = 1.0 + abs(abs(u_i) - abs(u_j)) ** n
    return (numerator / denominator) ** gamma


def appendix_b_contribution(
    u_i: float,
    u_j: float,
    n: float = 1.0,
    gamma: float = 1.0,
) -> float:
    """
    Single-point signed contribution c(u_i, u_j) = sign(u_i * u_j) * w(u_i, u_j).
    """
    w = appendix_b_weight(u_i, u_j, n=n, gamma=gamma)
    return float(np.sign(u_i * u_j)) * w


def appendix_b_polar(
    rho: float,
    theta: float,
    n: float = 1.0,
    gamma: float = 1.0,
) -> dict:
    """
    Compute MGS polar-form diagnostics as in Appendix B.

    u_i = rho * cos(theta), u_j = rho * sin(theta)

    Parameters
    ----------
    rho : float
        Radial distance.
    theta : float
        Angle in radians.
    n, gamma : float
        Kernel parameters.

    Returns
    -------
    dict with keys: u_i, u_j, w, c, w_diag (at 45°), w_axis (at 0°/90°)
    """
    u_i = rho * np.cos(theta)
    u_j = rho * np.sin(theta)
    w = appendix_b_weight(u_i, u_j, n=n, gamma=gamma)
    c = appendix_b_contribution(u_i, u_j, n=n, gamma=gamma)
    # Diagonal weight (theta=45°, cos=sin=1/sqrt(2))
    w_diag = (1.0 + rho / np.sqrt(2.0)) ** gamma
    # Axis weight (theta=0°)
    w_axis = (np.sqrt(1.0 + rho) / (1.0 + rho ** n)) ** gamma
    return {"u_i": u_i, "u_j": u_j, "w": w, "c": c, "w_diag": w_diag, "w_axis": w_axis}
