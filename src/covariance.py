"""
Benchmark covariance estimators: Historical Covariance (HC) and
Ledoit-Wolf Shrinkage (SM).

HC uses sample covariance with denominator T-1 (ddof=1), matching standard
pandas/numpy convention. This is documented and kept identical across all
comparison runs.

SM uses sklearn's LedoitWolf — Context7 confirmed; uses Oracle Approximating
Shrinkage (OAS) or LW closed-form; we use LedoitWolf (2004 closed-form).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.covariance import LedoitWolf

from src.mgs_estimator import repair_psd_covariance


def historical_covariance(
    returns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample covariance matrix (HC).

    Denominator: T-1 (ddof=1, unbiased sample covariance).

    Parameters
    ----------
    returns : np.ndarray, shape (T, K)
        Raw return window.

    Returns
    -------
    Sigma : np.ndarray, shape (K, K)
        Sample covariance matrix.
    sigma : np.ndarray, shape (K,)
        Sample standard deviations (sqrt of diagonal).
    """
    Sigma = np.cov(returns.T, ddof=1)  # shape (K, K)
    Sigma = 0.5 * (Sigma + Sigma.T)
    sigma = np.sqrt(np.diag(Sigma))

    # Ensure PSD
    eigenvalues = np.linalg.eigvalsh(Sigma)
    if eigenvalues.min() < 0:
        Sigma = repair_psd_covariance(Sigma, sigma)

    return Sigma, sigma


def ledoit_wolf_covariance(
    returns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ledoit-Wolf shrinkage covariance matrix (SM).

    Uses sklearn's LedoitWolf estimator (closed-form Oracle Approximating
    Shrinkage). Fitted on demeaned returns (assume_centered=False).

    Parameters
    ----------
    returns : np.ndarray, shape (T, K)
        Raw return window.

    Returns
    -------
    Sigma : np.ndarray, shape (K, K)
        Shrunk covariance matrix.
    sigma : np.ndarray, shape (K,)
        Standard deviations from diagonal.
    """
    lw = LedoitWolf(assume_centered=False)
    lw.fit(returns)
    Sigma = lw.covariance_
    Sigma = 0.5 * (Sigma + Sigma.T)
    sigma = np.sqrt(np.diag(Sigma))

    # LW is always PSD by construction, but ensure numerically
    eigenvalues = np.linalg.eigvalsh(Sigma)
    if eigenvalues.min() < 0:
        Sigma = repair_psd_covariance(Sigma, sigma)

    return Sigma, sigma
