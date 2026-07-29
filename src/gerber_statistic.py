"""
Original Gerber Statistic (GS) estimator.

Custom implementation — Context7 confirmed no standard library provides this.
Based on: Gerber, S., Markowitz, H., Ernst, P., Miao, Y., Rosenfeld, B.,
          & Sajjad Tabansheh, P. (2022). The Gerber statistic: A robust
          co-movement measure for portfolio optimization.
          The Journal of Portfolio Management, 48(3), 87-102.

Algorithm:
  For threshold fraction c (e.g. 0.5), each observation s is classified per pair (i,j):
    concordant : |r_i,s| > c*sigma_i AND |r_j,s| > c*sigma_j AND same_sign(r_i,s, r_j,s)
    discordant : |r_i,s| > c*sigma_i AND |r_j,s| > c*sigma_j AND diff_sign(r_i,s, r_j,s)
    tie        : at least one does NOT exceed threshold
  GS_ij = (N_concordant - N_discordant) / (N_concordant + N_discordant)
  GS_ii = 1
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from src.mgs_estimator import (
    population_volatility,
    mgs_to_covariance,
    repair_psd_correlation,
    repair_psd_covariance,
)


def gerber_matrix(
    returns: np.ndarray,
    c: float = 0.5,
) -> np.ndarray:
    """
    Compute the Gerber Statistic correlation matrix.

    Parameters
    ----------
    returns : np.ndarray, shape (T, K)
        Raw return window.
    c : float
        Threshold fraction. Paper uses c = 0.5.

    Returns
    -------
    G : np.ndarray, shape (K, K)
        Gerber correlation matrix with unit diagonal and values in [-1, 1].
    """
    T, K = returns.shape
    sigma = population_volatility(returns)
    threshold = c * sigma  # shape (K,)

    G = np.eye(K)
    for i in range(K):
        for j in range(i + 1, K):
            ri = returns[:, i]
            rj = returns[:, j]
            ti = threshold[i]
            tj = threshold[j]

            exceed_i = np.abs(ri) > ti
            exceed_j = np.abs(rj) > tj
            both_exceed = exceed_i & exceed_j

            same_sign = np.sign(ri) == np.sign(rj)

            n_conc = np.sum(both_exceed & same_sign)
            n_disc = np.sum(both_exceed & (~same_sign))
            denom = n_conc + n_disc

            if denom == 0:
                score = 0.0
            else:
                score = float(np.clip((n_conc - n_disc) / denom, -1.0, 1.0))

            G[i, j] = score
            G[j, i] = score

    G = 0.5 * (G + G.T)
    np.fill_diagonal(G, 1.0)
    return G


def gerber_covariance_matrix(
    returns: np.ndarray,
    c: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the Gerber Statistic covariance matrix.

    Converts GS correlation matrix to covariance via population volatilities:
    Sigma_GS = D @ G @ D

    Applies PSD repair (eigenvalue clipping) if needed.

    Parameters
    ----------
    returns : np.ndarray, shape (T, K)
        Raw return window.
    c : float
        GS threshold fraction (default 0.5 per Gerber et al. 2022).

    Returns
    -------
    Sigma : np.ndarray, shape (K, K)
        PSD covariance matrix.
    G : np.ndarray, shape (K, K)
        GS correlation matrix.
    """
    G = gerber_matrix(returns, c=c)

    # PSD repair on correlation
    eigenvalues = np.linalg.eigvalsh(G)
    if eigenvalues.min() < 1e-8:
        G = repair_psd_correlation(G)

    Sigma, sigma = mgs_to_covariance(G, returns)

    # PSD repair on covariance
    eig_cov = np.linalg.eigvalsh(Sigma)
    if eig_cov.min() < 0:
        Sigma = repair_psd_covariance(Sigma, sigma)

    return Sigma, G
