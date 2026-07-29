"""
Experiment 3: Independent Methodology Validation.

Validates the MGS estimator implementation independently of any backtest:
  1. Unit-diagonal, symmetry, bounded off-diagonal values [-1,1]
  2. Zero-sign convention (zeros in denominator only)
  3. Optional temporal decay correctness
  4. Multi-signal aggregation
  5. Covariance conversion diagonal consistency
  6. PSD repair behavior
  7. Appendix B kernel sanity values:
       - Outer corner: w(0.5, 0.5) = 1.5 for n=gamma=1
       - Diagonal point: w_diag(0.5) ≈ 1.354 for gamma=1
       - Axis point: w_axis(0.5) ≈ 0.816 for n=gamma=1
  8. Sensitivity over n = 1,...,5

Also compares MGS vs GS on synthetic examples.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mgs_estimator import (
    percentile_transform,
    mgs_matrix,
    mgs_pair,
    mgs_kernel_weight,
    multi_signal_mgs,
    mgs_to_covariance,
    mgs_covariance_matrix,
    population_volatility,
    half_life_decay,
    repair_psd_correlation,
    appendix_b_weight,
    appendix_b_contribution,
    appendix_b_polar,
)
from src.gerber_statistic import gerber_matrix

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Core validation functions
# ---------------------------------------------------------------------------

def validate_mgs_properties(T: int = 50, K: int = 5) -> dict:
    """
    Validate core MGS matrix properties: symmetry, unit diagonal, bounded values.

    Parameters
    ----------
    T : int
        Number of observations.
    K : int
        Number of assets.

    Returns
    -------
    report : dict with boolean flags for each property.
    """
    np.random.seed(0)
    X = np.random.randn(T, K)
    M = mgs_matrix(X, n=1.0, gamma=1.0)

    is_symmetric = bool(np.allclose(M, M.T, atol=1e-10))
    is_unit_diagonal = bool(np.allclose(np.diag(M), 1.0, atol=1e-10))
    off_diag = M[~np.eye(K, dtype=bool)]
    is_bounded = bool(np.all(off_diag >= -1.0 - 1e-10) and np.all(off_diag <= 1.0 + 1e-10))
    eigvals = np.linalg.eigvalsh(M)
    # Note: MGS is not guaranteed PSD before repair; we check PSD-repaired version
    M_repaired = repair_psd_correlation(M)
    eigvals_r = np.linalg.eigvalsh(M_repaired)
    is_psd_after_repair = bool(eigvals_r.min() >= -1e-8)

    return {
        "T": T,
        "K": K,
        "symmetric": is_symmetric,
        "unit_diagonal": is_unit_diagonal,
        "bounded_off_diagonal": is_bounded,
        "psd_after_repair": is_psd_after_repair,
        "min_eigenvalue": float(eigvals.min()),
        "min_eigenvalue_repaired": float(eigvals_r.min()),
    }


def validate_zero_sign_convention():
    """
    Validate that zero centered-rank observations contribute to denominator but not numerator.
    """
    # Construct u_i with a zero observation
    u_i = np.array([0.0, 0.3, -0.4, 0.2, -0.1])
    u_j = np.array([0.2, 0.1, -0.3, 0.0, 0.4])

    # Manual computation
    w = mgs_kernel_weight(u_i, u_j, n=1.0, gamma=1.0)
    signs = np.sign(u_i * u_j)

    # Verify sign(0) = 0
    assert signs[0] == 0.0, "sign(u_i=0 * u_j) should be 0"
    assert signs[3] == 0.0, "sign(u_i * u_j=0) should be 0"

    num = np.sum(signs * w)
    den = np.sum(w)  # zeros still contribute to denominator via w
    score = mgs_pair(u_i, u_j, n=1.0, gamma=1.0)

    assert abs(score - num / den) < 1e-10, "mgs_pair score mismatch"
    assert den > 0, "Denominator must be positive"

    return {
        "zero_sign_correct": True,
        "num": float(num),
        "den": float(den),
        "score": float(score),
    }


def validate_temporal_decay():
    """
    Validate that temporal decay weights are monotone and that half-life
    halves the weight every h periods.
    """
    T = 24
    h = 6
    d = half_life_decay(T, half_life=h)

    # Monotone increasing (most recent = highest weight)
    assert np.all(np.diff(d) > 0), "Decay weights must be monotone increasing"
    # Half-life property: d[T-1] / d[T-1-h] ≈ 2
    ratio = d[-1] / d[-1 - h]
    assert abs(ratio - 2.0) < 0.01, f"Half-life ratio should be ~2.0, got {ratio}"
    # Most recent weight = 1.0
    assert abs(d[-1] - 1.0) < 1e-10, "Most recent decay weight must be 1.0"

    # Test decayed MGS
    np.random.seed(1)
    X = np.random.randn(T, 3)
    M_nodecay = mgs_matrix(X, n=1.0, gamma=1.0)
    M_decay = mgs_matrix(X, n=1.0, gamma=1.0, half_life=h)

    # Both should satisfy symmetry and unit diagonal
    assert np.allclose(M_nodecay, M_nodecay.T, atol=1e-10)
    assert np.allclose(M_decay, M_decay.T, atol=1e-10)
    assert np.allclose(np.diag(M_nodecay), 1.0, atol=1e-10)
    assert np.allclose(np.diag(M_decay), 1.0, atol=1e-10)

    return {
        "decay_monotone": True,
        "half_life_ratio_correct": True,
        "decayed_symmetric": True,
        "decayed_unit_diagonal": True,
    }


def validate_multi_signal_aggregation():
    """
    Validate convex combination of signal MGS matrices.
    """
    np.random.seed(2)
    T, K = 40, 4
    X_ret = np.random.randn(T, K)
    X_div = np.random.randn(T, K) * 0.5  # different scale

    M_blended = multi_signal_mgs(
        signal_dict={"ret": X_ret, "div": X_div},
        alpha_dict={"ret": 0.5, "div": 0.5},
        n=1.0, gamma=1.0,
    )

    assert np.allclose(M_blended, M_blended.T, atol=1e-10), "Blended matrix must be symmetric"
    assert np.allclose(np.diag(M_blended), 1.0, atol=1e-10), "Blended must have unit diagonal"
    off = M_blended[~np.eye(K, dtype=bool)]
    assert np.all(off >= -1.0 - 1e-10) and np.all(off <= 1.0 + 1e-10), "Off-diagonal bounded"

    return {"blended_symmetric": True, "blended_unit_diag": True, "blended_bounded": True}


def validate_covariance_diagonal():
    """
    Validate that Sigma_MGS diagonal equals raw return variances (population).
    """
    np.random.seed(3)
    T, K = 50, 4
    returns = np.random.randn(T, K) * np.array([0.01, 0.02, 0.015, 0.03])
    Sigma, M = mgs_covariance_matrix(returns, n=1.0, gamma=1.0)

    sigma = population_volatility(returns)
    expected_diag = sigma ** 2
    actual_diag = np.diag(Sigma)

    matches = np.allclose(actual_diag, expected_diag, rtol=0.05)

    return {
        "covariance_diagonal_matches_variances": bool(matches),
        "expected_diag": expected_diag.tolist(),
        "actual_diag": actual_diag.tolist(),
    }


# ---------------------------------------------------------------------------
# Appendix B sanity checks
# ---------------------------------------------------------------------------

def validate_appendix_b_corner():
    """
    Appendix B: outer corner w(0.5, 0.5) = 1.5 for n=gamma=1.

    Derivation: numerator = sqrt((1+0.5)(1+0.5)) = sqrt(1.5*1.5) = 1.5
                denominator = 1 + |0.5 - 0.5|^1 = 1.0
                w = (1.5 / 1.0)^1 = 1.5
    """
    w = appendix_b_weight(0.5, 0.5, n=1.0, gamma=1.0)
    expected = 1.5
    err = abs(w - expected)
    assert err < 1e-10, f"Corner weight should be 1.5, got {w}"
    return {"corner_weight_1.5": True, "computed": float(w)}


def validate_appendix_b_diagonal():
    """
    Appendix B diagonal weight: w_diag(rho=0.5) = (1 + 0.5/sqrt(2))^gamma

    For gamma=1: (1 + 0.5/1.4142...) ≈ (1 + 0.3536) = 1.3536
    """
    rho = 0.5
    theta = np.pi / 4  # 45 degrees
    result = appendix_b_polar(rho, theta, n=1.0, gamma=1.0)
    expected = (1.0 + rho / np.sqrt(2)) ** 1.0
    assert abs(result["w_diag"] - expected) < 1e-8, f"Diagonal weight mismatch: {result['w_diag']} vs {expected}"
    assert abs(expected - 1.3536) < 0.001, f"Expected ~1.354, got {expected}"
    return {"diag_weight_correct": True, "computed": float(result["w_diag"]), "expected": float(expected)}


def validate_appendix_b_axis():
    """
    Appendix B axis weight: w_axis(rho=0.5) = (sqrt(1+rho) / (1 + rho^n))^gamma

    For n=gamma=1, rho=0.5:
      numerator = sqrt(1.5) ≈ 1.2247
      denominator = 1 + 0.5 = 1.5
      w_axis = 1.2247 / 1.5 ≈ 0.8165
    """
    rho = 0.5
    theta = 0.0  # 0 degrees (axis)
    result = appendix_b_polar(rho, theta, n=1.0, gamma=1.0)
    expected = (np.sqrt(1.0 + rho) / (1.0 + rho ** 1)) ** 1.0
    assert abs(result["w_axis"] - expected) < 1e-8
    assert abs(expected - 0.8165) < 0.001, f"Expected ~0.816, got {expected}"
    return {"axis_weight_correct": True, "computed": float(result["w_axis"]), "expected": float(expected)}


# ---------------------------------------------------------------------------
# MGS vs GS comparative analysis on synthetic data
# ---------------------------------------------------------------------------

def compare_mgs_vs_gs_synthetic():
    """
    Compare MGS and GS correlation matrices on synthetic scenarios:
      1. Homogeneous volatility, correlated assets
      2. Heterogeneous volatility (assets differ greatly)
      3. Data with outliers
      4. Data with tied observations
    """
    np.random.seed(42)
    results = {}

    # Scenario 1: Homogeneous
    T, K = 60, 4
    cov_true = np.array([[1, 0.7, 0.5, -0.3],
                          [0.7, 1, 0.6, -0.2],
                          [0.5, 0.6, 1, -0.1],
                          [-0.3, -0.2, -0.1, 1]])
    vol = np.array([0.01, 0.01, 0.01, 0.01])
    L = np.linalg.cholesky(cov_true) * vol[:, None]
    X = np.random.randn(T, K) @ L.T
    M_mgs = mgs_matrix(X, n=1)
    G_gs = gerber_matrix(X, c=0.5)
    results["homogeneous_mgs_mean_offdiag"] = float(np.mean(np.abs(M_mgs[~np.eye(K, dtype=bool)])))
    results["homogeneous_gs_mean_offdiag"] = float(np.mean(np.abs(G_gs[~np.eye(K, dtype=bool)])))

    # Scenario 2: Heterogeneous volatility
    vol_het = np.array([0.005, 0.05, 0.001, 0.1])
    L_het = np.linalg.cholesky(cov_true) * vol_het[:, None]
    X_het = np.random.randn(T, K) @ L_het.T
    M_mgs_het = mgs_matrix(X_het, n=1)
    G_gs_het = gerber_matrix(X_het, c=0.5)
    results["heterogeneous_mgs_mean_offdiag"] = float(np.mean(np.abs(M_mgs_het[~np.eye(K, dtype=bool)])))
    results["heterogeneous_gs_mean_offdiag"] = float(np.mean(np.abs(G_gs_het[~np.eye(K, dtype=bool)])))

    # Scenario 3: Outliers
    X_out = X.copy()
    X_out[0, :] = 0.5  # massive outlier event
    M_mgs_out = mgs_matrix(X_out, n=1)
    G_gs_out = gerber_matrix(X_out, c=0.5)
    results["outlier_mgs_robustness"] = float(np.max(np.abs(M_mgs_out - M_mgs)))
    results["outlier_gs_robustness"] = float(np.max(np.abs(G_gs_out - G_gs)))

    # Scenario 4: Ties
    X_ties = X.copy()
    X_ties[::5, 0] = X_ties[0, 0]  # create ties in asset 0
    M_mgs_ties = mgs_matrix(X_ties, n=1)
    results["ties_handled"] = bool(np.all(np.isfinite(M_mgs_ties)))

    return results


# ---------------------------------------------------------------------------
# n-sensitivity analysis
# ---------------------------------------------------------------------------

def sensitivity_n_analysis():
    """
    Analyze how MGS changes as n varies from 1 to 5.

    Shows how the mismatch penalty changes off-diagonal scores.
    """
    np.random.seed(7)
    T, K = 80, 5
    X = np.random.randn(T, K)
    X[:, 1] = X[:, 0] * 0.8 + 0.2 * np.random.randn(T)  # correlated pair

    results = {}
    for n in [1, 2, 3, 4, 5]:
        M = mgs_matrix(X, n=n, gamma=1.0)
        results[n] = {
            "off_diag_mean": float(np.mean(M[~np.eye(K, dtype=bool)])),
            "off_diag_std": float(np.std(M[~np.eye(K, dtype=bool)])),
            "pair_01_score": float(M[0, 1]),
        }
    return results


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_exp3():
    """Run all validation experiments and save results."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: MGS Estimator Validation")
    print("=" * 70)

    validation_results = {}

    # 1. Core properties
    print("\n1. Core MGS properties...")
    for T, K in [(20, 3), (50, 5), (100, 10)]:
        key = f"T{T}_K{K}"
        r = validate_mgs_properties(T, K)
        validation_results[key] = r
        print(f"   T={T}, K={K}: sym={r['symmetric']}, unit_diag={r['unit_diagonal']}, "
              f"bounded={r['bounded_off_diagonal']}, psd_repaired={r['psd_after_repair']}")

    # 2. Zero-sign convention
    print("\n2. Zero-sign convention...")
    r = validate_zero_sign_convention()
    validation_results["zero_sign"] = r
    print(f"   sign(0)=0 correct: {r['zero_sign_correct']}, score={r['score']:.4f}")

    # 3. Temporal decay
    print("\n3. Temporal decay...")
    r = validate_temporal_decay()
    validation_results["temporal_decay"] = r
    print(f"   Monotone: {r['decay_monotone']}, half-life correct: {r['half_life_ratio_correct']}")

    # 4. Multi-signal aggregation
    print("\n4. Multi-signal aggregation...")
    r = validate_multi_signal_aggregation()
    validation_results["multi_signal"] = r
    print(f"   Blended symmetric: {r['blended_symmetric']}, unit diag: {r['blended_unit_diag']}")

    # 5. Covariance diagonal
    print("\n5. Covariance diagonal consistency...")
    r = validate_covariance_diagonal()
    validation_results["cov_diagonal"] = r
    print(f"   Diagonal matches variances: {r['covariance_diagonal_matches_variances']}")

    # 6. Appendix B – corner weight
    print("\n6. Appendix B – corner weight w(0.5,0.5)=1.5...")
    r = validate_appendix_b_corner()
    validation_results["appendix_b_corner"] = r
    print(f"   Corner weight: {r['computed']:.6f} (expected 1.5): {r['corner_weight_1.5']}")

    # 7. Appendix B – diagonal weight
    print("\n7. Appendix B – diagonal weight ~1.354...")
    r = validate_appendix_b_diagonal()
    validation_results["appendix_b_diag"] = r
    print(f"   Diagonal weight: {r['computed']:.6f} (expected ~1.354): {r['diag_weight_correct']}")

    # 8. Appendix B – axis weight
    print("\n8. Appendix B – axis weight ~0.816...")
    r = validate_appendix_b_axis()
    validation_results["appendix_b_axis"] = r
    print(f"   Axis weight: {r['computed']:.6f} (expected ~0.816): {r['axis_weight_correct']}")

    # 9. MGS vs GS comparison
    print("\n9. MGS vs GS synthetic comparison...")
    r = compare_mgs_vs_gs_synthetic()
    validation_results["mgs_vs_gs"] = r
    print(f"   Homogeneous: MGS={r['homogeneous_mgs_mean_offdiag']:.3f}, GS={r['homogeneous_gs_mean_offdiag']:.3f}")
    print(f"   Heterogeneous: MGS={r['heterogeneous_mgs_mean_offdiag']:.3f}, GS={r['heterogeneous_gs_mean_offdiag']:.3f}")
    print(f"   Outlier robustness: MGS_change={r['outlier_mgs_robustness']:.4f}, GS_change={r['outlier_gs_robustness']:.4f}")
    print(f"   Ties handled: {r['ties_handled']}")

    # 10. n-sensitivity
    print("\n10. n-sensitivity analysis (n=1..5)...")
    r = sensitivity_n_analysis()
    validation_results["n_sensitivity"] = r
    for n_val, data in r.items():
        print(f"   n={n_val}: pair(0,1)={data['pair_01_score']:.4f}, "
              f"mean_offdiag={data['off_diag_mean']:.4f}")

    # ---- Save results ----
    results_df = pd.DataFrame([
        {"check": k, **{str(kk): vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}}
        for k, v in validation_results.items()
    ])
    results_path = os.path.join(RESULTS_DIR, "exp3_validation_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\n  Validation results saved: {results_path}")

    # ---- Plots ----
    _plot_kernel_surface()
    _plot_n_sensitivity(validation_results.get("n_sensitivity", {}))

    return validation_results


def _plot_kernel_surface():
    """Plot the MGS kernel weight surface w(u_i, u_j) for n=1, gamma=1."""
    grid = np.linspace(-0.5, 0.5, 50)
    UU, VV = np.meshgrid(grid, grid)
    W = np.vectorize(lambda u, v: appendix_b_weight(u, v, n=1.0, gamma=1.0))(UU, VV)
    C = np.vectorize(lambda u, v: appendix_b_contribution(u, v, n=1.0, gamma=1.0))(UU, VV)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    im0 = axes[0].contourf(UU, VV, W, levels=20, cmap="viridis")
    plt.colorbar(im0, ax=axes[0])
    axes[0].set_title("MGS Kernel Weight w(u_i, u_j), n=gamma=1")
    axes[0].set_xlabel("u_i")
    axes[0].set_ylabel("u_j")

    im1 = axes[1].contourf(UU, VV, C, levels=20, cmap="RdBu_r")
    plt.colorbar(im1, ax=axes[1])
    axes[1].set_title("Signed Contribution c(u_i, u_j) = sign(u_i u_j) * w")
    axes[1].set_xlabel("u_i")
    axes[1].set_ylabel("u_j")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp3_kernel_surface.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")


def _plot_n_sensitivity(n_sensitivity: dict):
    """Plot pair(0,1) MGS score vs n value."""
    if not n_sensitivity:
        return
    n_vals = sorted(n_sensitivity.keys())
    pair_scores = [n_sensitivity[n]["pair_01_score"] for n in n_vals]
    mean_offdiag = [n_sensitivity[n]["off_diag_mean"] for n in n_vals]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(n_vals, pair_scores, "o-", color="#1f77b4", lw=2)
    axes[0].set_xlabel("Mismatch parameter n")
    axes[0].set_ylabel("MGS score (correlated pair)")
    axes[0].set_title("MGS Score vs n (Correlated Pair)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(n_vals, mean_offdiag, "s-", color="#ff7f0e", lw=2)
    axes[1].set_xlabel("Mismatch parameter n")
    axes[1].set_ylabel("Mean |off-diagonal| score")
    axes[1].set_title("Mean Off-Diagonal MGS vs n")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp3_n_sensitivity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")


if __name__ == "__main__":
    run_exp3()
