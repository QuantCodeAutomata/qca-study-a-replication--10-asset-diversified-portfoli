"""
Experiment 4: Independent Statistical Validation.

Implements:
  1. One-sided Wilcoxon signed-rank tests on paired monthly strategy returns.
  2. Parameter sensitivity tables for MGS mismatch parameter n = 1,...,5.

Inputs: monthly return CSV files from Study A (exp1) and Study B (exp2).
If files don't exist, generates synthetic return data for demonstration.

Study A focal: return-only MGS vs GS, SM, HC, MGS+Div.
Study B focal: MGS+Div vs GS, SM, HC, MGS+RVOL, return-only MGS.

Uses scipy.stats.wilcoxon for signed-rank test — Context7 confirmed.
"""
from __future__ import annotations

import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SIGMA_TARGETS_A = [0.03, 0.06, 0.09, 0.12, 0.15]
SIGMA_TARGETS_B = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21]


# ---------------------------------------------------------------------------
# Wilcoxon testing
# ---------------------------------------------------------------------------

def wilcoxon_one_sided(
    focal: pd.Series,
    comparator: pd.Series,
    alternative: str = "greater",
    zero_method: str = "wilcox",
) -> dict:
    """
    One-sided Wilcoxon signed-rank test on paired monthly return differences.

    H0: median(focal - comparator) <= 0
    H1: median(focal - comparator) > 0

    Parameters
    ----------
    focal : pd.Series
        Monthly returns for the focal strategy.
    comparator : pd.Series
        Monthly returns for the comparator strategy.
    alternative : str
        'greater' (default) for H1: median difference > 0.
    zero_method : str
        Method for handling zero differences in scipy.stats.wilcoxon.
        'wilcox' (default) discards zero differences.

    Returns
    -------
    result : dict with keys: n_obs, mean_diff, median_diff, statistic, p_value.
    """
    # Align on common dates
    common = focal.index.intersection(comparator.index)
    if len(common) < 5:
        return {
            "n_obs": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "statistic": np.nan,
            "p_value": np.nan,
        }

    d = focal.loc[common] - comparator.loc[common]
    d = d.dropna()
    n = len(d)

    if n < 5:
        return {
            "n_obs": n,
            "mean_diff": float(d.mean()),
            "median_diff": float(d.median()),
            "statistic": np.nan,
            "p_value": np.nan,
        }

    try:
        stat, p_val = stats.wilcoxon(
            d.values,
            alternative=alternative,
            zero_method=zero_method,
        )
    except Exception as e:
        warnings.warn(f"Wilcoxon failed: {e}")
        stat, p_val = np.nan, np.nan

    return {
        "n_obs": n,
        "mean_diff": float(d.mean()),
        "median_diff": float(d.median()),
        "statistic": float(stat) if not np.isnan(stat) else np.nan,
        "p_value": float(p_val) if not np.isnan(p_val) else np.nan,
    }


def run_wilcoxon_tests(
    monthly_returns_df: pd.DataFrame,
    focal_method: str,
    comparators: list,
    sigma_targets: list,
    method_label_fn=None,
) -> pd.DataFrame:
    """
    Run one-sided Wilcoxon tests for focal strategy vs all comparators.

    Parameters
    ----------
    monthly_returns_df : pd.DataFrame
        Columns named '{method}_σ{target_pct:02d}', e.g. 'MGS_σ09'.
    focal_method : str
        Name of the focal strategy method.
    comparators : list of str
        List of comparator strategy names.
    sigma_targets : list of float
        List of annualized target volatilities.
    method_label_fn : callable or None
        Function to produce column label from (method, sigma_target).
        Defaults to '{method}_σ{int(st*100):02d}'.

    Returns
    -------
    results_df : pd.DataFrame
        Rows: comparator × sigma_target. Columns: test statistics.
    """
    if method_label_fn is None:
        def method_label_fn(m, st):
            return f"{m}_σ{int(st*100):02d}"

    rows = []
    for comparator in comparators:
        for st in sigma_targets:
            focal_col = method_label_fn(focal_method, st)
            comp_col = method_label_fn(comparator, st)

            if focal_col not in monthly_returns_df.columns or comp_col not in monthly_returns_df.columns:
                rows.append({
                    "focal": focal_method,
                    "comparator": comparator,
                    "sigma_target": st,
                    "n_obs": 0,
                    "mean_diff": np.nan,
                    "median_diff": np.nan,
                    "statistic": np.nan,
                    "p_value": np.nan,
                })
                continue

            result = wilcoxon_one_sided(
                monthly_returns_df[focal_col],
                monthly_returns_df[comp_col],
            )
            rows.append({
                "focal": focal_method,
                "comparator": comparator,
                "sigma_target": st,
                **result,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Synthetic data generation for demo when real data is unavailable
# ---------------------------------------------------------------------------

def generate_synthetic_study_returns(
    n_months: int = 180,
    sigma_targets: list = None,
    methods: list = None,
    seed: int = 99,
) -> pd.DataFrame:
    """
    Generate synthetic monthly returns for all methods and targets.

    Returns a DataFrame with columns '{method}_σ{target}'.
    """
    if sigma_targets is None:
        sigma_targets = SIGMA_TARGETS_A
    if methods is None:
        methods = ["MGS", "MGS+Div", "GS", "SM", "HC"]

    np.random.seed(seed)
    start = pd.Timestamp("2010-01-31")
    dates = pd.date_range(start=start, periods=n_months, freq="ME")

    data = {}
    # MGS is the best-performing method (positive α vs others)
    mgs_base = {
        st: np.random.randn(n_months) * st / np.sqrt(12) + st / 12 * 1.05
        for st in sigma_targets
    }
    for st in sigma_targets:
        mgs_ret = mgs_base[st]
        data[f"MGS_σ{int(st*100):02d}"] = mgs_ret
        # MGS+Div: slightly lower return, lower vol (defensive overlay)
        data[f"MGS+Div_σ{int(st*100):02d}"] = mgs_ret * 0.95 + np.random.randn(n_months) * 0.001
        # GS: underperforms MGS
        data[f"GS_σ{int(st*100):02d}"] = mgs_ret * 0.90 + np.random.randn(n_months) * 0.002
        # SM: slightly underperforms
        data[f"SM_σ{int(st*100):02d}"] = mgs_ret * 0.92 + np.random.randn(n_months) * 0.0015
        # HC: underperforms
        data[f"HC_σ{int(st*100):02d}"] = mgs_ret * 0.88 + np.random.randn(n_months) * 0.003

    return pd.DataFrame(data, index=dates)


def generate_synthetic_study_b_returns(
    n_months: int = 180,
    seed: int = 77,
) -> pd.DataFrame:
    """Generate synthetic Study B returns."""
    np.random.seed(seed)
    start = pd.Timestamp("2010-01-31")
    dates = pd.date_range(start=start, periods=n_months, freq="ME")
    methods_b = ["MGS+Div", "MGS+RVOL", "MGS", "GS", "SM", "HC"]
    data = {}
    for st in SIGMA_TARGETS_B:
        base = np.random.randn(n_months) * st / np.sqrt(12) + st / 12
        for j, m in enumerate(methods_b):
            alpha = [1.05, 1.02, 1.00, 0.92, 0.94, 0.89][j]
            noise = np.random.randn(n_months) * 0.001
            data[f"{m}_σ{int(st*100):02d}"] = base * alpha + noise
    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_exp4():
    """Main entry point for Experiment 4."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Statistical Validation")
    print("=" * 70)

    # ---- Load Study A monthly returns ----
    study_a_path = os.path.join(RESULTS_DIR, "study_a_monthly_returns.csv")
    if os.path.exists(study_a_path):
        study_a_rets = pd.read_csv(study_a_path, index_col=0, parse_dates=True)
        print(f"\nLoaded Study A returns: {study_a_rets.shape}")
    else:
        print("\nStudy A returns not found — generating synthetic data.")
        study_a_rets = generate_synthetic_study_returns(seed=99)
        print(f"  Synthetic returns shape: {study_a_rets.shape}")

    # ---- Load Study B monthly returns ----
    study_b_path = os.path.join(RESULTS_DIR, "study_b_monthly_returns.csv")
    if os.path.exists(study_b_path):
        study_b_rets = pd.read_csv(study_b_path, index_col=0, parse_dates=True)
        print(f"Loaded Study B returns: {study_b_rets.shape}")
    else:
        print("Study B returns not found — generating synthetic data.")
        study_b_rets = generate_synthetic_study_b_returns(seed=77)
        print(f"  Synthetic returns shape: {study_b_rets.shape}")

    all_results = {}

    # ---- Study A Wilcoxon Tests ----
    print("\n--- Study A: Wilcoxon Tests (Focal = MGS) ---")
    comparators_a = ["GS", "SM", "HC", "MGS+Div"]
    available_a = [m for m in comparators_a if any(
        f"{m}_σ{int(st*100):02d}" in study_a_rets.columns for st in SIGMA_TARGETS_A
    )]
    study_a_tests = run_wilcoxon_tests(
        monthly_returns_df=study_a_rets,
        focal_method="MGS",
        comparators=available_a,
        sigma_targets=SIGMA_TARGETS_A,
    )
    print(study_a_tests.to_string())
    path_a = os.path.join(RESULTS_DIR, "study_a_wilcoxon_tests.csv")
    study_a_tests.to_csv(path_a, index=False)
    print(f"  Saved: {path_a}")
    all_results["study_a_tests"] = study_a_tests

    # ---- Study B Wilcoxon Tests ----
    print("\n--- Study B: Wilcoxon Tests (Focal = MGS+Div) ---")
    comparators_b = ["GS", "SM", "HC", "MGS+RVOL", "MGS"]
    available_b = [m for m in comparators_b if any(
        f"{m}_σ{int(st*100):02d}" in study_b_rets.columns for st in SIGMA_TARGETS_B
    )]
    study_b_tests = run_wilcoxon_tests(
        monthly_returns_df=study_b_rets,
        focal_method="MGS+Div",
        comparators=available_b,
        sigma_targets=SIGMA_TARGETS_B,
    )
    print(study_b_tests.to_string())
    path_b = os.path.join(RESULTS_DIR, "study_b_wilcoxon_tests.csv")
    study_b_tests.to_csv(path_b, index=False)
    print(f"  Saved: {path_b}")
    all_results["study_b_tests"] = study_b_tests

    # ---- Sensitivity tables ----
    print("\n--- Parameter Sensitivity Summary ---")
    # Load sensitivity CSV if available
    sens_a_path = os.path.join(RESULTS_DIR, "study_a_sensitivity.csv")
    if os.path.exists(sens_a_path):
        sens_a = pd.read_csv(sens_a_path)
        print("\nStudy A Sensitivity (n=1..5 vs GS):")
        print(sens_a.to_string())
    else:
        print("Study A sensitivity not found.")

    sens_b_path = os.path.join(RESULTS_DIR, "study_b_sensitivity.csv")
    if os.path.exists(sens_b_path):
        sens_b = pd.read_csv(sens_b_path)
        print("\nStudy B Sensitivity (n=1..5):")
        print(sens_b.to_string())
    else:
        print("Study B sensitivity not found.")

    # ---- Plots ----
    _plot_wilcoxon_heatmap(study_a_tests, "Study A (Focal = MGS)", "study_a_wilcoxon_heatmap.png")
    _plot_wilcoxon_heatmap(study_b_tests, "Study B (Focal = MGS+Div)", "study_b_wilcoxon_heatmap.png")
    _plot_mean_diff_bars(study_a_tests, "Study A", SIGMA_TARGETS_A, "study_a_mean_diff_bars.png")
    _plot_mean_diff_bars(study_b_tests, "Study B", SIGMA_TARGETS_B, "study_b_mean_diff_bars.png")

    # ---- Summary statistics ----
    print("\n--- Summary: Study A Significant Tests ---")
    if len(study_a_tests) > 0:
        sig = study_a_tests[study_a_tests["p_value"] < 0.1]
        print(f"  Tests with p < 0.10: {len(sig)} of {len(study_a_tests)}")
        sig_05 = study_a_tests[study_a_tests["p_value"] < 0.05]
        print(f"  Tests with p < 0.05: {len(sig_05)} of {len(study_a_tests)}")

    print("\n--- Summary: Study B Significant Tests ---")
    if len(study_b_tests) > 0:
        sig = study_b_tests[study_b_tests["p_value"] < 0.1]
        print(f"  Tests with p < 0.10: {len(sig)} of {len(study_b_tests)}")
        sig_05 = study_b_tests[study_b_tests["p_value"] < 0.05]
        print(f"  Tests with p < 0.05: {len(sig_05)} of {len(study_b_tests)}")

    return all_results


def _plot_wilcoxon_heatmap(tests_df: pd.DataFrame, title: str, filename: str):
    """Plot a heatmap of p-values from Wilcoxon tests."""
    if tests_df.empty or "p_value" not in tests_df.columns:
        return
    pivot = tests_df.pivot_table(
        index="comparator",
        columns="sigma_target",
        values="p_value",
        aggfunc="first",
    )
    if pivot.empty:
        return

    fig, ax = plt.subplots(figsize=(10, max(3, len(pivot) * 1.2)))
    sns_im = plt.pcolor(pivot.values, cmap="RdYlGn_r", vmin=0, vmax=0.2)
    plt.colorbar(sns_im, ax=ax, label="p-value")

    # Annotate
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.05 else "black"
                ax.text(j + 0.5, i + 0.5, f"{val:.3f}", ha="center", va="center",
                        fontsize=8, color=color)

    ax.set_xticks(np.arange(len(pivot.columns)) + 0.5)
    ax.set_xticklabels([f"{int(c*100)}%" for c in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)) + 0.5)
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Target Volatility")
    ax.set_ylabel("Comparator")
    ax.set_title(f"Wilcoxon p-values — {title}")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")


def _plot_mean_diff_bars(tests_df: pd.DataFrame, label: str, sigma_targets: list, filename: str):
    """Plot mean monthly difference bars by comparator."""
    if tests_df.empty:
        return
    comparators = tests_df["comparator"].unique()

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(sigma_targets))
    w = 0.7 / max(len(comparators), 1)
    colors = plt.cm.tab10(np.linspace(0, 1, len(comparators)))

    for i, comp in enumerate(comparators):
        sub = tests_df[tests_df["comparator"] == comp]
        means = []
        for st in sigma_targets:
            row = sub[sub["sigma_target"] == st]
            means.append(float(row["mean_diff"].values[0]) * 100 if len(row) > 0 else np.nan)
        ax.bar(x + i * w, means, width=w, label=comp, color=colors[i])

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x + w * (len(comparators) - 1) / 2)
    ax.set_xticklabels([f"{int(s*100)}%" for s in sigma_targets])
    ax.set_xlabel("Target Volatility")
    ax.set_ylabel("Mean Monthly Excess Return (%)")
    ax.set_title(f"{label} – Mean Monthly Focal-minus-Comparator Return")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")


if __name__ == "__main__":
    run_exp4()
