"""
Experiment 1: Study A – 10-Asset Diversified Portfolio Backtest.

Replicates the paper's fixed-universe 10-asset empirical study with monthly
rebalancing and weekly estimation inputs.

Methods compared:
  - MGS: Modified Gerber Statistic (return-only), baseline n=1, gamma=1
  - MGS+Div: 50/50 blend of return-MGS and 4-week divergence MGS
  - GS: Original Gerber Statistic (c=0.5)
  - SM: Ledoit-Wolf shrinkage
  - HC: Historical covariance (sample cov, ddof=1)

Risk targets: 3%, 6%, 9%, 12%, 15% (annualized)
Parameter sensitivity: n = 1,...,5 for MGS vs GS.

All results saved to results/.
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
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.fetch_data import (
    fetch_study_a_daily,
    build_weekly_prices,
    build_monthly_prices,
    compute_returns_from_prices,
    get_risk_free_rate_approx,
    STUDY_A_TICKERS,
)
from src.mgs_estimator import mgs_covariance_matrix, multi_signal_mgs, mgs_to_covariance, repair_psd_correlation
from src.gerber_statistic import gerber_covariance_matrix
from src.covariance import historical_covariance, ledoit_wolf_covariance
from src.signals import compute_weekly_divergence_4w, extract_signal_window
from src.backtest import run_backtest, run_multi_target_backtest, summarize_multi_method, ASSUMPTIONS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SIGMA_TARGETS = [0.03, 0.06, 0.09, 0.12, 0.15]
N_VALUES = [1, 2, 3, 4, 5]
ESTIMATION_WINDOW_WEEKS = 156  # up to 36 months * 4.33 weeks ≈ 156 weeks


def load_or_generate_data() -> tuple:
    """
    Fetch or generate synthetic study data.

    Returns weekly_returns, monthly_returns, weekly_divergence_4w,
    risk_free_monthly, and the list of tickers used.
    """
    api_key = os.getenv("MASSIVE_TOKEN", os.getenv("MASSIVE_API_KEY", ""))
    daily_data = {}

    if api_key:
        print("Fetching Study A daily data from Massive API...")
        daily_data = fetch_study_a_daily(api_key=api_key)
        print(f"  Retrieved data for tickers: {list(daily_data.keys())}")
    else:
        print("  MASSIVE_TOKEN not set — generating synthetic data for Study A.")

    tickers = list(STUDY_A_TICKERS.keys())

    if len(daily_data) >= 5:
        # Use fetched data
        available_tickers = [t for t in tickers if t in daily_data]
        weekly_prices = build_weekly_prices({t: daily_data[t] for t in available_tickers})
        monthly_prices = build_monthly_prices({t: daily_data[t] for t in available_tickers})
        tickers_used = available_tickers
    else:
        # Synthetic data for testing/demo
        print("  Generating synthetic data for Study A (insufficient Massive data).")
        tickers_used, weekly_prices, monthly_prices = _generate_synthetic_study_a()

    # Compute returns
    weekly_returns = compute_returns_from_prices(weekly_prices).dropna(how="all")
    monthly_returns = compute_returns_from_prices(monthly_prices).dropna(how="all")

    # 4-week divergence signal (from weekly prices)
    from src.signals import compute_weekly_divergence_4w
    weekly_div = compute_weekly_divergence_4w(weekly_prices)

    # Risk-free rate
    if len(monthly_returns) > 0:
        rf = get_risk_free_rate_approx(
            str(monthly_returns.index[0].date()),
            str(monthly_returns.index[-1].date()),
        )
    else:
        rf = pd.Series(dtype=float)

    return weekly_returns, monthly_returns, weekly_div, rf, tickers_used


def _generate_synthetic_study_a() -> tuple:
    """
    Generate correlated synthetic price series for 10 assets to demonstrate
    the full methodology when real data is unavailable.

    Returns tickers_used, weekly_prices, monthly_prices.
    """
    np.random.seed(42)
    tickers = list(STUDY_A_TICKERS.keys())
    K = len(tickers)
    # Generate 2 years of weekly data
    n_weeks = 52 * 19  # ~19 years (2007–2025)
    start_date = pd.Timestamp("2007-01-05")  # first Friday
    dates_weekly = pd.date_range(start=start_date, periods=n_weeks, freq="W-FRI")

    # Simple correlation structure
    corr_base = np.full((K, K), 0.35)
    np.fill_diagonal(corr_base, 1.0)
    corr_base[5:7, :] = 0.05
    corr_base[:, 5:7] = 0.05
    corr_base[5:7, 5:7] = 1.0
    np.fill_diagonal(corr_base, 1.0)
    # PSD repair
    eigv, eigvec = np.linalg.eigh(corr_base)
    eigv = np.maximum(eigv, 0.01)
    corr_base = eigvec @ np.diag(eigv) @ eigvec.T
    d = np.sqrt(np.diag(corr_base))
    corr_base = corr_base / np.outer(d, d)
    np.fill_diagonal(corr_base, 1.0)

    vols_weekly = np.array([0.018, 0.022, 0.020, 0.025, 0.023, 0.008, 0.012, 0.020, 0.016, 0.020])
    D = np.diag(vols_weekly)
    cov_weekly = D @ corr_base @ D

    # Generate weekly returns
    L = np.linalg.cholesky(cov_weekly + 1e-8 * np.eye(K))
    raw = np.random.randn(n_weeks, K) @ L.T
    drift = np.array([0.0002, 0.0002, 0.0001, 0.0002, 0.0003, 0.0001, 0.0002, 0.0001, 0.00015, 0.0001])
    weekly_log_returns = raw + drift[None, :]

    # Convert to prices
    prices = np.exp(np.cumsum(weekly_log_returns, axis=0)) * 100
    weekly_prices = pd.DataFrame(prices, index=dates_weekly, columns=tickers)

    # Derive monthly prices
    monthly_prices = weekly_prices.resample("ME").last()

    return tickers, weekly_prices, monthly_prices


def make_mgs_cov_fn(n: float = 1.0, gamma: float = 1.0):
    """Factory for return-only MGS covariance function."""
    def cov_fn(returns_window: np.ndarray):
        return mgs_covariance_matrix(returns_window, n=n, gamma=gamma)
    return cov_fn


def make_mgs_div_cov_fn(
    weekly_div: pd.DataFrame,
    tickers: list,
    n: float = 1.0,
    gamma: float = 1.0,
    estimation_window_weeks: int = 156,
):
    """
    Factory for MGS+Div covariance function.

    Closes over weekly_div to build the blended 50/50 covariance at each call.
    Since the backtest calls covariance_fn(returns_window) without the date,
    we inject the latest available date from the returns_window length.
    """
    def cov_fn(returns_window: np.ndarray):
        T, K = returns_window.shape
        # Compute return-only MGS
        from src.mgs_estimator import mgs_matrix, mgs_to_covariance, repair_psd_correlation, population_volatility
        M_ret = mgs_matrix(returns_window, n=n, gamma=gamma)

        # For divergence MGS, use same-length divergence window
        # Extract div window aligned to the returns_window length
        # Note: We use only the available div data with the same T
        div_cols = [t for t in tickers if t in weekly_div.columns]
        div_avail = weekly_div[div_cols].dropna(how="any")
        T_div = min(T, len(div_avail))
        if T_div >= 10:
            div_window = div_avail.iloc[-T_div:].values
            M_div = mgs_matrix(div_window, n=n, gamma=gamma)
        else:
            M_div = M_ret.copy()

        # 50/50 blend
        M_blended = 0.5 * M_ret + 0.5 * M_div
        M_blended = 0.5 * (M_blended + M_blended.T)
        np.fill_diagonal(M_blended, 1.0)

        # PSD check
        eigv = np.linalg.eigvalsh(M_blended)
        if eigv.min() < 1e-8:
            M_blended = repair_psd_correlation(M_blended)

        Sigma, sigma = mgs_to_covariance(M_blended, returns_window)
        return Sigma, M_blended

    return cov_fn


def run_study_a():
    """Main entry point for Study A experiment."""
    print("\n" + "=" * 70)
    print("STUDY A: 10-Asset Diversified Portfolio Backtest")
    print("=" * 70)

    # Load data
    weekly_returns, monthly_returns, weekly_div, rf, tickers = load_or_generate_data()
    print(f"\nTickers: {tickers}")
    print(f"Weekly returns shape: {weekly_returns.shape}")
    print(f"Monthly returns shape: {monthly_returns.shape}")
    if len(monthly_returns) > 0:
        print(f"Monthly return period: {monthly_returns.index[0]} to {monthly_returns.index[-1]}")

    # Drop columns with excessive NaN
    weekly_returns = weekly_returns.dropna(axis=1, thresh=int(0.8 * len(weekly_returns)))
    monthly_returns = monthly_returns.dropna(axis=1, thresh=int(0.8 * len(monthly_returns)))
    tickers = list(monthly_returns.columns)
    K = len(tickers)
    print(f"Assets after filtering: {tickers}")

    if K < 2:
        print("Insufficient data. Exiting Study A.")
        return pd.DataFrame()

    # ---- Define covariance functions ----
    cov_fns = {
        "MGS": make_mgs_cov_fn(n=1, gamma=1),
        "MGS+Div": make_mgs_div_cov_fn(weekly_div, tickers, n=1, gamma=1),
        "GS": lambda w: gerber_covariance_matrix(w, c=0.5),
        "SM": lambda w: ledoit_wolf_covariance(w),
        "HC": lambda w: historical_covariance(w),
    }

    # ---- Run backtests ----
    results_by_method = {}
    for method_name, cov_fn in cov_fns.items():
        print(f"\nRunning {method_name}...")
        results_by_method[method_name] = run_multi_target_backtest(
            monthly_returns=monthly_returns,
            covariance_fn=cov_fn,
            sigma_targets=SIGMA_TARGETS,
            freq_data="weekly",
            weekly_returns=weekly_returns.reindex(columns=tickers),
            estimation_window_weeks=ESTIMATION_WINDOW_WEEKS,
            risk_free=rf,
            psi=0.001,
        )
        for st in SIGMA_TARGETS:
            stats = results_by_method[method_name][st]["stats"]
            print(f"  σ={st*100:.0f}% → GeoRet={stats.get('geo_return', np.nan):.4f}  "
                  f"Vol={stats.get('vol', np.nan):.4f}  Sharpe={stats.get('sharpe', np.nan):.3f}  "
                  f"MDD={stats.get('max_drawdown', np.nan):.4f}  "
                  f"TO={stats.get('avg_turnover', np.nan):.4f}")

    # ---- Summary table ----
    summary = summarize_multi_method(results_by_method, SIGMA_TARGETS)
    print("\n--- Study A Summary ---")
    print(summary.to_string())

    summary_path = os.path.join(RESULTS_DIR, "study_a_summary.csv")
    summary.to_csv(summary_path)
    print(f"  Saved: {summary_path}")

    # ---- Parameter sensitivity: n = 1..5 ----
    print("\n--- Parameter Sensitivity (MGS vs GS, n=1..5) ---")
    sensitivity_rows = []
    for n_val in N_VALUES:
        cov_mgs_n = make_mgs_cov_fn(n=n_val, gamma=1)
        for st in SIGMA_TARGETS:
            res_mgs = run_backtest(
                monthly_returns=monthly_returns,
                covariance_fn=cov_mgs_n,
                sigma_target=st,
                freq_data="weekly",
                weekly_returns=weekly_returns.reindex(columns=tickers),
                estimation_window_weeks=ESTIMATION_WINDOW_WEEKS,
                risk_free=rf,
                psi=0.001,
            )
            s = res_mgs["stats"]
            sensitivity_rows.append({
                "n": n_val,
                "method": "MGS",
                "sigma_target": st,
                "geo_return": s.get("geo_return", np.nan),
                "vol": s.get("vol", np.nan),
                "sharpe": s.get("sharpe", np.nan),
                "max_drawdown": s.get("max_drawdown", np.nan),
                "avg_turnover": s.get("avg_turnover", np.nan),
            })
        # GS for comparison (n not applicable but included for reference)
        res_gs = run_backtest(
            monthly_returns=monthly_returns,
            covariance_fn=lambda w: gerber_covariance_matrix(w, c=0.5),
            sigma_target=SIGMA_TARGETS[2],  # 9% sleeve
            freq_data="weekly",
            weekly_returns=weekly_returns.reindex(columns=tickers),
            estimation_window_weeks=ESTIMATION_WINDOW_WEEKS,
            risk_free=rf,
            psi=0.001,
        )
        s_gs = res_gs["stats"]
        sensitivity_rows.append({
            "n": n_val,
            "method": "GS",
            "sigma_target": SIGMA_TARGETS[2],
            "geo_return": s_gs.get("geo_return", np.nan),
            "vol": s_gs.get("vol", np.nan),
            "sharpe": s_gs.get("sharpe", np.nan),
            "max_drawdown": s_gs.get("max_drawdown", np.nan),
            "avg_turnover": s_gs.get("avg_turnover", np.nan),
        })

    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sens_path = os.path.join(RESULTS_DIR, "study_a_sensitivity.csv")
    sensitivity_df.to_csv(sens_path, index=False)
    print(sensitivity_df.to_string())
    print(f"  Saved: {sens_path}")

    # ---- Save monthly returns for Exp 4 ----
    monthly_rets_by_method = {}
    for method_name, by_target in results_by_method.items():
        for st in SIGMA_TARGETS:
            key = f"{method_name}_σ{int(st*100):02d}"
            monthly_rets_by_method[key] = by_target[st]["returns"]

    rets_df = pd.DataFrame(monthly_rets_by_method)
    rets_path = os.path.join(RESULTS_DIR, "study_a_monthly_returns.csv")
    rets_df.to_csv(rets_path)
    print(f"  Monthly returns saved: {rets_path}")

    # ---- Plots ----
    _plot_study_a(results_by_method, SIGMA_TARGETS)

    return summary


def _plot_study_a(results_by_method: dict, sigma_targets: list):
    """Generate Study A plots: cumulative returns and performance bars."""
    colors = {"MGS": "#1f77b4", "MGS+Div": "#ff7f0e", "GS": "#2ca02c",
              "SM": "#d62728", "HC": "#9467bd"}

    # Plot 1: Cumulative returns at 9% target
    st_plot = 0.09
    fig, ax = plt.subplots(figsize=(12, 6))
    for method, by_target in results_by_method.items():
        if st_plot not in by_target:
            continue
        ret = by_target[st_plot]["returns"]
        if len(ret) == 0:
            continue
        cum = (1.0 + ret).cumprod()
        ax.plot(cum.index, cum.values, label=method, color=colors.get(method))
    ax.set_title(f"Study A – Cumulative Returns (9% Target Volatility)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (1 = start)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "study_a_cumulative_returns_9pct.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")

    # Plot 2: Geometric return bar chart by risk sleeve
    methods = list(results_by_method.keys())
    geo_ret_data = {m: [] for m in methods}
    for m in methods:
        for st in sigma_targets:
            if st in results_by_method[m]:
                geo_ret_data[m].append(results_by_method[m][st]["stats"].get("geo_return", np.nan))
            else:
                geo_ret_data[m].append(np.nan)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(sigma_targets))
    w = 0.15
    for i, method in enumerate(methods):
        vals = [v * 100 for v in geo_ret_data[method]]
        ax.bar(x + i * w, vals, width=w, label=method, color=colors.get(method))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"{int(s*100)}%" for s in sigma_targets])
    ax.set_xlabel("Target Volatility")
    ax.set_ylabel("Annualized Geometric Return (%)")
    ax.set_title("Study A – Geometric Return by Method and Risk Sleeve")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "study_a_geo_returns_bar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")

    # Plot 3: Sharpe ratio comparison
    sharpe_data = {m: [] for m in methods}
    for m in methods:
        for st in sigma_targets:
            if st in results_by_method[m]:
                sharpe_data[m].append(results_by_method[m][st]["stats"].get("sharpe", np.nan))
            else:
                sharpe_data[m].append(np.nan)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, method in enumerate(methods):
        vals = sharpe_data[method]
        ax.bar(x + i * w, vals, width=w, label=method, color=colors.get(method))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"{int(s*100)}%" for s in sigma_targets])
    ax.set_xlabel("Target Volatility")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Study A – Sharpe Ratio by Method and Risk Sleeve")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "study_a_sharpe_bar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")


if __name__ == "__main__":
    run_study_a()
