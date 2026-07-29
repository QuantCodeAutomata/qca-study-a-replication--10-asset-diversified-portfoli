"""
Experiment 2: Study B – S&P 500 Top-30 Large-Cap Portfolio Backtest.

Approximated point-in-time large-cap study with monthly reconstitution.
WARNING: True point-in-time membership requires premium data (Compustat, FactSet).
This uses a survivorship-biased fixed set of historically large names.

Methods compared:
  - MGS: Return-only MGS (n=1, gamma=1)
  - MGS+Div: 50/50 blend (return MGS + 200-day price divergence MGS)
  - MGS+RVOL: 50/50 blend (return MGS + relative volume MGS)
  - GS: Original Gerber Statistic (c=0.5)
  - SM: Ledoit-Wolf shrinkage
  - HC: Historical covariance

Risk targets: 3%, 6%, 9%, 12%, 15%, 18%, 21% (annualized)
Estimation window: 60 months of monthly observations.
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.fetch_data import (
    fetch_study_b_daily,
    build_monthly_prices,
    build_monthly_volume,
    compute_returns_from_prices,
    get_risk_free_rate_approx,
    STUDY_B_APPROX_TICKERS,
)
from src.mgs_estimator import mgs_matrix, mgs_to_covariance, repair_psd_correlation, population_volatility
from src.gerber_statistic import gerber_covariance_matrix
from src.covariance import historical_covariance, ledoit_wolf_covariance
from src.signals import compute_200d_divergence, compute_relative_volume
from src.backtest import run_backtest, run_multi_target_backtest, summarize_multi_method, ASSUMPTIONS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SIGMA_TARGETS_B = [0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21]
ESTIMATION_WINDOW_MONTHS = 60
N_VALUES = [1, 2, 3, 4, 5]


def load_or_generate_study_b_data() -> tuple:
    """
    Load or generate Study B data.

    Returns:
        monthly_returns, monthly_div_200d, monthly_rvol, rf, tickers_used
    """
    api_key = os.getenv("MASSIVE_TOKEN", os.getenv("MASSIVE_API_KEY", ""))
    daily_data = {}

    if api_key:
        print("Fetching Study B daily data from Massive API...")
        daily_data = fetch_study_b_daily(api_key=api_key)
        print(f"  Retrieved: {list(daily_data.keys())}")
    else:
        print("  MASSIVE_TOKEN not set — generating synthetic data for Study B.")

    tickers = STUDY_B_APPROX_TICKERS

    if len(daily_data) >= 5:
        available_tickers = [t for t in tickers if t in daily_data]
        monthly_prices = build_monthly_prices({t: daily_data[t] for t in available_tickers})
        monthly_volume = build_monthly_volume({t: daily_data[t] for t in available_tickers})

        # 200-day divergence from daily prices
        daily_prices_all = pd.DataFrame(
            {t: daily_data[t]["close"] for t in available_tickers if "close" in daily_data[t].columns}
        )
        # Remove timezone
        daily_prices_all.index = daily_prices_all.index.tz_localize(None) if daily_prices_all.index.tz else daily_prices_all.index
        monthly_div_200d = compute_200d_divergence(daily_prices_all)
        monthly_rvol = compute_relative_volume(monthly_volume, sma_window=12)
        tickers_used = available_tickers
    else:
        print("  Generating synthetic data for Study B.")
        tickers_used, monthly_prices, monthly_volume = _generate_synthetic_study_b()
        # 200-day divergence: use simple monthly divergence as proxy
        monthly_div_200d = _synthetic_divergence(monthly_prices)
        monthly_rvol = compute_relative_volume(monthly_volume, sma_window=12)

    monthly_returns = compute_returns_from_prices(monthly_prices).dropna(how="all")

    if len(monthly_returns) > 0:
        rf = get_risk_free_rate_approx(
            str(monthly_returns.index[0].date()),
            str(monthly_returns.index[-1].date()),
        )
    else:
        rf = pd.Series(dtype=float)

    return monthly_returns, monthly_div_200d, monthly_rvol, rf, tickers_used


def _generate_synthetic_study_b() -> tuple:
    """Generate synthetic Study B data."""
    np.random.seed(123)
    tickers = STUDY_B_APPROX_TICKERS
    K = len(tickers)
    n_months = 12 * 15  # 15 years

    start_date = pd.Timestamp("2010-01-31")
    dates = pd.date_range(start=start_date, periods=n_months, freq="ME")

    # Correlated equity returns
    corr = np.full((K, K), 0.5)
    np.fill_diagonal(corr, 1.0)
    vols = np.random.uniform(0.02, 0.05, K)
    D = np.diag(vols)
    cov = D @ corr @ D + 1e-6 * np.eye(K)

    eigv, eigvec = np.linalg.eigh(cov)
    eigv = np.maximum(eigv, 1e-6)
    cov = eigvec @ np.diag(eigv) @ eigvec.T

    L = np.linalg.cholesky(cov)
    raw = np.random.randn(n_months, K) @ L.T
    drift = 0.005  # ~6% annual
    monthly_log_ret = raw + drift

    prices = np.exp(np.cumsum(monthly_log_ret, axis=0)) * 100
    monthly_prices = pd.DataFrame(prices, index=dates, columns=tickers)

    # Synthetic volume
    base_vol = np.random.uniform(1e6, 1e8, K)
    volume = np.abs(np.random.randn(n_months, K) * 0.2 + 1.0) * base_vol[None, :]
    monthly_volume = pd.DataFrame(volume, index=dates, columns=tickers)

    return tickers, monthly_prices, monthly_volume


def _synthetic_divergence(monthly_prices: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """Simple SMA divergence as 200-day proxy using monthly prices."""
    sma = monthly_prices.rolling(window=window, min_periods=window).mean()
    return monthly_prices / sma - 1.0


def _make_blended_mgs_cov_fn(
    signal_df: pd.DataFrame,
    tickers: list,
    signal_weight: float = 0.5,
    n: float = 1.0,
    gamma: float = 1.0,
    estimation_window: int = 60,
):
    """Factory: 50/50 return-MGS + signal-MGS covariance function."""
    def cov_fn(returns_window: np.ndarray):
        T = len(returns_window)
        M_ret = mgs_matrix(returns_window, n=n, gamma=gamma)

        sig_cols = [t for t in tickers if t in signal_df.columns]
        sig_avail = signal_df[sig_cols].dropna(how="any")
        T_sig = min(T, len(sig_avail))
        if T_sig >= 10:
            sig_window = sig_avail.iloc[-T_sig:].values
            M_sig = mgs_matrix(sig_window, n=n, gamma=gamma)
        else:
            M_sig = M_ret.copy()

        M_blended = (1 - signal_weight) * M_ret + signal_weight * M_sig
        M_blended = 0.5 * (M_blended + M_blended.T)
        np.fill_diagonal(M_blended, 1.0)

        eigv = np.linalg.eigvalsh(M_blended)
        if eigv.min() < 1e-8:
            M_blended = repair_psd_correlation(M_blended)

        Sigma, sigma = mgs_to_covariance(M_blended, returns_window)
        return Sigma, M_blended

    return cov_fn


def run_study_b():
    """Main entry point for Study B experiment."""
    print("\n" + "=" * 70)
    print("STUDY B: S&P 500 Top-30 Large-Cap Portfolio Backtest")
    print("=" * 70)

    monthly_returns, monthly_div_200d, monthly_rvol, rf, tickers = load_or_generate_study_b_data()

    # Align tickers
    monthly_returns = monthly_returns.dropna(axis=1, thresh=int(0.8 * len(monthly_returns)))
    tickers = list(monthly_returns.columns)
    K = len(tickers)
    print(f"\nAssets: {len(tickers)}, Period: {monthly_returns.index[0]} – {monthly_returns.index[-1]}")

    if K < 2:
        print("Insufficient data. Exiting Study B.")
        return pd.DataFrame()

    # Align signal DataFrames to available tickers
    div_cols = [t for t in tickers if t in monthly_div_200d.columns]
    rvol_cols = [t for t in tickers if t in monthly_rvol.columns]

    div_aligned = monthly_div_200d.reindex(columns=div_cols) if div_cols else pd.DataFrame()
    rvol_aligned = monthly_rvol.reindex(columns=rvol_cols) if rvol_cols else pd.DataFrame()

    # ---- Define covariance functions ----
    cov_fns = {
        "MGS": lambda w: (
            lambda M: (mgs_to_covariance(M, w)[0], M)
        )(_repair_if_needed(mgs_matrix(w, n=1, gamma=1))),
        "GS": lambda w: gerber_covariance_matrix(w, c=0.5),
        "SM": lambda w: ledoit_wolf_covariance(w),
        "HC": lambda w: historical_covariance(w),
    }

    if len(div_aligned) > 10:
        cov_fns["MGS+Div"] = _make_blended_mgs_cov_fn(
            div_aligned, tickers, signal_weight=0.5, n=1, gamma=1
        )
    else:
        cov_fns["MGS+Div"] = cov_fns["MGS"]

    if len(rvol_aligned) > 10:
        cov_fns["MGS+RVOL"] = _make_blended_mgs_cov_fn(
            rvol_aligned, tickers, signal_weight=0.5, n=1, gamma=1
        )
    else:
        cov_fns["MGS+RVOL"] = cov_fns["MGS"]

    # ---- Run backtests ----
    results_by_method = {}
    for method_name, cov_fn in cov_fns.items():
        print(f"\nRunning {method_name}...")
        results_by_method[method_name] = run_multi_target_backtest(
            monthly_returns=monthly_returns,
            covariance_fn=cov_fn,
            sigma_targets=SIGMA_TARGETS_B,
            freq_data="monthly",
            estimation_window_months=ESTIMATION_WINDOW_MONTHS,
            risk_free=rf,
            psi=0.001,
        )
        for st in SIGMA_TARGETS_B:
            stats = results_by_method[method_name][st]["stats"]
            print(f"  σ={st*100:.0f}% → GeoRet={stats.get('geo_return', np.nan):.4f}  "
                  f"Vol={stats.get('vol', np.nan):.4f}  Sharpe={stats.get('sharpe', np.nan):.3f}")

    # ---- Summary ----
    summary = summarize_multi_method(results_by_method, SIGMA_TARGETS_B)
    print("\n--- Study B Summary ---")
    print(summary.to_string())

    summary_path = os.path.join(RESULTS_DIR, "study_b_summary.csv")
    summary.to_csv(summary_path)
    print(f"  Saved: {summary_path}")

    # ---- Parameter sensitivity ----
    print("\n--- Study B Parameter Sensitivity (n=1..5) ---")
    sens_rows = []
    for n_val in N_VALUES:
        cov_fn_n = lambda w, nv=n_val: (
            lambda M: (mgs_to_covariance(M, w)[0], M)
        )(_repair_if_needed(mgs_matrix(w, n=nv, gamma=1)))
        for st in [0.09, 0.12, 0.15]:
            res = run_backtest(
                monthly_returns=monthly_returns,
                covariance_fn=cov_fn_n,
                sigma_target=st,
                freq_data="monthly",
                estimation_window_months=ESTIMATION_WINDOW_MONTHS,
                risk_free=rf,
                psi=0.001,
            )
            s = res["stats"]
            sens_rows.append({
                "n": n_val, "sigma_target": st,
                "geo_return": s.get("geo_return", np.nan),
                "vol": s.get("vol", np.nan),
                "sharpe": s.get("sharpe", np.nan),
                "max_drawdown": s.get("max_drawdown", np.nan),
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_path = os.path.join(RESULTS_DIR, "study_b_sensitivity.csv")
    sens_df.to_csv(sens_path, index=False)
    print(sens_df.to_string())
    print(f"  Saved: {sens_path}")

    # ---- Save monthly returns for Exp 4 ----
    monthly_rets_by_method = {}
    for method_name, by_target in results_by_method.items():
        for st in SIGMA_TARGETS_B:
            key = f"{method_name}_σ{int(st*100):02d}"
            monthly_rets_by_method[key] = by_target[st]["returns"]

    rets_df = pd.DataFrame(monthly_rets_by_method)
    rets_path = os.path.join(RESULTS_DIR, "study_b_monthly_returns.csv")
    rets_df.to_csv(rets_path)
    print(f"  Monthly returns saved: {rets_path}")

    # ---- Plots ----
    _plot_study_b(results_by_method, SIGMA_TARGETS_B)

    return summary


def _repair_if_needed(M: np.ndarray) -> np.ndarray:
    """Apply PSD repair to correlation matrix if needed."""
    eigv = np.linalg.eigvalsh(M)
    if eigv.min() < 1e-8:
        return repair_psd_correlation(M)
    return M


def _plot_study_b(results_by_method: dict, sigma_targets: list):
    """Generate Study B plots."""
    colors = {"MGS": "#1f77b4", "MGS+Div": "#ff7f0e", "MGS+RVOL": "#17becf",
              "GS": "#2ca02c", "SM": "#d62728", "HC": "#9467bd"}
    methods = list(results_by_method.keys())

    # Cumulative returns at 12% target
    st_plot = 0.12
    fig, ax = plt.subplots(figsize=(12, 6))
    for method in methods:
        if st_plot not in results_by_method[method]:
            continue
        ret = results_by_method[method][st_plot]["returns"]
        if len(ret) == 0:
            continue
        cum = (1.0 + ret).cumprod()
        ax.plot(cum.index, cum.values, label=method, color=colors.get(method))
    ax.set_title("Study B – Cumulative Returns (12% Target Volatility)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "study_b_cumulative_returns_12pct.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")

    # Geometric return bar
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(sigma_targets))
    w = 0.12
    for i, method in enumerate(methods):
        vals = [results_by_method[method].get(st, {}).get("stats", {}).get("geo_return", np.nan) * 100
                for st in sigma_targets]
        ax.bar(x + i * w, vals, width=w, label=method, color=colors.get(method))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"{int(s*100)}%" for s in sigma_targets])
    ax.set_xlabel("Target Volatility")
    ax.set_ylabel("Annualized Geometric Return (%)")
    ax.set_title("Study B – Geometric Return by Method and Risk Sleeve")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "study_b_geo_returns_bar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved: {path}")


if __name__ == "__main__":
    run_study_b()
