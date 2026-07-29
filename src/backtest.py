"""
Portfolio backtest engine.

Implements the monthly rebalancing loop:
  - At each month-end rebalance date, build covariance estimate and solve optimizer.
  - Realize next-month returns, deduct transaction costs.
  - Store weights, returns, turnover, ex-ante vol.

Performance analytics:
  - Annualized geometric return
  - Annualized realized volatility
  - Sharpe ratio
  - Cumulative return
  - Maximum drawdown
  - Average monthly turnover

Convention decisions (logged as assumptions):
  - Expected return: historical mean of weekly/monthly returns over estimation window,
    annualized by multiplying by 52 (weekly) or 12 (monthly).
  - Transaction cost: deducted proportionally from next-month's return as:
      realized_return_net = realized_return_gross - psi * turnover
    where psi = 10 bps = 0.001.
  - Cash return: 0% (residual weight 1 - sum(w) earns nothing).
  - Risk-free rate: for Sharpe ratio, use annualized 3M T-bill rate if provided,
    else 0.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.optimizer import (
    optimize_target_risk,
    compute_turnover,
    ex_ante_volatility,
)


ASSUMPTIONS = {
    "expected_return_estimator": "historical_mean_annualized",
    "transaction_cost_deduction": "next_period_proportional",
    "cash_return": 0.0,
    "HC_denominator": "T-1 (ddof=1, numpy/pandas default)",
    "PSD_repair": "eigenvalue_clip_renormalize_unit_diagonal",
    "weekly_aggregation": "last_trading_day_of_each_ISO_week",
    "percentile_convention": "rank/T centered at 0.5",
    "turnover_formula": "0.5 * L1_norm(w_new - w_old)",
    "GS_threshold": 0.5,
    "psi_bps": 10,
    "initial_weights": "zero_vector",
    "missing_data_policy": "exclude_asset_if_insufficient_history",
}


def compute_performance_stats(
    returns: pd.Series,
    risk_free: Optional[pd.Series] = None,
    periods_per_year: int = 12,
) -> Dict[str, float]:
    """
    Compute standard portfolio performance statistics.

    Parameters
    ----------
    returns : pd.Series
        Monthly net portfolio returns.
    risk_free : pd.Series or None
        Monthly risk-free rate. If None, uses 0.
    periods_per_year : int
        12 for monthly, 52 for weekly.

    Returns
    -------
    stats : dict
        Keys: geo_return, vol, sharpe, cum_return, max_drawdown, n_periods.
    """
    n = len(returns)
    if n == 0:
        return {
            "geo_return": np.nan,
            "vol": np.nan,
            "sharpe": np.nan,
            "cum_return": np.nan,
            "max_drawdown": np.nan,
            "n_periods": 0,
        }

    # Annualized geometric return
    cum = (1.0 + returns).prod()
    geo_return = cum ** (periods_per_year / n) - 1.0

    # Annualized volatility
    vol = returns.std(ddof=1) * np.sqrt(periods_per_year)

    # Sharpe ratio
    if risk_free is not None:
        rf_aligned = risk_free.reindex(returns.index).fillna(0.0)
        excess = returns - rf_aligned
    else:
        excess = returns.copy()
    sharpe_num = excess.mean() * periods_per_year
    sharpe_den = excess.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = sharpe_num / sharpe_den if sharpe_den > 1e-12 else np.nan

    # Maximum drawdown
    cum_series = (1.0 + returns).cumprod()
    rolling_max = cum_series.cummax()
    drawdowns = (cum_series - rolling_max) / rolling_max
    max_drawdown = float(drawdowns.min())

    return {
        "geo_return": float(geo_return),
        "vol": float(vol),
        "sharpe": float(sharpe),
        "cum_return": float(cum - 1.0),
        "max_drawdown": float(max_drawdown),
        "n_periods": int(n),
    }


def run_backtest(
    monthly_returns: pd.DataFrame,
    covariance_fn,
    sigma_target: float,
    estimation_window_months: int = 36,
    freq_data: str = "monthly",
    signal_fn=None,
    risk_free: Optional[pd.Series] = None,
    psi: float = 0.001,
    n_param: float = 1.0,
    gamma_param: float = 1.0,
    half_life: Optional[float] = None,
    periods_per_year: int = 12,
    weekly_returns: Optional[pd.DataFrame] = None,
    weekly_signal: Optional[pd.DataFrame] = None,
    estimation_window_weeks: int = 156,
) -> Dict:
    """
    Run a monthly rebalancing backtest.

    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Monthly asset returns (index=month-end dates, columns=assets).
        Used for realized return computation and monthly-frequency covariance.
    covariance_fn : callable
        Function that takes (returns_window: np.ndarray) → (Sigma, M).
        Sigma should be in weekly or monthly variance units (not annualized).
    sigma_target : float
        Annualized target volatility (e.g., 0.06 for 6%).
    estimation_window_months : int
        Maximum trailing months for monthly covariance estimation.
    freq_data : str
        'weekly' or 'monthly' — which frequency to use for covariance estimation.
    signal_fn : callable or None
        If provided, used for multi-signal MGS overlay. Should take the estimation
        data and return a covariance matrix.
    risk_free : pd.Series or None
        Monthly risk-free rate aligned with monthly_returns index.
    psi : float
        L1 turnover penalty per unit weight (default 0.001 = 10 bps).
    n_param, gamma_param, half_life : float or None
        MGS kernel parameters (passed through to covariance_fn if needed).
    periods_per_year : int
        Periods per year for annualization (12 for monthly).
    weekly_returns : pd.DataFrame or None
        Weekly returns for weekly-frequency covariance estimation.
    weekly_signal : pd.DataFrame or None
        Weekly signal values (e.g., divergence) for multi-signal MGS.
    estimation_window_weeks : int
        Maximum trailing weeks for weekly covariance (default 156 = 36 months * ~4.33).

    Returns
    -------
    result : dict
        Keys: returns (pd.Series), weights (pd.DataFrame), turnover (pd.Series),
        ex_ante_vol (pd.Series), stats (dict), assumptions (dict).
    """
    rebalance_dates = monthly_returns.index
    assets = list(monthly_returns.columns)
    K = len(assets)

    portfolio_returns: List[float] = []
    portfolio_dates: List[pd.Timestamp] = []
    weights_list: List[np.ndarray] = []
    turnover_list: List[float] = []
    ex_ante_vol_list: List[float] = []

    w_prev = np.zeros(K)

    for i, date in enumerate(rebalance_dates[:-1]):  # last date has no next return
        next_date = rebalance_dates[i + 1]

        # ---- Build estimation window ----
        if freq_data == "weekly" and weekly_returns is not None:
            # Use weekly data for covariance; take up to estimation_window_weeks
            avail_weekly = weekly_returns.loc[:date, assets]
            avail_weekly = avail_weekly.dropna(how="any")
            if len(avail_weekly) < 10:  # require at least 10 weekly obs
                portfolio_returns.append(0.0)
                portfolio_dates.append(next_date)
                weights_list.append(w_prev.copy())
                turnover_list.append(0.0)
                ex_ante_vol_list.append(0.0)
                continue
            window_weekly = avail_weekly.iloc[-estimation_window_weeks:]
            returns_window = window_weekly.values
        else:
            # Monthly data
            avail_monthly = monthly_returns.loc[:date, assets]
            avail_monthly = avail_monthly.dropna(how="any")
            if len(avail_monthly) < 6:
                portfolio_returns.append(0.0)
                portfolio_dates.append(next_date)
                weights_list.append(w_prev.copy())
                turnover_list.append(0.0)
                ex_ante_vol_list.append(0.0)
                continue
            window_monthly = avail_monthly.iloc[-estimation_window_months:]
            returns_window = window_monthly.values

        # ---- Estimate covariance ----
        try:
            Sigma_freq, _ = covariance_fn(returns_window)
        except Exception as e:
            portfolio_returns.append(0.0)
            portfolio_dates.append(next_date)
            weights_list.append(w_prev.copy())
            turnover_list.append(0.0)
            ex_ante_vol_list.append(0.0)
            continue

        # Annualize covariance (weekly → annual: * 52, monthly → annual: * 12)
        scale = 52 if freq_data == "weekly" else 12
        Sigma_ann = Sigma_freq * scale

        # ---- Expected returns (historical mean, annualized) ----
        mu_freq = returns_window.mean(axis=0)
        mu_ann = mu_freq * scale

        # ---- Optimize ----
        try:
            w_new = optimize_target_risk(
                mu=mu_ann,
                Sigma=Sigma_ann,
                sigma_target=sigma_target,
                w_prev=w_prev,
                psi=psi,
            )
        except Exception:
            w_new = w_prev.copy()

        # ---- Compute turnover ----
        turnover = compute_turnover(w_new, w_prev)

        # ---- Ex-ante vol ----
        eav = ex_ante_volatility(w_new, Sigma_ann)

        # ---- Realize next-month return ----
        next_asset_returns = monthly_returns.loc[next_date, assets].values
        gross_return = float(w_new @ next_asset_returns)
        # Transaction cost: deduct psi * L1_turnover from realized return
        tc = psi * 2 * turnover  # round-trip cost = psi * sum|w_new - w_old|
        net_return = gross_return - tc

        portfolio_returns.append(net_return)
        portfolio_dates.append(next_date)
        weights_list.append(w_new.copy())
        turnover_list.append(turnover)
        ex_ante_vol_list.append(eav)

        w_prev = w_new.copy()

    if len(portfolio_dates) == 0:
        return {
            "returns": pd.Series(dtype=float),
            "weights": pd.DataFrame(columns=assets),
            "turnover": pd.Series(dtype=float),
            "ex_ante_vol": pd.Series(dtype=float),
            "stats": compute_performance_stats(pd.Series(dtype=float), risk_free),
            "assumptions": ASSUMPTIONS,
        }

    ret_series = pd.Series(portfolio_returns, index=pd.DatetimeIndex(portfolio_dates))
    weights_df = pd.DataFrame(weights_list, index=pd.DatetimeIndex(portfolio_dates), columns=assets)
    turnover_series = pd.Series(turnover_list, index=pd.DatetimeIndex(portfolio_dates))
    ex_ante_vol_series = pd.Series(ex_ante_vol_list, index=pd.DatetimeIndex(portfolio_dates))

    # Align risk-free rate
    rf_aligned = None
    if risk_free is not None:
        rf_aligned = risk_free.reindex(ret_series.index).fillna(0.0)

    stats = compute_performance_stats(ret_series, rf_aligned, periods_per_year=periods_per_year)
    stats["avg_turnover"] = float(turnover_series.mean())

    return {
        "returns": ret_series,
        "weights": weights_df,
        "turnover": turnover_series,
        "ex_ante_vol": ex_ante_vol_series,
        "stats": stats,
        "assumptions": ASSUMPTIONS,
    }


def run_multi_target_backtest(
    monthly_returns: pd.DataFrame,
    covariance_fn,
    sigma_targets: List[float],
    **kwargs,
) -> Dict[float, Dict]:
    """
    Run a backtest for multiple target volatility levels.

    Parameters
    ----------
    monthly_returns : pd.DataFrame
        Monthly asset returns.
    covariance_fn : callable
        Covariance estimator.
    sigma_targets : list of float
        List of annualized target volatilities.
    **kwargs
        Additional kwargs passed to run_backtest.

    Returns
    -------
    results : dict
        Mapping sigma_target → backtest result dict.
    """
    results = {}
    for sigma_target in sigma_targets:
        results[sigma_target] = run_backtest(
            monthly_returns=monthly_returns,
            covariance_fn=covariance_fn,
            sigma_target=sigma_target,
            **kwargs,
        )
    return results


def summarize_multi_method(
    results_by_method: Dict[str, Dict[float, Dict]],
    sigma_targets: List[float],
) -> pd.DataFrame:
    """
    Produce a summary DataFrame of performance stats across methods and risk sleeves.

    Parameters
    ----------
    results_by_method : dict
        {method_name: {sigma_target: result_dict}}
    sigma_targets : list of float

    Returns
    -------
    summary : pd.DataFrame
        MultiIndex (method, sigma_target) with stat columns.
    """
    rows = []
    for method, by_target in results_by_method.items():
        for st in sigma_targets:
            if st not in by_target:
                continue
            s = by_target[st]["stats"]
            rows.append(
                {
                    "method": method,
                    "sigma_target": st,
                    "geo_return": s.get("geo_return", np.nan),
                    "vol": s.get("vol", np.nan),
                    "sharpe": s.get("sharpe", np.nan),
                    "cum_return": s.get("cum_return", np.nan),
                    "max_drawdown": s.get("max_drawdown", np.nan),
                    "avg_turnover": s.get("avg_turnover", np.nan),
                    "n_periods": s.get("n_periods", 0),
                }
            )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index(["method", "sigma_target"])
    return df
