"""
Signal computation for multi-signal MGS overlays.

Signals implemented:
  1. 4-week divergence (Study A, weekly data):
       Div_i,t^(4W) = P_i,t^(W) / SMA_4(P_i^(W))_t - 1
     where P_i,t^(W) is the weekly closing price and SMA_4 is the trailing
     4-week simple moving average of weekly closes.

  2. 200-day price divergence (Study B, daily data → month-end):
       Div_i,t^(200D) = AdjClose_i,t / MA_200(AdjClose_i)_t - 1
     where MA_200 is the trailing 200-trading-day moving average.

  3. Relative volume (Study B):
       RVOL_i,t = V_i,t / SMA_12(V_i)_t
     where V_i,t is monthly volume and SMA_12 is the trailing 12-month SMA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_weekly_divergence_4w(
    weekly_prices: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute the 4-week price divergence signal from weekly closing prices.

    Div_i,t^(4W) = P_t / SMA4(P)_t - 1

    SMA4 includes the current week's close, so it is the mean of the
    current and 3 preceding weekly closes (window=4, min_periods=4).

    Parameters
    ----------
    weekly_prices : pd.DataFrame
        DataFrame with weekly closing prices (index=date, columns=assets).

    Returns
    -------
    div : pd.DataFrame
        4-week divergence signal. NaN where SMA is undefined.
    """
    sma4 = weekly_prices.rolling(window=4, min_periods=4).mean()
    div = weekly_prices / sma4 - 1.0
    return div


def compute_200d_divergence(
    daily_prices: pd.DataFrame,
    freq: str = "ME",
) -> pd.DataFrame:
    """
    Compute the 200-day price-trend divergence at each month-end.

    Div_i,t^(200D) = AdjClose_i,t / MA_200(AdjClose_i)_t - 1

    MA_200 uses daily closes up to and including the observation date
    (trailing 200 trading-day SMA, min_periods=200).

    Parameters
    ----------
    daily_prices : pd.DataFrame
        Daily adjusted closing prices (index=date, columns=assets).
    freq : str
        Resampling frequency for month-end. Default 'ME' (month-end).

    Returns
    -------
    div_monthly : pd.DataFrame
        Month-end 200-day divergence. NaN where MA is unavailable.
    """
    ma200 = daily_prices.rolling(window=200, min_periods=200).mean()
    div_daily = daily_prices / ma200 - 1.0
    # Sample at month-end
    div_monthly = div_daily.resample(freq).last()
    return div_monthly


def compute_relative_volume(
    monthly_volume: pd.DataFrame,
    sma_window: int = 12,
) -> pd.DataFrame:
    """
    Compute relative volume: V_t / SMA_12(V)_t.

    Parameters
    ----------
    monthly_volume : pd.DataFrame
        Monthly volume (index=date, columns=assets).
    sma_window : int
        Window for SMA (default 12 months).

    Returns
    -------
    rvol : pd.DataFrame
        Relative volume. NaN where SMA is unavailable.
    """
    sma = monthly_volume.rolling(window=sma_window, min_periods=sma_window).mean()
    rvol = monthly_volume / sma
    return rvol


def extract_signal_window(
    signal_series: pd.DataFrame,
    end_date: pd.Timestamp,
    window_obs: int,
    columns: list,
) -> np.ndarray:
    """
    Extract a trailing window of signal observations for specified columns.

    Parameters
    ----------
    signal_series : pd.DataFrame
        Full signal history (index=date, columns=assets).
    end_date : pd.Timestamp
        Last date to include (month-end rebalance date, inclusive).
    window_obs : int
        Number of trailing observations to include.
    columns : list
        List of asset column names.

    Returns
    -------
    window : np.ndarray, shape (T, K) or None
        Extracted signal window. Returns None if insufficient data.
    """
    available = signal_series.loc[:end_date, columns].dropna(how="all")
    if len(available) < window_obs:
        return None
    window_df = available.iloc[-window_obs:]
    # Drop rows with any NaN
    window_df = window_df.dropna(how="any")
    if len(window_df) < 2:
        return None
    return window_df.values
