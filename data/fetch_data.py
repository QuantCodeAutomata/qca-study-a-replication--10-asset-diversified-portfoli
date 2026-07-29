"""
Data fetching for 10-asset Study A and S&P 500 large-cap Study B.

Data source: Massive REST API (requires MASSIVE_TOKEN env variable).

Study A – Fixed 10-asset universe proxies:
  Tickers are ETF proxies for the underlying index series. Data availability
  starts at ETF inception; the common period is constrained by the latest-
  starting ETF (approx 2007 for full suite).

  Asset                          Ticker   Approx inception
  -------------------------------------------------------
  S&P 500                        SPY      1993-01
  Russell 2000                   IWM      2000-05
  MSCI EAFE                      EFA      2001-08
  MSCI Emerging Markets          EEM      2003-04
  Nasdaq 100                     QQQ      1999-03
  Bloomberg US Agg Bond          AGG      2003-09
  Bloomberg US HY Bond           HYG      2007-04
  FTSE NAREIT All Equity REITs   VNQ      2004-09
  Gold                           GLD      2004-11
  S&P GSCI Commodity Index       GSG      2006-07

Assumption: Earliest common start for all 10 assets is 2007-07.
  Out-of-sample test period: 2007-07 to 2025-12.
  In-sample/estimation warm-up: 36 months before 2007-07, i.e., from 2004-07.

Study B – S&P 500 Top-30 large-cap:
  Requires point-in-time constituent membership. This is approximated using
  a fixed set of historically large S&P 500 constituents where available.
  This introduces survivorship bias; it is documented as an assumption.
  IMPORTANT: A true point-in-time implementation requires premium data.

Aggregation convention:
  - Weekly: last trading day of each ISO week (W-FRI or last available).
  - Monthly: last trading day of each calendar month (ME).
"""
from __future__ import annotations

import os
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from massive import RESTClient

    HAS_MASSIVE = True
except ImportError:
    HAS_MASSIVE = False
    warnings.warn("massive package not available; data fetching disabled.")


# ---------------------------------------------------------------------------
# Study A: 10-asset fixed universe
# ---------------------------------------------------------------------------

STUDY_A_TICKERS: Dict[str, str] = {
    "SPY": "S&P 500",
    "IWM": "Russell 2000",
    "EFA": "MSCI EAFE",
    "EEM": "MSCI Emerging Markets",
    "QQQ": "Nasdaq 100",
    "AGG": "Bloomberg US Agg Bond",
    "HYG": "Bloomberg US HY Bond",
    "VNQ": "FTSE NAREIT All Equity REITs",
    "GLD": "Gold",
    "GSG": "S&P GSCI Commodity",
}

# Earliest date we want to fetch raw data from (for 36-month warm-up)
STUDY_A_FETCH_START = "2004-01-01"
STUDY_A_FETCH_END = "2025-12-31"


def _fetch_daily_aggs(
    ticker: str,
    from_date: str,
    to_date: str,
    client: "RESTClient",
    max_retries: int = 3,
    pause: float = 0.5,
) -> pd.DataFrame:
    """
    Fetch daily OHLCV aggregate bars from Massive API.

    Parameters
    ----------
    ticker : str
        Asset ticker.
    from_date, to_date : str
        Date range in YYYY-MM-DD format.
    client : RESTClient
        Authenticated Massive REST client.
    max_retries : int
        Retry attempts on transient errors.
    pause : float
        Pause between retries in seconds.

    Returns
    -------
    df : pd.DataFrame
        Daily OHLCV with DatetimeIndex UTC, columns: open, high, low, close, volume.
    """
    for attempt in range(max_retries):
        try:
            aggs = []
            for bar in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=from_date,
                to=to_date,
                adjusted=True,
                limit=50000,
            ):
                aggs.append(bar)
            break
        except Exception as e:
            if attempt == max_retries - 1:
                warnings.warn(f"Failed to fetch {ticker}: {e}")
                return pd.DataFrame()
            time.sleep(pause * (2 ** attempt))

    if not aggs:
        return pd.DataFrame()

    rows = []
    for bar in aggs:
        rows.append(
            {
                "date": pd.Timestamp(bar.timestamp, unit="ms", tz="UTC").normalize(),
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
            }
        )
    df = pd.DataFrame(rows).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def fetch_study_a_daily(
    tickers: Optional[List[str]] = None,
    from_date: str = STUDY_A_FETCH_START,
    to_date: str = STUDY_A_FETCH_END,
    api_key: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Fetch daily adjusted OHLCV for all Study A tickers.

    Parameters
    ----------
    tickers : list of str or None
        Tickers to fetch. Defaults to all STUDY_A_TICKERS.
    from_date, to_date : str
        Date range.
    api_key : str or None
        Massive API key. Falls back to MASSIVE_TOKEN env var.

    Returns
    -------
    data : dict
        Mapping ticker → daily DataFrame.
    """
    if api_key is None:
        api_key = os.getenv("MASSIVE_TOKEN", os.getenv("MASSIVE_API_KEY", ""))
    if not HAS_MASSIVE or not api_key:
        warnings.warn("Cannot fetch: massive not installed or MASSIVE_TOKEN not set.")
        return {}

    if tickers is None:
        tickers = list(STUDY_A_TICKERS.keys())

    client = RESTClient(api_key=api_key)
    data = {}
    for ticker in tickers:
        df = _fetch_daily_aggs(ticker, from_date, to_date, client)
        if not df.empty:
            data[ticker] = df
        time.sleep(0.2)  # rate-limit courtesy pause
    return data


def build_weekly_prices(
    daily_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Construct weekly closing prices from daily data.

    Convention: last trading day of each ISO week (W-FRI in pandas resampling).

    Parameters
    ----------
    daily_data : dict
        Mapping ticker → daily DataFrame with 'close' column.

    Returns
    -------
    weekly_prices : pd.DataFrame
        Weekly closing prices (index=week-end date, columns=tickers).
    """
    series_list = {}
    for ticker, df in daily_data.items():
        if "close" not in df.columns:
            continue
        # Remove timezone for resampling convenience
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        s = pd.Series(df["close"].values, index=idx, name=ticker)
        weekly = s.resample("W-FRI").last()  # last price of each week ending Friday
        series_list[ticker] = weekly

    if not series_list:
        return pd.DataFrame()

    weekly_prices = pd.DataFrame(series_list)
    return weekly_prices.sort_index()


def build_monthly_prices(
    daily_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Construct month-end closing prices from daily data.

    Convention: last trading day of each calendar month.

    Parameters
    ----------
    daily_data : dict
        Mapping ticker → daily DataFrame with 'close' column.

    Returns
    -------
    monthly_prices : pd.DataFrame
        Month-end closing prices (index=month-end date, columns=tickers).
    """
    series_list = {}
    for ticker, df in daily_data.items():
        if "close" not in df.columns:
            continue
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        s = pd.Series(df["close"].values, index=idx, name=ticker)
        monthly = s.resample("ME").last()
        series_list[ticker] = monthly

    if not series_list:
        return pd.DataFrame()

    return pd.DataFrame(series_list).sort_index()


def build_monthly_volume(
    daily_data: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Aggregate daily volume to monthly totals.

    Parameters
    ----------
    daily_data : dict
        Mapping ticker → daily DataFrame with 'volume' column.

    Returns
    -------
    monthly_volume : pd.DataFrame
        Monthly total volume (index=month-end date, columns=tickers).
    """
    series_list = {}
    for ticker, df in daily_data.items():
        if "volume" not in df.columns:
            continue
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        s = pd.Series(df["volume"].values, index=idx, name=ticker)
        monthly = s.resample("ME").sum()
        series_list[ticker] = monthly

    if not series_list:
        return pd.DataFrame()

    return pd.DataFrame(series_list).sort_index()


def compute_returns_from_prices(
    prices: pd.DataFrame,
    log_returns: bool = False,
) -> pd.DataFrame:
    """
    Compute period-over-period returns from price series.

    Parameters
    ----------
    prices : pd.DataFrame
        Price series (any frequency).
    log_returns : bool
        If True, compute log returns. Default False (simple returns).

    Returns
    -------
    returns : pd.DataFrame
        Period returns; first row is NaN (dropped).
    """
    if log_returns:
        ret = np.log(prices).diff().dropna(how="all")
    else:
        ret = prices.pct_change().dropna(how="all")
    return ret


# ---------------------------------------------------------------------------
# Study B: S&P 500 Top-30 (approximation)
# ---------------------------------------------------------------------------

# Approximation: historically dominant S&P 500 large-caps with long histories.
# WARNING: This is NOT point-in-time; it introduces survivorship bias.
# True point-in-time requires premium data (e.g., Compustat, FactSet).
STUDY_B_APPROX_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "BRK-B", "JNJ", "JPM", "XOM",
    "UNH", "V", "PG", "CVX", "HD", "MA", "BAC", "ABBV", "PFE", "AVGO",
    "KO", "MRK", "LLY", "PEP", "COST", "TMO", "WMT", "MCD", "CSCO",
    "ACN", "ABT",
]

STUDY_B_FETCH_START = "2000-01-01"
STUDY_B_FETCH_END = "2025-12-31"


def fetch_study_b_daily(
    tickers: Optional[List[str]] = None,
    from_date: str = STUDY_B_FETCH_START,
    to_date: str = STUDY_B_FETCH_END,
    api_key: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Fetch daily adjusted OHLCV for Study B large-cap tickers.

    Assumption: Uses a fixed set of current large S&P 500 components as a
    survivorship-biased approximation. True point-in-time constituent data
    is not available via standard free APIs.

    Parameters
    ----------
    tickers : list of str or None
        Tickers. Defaults to STUDY_B_APPROX_TICKERS (top 30 approx).
    from_date, to_date : str
        Date range.
    api_key : str or None
        Massive API key.

    Returns
    -------
    data : dict
        Mapping ticker → daily DataFrame.
    """
    if api_key is None:
        api_key = os.getenv("MASSIVE_TOKEN", os.getenv("MASSIVE_API_KEY", ""))
    if not HAS_MASSIVE or not api_key:
        warnings.warn("Cannot fetch: massive not installed or MASSIVE_TOKEN not set.")
        return {}

    if tickers is None:
        tickers = STUDY_B_APPROX_TICKERS

    client = RESTClient(api_key=api_key)
    data = {}
    for ticker in tickers:
        df = _fetch_daily_aggs(ticker, from_date, to_date, client)
        if not df.empty:
            data[ticker] = df
        time.sleep(0.2)
    return data


# ---------------------------------------------------------------------------
# Risk-free rate (approximation)
# ---------------------------------------------------------------------------

def get_risk_free_rate_approx(
    start_date: str,
    end_date: str,
) -> pd.Series:
    """
    Approximate monthly risk-free rate from a constant 3M T-bill assumption.

    Note: True risk-free rate requires external data (FRED, etc.).
    This function returns a simple constant 2% annual rate (0.0017/month)
    as a placeholder. Replace with actual data for precise Sharpe ratios.

    Parameters
    ----------
    start_date, end_date : str
        Date range.

    Returns
    -------
    rf_monthly : pd.Series
        Monthly risk-free rate (approximately 0.02/12 per month).
    """
    dates = pd.date_range(start=start_date, end=end_date, freq="ME")
    rf = pd.Series(0.02 / 12, index=dates, name="risk_free")
    return rf
