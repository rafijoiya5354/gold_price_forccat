"""
ml/utils/api_fetcher.py
Lightweight wrapper around yfinance for live market data fetching.
Handles rate limits, failures, and returns clean dicts for the Flask API.
"""

import logging
from datetime import datetime, timedelta

import pandas as pd

logger = logging.getLogger(__name__)

TICKERS = {
    "gold":  "GC=F",
    "oil":   "CL=F",
    "dxy":   "DX-Y.NYB",
}


def _download(ticker: str, period: str = "5d") -> pd.DataFrame:
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        return df
    except Exception as e:
        logger.error("yfinance error for %s: %s", ticker, e)
        return pd.DataFrame()


def get_spot_prices() -> dict:
    """
    Return the latest spot prices for gold, oil, and DXY.

    Returns
    -------
    dict { gold, oil, dxy, changes, timestamp }
    """
    result = {}
    for key, ticker in TICKERS.items():
        df = _download(ticker, "5d")
        if df.empty or "Close" not in df.columns:
            result[key] = None
            result[f"{key}_change"] = None
        else:
            closes = df["Close"].dropna()
            result[key]          = round(float(closes.iloc[-1]), 2)
            result[f"{key}_change"] = (
                round((float(closes.iloc[-1]) / float(closes.iloc[-2]) - 1) * 100, 3)
                if len(closes) >= 2 else None
            )

    result["timestamp"] = datetime.utcnow().isoformat() + "Z"
    return result


def get_price_history(key: str, period: str = "1y") -> list:
    """
    Return OHLCV history as a list of dicts for a given asset.

    Parameters
    ----------
    key    : 'gold', 'oil', or 'dxy'
    period : yfinance period string (1mo, 3mo, 1y, 5y, max)
    """
    ticker = TICKERS.get(key)
    if not ticker:
        return []
    df = _download(ticker, period)
    if df.empty:
        return []
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    records = df[["Date", "Close"]].dropna()
    records.columns = ["date", "close"]
    return records.to_dict(orient="records")
