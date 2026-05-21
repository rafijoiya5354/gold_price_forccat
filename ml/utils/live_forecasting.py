"""
ml/utils/live_forecasting.py
Fetches live market data via yfinance and produces next-day predictions.
Falls back to the last known historical values if the API is unavailable.
"""

import logging
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Ticker symbols
GOLD_TICKER = "GC=F"
OIL_TICKER  = "CL=F"
DXY_TICKER  = "DX-Y.NYB"


def _safe_fetch(ticker: str, period: str = "5d") -> float | None:
    """Fetch the latest closing price for a ticker. Returns None on failure."""
    try:
        import yfinance as yf
        data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if data.empty:
            return None
        return float(data["Close"].dropna().iloc[-1])
    except Exception as exc:
        logger.warning("yfinance fetch failed for %s: %s", ticker, exc)
        return None


def fetch_live_prices() -> dict:
    """
    Fetch current gold, oil, and DXY prices from Yahoo Finance.

    Returns
    -------
    dict with keys: gold, oil, dxy, timestamp, source
    """
    gold = _safe_fetch(GOLD_TICKER)
    oil  = _safe_fetch(OIL_TICKER)
    dxy  = _safe_fetch(DXY_TICKER)

    return {
        "gold":      gold,
        "oil":       oil,
        "dxy":       dxy,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "source":    "yfinance" if gold else "unavailable",
    }


def fetch_live_history(period: str = "1y") -> pd.DataFrame:
    """
    Download historical OHLCV data for gold, oil, and DXY
    and merge into a single wide dataframe suitable for feature engineering.

    Returns
    -------
    pd.DataFrame with columns matching the original dataset schema.
    """
    try:
        import yfinance as yf
        gold_df = yf.download(GOLD_TICKER, period=period, progress=False, auto_adjust=True)[["Close"]].rename(
            columns={"Close": "Gold_Price_XAU_USD"}
        )
        oil_df  = yf.download(OIL_TICKER, period=period, progress=False, auto_adjust=True)[["Close"]].rename(
            columns={"Close": "Crude_Oil_Price"}
        )
        dxy_df  = yf.download(DXY_TICKER, period=period, progress=False, auto_adjust=True)[["Close"]].rename(
            columns={"Close": "US_Dollar_Index_DXY"}
        )

        merged = gold_df.join(oil_df, how="inner").join(dxy_df, how="inner")
        merged.index.name = "Date"
        merged = merged.reset_index()
        merged["Date"] = pd.to_datetime(merged["Date"])
        merged = merged.dropna()
        logger.info("Live history fetched: %d rows", len(merged))
        return merged
    except Exception as exc:
        logger.error("Could not fetch live history: %s", exc)
        return pd.DataFrame()


def predict_next_day(
    model,
    scaler,
    feature_names: list,
    history_df: pd.DataFrame,
    live_prices: dict | None = None,
) -> dict:
    """
    Predict next-day gold price using live or latest historical data.

    Returns
    -------
    dict with keys: prediction, input_gold, input_oil, input_dxy, timestamp
    """
    from ml.utils.feature_engineering import build_single_row

    # Use live prices if available, else fall back to last row
    gold      = live_prices["gold"]      if live_prices and live_prices["gold"]  else float(history_df["Gold_Price_XAU_USD"].iloc[-1])
    oil       = live_prices["oil"]       if live_prices and live_prices["oil"]   else float(history_df["Crude_Oil_Price"].iloc[-1])
    dxy       = live_prices["dxy"]       if live_prices and live_prices["dxy"]   else float(history_df["US_Dollar_Index_DXY"].iloc[-1])
    inflation = float(history_df["Inflation_Rate_Pct"].iloc[-1])

    row_df = build_single_row(gold, dxy, oil, inflation, history_df, feature_names)
    X_sc   = scaler.transform(row_df.values)
    pred   = float(model.predict(X_sc)[0])

    return {
        "prediction": round(pred, 2),
        "input_gold": round(gold, 2),
        "input_oil":  round(oil, 2),
        "input_dxy":  round(dxy, 2),
        "timestamp":  datetime.utcnow().isoformat() + "Z",
    }
