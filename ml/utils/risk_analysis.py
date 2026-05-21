"""
ml/utils/risk_analysis.py
Financial risk metrics for gold price series.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


def daily_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna() * 100


def annualised_volatility(prices: pd.Series) -> float:
    ret = daily_returns(prices)
    return float(ret.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def value_at_risk(prices: pd.Series, confidence: float = 0.95) -> float:
    """1-day VaR at given confidence level (negative = loss)."""
    ret = daily_returns(prices)
    return float(np.percentile(ret, (1 - confidence) * 100))


def max_drawdown(prices: pd.Series) -> float:
    """Maximum peak-to-trough percentage decline."""
    cummax = prices.cummax()
    drawdown = (prices / cummax - 1) * 100
    return float(drawdown.min())


def drawdown_series(prices: pd.Series) -> pd.Series:
    cummax = prices.cummax()
    return (prices / cummax - 1) * 100


def rolling_volatility(prices: pd.Series, window: int = 30) -> pd.Series:
    ret = daily_returns(prices)
    return ret.rolling(window).std()


def compute_full_risk_report(df: pd.DataFrame) -> dict:
    """
    Compute all risk metrics from the historical dataframe.

    Returns
    -------
    dict suitable for JSON serialisation / template rendering.
    """
    prices = df["Gold_Price_XAU_USD"]
    ret    = daily_returns(prices)

    ann_vol  = annualised_volatility(prices)
    var_95   = value_at_risk(prices, 0.95)
    var_99   = value_at_risk(prices, 0.99)
    max_dd   = max_drawdown(prices)
    mean_ret = float(ret.mean())
    sharpe   = (mean_ret * TRADING_DAYS_PER_YEAR) / (ann_vol + 1e-9)

    # Rolling volatility (30d) — classify current risk level
    roll_vol_30 = rolling_volatility(prices, 30)
    current_vol = float(roll_vol_30.iloc[-1]) if not roll_vol_30.empty else 0.0

    if current_vol > 2.0:
        risk_level = "HIGH"
        risk_color = "#E53935"
    elif current_vol > 1.0:
        risk_level = "MODERATE"
        risk_color = "#FF9800"
    else:
        risk_level = "LOW"
        risk_color = "#43A047"

    return {
        "annualised_volatility": round(ann_vol, 2),
        "var_95":                round(var_95, 4),
        "var_99":                round(var_99, 4),
        "max_drawdown":          round(max_dd, 2),
        "mean_daily_return":     round(mean_ret, 4),
        "sharpe_ratio":          round(sharpe, 3),
        "current_30d_vol":       round(current_vol, 3),
        "risk_level":            risk_level,
        "risk_color":            risk_color,
    }
