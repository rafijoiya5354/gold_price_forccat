"""
ml/utils/feature_engineering.py
Replicates the exact feature engineering from the notebook so that
live inference and historical analysis share identical feature logic.
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

LAG_PERIODS    = [1, 3, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Decompose the Date column into year, month, day-of-year, day-of-week."""
    df = df.copy()
    df["Year"]  = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["DOY"]   = df["Date"].dt.dayofyear
    df["DOW"]   = df["Date"].dt.dayofweek
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag gold price and DXY by 1, 3, 7, 14, 30 days."""
    df = df.copy()
    for lag in LAG_PERIODS:
        df[f"Gold_Lag_{lag}d"] = df["Gold_Price_XAU_USD"].shift(lag)
        df[f"DXY_Lag_{lag}d"]  = df["US_Dollar_Index_DXY"].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling mean and standard deviation for gold and oil."""
    df = df.copy()
    for w in ROLLING_WINDOWS:
        df[f"Gold_MA_{w}d"]  = df["Gold_Price_XAU_USD"].rolling(w).mean()
        df[f"Gold_Std_{w}d"] = df["Gold_Price_XAU_USD"].rolling(w).std()
        df[f"Oil_MA_{w}d"]   = df["Crude_Oil_Price"].rolling(w).mean()
    return df


def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """Percentage-change momentum features for gold, oil, and DXY."""
    df = df.copy()
    df["Gold_Pct_1d"] = df["Gold_Price_XAU_USD"].pct_change(1)  * 100
    df["Gold_Pct_7d"] = df["Gold_Price_XAU_USD"].pct_change(7)  * 100
    df["Oil_Pct_7d"]  = df["Crude_Oil_Price"].pct_change(7)     * 100
    df["DXY_Pct_7d"]  = df["US_Dollar_Index_DXY"].pct_change(7) * 100
    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived ratio features capturing relative commodity valuation."""
    df = df.copy()
    df["Gold_Oil_Ratio"] = df["Gold_Price_XAU_USD"] / df["Crude_Oil_Price"]
    df["Real_DXY"]       = df["US_Dollar_Index_DXY"] - df["Inflation_Rate_Pct"]
    return df


def run_feature_engineering(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """
    Apply all feature engineering steps in order.

    Parameters
    ----------
    df       : Clean raw dataframe (output of preprocessing_pipeline).
    drop_na  : Whether to drop rows with NaN introduced by lags/rolling.

    Returns
    -------
    pd.DataFrame with all 32 features ready for model input.
    """
    df = add_date_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_momentum_features(df)
    df = add_ratio_features(df)

    if drop_na:
        before = len(df)
        df = df.dropna().reset_index(drop=True)
        logger.info("Dropped %d NaN rows after FE. Remaining: %d", before - len(df), len(df))

    return df


def build_single_row(
    gold_price: float,
    dxy: float,
    oil_price: float,
    inflation: float,
    history_df: pd.DataFrame,
    feature_names: list,
) -> pd.DataFrame:
    """
    Build a single-row feature vector for live/next-day prediction.

    Parameters
    ----------
    gold_price    : Latest gold spot price.
    dxy           : Latest US Dollar Index value.
    oil_price     : Latest crude oil price.
    inflation     : Latest inflation rate (%).
    history_df    : The fully feature-engineered historical dataframe.
    feature_names : Ordered list of feature column names from FEATURES.pkl.

    Returns
    -------
    pd.DataFrame with one row matching the model's expected feature order.
    """
    last = history_df.iloc[-1].copy()

    # Construct a temporary extended row using latest live values
    new_row = {
        "Date":                pd.Timestamp.today(),
        "Gold_Price_XAU_USD":  gold_price,
        "US_Dollar_Index_DXY": dxy,
        "Crude_Oil_Price":     oil_price,
        "Inflation_Rate_Pct":  inflation,
    }

    # Inherit lag/rolling from last historical row (shift-1 approximation)
    for lag in LAG_PERIODS:
        new_row[f"Gold_Lag_{lag}d"] = (
            gold_price if lag == 1 else history_df["Gold_Price_XAU_USD"].iloc[-lag]
        )
        new_row[f"DXY_Lag_{lag}d"] = (
            dxy if lag == 1 else history_df["US_Dollar_Index_DXY"].iloc[-lag]
        )

    for w in ROLLING_WINDOWS:
        tail = history_df["Gold_Price_XAU_USD"].tail(w).tolist() + [gold_price]
        new_row[f"Gold_MA_{w}d"]  = np.mean(tail[-w:])
        new_row[f"Gold_Std_{w}d"] = np.std(tail[-w:], ddof=1)
        oil_tail = history_df["Crude_Oil_Price"].tail(w).tolist() + [oil_price]
        new_row[f"Oil_MA_{w}d"]   = np.mean(oil_tail[-w:])

    prev_gold = history_df["Gold_Price_XAU_USD"].iloc[-1]
    prev_7d   = history_df["Gold_Price_XAU_USD"].iloc[-7]
    new_row["Gold_Pct_1d"]    = (gold_price / prev_gold - 1) * 100
    new_row["Gold_Pct_7d"]    = (gold_price / prev_7d   - 1) * 100
    new_row["Oil_Pct_7d"]     = (oil_price  / history_df["Crude_Oil_Price"].iloc[-7] - 1) * 100
    new_row["DXY_Pct_7d"]     = (dxy        / history_df["US_Dollar_Index_DXY"].iloc[-7] - 1) * 100
    new_row["Gold_Oil_Ratio"] = gold_price / oil_price
    new_row["Real_DXY"]       = dxy - inflation

    import datetime
    today = datetime.date.today()
    new_row["Year"]  = today.year
    new_row["Month"] = today.month
    new_row["DOY"]   = today.timetuple().tm_yday
    new_row["DOW"]   = today.weekday()

    row_df = pd.DataFrame([new_row])
    return row_df[feature_names]
