"""
ml/utils/forecasting.py
Recursive multi-step gold price forecasting using the trained LR model.
Each predicted value feeds back as the next step's lag feature.

IMPORTANT: Uses pd.Timedelta (not datetime.timedelta) to avoid the
pandas >= 2.0 TypeError: "Addition/subtraction of integers with Timestamp
is no longer supported."
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

LAG_PERIODS     = [1, 3, 7, 14, 30]
ROLLING_WINDOWS = [7, 14, 30]


def _update_row_for_step(
    row: dict,
    new_gold: float,
    price_history: list,
    dxy_history: list,
    oil_history: list,
    step_date: pd.Timestamp,
) -> dict:
    """Update a feature-row dict with the latest predicted gold price."""
    row = row.copy()

    price_history = price_history + [new_gold]

    # Lag features
    for lag in LAG_PERIODS:
        row[f"Gold_Lag_{lag}d"] = price_history[-lag - 1] if len(price_history) > lag else price_history[0]
        row[f"DXY_Lag_{lag}d"]  = dxy_history[-lag - 1]  if len(dxy_history)   > lag else dxy_history[0]

    # Rolling features
    for w in ROLLING_WINDOWS:
        tail = price_history[-w:]
        row[f"Gold_MA_{w}d"]  = np.mean(tail)
        row[f"Gold_Std_{w}d"] = np.std(tail, ddof=1) if len(tail) > 1 else 0.0
        row[f"Oil_MA_{w}d"]   = np.mean(oil_history[-w:])

    # Momentum
    row["Gold_Pct_1d"] = (new_gold / price_history[-2] - 1) * 100 if len(price_history) >= 2 else 0.0
    row["Gold_Pct_7d"] = (new_gold / price_history[-8] - 1) * 100 if len(price_history) >= 8 else 0.0
    row["Oil_Pct_7d"]  = (oil_history[-1] / oil_history[-8] - 1) * 100 if len(oil_history) >= 8 else 0.0
    row["DXY_Pct_7d"]  = (dxy_history[-1] / dxy_history[-8] - 1) * 100 if len(dxy_history) >= 8 else 0.0

    row["Gold_Oil_Ratio"] = new_gold / oil_history[-1]
    row["Real_DXY"]       = dxy_history[-1] - row.get("Inflation_Rate_Pct", 5.0)

    # Date features
    row["Year"]  = step_date.year
    row["Month"] = step_date.month
    row["DOY"]   = step_date.dayofyear
    row["DOW"]   = step_date.dayofweek

    return row


def recursive_forecast(
    model,
    scaler,
    feature_names: list,
    history_df: pd.DataFrame,
    n_steps: int,
) -> pd.DataFrame:
    """
    Produce an n-step-ahead recursive forecast.

    Parameters
    ----------
    model        : Trained sklearn model with .predict().
    scaler       : Fitted StandardScaler.
    feature_names: Ordered feature list from FEATURES.pkl.
    history_df   : Feature-engineered historical dataframe.
    n_steps      : Number of future days to forecast.

    Returns
    -------
    pd.DataFrame with columns ['Date', 'Forecast', 'Lower', 'Upper'].
    """
    price_history = history_df["Gold_Price_XAU_USD"].tolist()
    dxy_history   = history_df["US_Dollar_Index_DXY"].tolist()
    oil_history   = history_df["Crude_Oil_Price"].tolist()

    # pd.Timestamp + pd.Timedelta avoids the pandas >= 2.0 integer-Timestamp error
    last_date   = pd.Timestamp(history_df["Date"].iloc[-1])
    seed_row    = history_df[feature_names].iloc[-1].to_dict()

    forecasts   = []
    step_dates  = []
    current_row = seed_row.copy()

    for step in range(1, n_steps + 1):
        X     = np.array([[current_row[f] for f in feature_names]])
        X_sc  = scaler.transform(X)
        pred  = float(model.predict(X_sc)[0])

        # ── KEY FIX: use pd.Timedelta, NOT datetime.timedelta ──────────────
        step_date = last_date + pd.Timedelta(days=step)

        forecasts.append(pred)
        step_dates.append(step_date)

        current_row = _update_row_for_step(
            current_row, pred,
            price_history, dxy_history, oil_history, step_date
        )
        price_history.append(pred)

    forecasts = np.array(forecasts)
    margin    = forecasts * 0.015   # ±1.5% confidence band

    return pd.DataFrame({
        "Date":     step_dates,
        "Forecast": np.round(forecasts, 2),
        "Lower":    np.round(forecasts - margin, 2),
        "Upper":    np.round(forecasts + margin, 2),
    })


def get_all_forecasts(model, scaler, feature_names, history_df) -> dict:
    """
    Return forecasts for all standard horizons (7d, 30d, 6m).

    Returns
    -------
    dict  { '7d': DataFrame, '30d': DataFrame, '6m': DataFrame }
    """
    from config import FORECAST_HORIZONS
    return {
        label: recursive_forecast(model, scaler, feature_names, history_df, days)
        for label, days in FORECAST_HORIZONS.items()
    }
