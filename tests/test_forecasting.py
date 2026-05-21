"""
tests/test_forecasting.py
Unit tests for the recursive multi-step forecasting module.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd


def _setup():
    from ml.utils.model_loader import load_all
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    model, scaler, features = load_all()
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)
    return model, scaler, features, fe


def test_forecast_7d_shape():
    from ml.utils.forecasting import recursive_forecast
    model, scaler, features, fe = _setup()
    fc = recursive_forecast(model, scaler, features, fe, 7)
    assert len(fc) == 7
    assert set(fc.columns) >= {"Date", "Forecast", "Lower", "Upper"}


def test_forecast_30d_shape():
    from ml.utils.forecasting import recursive_forecast
    model, scaler, features, fe = _setup()
    fc = recursive_forecast(model, scaler, features, fe, 30)
    assert len(fc) == 30


def test_forecast_6m_shape():
    from ml.utils.forecasting import recursive_forecast
    model, scaler, features, fe = _setup()
    fc = recursive_forecast(model, scaler, features, fe, 182)
    assert len(fc) == 182


def test_forecast_dates_are_future():
    from ml.utils.forecasting import recursive_forecast
    model, scaler, features, fe = _setup()
    fc   = recursive_forecast(model, scaler, features, fe, 7)
    last = pd.Timestamp(fe["Date"].iloc[-1])
    assert all(pd.Timestamp(d) > last for d in fc["Date"])


def test_forecast_lower_upper_spread():
    from ml.utils.forecasting import recursive_forecast
    model, scaler, features, fe = _setup()
    fc = recursive_forecast(model, scaler, features, fe, 7)
    assert all(fc["Upper"] > fc["Forecast"])
    assert all(fc["Lower"] < fc["Forecast"])


def test_forecast_values_in_range():
    from ml.utils.forecasting import recursive_forecast
    model, scaler, features, fe = _setup()
    fc = recursive_forecast(model, scaler, features, fe, 30)
    for v in fc["Forecast"]:
        assert 1000 < v < 15000, f"Forecast {v:.0f} outside plausible range"


def test_get_all_forecasts_keys():
    from ml.utils.forecasting import get_all_forecasts
    model, scaler, features, fe = _setup()
    results = get_all_forecasts(model, scaler, features, fe)
    assert set(results.keys()) == {"7d", "30d", "6m"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
