"""
tests/test_preprocessing.py
Unit tests for data preprocessing and feature engineering utilities.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import pandas as pd
import numpy as np


def test_load_raw_data():
    from ml.utils.preprocessing import load_raw_data
    df = load_raw_data()
    assert isinstance(df, pd.DataFrame)
    assert "Date" in df.columns
    assert "Gold_Price_XAU_USD" in df.columns
    assert str(df["Date"].dtype).startswith("datetime64")
    assert df["Date"].is_monotonic_increasing, "Dataset should be sorted by date"


def test_no_missing_after_preprocess():
    from ml.utils.preprocessing import preprocess_pipeline
    df = preprocess_pipeline()
    assert df.isnull().sum().sum() == 0


def test_no_duplicates_after_preprocess():
    from ml.utils.preprocessing import preprocess_pipeline
    df = preprocess_pipeline()
    assert df.duplicated().sum() == 0


def test_date_features():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import add_date_features
    raw = preprocess_pipeline()
    fe  = add_date_features(raw)
    for col in ["Year", "Month", "DOY", "DOW"]:
        assert col in fe.columns
    assert fe["Month"].between(1, 12).all()
    assert fe["DOW"].between(0, 6).all()


def test_lag_features():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import add_date_features, add_lag_features
    raw = preprocess_pipeline()
    fe  = add_lag_features(add_date_features(raw))
    for lag in [1, 3, 7, 14, 30]:
        assert f"Gold_Lag_{lag}d" in fe.columns
        assert f"DXY_Lag_{lag}d" in fe.columns


def test_rolling_features():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import add_date_features, add_lag_features, add_rolling_features
    raw = preprocess_pipeline()
    fe  = add_rolling_features(add_lag_features(add_date_features(raw)))
    for w in [7, 14, 30]:
        assert f"Gold_MA_{w}d" in fe.columns
        assert f"Gold_Std_{w}d" in fe.columns


def test_momentum_features():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)
    for col in ["Gold_Pct_1d", "Gold_Pct_7d", "Oil_Pct_7d", "DXY_Pct_7d"]:
        assert col in fe.columns


def test_ratio_features():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)
    assert "Gold_Oil_Ratio" in fe.columns
    assert "Real_DXY" in fe.columns
    assert (fe["Gold_Oil_Ratio"] > 0).all(), "Gold/Oil ratio must be positive"


def test_feature_count():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.model_loader import load_features
    raw      = preprocess_pipeline()
    fe       = run_feature_engineering(raw)
    features = load_features()
    for f in features:
        assert f in fe.columns, f"Expected feature '{f}' missing from engineered df"


def test_risk_metrics():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.risk_analysis import compute_full_risk_report
    raw  = preprocess_pipeline()
    fe   = run_feature_engineering(raw)
    risk = compute_full_risk_report(fe)
    assert "annualised_volatility" in risk
    assert "var_95" in risk
    assert "max_drawdown" in risk
    assert risk["max_drawdown"] < 0, "Max drawdown must be negative"
    assert 5 < risk["annualised_volatility"] < 50, "Annual vol out of expected range"


def test_recommendation_engine():
    from ml.utils.recommendation import generate_recommendation
    rec = generate_recommendation(
        gold_7d_pct=3.0, inflation=7.0, dxy=93.0, oil_7d_pct=6.0
    )
    assert "action" in rec
    assert rec["action"] in ["BUY", "SELL", "HOLD", "MONITOR"]
    assert 0 <= rec["confidence_pct"] <= 100
    assert isinstance(rec["signals"], list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
