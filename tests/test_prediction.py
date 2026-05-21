"""
tests/test_prediction.py
Unit tests for prediction pipeline: model loading, feature engineering,
single-row prediction, and API-level prediction.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
import pandas as pd


# ── Model Loading ─────────────────────────────────────────────────────────────
def test_model_loads():
    from ml.utils.model_loader import load_model
    model = load_model()
    assert hasattr(model, "predict"), "Model must have a predict() method"


def test_scaler_loads():
    from ml.utils.model_loader import load_scaler
    scaler = load_scaler()
    assert hasattr(scaler, "transform"), "Scaler must have a transform() method"


def test_features_loads():
    from ml.utils.model_loader import load_features
    features = load_features()
    assert isinstance(features, list), "Features must be a list"
    assert len(features) == 32, f"Expected 32 features, got {len(features)}"


# ── Preprocessing ─────────────────────────────────────────────────────────────
def test_preprocessing_pipeline():
    from ml.utils.preprocessing import preprocess_pipeline
    df = preprocess_pipeline()
    assert isinstance(df, pd.DataFrame)
    assert "Gold_Price_XAU_USD" in df.columns
    assert df.isnull().sum().sum() == 0, "No nulls expected after preprocessing"
    assert len(df) > 4000


# ── Feature Engineering ───────────────────────────────────────────────────────
def test_feature_engineering():
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering, LAG_PERIODS
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)
    assert "Gold_Lag_1d" in fe.columns
    assert "Gold_MA_30d" in fe.columns
    assert "Gold_Oil_Ratio" in fe.columns
    assert "Real_DXY" in fe.columns
    assert fe.isnull().sum().sum() == 0, "No nulls after FE + dropna"


# ── Single-Row Prediction ─────────────────────────────────────────────────────
def test_single_prediction_shape():
    from ml.utils.model_loader import load_all
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering, build_single_row

    model, scaler, features = load_all()
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)
    last = fe.iloc[-1]

    row = build_single_row(
        gold_price=float(last["Gold_Price_XAU_USD"]),
        dxy=float(last["US_Dollar_Index_DXY"]),
        oil_price=float(last["Crude_Oil_Price"]),
        inflation=float(last["Inflation_Rate_Pct"]),
        history_df=fe,
        feature_names=features,
    )
    assert row.shape == (1, 32), f"Expected shape (1, 32), got {row.shape}"


def test_prediction_value_in_range():
    from ml.utils.model_loader import load_all
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering

    model, scaler, features = load_all()
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)

    X_sc  = scaler.transform(fe[features].tail(10).values)
    preds = model.predict(X_sc)

    for p in preds:
        assert 1000 < p < 10000, f"Prediction {p:.0f} out of plausible range"


def test_r2_score_above_threshold():
    from ml.utils.model_loader import load_all
    from ml.utils.preprocessing import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from sklearn.metrics import r2_score

    model, scaler, features = load_all()
    raw = preprocess_pipeline()
    fe  = run_feature_engineering(raw)

    split = int(len(fe) * 0.8)
    X_test = scaler.transform(fe[features].iloc[split:].values)
    y_test = fe["Gold_Price_XAU_USD"].iloc[split:].values
    preds  = model.predict(X_test)
    r2     = r2_score(y_test, preds)

    assert r2 > 0.95, f"R² {r2:.4f} below threshold of 0.95"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
