"""
api/analytics_api.py
Blueprint: /api/analytics
EDA, SHAP, risk, and chart data endpoints.
"""

from flask import Blueprint, jsonify, request
import logging

analytics_bp = Blueprint("analytics", __name__, url_prefix="/api/analytics")
logger = logging.getLogger(__name__)


@analytics_bp.route("/summary", methods=["GET"])
def summary():
    """GET /api/analytics/summary — dataset statistics."""
    from ml.utils.preprocessing import preprocess_pipeline, get_statistical_summary
    try:
        df = preprocess_pipeline()
        return jsonify(get_statistical_summary(df))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@analytics_bp.route("/risk", methods=["GET"])
def risk():
    """GET /api/analytics/risk — full risk metrics."""
    from ml.utils.preprocessing       import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.risk_analysis        import compute_full_risk_report
    try:
        raw  = preprocess_pipeline()
        feat = run_feature_engineering(raw)
        return jsonify(compute_full_risk_report(feat))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@analytics_bp.route("/shap", methods=["GET"])
def shap():
    """GET /api/analytics/shap — global SHAP feature importance."""
    from ml.utils.model_loader        import load_all
    from ml.utils.preprocessing        import preprocess_pipeline
    from ml.utils.feature_engineering  import run_feature_engineering
    from ml.utils.shap_utils           import compute_shap_values, get_global_importance

    n = int(request.args.get("n", 300))
    try:
        model, scaler, features = load_all()
        raw  = preprocess_pipeline()
        feat = run_feature_engineering(raw)
        X    = feat[features].values[-n:]
        sv, ev = compute_shap_values(model, scaler, X, features)
        importance = get_global_importance(sv, features)
        return jsonify({"expected_value": round(ev, 2), "importance": importance})
    except Exception as e:
        logger.exception("SHAP failed")
        return jsonify({"error": str(e)}), 500


@analytics_bp.route("/shap/explain", methods=["GET"])
def shap_explain():
    """GET /api/analytics/shap/explain?idx=-1 — single-row SHAP explanation."""
    from ml.utils.model_loader        import load_all
    from ml.utils.preprocessing        import preprocess_pipeline
    from ml.utils.feature_engineering  import run_feature_engineering
    from ml.utils.shap_utils           import compute_shap_values, get_single_explanation

    idx = int(request.args.get("idx", -1))
    n   = int(request.args.get("n", 300))
    try:
        model, scaler, features = load_all()
        raw  = preprocess_pipeline()
        feat = run_feature_engineering(raw)
        X    = feat[features].values[-n:]
        sv, ev = compute_shap_values(model, scaler, X, features)
        expl = get_single_explanation(sv, X, features, ev, idx)
        return jsonify(expl)
    except Exception as e:
        logger.exception("SHAP explain failed")
        return jsonify({"error": str(e)}), 500


@analytics_bp.route("/correlation", methods=["GET"])
def correlation():
    """GET /api/analytics/correlation — Pearson correlation matrix."""
    from ml.utils.preprocessing import preprocess_pipeline
    import pandas as pd
    try:
        df   = preprocess_pipeline()
        cols = ["Gold_Price_XAU_USD", "US_Dollar_Index_DXY", "Crude_Oil_Price", "Inflation_Rate_Pct"]
        corr = df[cols].corr().round(4).to_dict()
        return jsonify(corr)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
