"""
api/recommendation_api.py
Blueprint: /api/recommend
Investment recommendation based on current macro signals.
"""

from flask import Blueprint, jsonify, request
import logging

rec_bp = Blueprint("recommendation", __name__, url_prefix="/api")
logger = logging.getLogger(__name__)


@rec_bp.route("/recommend", methods=["GET"])
def recommend():
    """
    GET /api/recommend
    Reads latest macro values from the dataset and runs the recommendation engine.
    Optional query params override defaults: gold_7d, inflation, dxy, oil_7d
    """
    from ml.utils.preprocessing       import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.risk_analysis        import compute_full_risk_report
    from ml.utils.recommendation       import generate_recommendation
    from ml.utils.model_loader         import load_all
    import numpy as np

    try:
        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        last    = feat_df.iloc[-1]

        # Override with query params if provided
        gold_7d    = float(request.args.get("gold_7d",    last.get("Gold_Pct_7d", 0)))
        inflation  = float(request.args.get("inflation",  last["Inflation_Rate_Pct"]))
        dxy        = float(request.args.get("dxy",        last["US_Dollar_Index_DXY"]))
        oil_7d     = float(request.args.get("oil_7d",     last.get("Oil_Pct_7d", 0)))

        # Get model-predicted 7-day change
        model, scaler, features = load_all()
        from ml.utils.forecasting import recursive_forecast
        fc7 = recursive_forecast(model, scaler, features, feat_df, 7)
        current_gold  = float(feat_df["Gold_Price_XAU_USD"].iloc[-1])
        pred_7d_price = float(fc7["Forecast"].iloc[-1])
        pred_7d_pct   = (pred_7d_price / current_gold - 1) * 100

        # Current 30-day volatility
        risk  = compute_full_risk_report(feat_df)
        vol30 = risk["current_30d_vol"]

        rec = generate_recommendation(
            gold_7d_pct=gold_7d,
            inflation=inflation,
            dxy=dxy,
            oil_7d_pct=oil_7d,
            predicted_change_pct=pred_7d_pct,
            volatility_30d=vol30,
        )
        rec["current_gold_price"]  = round(current_gold, 2)
        rec["predicted_7d_price"]  = round(pred_7d_price, 2)
        rec["predicted_7d_change"] = round(pred_7d_pct, 2)
        return jsonify(rec)

    except Exception as e:
        logger.exception("Recommendation failed")
        return jsonify({"error": str(e)}), 500
