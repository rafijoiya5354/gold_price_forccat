"""
api/live_data_api.py
Blueprint: /api/live
Live market data from yfinance + next-day prediction.
"""

from flask import Blueprint, jsonify, request
import logging

live_bp = Blueprint("live", __name__, url_prefix="/api/live")
logger  = logging.getLogger(__name__)


@live_bp.route("/prices", methods=["GET"])
def live_prices():
    """GET /api/live/prices — current spot prices + 1-day change."""
    from ml.utils.api_fetcher import get_spot_prices
    try:
        data = get_spot_prices()
        return jsonify(data)
    except Exception as e:
        logger.exception("Live prices failed")
        return jsonify({"error": str(e)}), 500


@live_bp.route("/predict", methods=["GET"])
def live_predict():
    """GET /api/live/predict — fetch live prices and predict next-day gold."""
    from ml.utils.model_loader       import load_all
    from ml.utils.preprocessing       import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.live_forecasting    import fetch_live_prices, predict_next_day

    try:
        model, scaler, features = load_all()
        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)

        live = fetch_live_prices()
        result = predict_next_day(model, scaler, features, feat_df, live)
        result["live_prices"] = live
        return jsonify(result)

    except Exception as e:
        logger.exception("Live prediction failed")
        return jsonify({"error": str(e)}), 500


@live_bp.route("/history/<asset>", methods=["GET"])
def live_history(asset: str):
    """
    GET /api/live/history/<asset>?period=1y
    asset: gold | oil | dxy
    """
    from ml.utils.api_fetcher import get_price_history
    period = request.args.get("period", "1y")
    try:
        data = get_price_history(asset, period)
        if not data:
            return jsonify({"error": "No data returned. Check asset name or network."}), 404
        return jsonify({"asset": asset, "period": period, "data": data})
    except Exception as e:
        logger.exception("Live history failed")
        return jsonify({"error": str(e)}), 500
