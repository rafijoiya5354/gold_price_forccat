"""
api/forecasting_api.py
Blueprint: /api/forecast
Multi-step recursive forecasting endpoints.
"""

from flask import Blueprint, request, jsonify
import logging

forecasting_bp = Blueprint("forecasting", __name__, url_prefix="/api")
logger = logging.getLogger(__name__)


@forecasting_bp.route("/forecast/<horizon>", methods=["GET"])
def forecast(horizon: str):
    """
    GET /api/forecast/<horizon>
    horizon: '7d', '30d', or '6m'
    Returns: { dates, forecast, lower, upper, summary }
    """
    from config import FORECAST_HORIZONS
    from ml.utils.model_loader       import load_all
    from ml.utils.preprocessing       import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.forecasting          import recursive_forecast

    if horizon not in FORECAST_HORIZONS:
        return jsonify({"error": f"Invalid horizon. Choose from {list(FORECAST_HORIZONS)}"}), 400

    try:
        model, scaler, features = load_all()
        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        n_steps = FORECAST_HORIZONS[horizon]

        fc_df = recursive_forecast(model, scaler, features, feat_df, n_steps)

        first_price = float(fc_df["Forecast"].iloc[0])
        last_price  = float(fc_df["Forecast"].iloc[-1])
        pct_change  = round((last_price / first_price - 1) * 100, 2)

        return jsonify({
            "horizon":   horizon,
            "n_steps":   n_steps,
            "dates":     fc_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
            "forecast":  fc_df["Forecast"].tolist(),
            "lower":     fc_df["Lower"].tolist(),
            "upper":     fc_df["Upper"].tolist(),
            "summary": {
                "start_price": round(first_price, 2),
                "end_price":   round(last_price, 2),
                "pct_change":  pct_change,
                "trend":       "Bullish 📈" if pct_change > 0 else "Bearish 📉",
            },
        })

    except Exception as e:
        logger.exception("Forecast failed")
        return jsonify({"error": str(e)}), 500


@forecasting_bp.route("/forecast/all", methods=["GET"])
def forecast_all():
    """GET /api/forecast/all — returns all three horizons in one call."""
    from config import FORECAST_HORIZONS
    from ml.utils.model_loader       import load_all
    from ml.utils.preprocessing       import preprocess_pipeline
    from ml.utils.feature_engineering import run_feature_engineering
    from ml.utils.forecasting          import recursive_forecast

    try:
        model, scaler, features = load_all()
        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)

        output = {}
        for label, n in FORECAST_HORIZONS.items():
            fc_df = recursive_forecast(model, scaler, features, feat_df, n)
            pct   = round((fc_df["Forecast"].iloc[-1] / fc_df["Forecast"].iloc[0] - 1) * 100, 2)
            output[label] = {
                "dates":     fc_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
                "forecast":  fc_df["Forecast"].tolist(),
                "lower":     fc_df["Lower"].tolist(),
                "upper":     fc_df["Upper"].tolist(),
                "pct_change": pct,
                "trend":     "Bullish" if pct > 0 else "Bearish",
            }
        return jsonify(output)

    except Exception as e:
        logger.exception("Forecast all failed")
        return jsonify({"error": str(e)}), 500
