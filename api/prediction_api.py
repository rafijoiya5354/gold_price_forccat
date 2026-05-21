"""
api/prediction_api.py
Blueprint: /api/predict
Handles single-row gold price prediction requests.
"""

from flask import Blueprint, request, jsonify
import numpy as np
import logging

prediction_bp = Blueprint("prediction", __name__, url_prefix="/api")
logger = logging.getLogger(__name__)


@prediction_bp.route("/predict", methods=["POST"])
def predict():
    """
    POST /api/predict
    Body (JSON):
        {
            "gold":      float  — current gold spot price
            "dxy":       float  — current Dollar Index
            "oil":       float  — current crude oil price
            "inflation": float  — current inflation rate (%)
        }
    Returns:
        { prediction, input, confidence_interval }
    """
    try:
        from ml.utils.model_loader       import load_all
        from ml.utils.feature_engineering import build_single_row
        from ml.utils.preprocessing       import preprocess_pipeline
        from ml.utils.feature_engineering import run_feature_engineering

        data = request.get_json(force=True)
        gold      = float(data["gold"])
        dxy       = float(data["dxy"])
        oil       = float(data["oil"])
        inflation = float(data["inflation"])

        model, scaler, features = load_all()

        # Build full feature history for lag context
        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)

        row_df = build_single_row(gold, dxy, oil, inflation, feat_df, features)
        X_sc   = scaler.transform(row_df.values)
        pred   = float(model.predict(X_sc)[0])

        return jsonify({
            "prediction": round(pred, 2),
            "lower":      round(pred * 0.985, 2),
            "upper":      round(pred * 1.015, 2),
            "input":      {"gold": gold, "dxy": dxy, "oil": oil, "inflation": inflation},
        })

    except KeyError as e:
        return jsonify({"error": f"Missing field: {e}"}), 400
    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500


@prediction_bp.route("/predict/history", methods=["GET"])
def predict_history():
    """
    GET /api/predict/history
    Returns model predictions vs actual for the last N days.
    Query param: n (default 90)
    """
    try:
        from ml.utils.model_loader       import load_all
        from ml.utils.preprocessing       import preprocess_pipeline
        from ml.utils.feature_engineering import run_feature_engineering

        n = int(request.args.get("n", 90))
        model, scaler, features = load_all()

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        tail    = feat_df.tail(n)

        X_sc   = scaler.transform(tail[features].values)
        preds  = model.predict(X_sc).tolist()
        actuals = tail["Gold_Price_XAU_USD"].tolist()
        dates   = tail["Date"].dt.strftime("%Y-%m-%d").tolist()

        return jsonify({
            "dates":      dates,
            "actual":     [round(v, 2) for v in actuals],
            "predicted":  [round(v, 2) for v in preds],
        })

    except Exception as e:
        logger.exception("History prediction failed")
        return jsonify({"error": str(e)}), 500
