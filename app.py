"""
app.py — Main Flask application entry point.
Registers all blueprints and serves template routes.
"""

import os
import sys
import logging
from datetime import datetime

from flask import Flask, render_template, jsonify, send_file, abort
import io

# ── Ensure project root is on path ───────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SECRET_KEY, DEBUG, HOST, PORT

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ── App Factory ───────────────────────────────────────────────────────────────
def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = SECRET_KEY

    # ── Register API blueprints ───────────────────────────────────────────────
    from api.prediction_api    import prediction_bp
    from api.forecasting_api   import forecasting_bp
    from api.live_data_api     import live_bp
    from api.recommendation_api import rec_bp
    from api.analytics_api      import analytics_bp

    app.register_blueprint(prediction_bp)
    app.register_blueprint(forecasting_bp)
    app.register_blueprint(live_bp)
    app.register_blueprint(rec_bp)
    app.register_blueprint(analytics_bp)

    # ────────────────────────────────────────────────────────────────────────
    # Page routes
    # ────────────────────────────────────────────────────────────────────────

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/dashboard")
    def dashboard():
        from ml.utils.preprocessing       import preprocess_pipeline
        from ml.utils.feature_engineering import run_feature_engineering
        from ml.utils.model_loader         import load_all
        from ml.utils.risk_analysis        import compute_full_risk_report
        from ml.utils.recommendation       import generate_recommendation
        from ml.utils.visualization        import (
            gold_price_history, correlation_heatmap,
            moving_average_chart, volatility_chart,
        )

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        model, scaler, features = load_all()

        last    = feat_df.iloc[-1]
        risk    = compute_full_risk_report(feat_df)

        rec = generate_recommendation(
            gold_7d_pct=float(last.get("Gold_Pct_7d", 0)),
            inflation=float(last["Inflation_Rate_Pct"]),
            dxy=float(last["US_Dollar_Index_DXY"]),
            oil_7d_pct=float(last.get("Oil_Pct_7d", 0)),
        )

        kpi = {
            "gold_price":  round(float(last["Gold_Price_XAU_USD"]), 2),
            "dxy":         round(float(last["US_Dollar_Index_DXY"]), 2),
            "oil":         round(float(last["Crude_Oil_Price"]), 2),
            "inflation":   round(float(last["Inflation_Rate_Pct"]), 2),
            "risk_level":  risk["risk_level"],
            "action":      rec["action"],
            "action_icon": rec["action_icon"],
            "records":     len(feat_df),
            "date_range":  f"{raw_df['Date'].min().date()} — {raw_df['Date'].max().date()}",
        }

        charts = {
            "price_history": gold_price_history(feat_df),
            "correlation":   correlation_heatmap(feat_df),
            "ma_chart":      moving_average_chart(feat_df),
            "vol_chart":     volatility_chart(feat_df),
        }

        return render_template("dashboard.html", kpi=kpi, charts=charts, risk=risk, rec=rec)

    @app.route("/prediction")
    def prediction_page():
        from ml.utils.preprocessing       import preprocess_pipeline
        from ml.utils.feature_engineering import run_feature_engineering
        from ml.utils.model_loader         import load_all
        from ml.utils.visualization        import gold_price_history

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        model, scaler, features = load_all()

        last  = feat_df.iloc[-1]
        X_sc  = scaler.transform(feat_df[features].tail(90).values)
        preds = model.predict(X_sc).tolist()
        acts  = feat_df["Gold_Price_XAU_USD"].tail(90).tolist()
        dates = feat_df["Date"].tail(90).dt.strftime("%Y-%m-%d").tolist()

        defaults = {
            "gold":      round(float(last["Gold_Price_XAU_USD"]), 2),
            "dxy":       round(float(last["US_Dollar_Index_DXY"]), 2),
            "oil":       round(float(last["Crude_Oil_Price"]), 2),
            "inflation": round(float(last["Inflation_Rate_Pct"]), 2),
        }

        return render_template("prediction.html",
                               defaults=defaults,
                               dates=dates,
                               actuals=acts,
                               predictions=preds)

    @app.route("/forecast")
    def forecast_page():
        from ml.utils.preprocessing       import preprocess_pipeline
        from ml.utils.feature_engineering import run_feature_engineering
        from ml.utils.model_loader         import load_all
        from ml.utils.forecasting          import recursive_forecast
        from ml.utils.visualization        import forecast_chart
        from config import FORECAST_HORIZONS

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        model, scaler, features = load_all()

        forecasts = {}
        charts    = {}
        for label, n in FORECAST_HORIZONS.items():
            fc_df = recursive_forecast(model, scaler, features, feat_df, n)
            forecasts[label] = {
                "dates":    fc_df["Date"].dt.strftime("%Y-%m-%d").tolist(),
                "forecast": fc_df["Forecast"].tolist(),
                "lower":    fc_df["Lower"].tolist(),
                "upper":    fc_df["Upper"].tolist(),
                "pct_change": round((fc_df["Forecast"].iloc[-1] / fc_df["Forecast"].iloc[0] - 1) * 100, 2),
                "trend":    "Bullish 📈" if fc_df["Forecast"].iloc[-1] > fc_df["Forecast"].iloc[0] else "Bearish 📉",
            }
            charts[label] = forecast_chart(feat_df, fc_df, label.upper())

        return render_template("forecast.html", forecasts=forecasts, charts=charts)

    @app.route("/analytics")
    def analytics_page():
        from ml.utils.preprocessing       import preprocess_pipeline
        from ml.utils.feature_engineering import run_feature_engineering
        from ml.utils.visualization        import (
            multi_variable_comparison, correlation_heatmap,
            scatter_gold_vs_factor, return_distribution,
        )

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)

        charts = {
            "multi_var":   multi_variable_comparison(raw_df),
            "correlation": correlation_heatmap(raw_df),
            "vs_dxy":      scatter_gold_vs_factor(raw_df, "US_Dollar_Index_DXY"),
            "vs_oil":      scatter_gold_vs_factor(raw_df, "Crude_Oil_Price"),
            "vs_inflation":scatter_gold_vs_factor(raw_df, "Inflation_Rate_Pct"),
            "returns":     return_distribution(feat_df),
        }

        return render_template("analytics.html", charts=charts)

    @app.route("/shap")
    def shap_page():
        from ml.utils.model_loader        import load_all
        from ml.utils.preprocessing        import preprocess_pipeline
        from ml.utils.feature_engineering  import run_feature_engineering
        from ml.utils.shap_utils           import (
            compute_shap_values, get_global_importance, get_single_explanation,
        )
        from ml.utils.visualization        import shap_bar_chart, shap_waterfall_chart

        model, scaler, features = load_all()
        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        X       = feat_df[features].values[-300:]

        sv, ev     = compute_shap_values(model, scaler, X, features)
        importance = get_global_importance(sv, features)
        explanation= get_single_explanation(sv, X, features, ev, -1)

        charts = {
            "bar":       shap_bar_chart(importance),
            "waterfall": shap_waterfall_chart(explanation),
        }

        return render_template("shap_analysis.html",
                               importance=importance[:15],
                               explanation=explanation,
                               charts=charts)

    @app.route("/recommendation")
    def recommendation_page():
        from ml.utils.preprocessing        import preprocess_pipeline
        from ml.utils.feature_engineering   import run_feature_engineering
        from ml.utils.model_loader          import load_all
        from ml.utils.forecasting           import recursive_forecast
        from ml.utils.risk_analysis         import compute_full_risk_report
        from ml.utils.recommendation        import generate_recommendation, DECISION_MATRIX

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        model, scaler, features = load_all()
        last    = feat_df.iloc[-1]

        fc7 = recursive_forecast(model, scaler, features, feat_df, 7)
        cur = float(last["Gold_Price_XAU_USD"])
        p7  = float(fc7["Forecast"].iloc[-1])
        pred_7d_pct = (p7 / cur - 1) * 100

        risk = compute_full_risk_report(feat_df)

        rec = generate_recommendation(
            gold_7d_pct=float(last.get("Gold_Pct_7d", 0)),
            inflation=float(last["Inflation_Rate_Pct"]),
            dxy=float(last["US_Dollar_Index_DXY"]),
            oil_7d_pct=float(last.get("Oil_Pct_7d", 0)),
            predicted_change_pct=pred_7d_pct,
            volatility_30d=risk["current_30d_vol"],
        )
        rec["current_gold"]   = round(cur, 2)
        rec["predicted_7d"]   = round(p7, 2)
        rec["pred_change_pct"]= round(pred_7d_pct, 2)

        return render_template("recommendation.html", rec=rec, matrix=DECISION_MATRIX, risk=risk)

    @app.route("/report")
    def report_page():
        return render_template("report.html")

    @app.route("/report/download")
    def download_report():
        """Generate and stream a PDF report."""
        from ml.utils.preprocessing        import preprocess_pipeline
        from ml.utils.feature_engineering   import run_feature_engineering
        from ml.utils.model_loader          import load_all
        from ml.utils.forecasting           import recursive_forecast
        from ml.utils.risk_analysis         import compute_full_risk_report
        from ml.utils.recommendation        import generate_recommendation
        from ml.utils.shap_utils            import compute_shap_values, get_global_importance
        from reports.report_generator       import generate_pdf_report
        from config import FORECAST_HORIZONS

        raw_df  = preprocess_pipeline()
        feat_df = run_feature_engineering(raw_df)
        model, scaler, features = load_all()
        last    = feat_df.iloc[-1]

        # Prediction
        X_sc   = scaler.transform(feat_df[features].iloc[[-1]].values)
        pred   = float(model.predict(X_sc)[0])
        pred_data = {
            "prediction": round(pred, 2),
            "lower":      round(pred * 0.985, 2),
            "upper":      round(pred * 1.015, 2),
            "input": {
                "gold":      round(float(last["Gold_Price_XAU_USD"]), 2),
                "dxy":       round(float(last["US_Dollar_Index_DXY"]), 2),
                "oil":       round(float(last["Crude_Oil_Price"]), 2),
                "inflation": round(float(last["Inflation_Rate_Pct"]), 2),
            },
        }

        # Forecasts
        fc_data = {}
        for label, n in FORECAST_HORIZONS.items():
            fc_df = recursive_forecast(model, scaler, features, feat_df, n)
            pct   = round((fc_df["Forecast"].iloc[-1] / fc_df["Forecast"].iloc[0] - 1) * 100, 2)
            fc_data[label] = {
                "summary": {
                    "start_price": round(float(fc_df["Forecast"].iloc[0]), 2),
                    "end_price":   round(float(fc_df["Forecast"].iloc[-1]), 2),
                    "pct_change":  pct,
                    "trend":       "Bullish 📈" if pct > 0 else "Bearish 📉",
                }
            }

        # Risk
        risk = compute_full_risk_report(feat_df)

        # Recommendation
        fc7    = recursive_forecast(model, scaler, features, feat_df, 7)
        p7     = float(fc7["Forecast"].iloc[-1])
        cur    = float(last["Gold_Price_XAU_USD"])
        rec = generate_recommendation(
            gold_7d_pct=float(last.get("Gold_Pct_7d", 0)),
            inflation=float(last["Inflation_Rate_Pct"]),
            dxy=float(last["US_Dollar_Index_DXY"]),
            oil_7d_pct=float(last.get("Oil_Pct_7d", 0)),
            predicted_change_pct=(p7 / cur - 1) * 100,
            volatility_30d=risk["current_30d_vol"],
        )

        # SHAP
        X       = feat_df[features].values[-200:]
        sv, ev  = compute_shap_values(model, scaler, X, features)
        importance = get_global_importance(sv, features)

        # Generate PDF
        pdf_bytes = generate_pdf_report(pred_data, fc_data, risk, rec, importance)

        ts   = datetime.now().strftime("%Y%m%d_%H%M")
        fname = f"Gold_Intelligence_Report_{ts}.pdf"
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=fname,
        )

    # ── Health check ─────────────────────────────────────────────────────────
    @app.route("/health")
    def health():
        return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})

    # ── Error handlers ────────────────────────────────────────────────────────
    @app.errorhandler(404)
    def not_found(e):
        return render_template("index.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error", "detail": str(e)}), 500

    logger.info("✅ Flask application created successfully")
    return app


# ── Entry point ───────────────────────────────────────────────────────────────
app = create_app()

if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=DEBUG)
