# 🏆 AI-Powered Gold Price Intelligence Dashboard

> **A production-ready financial AI web application** that predicts gold prices using
> machine learning, generates multi-horizon forecasts, explains model decisions with SHAP,
> performs risk analysis, and delivers intelligent investment signals.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Model Details](#model-details)
- [Tech Stack](#tech-stack)
- [Testing](#testing)

---

## Overview

This platform combines macroeconomic indicators — **Gold Price (XAU/USD)**, **US Dollar Index (DXY)**,
**Crude Oil**, and **Inflation Rate** — with a trained Linear Regression model to deliver:

| Feature | Description |
|---------|-------------|
| 🤖 Prediction | Next-day gold price from live/custom inputs |
| 🔮 Forecasting | 7-day, 30-day, 6-month recursive forecasts |
| 🔍 Explainability | SHAP feature importance and waterfall plots |
| ⚠️ Risk Analysis | VaR, Sharpe ratio, max drawdown, rolling volatility |
| 💡 Investment Signal | Buy · Sell · Hold · Monitor with confidence score |
| 📄 PDF Reports | Downloadable professional financial reports |
| 📊 Live Data | Real-time prices via yfinance (GC=F, CL=F, DX-Y.NYB) |

---

## Features

- **Dark fintech UI** — professional dashboard with sidebar navigation
- **Plotly interactive charts** — zoomable, hoverable, responsive
- **Modular Flask backend** — clean Blueprint architecture
- **SHAP explainability** — understand exactly why the model predicts what it predicts
- **ReportLab PDF** — branded multi-section financial intelligence reports
- **32 engineered features** — lags, rolling statistics, momentum, ratio indicators
- **REST API** — all predictions and forecasts available as JSON endpoints
- **Pytest test suite** — 15+ unit tests covering the full pipeline

---

## Project Structure

```
Gold_price_analysis/
├── app.py                         # Flask app factory + page routes
├── config.py                      # Centralised configuration
├── requirements.txt               # All dependencies
├── README.md
├── .gitignore
│
├── ml/
│   ├── data/                      # Dataset (CSV)
│   ├── models/                    # lr_model.pkl · scaler.pkl · FEATURES.pkl
│   ├── notebook/                  # Original Jupyter notebook
│   └── utils/
│       ├── model_loader.py        # Cached artefact loader
│       ├── preprocessing.py       # Data loading & cleaning
│       ├── feature_engineering.py # 32-feature FE pipeline
│       ├── forecasting.py         # Recursive multi-step forecasting
│       ├── live_forecasting.py    # yfinance live data + next-day prediction
│       ├── recommendation.py      # Buy/Sell/Hold signal engine
│       ├── risk_analysis.py       # VaR, Sharpe, drawdown metrics
│       ├── shap_utils.py          # SHAP values, importance, waterfall
│       ├── visualization.py       # Plotly chart factory
│       └── api_fetcher.py         # yfinance wrapper
│
├── api/
│   ├── prediction_api.py          # POST /api/predict
│   ├── forecasting_api.py         # GET /api/forecast/<horizon>
│   ├── live_data_api.py           # GET /api/live/*
│   ├── recommendation_api.py      # GET /api/recommend
│   └── analytics_api.py           # GET /api/analytics/*
│
├── templates/                     # Jinja2 HTML templates
├── static/css/                    # Style sheets (dark theme)
├── static/js/                     # Dashboard JS + chart helpers
├── reports/report_generator.py    # ReportLab PDF builder
└── tests/                         # Pytest unit tests
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Verify model artefacts exist
```
ml/models/lr_model.pkl
ml/models/scaler.pkl
ml/models/FEATURES.pkl
```

### 3. Run the application
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

### 4. Production deployment (Gunicorn)
```bash
gunicorn -w 4 -b 0.0.0.0:5000 "app:app"
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Next-day prediction from JSON input |
| GET | `/api/predict/history?n=90` | Last N days actual vs predicted |
| GET | `/api/forecast/7d` | 7-day recursive forecast |
| GET | `/api/forecast/30d` | 30-day recursive forecast |
| GET | `/api/forecast/6m` | 6-month recursive forecast |
| GET | `/api/forecast/all` | All three horizons in one call |
| GET | `/api/live/prices` | Live spot prices (yfinance) |
| GET | `/api/live/predict` | Live next-day prediction |
| GET | `/api/recommend` | Investment signal + macro analysis |
| GET | `/api/analytics/risk` | Full risk metrics JSON |
| GET | `/api/analytics/shap` | SHAP global importance |
| GET | `/api/analytics/shap/explain` | Single-prediction explanation |
| GET | `/report/download` | Download PDF report |
| GET | `/health` | Health check |

### Example: Prediction Request
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"gold": 3200, "dxy": 104.5, "oil": 78.3, "inflation": 3.2}'
```

---

## Model Details

| Property | Value |
|----------|-------|
| Algorithm | Linear Regression (scikit-learn) |
| Features | 32 engineered (lags, rolling stats, momentum, ratios) |
| Scaling | StandardScaler (fitted on training set) |
| R² Score | ≈ 1.00 (high due to dominant lag features) |
| Key Features | `Gold_Lag_1d`, `Gold_Lag_7d`, `Gold_MA_30d`, `Inflation_Rate_Pct` |
| Training Period | 2015–2024 (80% split, chronological) |

> **Note:** The near-perfect R² is expected — gold price is highly autocorrelated.
> The model essentially learns: "tomorrow's price ≈ today's price ± macro adjustments."
> SHAP confirms lag features dominate, with inflation and DXY as secondary drivers.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Flask 3.x |
| ML | scikit-learn · Linear Regression |
| Explainability | SHAP (LinearExplainer) |
| Visualisation | Plotly (dark theme) |
| Live Data | yfinance |
| PDF Reports | ReportLab |
| Frontend | Vanilla JS · CSS custom properties · Inter font |
| Testing | pytest |
| Deployment | Gunicorn |

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=ml --cov-report=term-missing
```

**Test Coverage:**
- `test_preprocessing.py` — data loading, null checks, feature columns
- `test_prediction.py` — model loading, output range, R² validation
- `test_forecasting.py` — forecast length, date ordering, confidence bands

---

## 📌 Disclaimer

> This application is built for educational and portfolio demonstration purposes.
> Predictions generated by the model do not constitute financial advice.
> Always consult a qualified financial advisor before making investment decisions.

---

*Built with Python · Flask · scikit-learn · SHAP · Plotly · ReportLab*
