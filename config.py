"""
config.py — Centralised application configuration.
All paths, constants, and settings are defined here so other modules
import from a single source of truth.
"""

import os

# ── Base Paths ──────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
ML_DIR      = os.path.join(BASE_DIR, "ml")
DATA_DIR    = os.path.join(ML_DIR, "data")
MODELS_DIR  = os.path.join(ML_DIR, "models")
PLOTS_DIR   = os.path.join(BASE_DIR, "plots")
REPORTS_DIR = os.path.join(BASE_DIR, "reports", "generated_reports")
CHARTS_DIR  = os.path.join(BASE_DIR, "reports", "charts")
UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")

# ── Data Files ──────────────────────────────────────────────────────────────
DATASET_PATH = os.path.join(DATA_DIR, "Gold_vs_Economic_Factors_2015_2026.csv")

# ── Model Artefacts ─────────────────────────────────────────────────────────
LR_MODEL_PATH    = os.path.join(MODELS_DIR, "lr_model.pkl")
SCALER_PATH      = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURES_PATH    = os.path.join(MODELS_DIR, "FEATURES.pkl")

# ── Live Data (yfinance tickers) ─────────────────────────────────────────────
GOLD_TICKER  = "GC=F"
OIL_TICKER   = "CL=F"
DXY_TICKER   = "DX-Y.NYB"

# ── Forecasting Horizons ────────────────────────────────────────────────────
FORECAST_HORIZONS = {
    "7d":  7,
    "30d": 30,
    "6m":  182,
}

# ── Risk Thresholds ─────────────────────────────────────────────────────────
HIGH_VOLATILITY_THRESHOLD  = 2.0   # daily % std dev above which risk is "high"
HIGH_INFLATION_THRESHOLD   = 6.5   # inflation % above which gold demand spikes
STRONG_DXY_THRESHOLD       = 103   # DXY above → gold headwind
WEAK_DXY_THRESHOLD         = 95    # DXY below → gold tailwind

# ── Flask ────────────────────────────────────────────────────────────────────
SECRET_KEY  = os.environ.get("SECRET_KEY", "gold-fintech-dashboard-2025")
DEBUG       = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
HOST        = "0.0.0.0"
PORT        = 5000

# ── Plot Style ───────────────────────────────────────────────────────────────
PLOT_TEMPLATE   = "plotly_dark"
GOLD_COLOR      = "#FFD700"
ACCENT_COLOR    = "#2196F3"
DANGER_COLOR    = "#E53935"
SUCCESS_COLOR   = "#43A047"
WARNING_COLOR   = "#FF9800"
