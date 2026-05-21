"""
ml/utils/visualization.py
Plotly chart factory functions.  Every function returns a JSON string
(plotly.io.to_json) that can be embedded directly into templates.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.io as pio
import json
import logging

logger = logging.getLogger(__name__)

TEMPLATE   = "plotly_dark"
GOLD_COLOR = "#FFD700"
BLUE_COLOR = "#2196F3"
RED_COLOR  = "#E53935"
GREEN_COLOR= "#43A047"
ORANGE     = "#FF9800"


def _fig_to_json(fig) -> str:
    return pio.to_json(fig)


# ── Price History Chart ──────────────────────────────────────────────────────
def gold_price_history(df: pd.DataFrame) -> str:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Gold_Price_XAU_USD"],
        mode="lines", name="Gold Price",
        line=dict(color=GOLD_COLOR, width=1.5),
        fill="tozeroy", fillcolor="rgba(255,215,0,0.08)",
    ))
    fig.update_layout(
        template=TEMPLATE,
        title="Gold Price (XAU/USD) — 2015 to Present",
        xaxis_title="Date", yaxis_title="Price (USD)",
        height=380, margin=dict(l=40, r=20, t=50, b=40),
    )
    return _fig_to_json(fig)


# ── Multi-Variable Comparison ────────────────────────────────────────────────
def multi_variable_comparison(df: pd.DataFrame) -> str:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        subplot_titles=[
                            "Gold Price (USD)", "Dollar Index (DXY)",
                            "Crude Oil (USD/bbl)", "Inflation Rate (%)"
                        ])
    data_map = [
        ("Gold_Price_XAU_USD", GOLD_COLOR),
        ("US_Dollar_Index_DXY", BLUE_COLOR),
        ("Crude_Oil_Price",     RED_COLOR),
        ("Inflation_Rate_Pct",  ORANGE),
    ]
    for i, (col, color) in enumerate(data_map, start=1):
        fig.add_trace(go.Scatter(
            x=df["Date"], y=df[col],
            mode="lines", line=dict(color=color, width=1.2),
            name=col.replace("_", " "), showlegend=True,
        ), row=i, col=1)

    fig.update_layout(template=TEMPLATE, height=700,
                      title="Economic Indicators — Multi-Variable Comparison",
                      margin=dict(l=40, r=20, t=60, b=40))
    return _fig_to_json(fig)


# ── Correlation Heatmap ──────────────────────────────────────────────────────
def correlation_heatmap(df: pd.DataFrame) -> str:
    cols = ["Gold_Price_XAU_USD", "US_Dollar_Index_DXY",
            "Crude_Oil_Price", "Inflation_Rate_Pct"]
    corr = df[cols].corr().round(3)
    labels = ["Gold", "DXY", "Oil", "Inflation"]

    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels,
        colorscale="RdYlGn", zmid=0,
        text=corr.values.round(3), texttemplate="%{text}",
        colorbar=dict(title="r"),
    ))
    fig.update_layout(template=TEMPLATE, title="Pearson Correlation Matrix",
                      height=380, margin=dict(l=40, r=20, t=50, b=40))
    return _fig_to_json(fig)


# ── Forecast Chart ───────────────────────────────────────────────────────────
def forecast_chart(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    label: str = "Forecast",
    hist_days: int = 120,
) -> str:
    hist_tail = history_df.tail(hist_days)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hist_tail["Date"], y=hist_tail["Gold_Price_XAU_USD"],
        mode="lines", name="Historical",
        line=dict(color=GOLD_COLOR, width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"], y=forecast_df["Forecast"],
        mode="lines", name=f"{label} Forecast",
        line=dict(color=BLUE_COLOR, width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
        y=pd.concat([forecast_df["Upper"], forecast_df["Lower"][::-1]]),
        fill="toself", fillcolor="rgba(33,150,243,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence Band", showlegend=True,
    ))
    # Use layout shapes instead of add_vline — compatible with Plotly 6.x + Pandas 3.x
    today_str = pd.Timestamp(history_df["Date"].iloc[-1]).strftime("%Y-%m-%d")
    fig.update_layout(shapes=[dict(
        type="line", xref="x", yref="paper",
        x0=today_str, x1=today_str, y0=0, y1=1,
        line=dict(color="grey", dash="dot", width=1.5),
    )], annotations=[dict(
        x=today_str, y=1.02, xref="x", yref="paper",
        text="Today", showarrow=False, font=dict(color="grey", size=11),
    )])
    fig.update_layout(
        template=TEMPLATE,
        title=f"Gold Price — {label} Forecast",
        xaxis_title="Date", yaxis_title="Price (USD)",
        height=420, margin=dict(l=40, r=20, t=50, b=40),
    )
    return _fig_to_json(fig)


# ── Moving Average Trend Chart ───────────────────────────────────────────────
def moving_average_chart(df: pd.DataFrame) -> str:
    d = df.copy()
    d["MA_20"]  = d["Gold_Price_XAU_USD"].rolling(20).mean()
    d["MA_50"]  = d["Gold_Price_XAU_USD"].rolling(50).mean()
    d["MA_200"] = d["Gold_Price_XAU_USD"].rolling(200).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["Date"], y=d["Gold_Price_XAU_USD"],
                             mode="lines", name="Daily", line=dict(color=GOLD_COLOR, width=0.8), opacity=0.6))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["MA_20"],  mode="lines", name="MA-20",  line=dict(color=BLUE_COLOR)))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["MA_50"],  mode="lines", name="MA-50",  line=dict(color=ORANGE)))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["MA_200"], mode="lines", name="MA-200", line=dict(color=RED_COLOR, width=2)))
    fig.update_layout(template=TEMPLATE, title="Moving Average Analysis",
                      xaxis_title="Date", yaxis_title="Gold Price (USD)",
                      height=400, margin=dict(l=40, r=20, t=50, b=40))
    return _fig_to_json(fig)


# ── Volatility Chart ─────────────────────────────────────────────────────────
def volatility_chart(df: pd.DataFrame) -> str:
    d = df.copy()
    d["Return_Pct"]    = d["Gold_Price_XAU_USD"].pct_change() * 100
    d["Vol_7d"]        = d["Return_Pct"].rolling(7).std()
    d["Vol_30d"]       = d["Return_Pct"].rolling(30).std()
    d["Drawdown"]      = (d["Gold_Price_XAU_USD"] / d["Gold_Price_XAU_USD"].cummax() - 1) * 100

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=["Rolling Volatility (%)", "Drawdown (%)"])
    fig.add_trace(go.Scatter(x=d["Date"], y=d["Vol_7d"],   mode="lines",
                             name="7-Day Vol", line=dict(color=RED_COLOR)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d["Vol_30d"],  mode="lines",
                             name="30-Day Vol", line=dict(color=ORANGE, width=1.8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d["Date"], y=d["Drawdown"], mode="lines", fill="tozeroy",
                             name="Drawdown", line=dict(color=RED_COLOR),
                             fillcolor="rgba(229,57,53,0.2)"), row=2, col=1)
    fig.update_layout(template=TEMPLATE, title="Risk & Volatility Dashboard",
                      height=520, margin=dict(l=40, r=20, t=60, b=40))
    return _fig_to_json(fig)


# ── Scatter: Gold vs Single Factor ───────────────────────────────────────────
def scatter_gold_vs_factor(df: pd.DataFrame, factor_col: str) -> str:
    """Scatter with manual OLS trend line — no statsmodels dependency."""
    x = df[factor_col].dropna().values
    y = df.loc[df[factor_col].notna(), "Gold_Price_XAU_USD"].values
    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = m * x_line + b
    r = float(np.corrcoef(x, y)[0, 1])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(color=GOLD_COLOR, size=4, opacity=0.3),
        name="Data",
    ))
    fig.add_trace(go.Scatter(
        x=x_line, y=y_line, mode="lines",
        line=dict(color=BLUE_COLOR, width=2),
        name=f"Trend (r={r:.3f})",
    ))
    fig.update_layout(
        template=TEMPLATE,
        title=f"Gold vs {factor_col.replace('_', ' ')}  (r = {r:.3f})",
        xaxis_title=factor_col.replace("_", " "),
        yaxis_title="Gold Price (USD)",
        height=380, margin=dict(l=40, r=20, t=50, b=40),
    )
    return _fig_to_json(fig)


# ── SHAP Bar Chart (Plotly version) ──────────────────────────────────────────
def shap_bar_chart(importance_list: list) -> str:
    top = importance_list[:15]
    features = [d["feature"] for d in reversed(top)]
    values   = [d["importance"] for d in reversed(top)]

    fig = go.Figure(go.Bar(
        x=values, y=features, orientation="h",
        marker=dict(color=GOLD_COLOR, opacity=0.85),
    ))
    fig.update_layout(template=TEMPLATE, title="SHAP Feature Importance (Mean |SHAP|)",
                      xaxis_title="Mean |SHAP| Value", yaxis_title="Feature",
                      height=480, margin=dict(l=180, r=20, t=50, b=40))
    return _fig_to_json(fig)


# ── SHAP Waterfall Chart ──────────────────────────────────────────────────────
def shap_waterfall_chart(explanation: dict) -> str:
    contribs = explanation["contributions"][:12]
    features = [c["feature"] for c in contribs]
    shapvals = [c["shap"] for c in contribs]
    colors   = [GREEN_COLOR if v >= 0 else RED_COLOR for v in shapvals]

    fig = go.Figure(go.Bar(
        x=shapvals, y=features, orientation="h",
        marker_color=colors, opacity=0.85,
    ))
    fig.add_vline(x=0, line_color="grey", line_dash="dot")
    fig.update_layout(
        template=TEMPLATE,
        title=f"SHAP Waterfall — Prediction: ${explanation['prediction']:,.0f}  (Base: ${explanation['expected_value']:,.0f})",
        xaxis_title="SHAP Value (USD impact on prediction)",
        height=480, margin=dict(l=200, r=20, t=60, b=40),
    )
    return _fig_to_json(fig)


# ── Return Distribution ───────────────────────────────────────────────────────
def return_distribution(df: pd.DataFrame) -> str:
    ret = df["Gold_Price_XAU_USD"].pct_change().dropna() * 100
    var95 = float(np.percentile(ret, 5))

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=ret, nbinsx=100, name="Daily Returns",
                               marker_color=GOLD_COLOR, opacity=0.75))
    fig.add_vline(x=var95, line_color=RED_COLOR, line_dash="dash",
                  annotation_text=f"VaR 95%: {var95:.2f}%")
    fig.add_vline(x=float(ret.mean()), line_color=GREEN_COLOR, line_dash="dot",
                  annotation_text=f"Mean: {ret.mean():.3f}%")
    fig.update_layout(template=TEMPLATE, title="Daily Return Distribution",
                      xaxis_title="Daily Return (%)", yaxis_title="Count",
                      height=380, margin=dict(l=40, r=20, t=50, b=40))
    return _fig_to_json(fig)
