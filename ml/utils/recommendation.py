"""
ml/utils/recommendation.py
Rule-based investment recommendation engine.
Combines macro signals to generate Buy / Sell / Hold / Monitor outputs.
"""

import logging

logger = logging.getLogger(__name__)

# ── Thresholds (mirror config.py so this module can be used standalone) ──────
HIGH_INFLATION  = 6.5
STRONG_DXY      = 103.0
WEAK_DXY        = 95.0
MOMENTUM_UP     = 2.0   # 7-day gold % change above which momentum is bullish
MOMENTUM_DOWN   = -2.0
OIL_SURGE       = 5.0   # 7-day oil % change above which oil is inflationary signal


def generate_recommendation(
    gold_7d_pct: float,
    inflation: float,
    dxy: float,
    oil_7d_pct: float,
    predicted_change_pct: float = 0.0,
    volatility_30d: float = 0.0,
) -> dict:
    """
    Generate an investment recommendation based on macro signals.

    Parameters
    ----------
    gold_7d_pct          : 7-day % change in gold price.
    inflation            : Current inflation rate (%).
    dxy                  : Current US Dollar Index.
    oil_7d_pct           : 7-day % change in crude oil.
    predicted_change_pct : Model-predicted 7-day % change (optional).
    volatility_30d       : 30-day rolling % standard deviation of gold (optional).

    Returns
    -------
    dict {
        action, confidence_pct, rationale,
        bullish_count, bearish_count, signals
    }
    """
    bullish = 0
    bearish = 0
    signals = []

    # ── Signal 1: Inflation ───────────────────────────────────────────────────
    if inflation >= HIGH_INFLATION:
        bullish += 2
        signals.append({
            "category": "Inflation",
            "icon": "🔴",
            "text": f"High inflation ({inflation:.1f}%) drives gold demand as hedge",
            "impact": "bullish",
        })
    elif inflation <= 3.0:
        bearish += 1
        signals.append({
            "category": "Inflation",
            "icon": "🟢",
            "text": f"Low inflation ({inflation:.1f}%) reduces gold's safe-haven appeal",
            "impact": "bearish",
        })
    else:
        signals.append({
            "category": "Inflation",
            "icon": "🟡",
            "text": f"Moderate inflation ({inflation:.1f}%) — neutral",
            "impact": "neutral",
        })

    # ── Signal 2: Dollar Index ────────────────────────────────────────────────
    if dxy >= STRONG_DXY:
        bearish += 2
        signals.append({
            "category": "Dollar Index",
            "icon": "🔴",
            "text": f"Strong USD (DXY {dxy:.1f}) creates gold headwind",
            "impact": "bearish",
        })
    elif dxy <= WEAK_DXY:
        bullish += 2
        signals.append({
            "category": "Dollar Index",
            "icon": "🟢",
            "text": f"Weak USD (DXY {dxy:.1f}) — gold becomes more attractive",
            "impact": "bullish",
        })
    else:
        signals.append({
            "category": "Dollar Index",
            "icon": "🟡",
            "text": f"Neutral USD (DXY {dxy:.1f})",
            "impact": "neutral",
        })

    # ── Signal 3: Gold Momentum ───────────────────────────────────────────────
    if gold_7d_pct >= MOMENTUM_UP:
        bullish += 1
        signals.append({
            "category": "Gold Momentum",
            "icon": "📈",
            "text": f"Gold gaining momentum (+{gold_7d_pct:.1f}% over 7 days)",
            "impact": "bullish",
        })
    elif gold_7d_pct <= MOMENTUM_DOWN:
        bearish += 1
        signals.append({
            "category": "Gold Momentum",
            "icon": "📉",
            "text": f"Gold losing momentum ({gold_7d_pct:.1f}% over 7 days)",
            "impact": "bearish",
        })
    else:
        signals.append({
            "category": "Gold Momentum",
            "icon": "➡️",
            "text": f"Gold momentum flat ({gold_7d_pct:+.1f}% / 7d)",
            "impact": "neutral",
        })

    # ── Signal 4: Oil Prices ──────────────────────────────────────────────────
    if oil_7d_pct >= OIL_SURGE:
        bullish += 1
        signals.append({
            "category": "Crude Oil",
            "icon": "⛽",
            "text": f"Rising oil (+{oil_7d_pct:.1f}%) may drive inflation → gold demand",
            "impact": "bullish",
        })
    elif oil_7d_pct <= -OIL_SURGE:
        bearish += 1
        signals.append({
            "category": "Crude Oil",
            "icon": "⛽",
            "text": f"Falling oil ({oil_7d_pct:.1f}%) signals deflationary pressure",
            "impact": "bearish",
        })

    # ── Signal 5: Model Prediction ────────────────────────────────────────────
    if predicted_change_pct >= 1.5:
        bullish += 1
        signals.append({
            "category": "AI Model",
            "icon": "🤖",
            "text": f"ML model forecasts {predicted_change_pct:+.1f}% upside",
            "impact": "bullish",
        })
    elif predicted_change_pct <= -1.5:
        bearish += 1
        signals.append({
            "category": "AI Model",
            "icon": "🤖",
            "text": f"ML model forecasts {predicted_change_pct:+.1f}% downside",
            "impact": "bearish",
        })

    # ── Signal 6: Volatility Risk ─────────────────────────────────────────────
    if volatility_30d > 2.0:
        signals.append({
            "category": "Volatility",
            "icon": "⚠️",
            "text": f"High market volatility ({volatility_30d:.2f}%) — exercise caution",
            "impact": "neutral",
        })

    # ── Final Decision ────────────────────────────────────────────────────────
    net = bullish - bearish
    if net >= 2:
        action      = "BUY"
        action_icon = "🟢"
        action_desc = "Market conditions strongly favour gold accumulation"
    elif net <= -2:
        action      = "SELL"
        action_icon = "🔴"
        action_desc = "Multiple bearish macro signals — consider reducing gold exposure"
    elif net == 1:
        action      = "HOLD"
        action_icon = "🟡"
        action_desc = "Marginally bullish — hold existing positions; await confirmation"
    elif net == -1:
        action      = "MONITOR"
        action_icon = "🟠"
        action_desc = "Mild bearish pressure — monitor but avoid new long positions"
    else:
        action      = "HOLD"
        action_icon = "🟡"
        action_desc = "Mixed signals — maintain current position and await clarity"

    confidence = min(abs(net) / 6 * 100, 95)

    return {
        "action":          action,
        "action_icon":     action_icon,
        "action_desc":     action_desc,
        "confidence_pct":  round(confidence, 1),
        "bullish_count":   bullish,
        "bearish_count":   bearish,
        "net_score":       net,
        "signals":         signals,
    }


DECISION_MATRIX = [
    {
        "condition":   "High inflation (>6.5%) + Weak Dollar (DXY <95)",
        "signal":      "🟢 BUY GOLD",
        "rationale":   "Classic inflation hedge — peak gold demand environment",
        "confidence":  "High",
    },
    {
        "condition":   "Strong Dollar (DXY >103) + Low Inflation (<3%)",
        "signal":      "🔴 SELL GOLD",
        "rationale":   "Real rates likely rising; dollar dominance reduces gold appeal",
        "confidence":  "High",
    },
    {
        "condition":   "Rising Oil (>+5%) + Moderate Inflation",
        "signal":      "🟡 MONITOR",
        "rationale":   "Oil-led inflation may eventually boost gold with a lag",
        "confidence":  "Medium",
    },
    {
        "condition":   "Stable macro, no clear trend",
        "signal":      "🟡 HOLD",
        "rationale":   "Wait for directional macro signal before acting",
        "confidence":  "Medium",
    },
    {
        "condition":   "Gold 7d momentum >+2% + Weak DXY + AI bullish signal",
        "signal":      "🟢 BUY GOLD",
        "rationale":   "Technical and macro alignment — strong entry opportunity",
        "confidence":  "High",
    },
    {
        "condition":   "Gold 7d drop <−2% + Strong DXY + AI bearish signal",
        "signal":      "🔴 REDUCE EXPOSURE",
        "rationale":   "Risk-off environment; dollar dominance phase underway",
        "confidence":  "High",
    },
]
