"""
reports/report_generator.py
Generates a professional PDF financial intelligence report using ReportLab.
"""

import os
import io
import logging
from datetime import datetime

from reportlab.lib.pagesizes  import A4
from reportlab.lib.styles     import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units      import cm
from reportlab.lib             import colors
from reportlab.platypus        import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak,
)
from reportlab.lib.enums       import TA_CENTER, TA_LEFT

logger = logging.getLogger(__name__)

# ── Brand colours ─────────────────────────────────────────────────────────────
GOLD    = colors.HexColor("#FFD700")
DARK    = colors.HexColor("#1a1a2e")
GREY    = colors.HexColor("#888888")
GREEN   = colors.HexColor("#43A047")
RED     = colors.HexColor("#E53935")
WHITE   = colors.white
BLACK   = colors.black


def _styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("title", parent=base["Title"],
                                fontSize=22, textColor=DARK, alignment=TA_CENTER,
                                spaceAfter=8, fontName="Helvetica-Bold"),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"],
                                   fontSize=12, textColor=GREY, alignment=TA_CENTER,
                                   spaceAfter=18),
        "heading": ParagraphStyle("heading", parent=base["Heading2"],
                                  fontSize=13, textColor=DARK, fontName="Helvetica-Bold",
                                  spaceBefore=14, spaceAfter=6),
        "body": ParagraphStyle("body", parent=base["Normal"],
                                fontSize=10, textColor=BLACK, leading=15,
                                spaceAfter=6),
        "caption": ParagraphStyle("caption", parent=base["Normal"],
                                  fontSize=8, textColor=GREY, alignment=TA_CENTER),
        "kpi": ParagraphStyle("kpi", parent=base["Normal"],
                              fontSize=11, textColor=DARK, fontName="Helvetica-Bold",
                              alignment=TA_CENTER),
    }
    return styles


def _kpi_table(rows: list, col_widths=None) -> Table:
    """Build a styled two-column KPI table."""
    col_widths = col_widths or [9 * cm, 7 * cm]
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",   (0, 0), (-1, 0), GOLD),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0), 10),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, colors.HexColor("#f8f9fa")]),
        ("FONTSIZE",    (0, 1), (-1, -1), 9),
        ("TOPPADDING",  (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


def generate_pdf_report(
    prediction_data: dict,
    forecast_data:   dict,
    risk_data:       dict,
    recommendation:  dict,
    shap_importance: list,
    output_path:     str | None = None,
) -> bytes:
    """
    Generate a professional PDF report.

    Parameters
    ----------
    prediction_data : dict from prediction API { prediction, input, ... }
    forecast_data   : dict { '7d': {...}, '30d': {...}, '6m': {...} }
    risk_data       : dict from compute_full_risk_report()
    recommendation  : dict from generate_recommendation()
    shap_importance : list of { feature, importance }
    output_path     : If provided, also save to disk.

    Returns
    -------
    bytes  PDF file content.
    """
    buf    = io.BytesIO()
    doc    = SimpleDocTemplate(
        buf, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )
    S      = _styles()
    story  = []
    ts     = datetime.now().strftime("%B %d, %Y  %H:%M UTC")

    # ── Cover ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1.5 * cm))
    story.append(Paragraph("🏆 Gold Price Intelligence Report", S["title"]))
    story.append(Paragraph("AI-Powered Financial Analysis | Linear Regression Model", S["subtitle"]))
    story.append(Paragraph(f"Generated: {ts}", S["caption"]))
    story.append(HRFlowable(width="100%", thickness=2, color=GOLD, spaceAfter=20))

    # ── Section 1: Prediction ─────────────────────────────────────────────────
    story.append(Paragraph("1. Gold Price Prediction", S["heading"]))
    pred_rows = [
        ["Metric", "Value"],
        ["Predicted Gold Price",   f"${prediction_data.get('prediction', 'N/A'):,.2f}"],
        ["Lower Bound (95%)",      f"${prediction_data.get('lower', 'N/A'):,.2f}"],
        ["Upper Bound (95%)",      f"${prediction_data.get('upper', 'N/A'):,.2f}"],
        ["Input Gold Price",       f"${prediction_data.get('input', {}).get('gold', 'N/A'):,.2f}"],
        ["Input Dollar Index",     f"{prediction_data.get('input', {}).get('dxy', 'N/A'):.2f}"],
        ["Input Oil Price",        f"${prediction_data.get('input', {}).get('oil', 'N/A'):,.2f}"],
        ["Input Inflation Rate",   f"{prediction_data.get('input', {}).get('inflation', 'N/A'):.2f}%"],
    ]
    story.append(_kpi_table(pred_rows))
    story.append(Spacer(1, 0.5 * cm))

    # ── Section 2: Forecasts ──────────────────────────────────────────────────
    story.append(Paragraph("2. Multi-Horizon Price Forecasts", S["heading"]))
    fc_rows = [["Horizon", "Start Price", "End Price", "% Change", "Trend"]]
    for h, fd in forecast_data.items():
        s = fd.get("summary", fd)
        fc_rows.append([
            h.upper(),
            f"${s.get('start_price', 0):,.2f}",
            f"${s.get('end_price', 0):,.2f}",
            f"{s.get('pct_change', 0):+.2f}%",
            s.get("trend", "—"),
        ])
    tbl = Table(fc_rows, colWidths=[3*cm, 4*cm, 4*cm, 3.5*cm, 3*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",   (0, 0), (-1, 0), GOLD),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, colors.HexColor("#f8f9fa")]),
        ("FONTSIZE",    (0, 0), (-1, -1), 9),
        ("TOPPADDING",  (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.5 * cm))

    # ── Section 3: Risk Analysis ──────────────────────────────────────────────
    story.append(Paragraph("3. Financial Risk Analysis", S["heading"]))
    risk_rows = [
        ["Risk Metric", "Value"],
        ["Annual Volatility",       f"{risk_data.get('annualised_volatility', 0):.2f}%"],
        ["Value at Risk (95%)",      f"{risk_data.get('var_95', 0):.3f}% / day"],
        ["Value at Risk (99%)",      f"{risk_data.get('var_99', 0):.3f}% / day"],
        ["Maximum Drawdown",         f"{risk_data.get('max_drawdown', 0):.2f}%"],
        ["Sharpe Ratio",             f"{risk_data.get('sharpe_ratio', 0):.3f}"],
        ["Current 30-Day Volatility",f"{risk_data.get('current_30d_vol', 0):.3f}%"],
        ["Risk Level",               risk_data.get('risk_level', 'N/A')],
    ]
    story.append(_kpi_table(risk_rows))
    story.append(Spacer(1, 0.5 * cm))

    # ── Section 4: Investment Recommendation ──────────────────────────────────
    story.append(Paragraph("4. Investment Recommendation", S["heading"]))
    action = recommendation.get("action", "—")
    conf   = recommendation.get("confidence_pct", 0)
    story.append(Paragraph(
        f"<b>Signal:</b> {recommendation.get('action_icon','')} {action}  |  "
        f"<b>Confidence:</b> {conf:.0f}%",
        S["body"]
    ))
    story.append(Paragraph(recommendation.get("action_desc", ""), S["body"]))
    story.append(Spacer(1, 0.3 * cm))

    sig_rows = [["Category", "Signal", "Impact"]]
    for s in recommendation.get("signals", []):
        sig_rows.append([
            s.get("category", ""),
            s.get("text", ""),
            s.get("impact", "").upper(),
        ])
    tbl = Table(sig_rows, colWidths=[4*cm, 10*cm, 3*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR",   (0, 0), (-1, 0), GOLD),
        ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN",       (0, 0), (-1, -1), "LEFT"),
        ("ALIGN",       (2, 0), (2, -1), "CENTER"),
        ("GRID",        (0, 0), (-1, -1), 0.5, colors.HexColor("#dddddd")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, colors.HexColor("#f8f9fa")]),
        ("FONTSIZE",    (0, 0), (-1, -1), 8),
        ("TOPPADDING",  (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("WORDWRAP",    (0, 0), (-1, -1), True),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.5 * cm))

    # ── Section 5: SHAP Feature Importance ────────────────────────────────────
    story.append(Paragraph("5. AI Explainability — Top Features (SHAP)", S["heading"]))
    shap_rows = [["Rank", "Feature", "Mean |SHAP| Value"]]
    for i, item in enumerate(shap_importance[:10], 1):
        shap_rows.append([str(i), item["feature"], f"{item['importance']:.4f}"])
    story.append(_kpi_table(shap_rows, col_widths=[2*cm, 11*cm, 4.5*cm]))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1 * cm))
    story.append(HRFlowable(width="100%", thickness=1, color=GREY))
    story.append(Paragraph(
        "Disclaimer: This report is generated by an AI model for informational purposes only. "
        "It does not constitute financial advice. Past performance is not indicative of future results.",
        S["caption"]
    ))

    doc.build(story)
    pdf_bytes = buf.getvalue()

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)
        logger.info("PDF report saved to %s", output_path)

    return pdf_bytes
