"""
ml/utils/shap_utils.py
SHAP explainability helpers for the trained Linear Regression model.
Returns JSON-serialisable structures for use in Flask templates.
"""

import numpy as np
import pandas as pd
import logging
import base64
import io

logger = logging.getLogger(__name__)


def compute_shap_values(model, scaler, X: np.ndarray, feature_names: list):
    """
    Compute SHAP values using shap.LinearExplainer (fastest for LR models).

    Returns
    -------
    shap_values   : np.ndarray, shape (n_samples, n_features)
    expected_value: float
    """
    try:
        import shap
        X_sc       = scaler.transform(X)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer  = shap.LinearExplainer(model, X_sc, feature_perturbation="interventional")
        shap_vals  = explainer.shap_values(X_sc)
        exp_val    = float(explainer.expected_value)
        logger.info("SHAP values computed for %d samples", len(X))
        return shap_vals, exp_val
    except Exception as e:
        logger.error("SHAP computation failed: %s", e)
        raise


def get_global_importance(shap_values: np.ndarray, feature_names: list) -> list:
    """
    Mean |SHAP| per feature — global feature importance.

    Returns
    -------
    List of dicts [{'feature': str, 'importance': float}] sorted descending.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = [
        {"feature": f, "importance": round(float(v), 4)}
        for f, v in zip(feature_names, mean_abs)
    ]
    return sorted(importance, key=lambda x: x["importance"], reverse=True)


def get_single_explanation(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: list,
    expected_value: float,
    sample_idx: int = -1,
) -> dict:
    """
    Build a waterfall-style explanation for one prediction.

    Returns
    -------
    dict {
        expected_value, prediction, contributions: [{'feature', 'value', 'shap'}]
    }
    """
    sv    = shap_values[sample_idx]
    xvals = X[sample_idx]

    contribs = [
        {
            "feature": f,
            "value":   round(float(v), 4),
            "shap":    round(float(s), 2),
        }
        for f, v, s in zip(feature_names, xvals, sv)
    ]
    # Sort by absolute SHAP descending
    contribs = sorted(contribs, key=lambda x: abs(x["shap"]), reverse=True)

    prediction = expected_value + float(sv.sum())

    return {
        "expected_value": round(expected_value, 2),
        "prediction":     round(prediction, 2),
        "contributions":  contribs[:15],   # top 15 for display
    }


def plot_shap_bar_to_base64(shap_values, feature_names, max_display=15) -> str:
    """
    Generate a SHAP bar chart and return as a base64 PNG string
    (for embedding directly in HTML via <img src="data:image/png;base64,...">).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    importance  = np.abs(shap_values).mean(axis=0)
    indices     = np.argsort(importance)[-max_display:]
    top_feats   = [feature_names[i] for i in indices]
    top_vals    = importance[indices]

    bars = ax.barh(top_feats, top_vals, color="#FFD700", alpha=0.85)
    ax.set_xlabel("Mean |SHAP| Value", color="white")
    ax.set_title("SHAP Feature Importance", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
