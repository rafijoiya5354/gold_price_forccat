"""
ml/utils/model_loader.py
Centralised loader for all ML artefacts (model, scaler, feature list).
Caches objects in memory so they are only loaded once per process.
"""

import pickle
import logging
from functools import lru_cache

from config import LR_MODEL_PATH, SCALER_PATH, FEATURES_PATH

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained Linear Regression model."""
    with open(LR_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    logger.info("✅ Linear Regression model loaded from %s", LR_MODEL_PATH)
    return model


@lru_cache(maxsize=1)
def load_scaler():
    """Load and cache the fitted StandardScaler."""
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    logger.info("✅ Scaler loaded from %s", SCALER_PATH)
    return scaler


@lru_cache(maxsize=1)
def load_features() -> list:
    """Load and cache the ordered feature name list."""
    with open(FEATURES_PATH, "rb") as f:
        features = pickle.load(f)
    logger.info("✅ Feature list loaded (%d features)", len(features))
    return features


def load_all():
    """Convenience: load everything and return (model, scaler, features)."""
    return load_model(), load_scaler(), load_features()
