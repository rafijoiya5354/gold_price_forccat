"""
ml/utils/preprocessing.py
Data loading and cleaning utilities extracted from the notebook.
All functions are pure (no side-effects) and fully reusable.
"""

import pandas as pd
import numpy as np
import logging

from config import DATASET_PATH

logger = logging.getLogger(__name__)


# ── Column constants ─────────────────────────────────────────────────────────
TARGET  = "Gold_Price_XAU_USD"
RAW_FEATURES = ["US_Dollar_Index_DXY", "Crude_Oil_Price", "Inflation_Rate_Pct"]


def load_raw_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Load the raw CSV dataset.

    Returns
    -------
    pd.DataFrame  Sorted by Date with datetime index.
    """
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    logger.info("Loaded dataset: %s rows, %s columns", *df.shape)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped = n_before - len(df)
    if dropped:
        logger.warning("Removed %d duplicate rows", dropped)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill then back-fill any NaNs in numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = df[numeric_cols].isnull().sum().sum()
    if missing_before:
        df[numeric_cols] = df[numeric_cols].fillna(method="ffill").fillna(method="bfill")
        logger.info("Filled %d missing values", missing_before)
    return df


def get_statistical_summary(df: pd.DataFrame) -> dict:
    """Return a JSON-serialisable statistical summary of numeric columns."""
    desc = df.describe().round(2)
    return desc.to_dict()


def preprocess_pipeline(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Full preprocessing pipeline: load → deduplicate → fill nulls.

    Returns
    -------
    pd.DataFrame  Clean dataset ready for feature engineering.
    """
    df = load_raw_data(path)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    return df
