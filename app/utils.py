"""Chargement des artefacts de data/ pour le dashboard Streamlit (Équipe A)."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.diabete.config import (
    CLEAN_DATA_PATH,
    CONFUSION_MATRIX_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
    SHAP_SUMMARY_PATH,
)


@st.cache_data
def load_clean_data(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_metrics(path: Path = METRICS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


@st.cache_resource
def load_scaler(path: Path = SCALER_PATH):
    return joblib.load(path)


@st.cache_resource
def load_shap_explainer(path: Path = SHAP_EXPLAINER_PATH):
    return joblib.load(path)


__all__ = [
    "CONFUSION_MATRIX_PATH",
    "FEATURES",
    "SHAP_SUMMARY_PATH",
    "load_clean_data",
    "load_metrics",
    "load_model",
    "load_scaler",
    "load_shap_explainer",
]
