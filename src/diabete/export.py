"""Export des artefacts dans data/ (zone d'échange Équipe B -> Équipe A)."""

from pathlib import Path

import joblib
import pandas as pd

from src.diabete.config import (
    CLEAN_DATA_PATH,
    DATA_DIR,
    IMAGES_DIR,
    METRICS_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
)


def ensure_data_dirs() -> None:
    """Crée data/ et data/images/ si nécessaire."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def export_clean_data(df_clean: pd.DataFrame, path: Path = CLEAN_DATA_PATH) -> Path:
    """Exporte le dataset nettoyé pour l'onglet Exploration du dashboard."""
    ensure_data_dirs()
    df_clean.to_csv(path, index=False)
    return path


def export_scaler(scaler, path: Path = SCALER_PATH) -> Path:
    """Sauvegarde le StandardScaler ajusté sur le train uniquement."""
    ensure_data_dirs()
    joblib.dump(scaler, path)
    return path


def export_model(model, path: Path = MODEL_PATH) -> Path:
    """Sauvegarde le meilleur modèle entraîné."""
    ensure_data_dirs()
    joblib.dump(model, path)
    return path


def export_metrics(metrics_df: pd.DataFrame, path: Path = METRICS_PATH) -> Path:
    """Sauvegarde metrics.csv en respectant exactement le schéma du contrat B -> A."""
    ensure_data_dirs()
    metrics_df[METRICS_COLUMNS].to_csv(path, index=False)
    return path


def export_shap_explainer(explainer, path: Path = SHAP_EXPLAINER_PATH) -> Path:
    """Sauvegarde l'explainer SHAP (utilisé par Mohamed lors de l'étape XAI)."""
    ensure_data_dirs()
    joblib.dump(explainer, path)
    return path
