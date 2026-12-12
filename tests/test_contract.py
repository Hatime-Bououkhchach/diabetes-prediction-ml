"""Tests du contrat d'interface data/ entre l'équipe B et l'équipe A."""

import joblib
import pandas as pd

from src.diabete.config import (
    CLEAN_DATA_PATH,
    CONFUSION_MATRIX_PATH,
    FEATURES,
    METRICS_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    SCALER_PATH,
    TARGET,
    ZERO_AS_MISSING,
)


def test_hatime_contract_files_exist():
    """Vérifie que tous les livrables de Hatime (Équipe B) sont présents dans data/."""
    for path in [
        RAW_DATA_PATH,
        CLEAN_DATA_PATH,
        MODEL_PATH,
        SCALER_PATH,
        METRICS_PATH,
        CONFUSION_MATRIX_PATH,
    ]:
        assert path.exists(), f"Fichier manquant dans data/ : {path}"


def test_metrics_csv_schema():
    df = pd.read_csv(METRICS_PATH)
    assert list(df.columns) == METRICS_COLUMNS
    assert len(df) >= 3
    for col in ["accuracy", "precision", "recall", "f1", "auc"]:
        assert df[col].between(0.0, 1.0).all()


def test_clean_data_csv_schema():
    df = pd.read_csv(CLEAN_DATA_PATH)
    assert list(df.columns) == FEATURES + [TARGET]
    assert len(df) == 768
    for col in ZERO_AS_MISSING:
        assert (df[col] == 0).sum() == 0


def test_exported_model_and_scaler_predict():
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    df_clean = pd.read_csv(CLEAN_DATA_PATH)
    sample = df_clean[FEATURES].iloc[:5]
    sample_scaled = pd.DataFrame(scaler.transform(sample), columns=FEATURES)
    proba = model.predict_proba(sample_scaled)
    assert proba.shape == (5, 2)
    assert (proba >= 0.0).all() and (proba <= 1.0).all()
