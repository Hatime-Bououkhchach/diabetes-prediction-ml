"""Chargement, nettoyage, séparation et normalisation des données Pima."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.diabete.config import (
    FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
    TEST_SIZE,
    ZERO_AS_MISSING,
)


def load_raw(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Charge le dataset brut et garantit l'ordre canonique des colonnes."""
    df = pd.read_csv(path)
    expected = FEATURES + ([TARGET] if TARGET in df.columns else [])
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans {path}: {missing}")
    return df[expected].copy()


def count_impossible_zeros(df: pd.DataFrame) -> pd.Series:
    """Compte le nombre de 0 physiologiquement impossibles par variable."""
    cols = [col for col in ZERO_AS_MISSING if col in df.columns]
    return (df[cols] == 0).sum()


def compute_medians(
    df: pd.DataFrame, cols: list[str] | None = None
) -> pd.Series:
    """Calcule les médianes hors valeurs 0 sur les colonnes cibles."""
    target_cols = [col for col in (cols or ZERO_AS_MISSING) if col in df.columns]
    temp = df[target_cols].replace(0, np.nan)
    return temp.median()


def clean(
    df: pd.DataFrame, medians: pd.Series | None = None
) -> pd.DataFrame:
    """Remplace les 0 impossibles par la médiane (fournie ou calculée sur df)."""
    df_clean = df.copy()
    cols = [col for col in ZERO_AS_MISSING if col in df_clean.columns]

    if medians is None:
        medians = compute_medians(df_clean, cols)

    for col in cols:
        df_clean[col] = df_clean[col].replace(0, np.nan).fillna(medians[col])

    ordered_cols = FEATURES + ([TARGET] if TARGET in df_clean.columns else [])
    return df_clean[[col for col in ordered_cols if col in df_clean.columns]]


def split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Sépare le dataset en train/test (80/20 stratifié) avant imputation/scaling."""
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def impute_train_test(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Calcule les médianes sur le train uniquement et impute train/test sans fuite."""
    medians = compute_medians(X_train)
    X_train_clean = clean(X_train, medians=medians)
    X_test_clean = clean(X_test, medians=medians)
    return X_train_clean, X_test_clean, medians


def scale(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Ajuste StandardScaler sur X_train[FEATURES] et transforme train et test."""
    scaler = StandardScaler()
    X_train_ordered = X_train[FEATURES]
    X_test_ordered = X_test[FEATURES]

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_ordered),
        columns=FEATURES,
        index=X_train_ordered.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_ordered),
        columns=FEATURES,
        index=X_test_ordered.index,
    )
    return X_train_scaled, X_test_scaled, scaler


class ZeroMedianImputer(BaseEstimator, TransformerMixin):
    """Imputeur compatible scikit-learn évitant toute fuite de données en validation croisée."""

    def __init__(self, zero_cols: tuple[str, ...] = tuple(ZERO_AS_MISSING)):
        self.zero_cols = zero_cols

    def fit(self, X: pd.DataFrame, y=None):
        df = pd.DataFrame(X, columns=FEATURES)
        self.medians_ = compute_medians(df, list(self.zero_cols))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X, columns=FEATURES)
        return clean(df, medians=self.medians_)
