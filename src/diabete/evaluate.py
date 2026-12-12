
"""Évaluation des modèles ML, validation croisée et sélection du meilleur modèle."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    make_scorer,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.diabete.config import (
    CONFUSION_MATRIX_PATH,
    CV_FOLDS,
    METRICS_COLUMNS,
    RANDOM_STATE,
)
from src.diabete.data import ZeroMedianImputer


# ==========================================================
# 1. ÉVALUATION SUR LE JEU DE TEST
# ==========================================================

def evaluate(model, X_test, y_test) -> dict[str, float]:
    """Calcule les cinq métriques de classification."""

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, y_pred, zero_division=0)
        ),
        "auc": float(
            roc_auc_score(y_test, y_proba)
        ),
    }


# ==========================================================
# 2. CONSTRUCTION DU PIPELINE DE VALIDATION CROISÉE
# ==========================================================

def build_cv_pipeline(model) -> Pipeline:
    """
    Construit un pipeline qui réalise :
    - Imputation des valeurs impossibles.
    - Normalisation StandardScaler.
    - Classification.

    Le prétraitement est ajusté séparément dans chaque pli.
    """

    return Pipeline(
        steps=[
            ("imputer", ZeroMedianImputer()),
            ("scaler", StandardScaler()),
            ("model", clone(model)),
        ]
    )


# ==========================================================
# 3. VALIDATION CROISÉE STRATIFIÉE À 5 PLIS
# ==========================================================

def cross_validate_model(
    model,
    X_raw: pd.DataFrame,
    y: pd.Series,
    cv: int = CV_FOLDS,
) -> dict[str, float]:
    """Calcule les métriques moyennes et leurs écarts-types."""

    if cv < 2:
        raise ValueError("Le nombre de plis doit être supérieur ou égal à 2.")

    pipeline = build_cv_pipeline(model)

    skf = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            zero_division=0,
        ),
        "recall": make_scorer(
            recall_score,
            zero_division=0,
        ),
        "f1": make_scorer(
            f1_score,
            zero_division=0,
        ),
        "auc": "roc_auc",
    }

    results = cross_validate(
        pipeline,
        X_raw,
        y,
        cv=skf,
        scoring=scoring,
        error_score="raise",
    )

    summary = {}

    for metric in scoring:

        scores = results[f"test_{metric}"]

        summary[f"{metric}_mean"] = float(
            np.mean(scores)
        )

        summary[f"{metric}_std"] = float(
            np.std(scores)
        )

    return summary


# ==========================================================
# 4. PROBABILITÉS OUT-OF-FOLD
# ==========================================================

def cross_val_probabilities(
    model,
    X_raw: pd.DataFrame,
    y: pd.Series,
    cv: int = CV_FOLDS,
) -> np.ndarray:
    """
    Calcule une probabilité pour chaque observation
    avec des prédictions Out-of-Fold.

    Une observation n'est jamais utilisée pour entraîner
    le modèle qui produit sa propre prédiction.
    """

    if len(X_raw) != len(y):
        raise ValueError(
            "X_raw et y doivent avoir le même nombre de lignes."
        )

    pipeline = build_cv_pipeline(model)

    skf = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    probabilities = cross_val_predict(
        pipeline,
        X_raw,
        y,
        cv=skf,
        method="predict_proba",
    )

    return np.asarray(probabilities)[:, 1]


# ==========================================================
# 5. ÉVALUATION DE TOUS LES MODÈLES
# ==========================================================

def evaluate_all(
    models: dict,
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    X_test_scaled: pd.DataFrame,
    y_test: pd.Series,
    X_train_raw: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]:

    """
    Entraîne et compare les modèles.

    Retourne :
    - metrics_df : résultats sur le test.
    - cv_df : résultats de validation croisée.
    - fitted_models : modèles entraînés sur le train.
    """

    rows = []
    cv_rows = []
    fitted_models = {}

    for name, base_model in models.items():

        print(f"\nÉvaluation du modèle : {name}")

        # Entraînement sur le jeu train.
        estimator = clone(base_model)

        estimator.fit(
            X_train_scaled,
            y_train,
        )

        fitted_models[name] = estimator

        # Évaluation finale sur le jeu test.
        test_scores = evaluate(
            estimator,
            X_test_scaled,
            y_test,
        )

        rows.append({
            "model": name,
            **test_scores,
        })

        # Validation croisée exclusivement sur le train brut.
        if X_train_raw is not None:

            cv_scores = cross_validate_model(
                base_model,
                X_train_raw,
                y_train,
                cv=CV_FOLDS,
            )

            cv_rows.append({
                "model": name,
                **cv_scores,
            })

    metrics_df = pd.DataFrame(rows)[METRICS_COLUMNS]

    cv_df = (
        pd.DataFrame(cv_rows)
        if cv_rows
        else None
    )

    return metrics_df, cv_df, fitted_models


# ==========================================================
# 6. SÉLECTION DU MEILLEUR MODÈLE
# ==========================================================

def select_best_model(
    cv_df: pd.DataFrame,
    fitted_models: dict,
    criterion: str = "recall_mean",
) -> tuple[str, object]:

    """
    Sélectionne le meilleur modèle sur la validation croisée.

    Priorités :
    1. Recall moyen.
    2. F1 moyen si disponible.
    3. AUC moyenne si disponible.

    Le jeu de test n'est jamais utilisé pour cette sélection.
    """

    if cv_df is None or cv_df.empty:

        raise ValueError(
            "Les résultats de validation croisée sont absents."
        )

    if "model" not in cv_df.columns:

        raise ValueError(
            "La colonne model est absente de cv_df."
        )

    if criterion not in cv_df.columns:

        raise ValueError(
            f"Le critère {criterion} est absent de cv_df. "
            f"Colonnes disponibles : {cv_df.columns.tolist()}"
        )

    # Critères secondaires facultatifs.
    ranking_columns = [criterion]

    for column in ["f1_mean", "auc_mean"]:

        if column in cv_df.columns:
            ranking_columns.append(column)

    print(
        "\nCritères utilisés pour la sélection :",
        ranking_columns,
    )

    missing_optional = [
        column
        for column in ["f1_mean", "auc_mean"]
        if column not in cv_df.columns
    ]

    if missing_optional:

        print(
            "Attention : critères secondaires absents :",
            missing_optional,
        )

    ranked = cv_df.sort_values(
        by=ranking_columns,
        ascending=[False] * len(ranking_columns),
        kind="mergesort",
    )

    best_name = str(
        ranked.iloc[0]["model"]
    )

    if best_name not in fitted_models:

        raise ValueError(
            f"Le modèle {best_name} est introuvable."
        )

    return best_name, fitted_models[best_name]


# ==========================================================
# 7. MATRICE DE CONFUSION
# ==========================================================

def save_confusion_matrix(
    model,
    X_test,
    y_test,
    output_path: Path = CONFUSION_MATRIX_PATH,
    model_name: str = "",
) -> Path:

    """Génère et sauvegarde la matrice de confusion."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
    )

    fig, ax = plt.subplots(
        figsize=(5.5, 4.5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "Non diabétique (0)",
            "Diabétique (1)",
        ],
        yticklabels=[
            "Non diabétique (0)",
            "Diabétique (1)",
        ],
        ax=ax,
    )

    title = "Matrice de confusion"

    if model_name:
        title += f" — {model_name}"

    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xlabel("Prédiction")
    ax.set_ylabel("Réalité")

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=150,
    )

    plt.close(fig)

    return output_path


# ==========================================================
# 8. ANALYSE DES SEUILS DE CLASSIFICATION
# ==========================================================

def analyze_thresholds(
    y_true,
    y_proba,
    thresholds: tuple[float, ...] = (
        0.50,
        0.40,
        0.35,
        0.30,
    ),
) -> pd.DataFrame:

    """
    Analyse Precision, Recall et F1 pour différents seuils.

    y_proba doit contenir les probabilités Out-of-Fold
    calculées uniquement sur les données d'entraînement.
    """

    y_true = np.asarray(y_true)

    y_proba = np.asarray(
        y_proba,
        dtype=float,
    )

    if len(y_true) == 0 or len(y_true) != len(y_proba):

        raise ValueError(
            "Les données doivent être non vides et de même longueur."
        )

    if not np.isin(y_true, [0, 1]).all():

        raise ValueError(
            "Les classes doivent être codées 0 et 1."
        )

    if not np.isfinite(y_proba).all():

        raise ValueError(
            "Les probabilités contiennent des valeurs invalides."
        )

    if ((y_proba < 0) | (y_proba > 1)).any():

        raise ValueError(
            "Les probabilités doivent être comprises entre 0 et 1."
        )

    if not thresholds:

        raise ValueError(
            "La liste des seuils est vide."
        )

    if any(
        threshold < 0 or threshold > 1
        for threshold in thresholds
    ):

        raise ValueError(
            "Les seuils doivent être compris entre 0 et 1."
        )

    rows = []

    for threshold in sorted(set(thresholds), reverse=True):

        y_pred = (
            y_proba >= threshold
        ).astype(int)

        rows.append({

            "threshold": float(threshold),

            "precision": float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

            "recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

            "f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        })

    return pd.DataFrame(rows)
