
"""
Définition des modèles de classification supervisée.
Équipe B - Hatime.

Modèles :
- Logistic Regression
- Random Forest
- SVM avec calibration des probabilités
- XGBoost (optionnel)
"""

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

from src.diabete.config import RANDOM_STATE


# ==================================================
# 1. CRÉATION DES MODÈLES
# ==================================================

def get_models(include_xgboost: bool = False) -> dict:
    """
    Retourne les modèles candidats.

    Les modèles utilisent une graine aléatoire fixe
    afin de garantir la reproductibilité des expériences.
    """

    models = {

        # ------------------------------------------
        # Logistic Regression
        # ------------------------------------------

        "LogReg": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),

        # ------------------------------------------
        # Random Forest
        # ------------------------------------------

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        # ------------------------------------------
        # Support Vector Machine (SVM)
        # ------------------------------------------

        "SVM": CalibratedClassifierCV(
            estimator=SVC(
                kernel="rbf",
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            cv=5,
            ensemble=False,
        ),
    }

    # ----------------------------------------------
    # XGBoost : modèle optionnel
    # ----------------------------------------------

    if include_xgboost:

        try:

            from xgboost import XGBClassifier

            models["XGBoost"] = XGBClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1,
            )

        except ImportError:

            print(
                "Attention : XGBoost n'est pas installé. "
                "Le modèle sera ignoré."
            )

    return models


# ==================================================
# 2. ENTRAÎNEMENT D'UN MODÈLE
# ==================================================

def fit_model(model, X_train, y_train):
    """
    Entraîne une copie indépendante du modèle.

    Le modèle original n'est pas modifié.
    """

    estimator = clone(model)

    estimator.fit(
        X_train,
        y_train,
    )

    return estimator
