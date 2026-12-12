"""Tests unitaires des modèles ML et des métriques d'évaluation."""

import numpy as np

from src.diabete.config import METRICS_COLUMNS

from src.diabete.data import (
    impute_train_test,
    load_raw,
    scale,
    split,
)

from src.diabete.evaluate import (
    analyze_thresholds,
    cross_val_probabilities,
    evaluate,
    evaluate_all,
    select_best_model,
)

from src.diabete.models import get_models


# ==================================================
# TEST 1 : Vérification des probabilités des modèles
# ==================================================

def test_models_predict_proba_bounds():

    df = load_raw()

    X_train, X_test, y_train, y_test = split(df)

    X_train_imp, X_test_imp, _ = impute_train_test(
        X_train,
        X_test,
    )

    X_train_s, X_test_s, _ = scale(
        X_train_imp,
        X_test_imp,
    )

    models = get_models()

    assert set(models.keys()) >= {
        "LogReg",
        "RandomForest",
        "SVM",
    }

    for name, model in models.items():

        model.fit(
            X_train_s,
            y_train,
        )

        proba = model.predict_proba(
            X_test_s
        )

        assert proba.shape == (
            len(X_test_s),
            2,
        ), f"Forme inattendue pour {name}"

        assert np.isfinite(proba).all()

        assert (
            (proba >= 0.0).all()
            and
            (proba <= 1.0).all()
        )

        scores = evaluate(
            model,
            X_test_s,
            y_test,
        )

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auc",
        ]:

            assert (
                0.0 <= scores[metric] <= 1.0
            )


# ==================================================
# TEST 2 : Évaluation et sélection du meilleur modèle
# ==================================================

def test_evaluate_all_and_select_best():

    df = load_raw()

    X_train, X_test, y_train, y_test = split(df)

    X_train_imp, X_test_imp, _ = impute_train_test(
        X_train,
        X_test,
    )

    X_train_s, X_test_s, _ = scale(
        X_train_imp,
        X_test_imp,
    )

    models = get_models()

    metrics_df, cv_df, fitted_models = evaluate_all(
        models=models,
        X_train_scaled=X_train_s,
        y_train=y_train,
        X_test_scaled=X_test_s,
        y_test=y_test,
        X_train_raw=X_train,
    )

    # Vérification du tableau des métriques de test.

    assert list(metrics_df.columns) == METRICS_COLUMNS

    # Vérification de la validation croisée.

    assert cv_df is not None

    assert len(cv_df) == len(models)

    assert {
        "recall_mean",
        "f1_mean",
        "auc_mean",
    }.issubset(cv_df.columns)

    # Calcul du modèle attendu à partir des résultats CV.

    expected_name = str(
        cv_df.sort_values(
            by=[
                "recall_mean",
                "f1_mean",
                "auc_mean",
            ],
            ascending=[
                False,
                False,
                False,
            ],
            kind="mergesort",
        ).iloc[0]["model"]
    )

    # Sélection du meilleur modèle sur la validation croisée.

    best_name, best_model = select_best_model(
        cv_df,
        fitted_models,
        criterion="recall_mean",
    )

    assert best_name == expected_name

    assert best_name in fitted_models

    assert hasattr(
        best_model,
        "predict_proba",
    )

    # Vérification des probabilités Out-of-Fold.

    oof_probabilities = cross_val_probabilities(
        models[best_name],
        X_train,
        y_train,
    )

    assert oof_probabilities.shape == (
        len(y_train),
    )

    assert np.isfinite(
        oof_probabilities
    ).all()

    assert (
        (oof_probabilities >= 0.0)
        &
        (oof_probabilities <= 1.0)
    ).all()

    # Analyse des seuils.

    thresholds_df = analyze_thresholds(
        y_train,
        oof_probabilities,
    )

    assert list(thresholds_df.columns) == [
        "threshold",
        "precision",
        "recall",
        "f1",
    ]

    assert len(thresholds_df) == 4

    # Quand le seuil diminue, le Recall ne doit
    # pas diminuer puisque davantage de prédictions
    # positives peuvent être obtenues.

    assert (
        thresholds_df.iloc[-1]["recall"]
        >=
        thresholds_df.iloc[0]["recall"]
    )


# ==================================================
# TEST 3 : Vérification de la reproductibilité
# ==================================================

def test_training_is_reproducible():

    """
    Vérifie qu'avec une graine aléatoire fixée,
    deux entraînements produisent les mêmes prédictions.
    """

    df = load_raw()

    X_train, X_test, y_train, y_test = split(df)

    X_train_imp, X_test_imp, _ = impute_train_test(
        X_train,
        X_test,
    )

    X_train_s, X_test_s, _ = scale(
        X_train_imp,
        X_test_imp,
    )

    m1 = get_models()["RandomForest"].fit(
        X_train_s,
        y_train,
    )

    m2 = get_models()["RandomForest"].fit(
        X_train_s,
        y_train,
    )

    assert (
        m1.predict_proba(X_test_s)
        ==
        m2.predict_proba(X_test_s)
    ).all()


# ==================================================
# TEST 4 : Vérification des seuils invalides
# ==================================================

def test_analyze_thresholds_rejects_invalid_probabilities():

    """
    Vérifie que la fonction refuse les probabilités
    supérieures à 1 ou inférieures à 0.
    """

    y_true = np.array([
        0,
        1,
        0,
        1,
    ])

    invalid_probabilities = np.array([
        0.2,
        1.2,
        0.3,
        0.8,
    ])

    try:

        analyze_thresholds(
            y_true,
            invalid_probabilities,
        )

    except ValueError as error:

        assert (
            "comprises entre 0 et 1"
            in str(error)
        )

    else:

        raise AssertionError(
            "Une probabilité supérieure à 1 "
            "aurait dû être rejetée."
        )