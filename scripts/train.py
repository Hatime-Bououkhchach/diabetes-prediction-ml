"""Pipeline reproductible complet :
données -> modèles -> évaluation -> export data/.
"""

import sys
from pathlib import Path

# Permet d'exécuter :
# python scripts/train.py
# directement depuis la racine du projet.

ROOT_DIR = Path(__file__).resolve().parents[1]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from src.diabete.config import CONFUSION_MATRIX_PATH

from src.diabete.data import (
    clean,
    impute_train_test,
    load_raw,
    scale,
    split,
)

from src.diabete.evaluate import (
    analyze_thresholds,
    cross_val_probabilities,
    evaluate_all,
    save_confusion_matrix,
    select_best_model,
)

from src.diabete.export import (
    export_clean_data,
    export_metrics,
    export_model,
    export_scaler,
)

from src.diabete.models import get_models


def main() -> None:

    # --------------------------------------------------
    # 1. Chargement des données
    # --------------------------------------------------

    print("1. Chargement du dataset brut...")

    df_raw = load_raw()

    print(f"   Dimensions : {df_raw.shape}")


    # --------------------------------------------------
    # 2. Nettoyage des données
    # --------------------------------------------------

    print(
        "2. Export du dataset nettoyé "
        "(pour la page Exploration)..."
    )

    df_clean = clean(df_raw)

    export_clean_data(df_clean)


    # --------------------------------------------------
    # 3. Séparation Train / Test
    # --------------------------------------------------

    print(
        "3. Séparation train/test "
        "(80/20 stratifiée) et imputation..."
    )

    X_train_raw, X_test_raw, y_train, y_test = split(
        df_raw
    )

    X_train_imp, X_test_imp, _ = impute_train_test(
        X_train_raw,
        X_test_raw,
    )


    # --------------------------------------------------
    # 4. Normalisation
    # --------------------------------------------------

    print(
        "4. Normalisation avec StandardScaler "
        "(ajusté sur le train uniquement)..."
    )

    X_train_scaled, X_test_scaled, scaler = scale(
        X_train_imp,
        X_test_imp,
    )

    export_scaler(scaler)


    # --------------------------------------------------
    # 5. Entraînement des modèles
    # --------------------------------------------------

    print(
        "5. Entraînement et évaluation des modèles "
        "(validation croisée 5 plis)..."
    )

    models = get_models()

    metrics_df, cv_df, fitted_models = evaluate_all(
        models=models,
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        X_test_scaled=X_test_scaled,
        y_test=y_test,
        X_train_raw=X_train_raw,
    )


    # --------------------------------------------------
    # 6. Affichage des métriques du jeu de test
    # --------------------------------------------------

    print(
        "\n--- Métriques finales sur le jeu de test ---"
    )

    print(
        metrics_df.to_string(index=False)
    )


    # --------------------------------------------------
    # 7. Vérification des résultats de validation croisée
    # --------------------------------------------------

    if cv_df is None or cv_df.empty:

        raise RuntimeError(
            "Les résultats de validation croisée sont absents. "
            "La sélection du modèle est interrompue."
        )

    print(
        "\n--- Validation croisée 5 plis "
        "(moyenne ± écart-type) ---"
    )

    print(
        cv_df.to_string(index=False)
    )


    # --------------------------------------------------
    # 8. Sélection du meilleur modèle
    # --------------------------------------------------

    # IMPORTANT :
    # La sélection utilise uniquement les résultats CV.
    # Le jeu de test ne participe pas au choix du modèle.

    best_name, best_model = select_best_model(
        cv_df=cv_df,
        fitted_models=fitted_models,
        criterion="recall_mean",
    )

    print(
        "\n6. Meilleur modèle retenu par Recall moyen "
        f"en validation croisée : {best_name}"
    )


    # --------------------------------------------------
    # 9. Probabilités Out-of-Fold
    # --------------------------------------------------

    # Les probabilités sont calculées uniquement
    # sur le jeu d'entraînement.

    oof_probabilities = cross_val_probabilities(
        model=models[best_name],
        X_raw=X_train_raw,
        y=y_train,
    )


    # --------------------------------------------------
    # 10. Analyse des seuils de classification
    # --------------------------------------------------

    thresholds_df = analyze_thresholds(
        y_true=y_train,
        y_proba=oof_probabilities,
    )

    print(
        "\n--- Analyse des seuils sur prédictions "
        "Out-of-Fold (train) ---"
    )

    print(
        thresholds_df.to_string(index=False)
    )


    # Sélection indicative du seuil :
    # F1 prioritaire, puis Recall et Precision.

    recommended = thresholds_df.sort_values(
        by=[
            "f1",
            "recall",
            "precision",
        ],
        ascending=[
            False,
            False,
            False,
        ],
        kind="mergesort",
    ).iloc[0]

    print(
        "\nSeuil candidat retenu sur le train OOF "
        "(F1 puis Recall) : "
        f"{recommended['threshold']:.2f}"
    )

    # IMPORTANT :
    # Le seuil candidat est présenté pour l'analyse.
    # Il n'est pas appliqué automatiquement au modèle exporté.
    # L'application de l'équipe A conserve le seuil standard
    # jusqu'à une intégration et une validation communes.


    # --------------------------------------------------
    # 11. Export des livrables pour l'équipe A
    # --------------------------------------------------

    print(
        "\n7. Export des artefacts pour l'équipe A..."
    )

    export_metrics(metrics_df)

    export_model(best_model)

    save_confusion_matrix(
        best_model,
        X_test_scaled,
        y_test,
        output_path=CONFUSION_MATRIX_PATH,
        model_name=best_name,
    )

    print(
        "   Artefacts exportés dans data/ avec succès."
    )


if __name__ == "__main__":
    main()