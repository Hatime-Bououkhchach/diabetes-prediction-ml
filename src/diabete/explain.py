"""Explicabilité XAI (SHAP / LIME) — Module attribué à Mohamed (Équipe B).

Ce fichier contient le squelette et les signatures attendues pour l'intégration
avec le pipeline et le dashboard Streamlit.
"""


def build_shap_explainer(model, X_train_scaled):
    """TODO (Mohamed) : construire et retourner l'explainer SHAP adapté au meilleur modèle.

    Note : si le meilleur modèle est un RandomForest ou LogReg, privilégier
    TreeExplainer / LinearExplainer (rapide). Un SVM impose KernelExplainer (lent).
    """
    raise NotImplementedError("À implémenter par Mohamed (partie XAI).")


def save_shap_summary(explainer, X_test_scaled, output_path):
    """TODO (Mohamed) : générer et sauvegarder data/images/shap_summary.png."""
    raise NotImplementedError("À implémenter par Mohamed (partie XAI).")


def explain_with_lime(model, X_train_scaled, X_instance):
    """TODO (Mohamed, optionnel) : produire une explication locale LIME."""
    raise NotImplementedError("À implémenter par Mohamed (partie LIME optionnelle).")
