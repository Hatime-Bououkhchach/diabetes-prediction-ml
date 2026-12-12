"""Point d'entrée du dashboard Streamlit — Équipe A (Iqbal & Chaimae).

Squelette prêt à être complété par l'équipe A sans modifier data/ ni src/.
"""

import streamlit as st

st.set_page_config(
    page_title="Prédiction du Diabète — ML & XAI",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Prédiction du Diabète (Pima Indians Diabetes)")
st.markdown(
    """
    Application pédagogique de prédiction du diabète combinant **Machine Learning** et **XAI (SHAP)**.

    - **Équipe A (Dashboard)** : Iqbal, Chaimae
    - **Équipe B (ML & XAI)** : Hatime, Mohamed

    > *Avertissement : outil pédagogique uniquement, ne constitue pas un avis médical.*
    """
)
st.info("Squelette prêt pour l'équipe A — utiliser le menu latéral pour naviguer entre les pages.")
