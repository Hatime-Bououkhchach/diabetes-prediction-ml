import plotly.express as px
import streamlit as st
from utils import load_data, page_header, kpis, style_fig, section, FEATURES, LABELS_FR

st.markdown("""
<style>
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 8px;}
.step {background: #fff; border: 1px solid #E3E9F1; border-radius: 18px; padding: 22px 22px 24px 22px;
    box-shadow: 0 2px 8px rgba(16,24,40,.05); transition: all .2s ease; position: relative; overflow: hidden;}
.step::before {content: ""; position: absolute; left: 0; top: 0; right: 0; height: 4px;
    background: linear-gradient(90deg, #14B8A6, #0F4C81);}
.step:hover {transform: translateY(-4px); box-shadow: 0 14px 28px rgba(15,76,129,.14);}
.step-top {display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px;}
.step-num {width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-weight: 800; color: #fff; font-size: .95rem;
    background: linear-gradient(135deg, #0F4C81, #14B8A6);}
.step-ico {font-size: 1.7rem;}
.step-title {color: #0B2545; font-weight: 800; font-size: 1.1rem; margin-bottom: 6px;}
.step-text {color: #5B6B7F; font-size: .92rem; line-height: 1.55;}

.pills {display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0 4px 0;}
.pill {background: #fff; border: 1px solid #D5E0EC; color: #0F4C81; font-weight: 700; font-size: .85rem;
    padding: 7px 16px; border-radius: 999px; box-shadow: 0 1px 3px rgba(16,24,40,.05);}

.notice {display: flex; gap: 14px; align-items: flex-start; background: #FFFBEB; border: 1px solid #FCE7A8;
    border-left: 5px solid #F59E0B; border-radius: 14px; padding: 14px 18px; margin-top: 18px;
    color: #7A5B10; font-size: .92rem;}
.notice b {color: #5E4508;}
.insight {color: #5B6B7F; font-size: .88rem; margin-top: -4px;}
@media (max-width: 900px) {.steps {grid-template-columns: 1fr;}}
</style>
""", unsafe_allow_html=True)

page_header("🩺", "Prédiction du diabète par IA explicable",
            "Machine Learning + SHAP : prédire le risque de diabète et comprendre pourquoi.")

df = load_data()
n_diab = int(df["Outcome"].sum())
kpis([
    ("Patientes", f"{len(df):,}".replace(",", " "), "Pima Indians Diabetes", "👥"),
    ("Variables cliniques", df.shape[1] - 1, "glucose, IMC, âge…", "🧬"),
    ("Diabétiques", f"{df['Outcome'].mean() * 100:.1f} %", f"{n_diab} patientes", "🩸"),
    ("Âge moyen", f"{df['Age'].mean():.0f} ans", f"de {int(df['Age'].min())} à {int(df['Age'].max())} ans", "📊"),
])

# ---------- Parcours ----------
section("Comment fonctionne le projet")
steps = [
    ("1", "🔎", "Explorer", "Distributions, corrélations et répartition des patientes pour comprendre les données."),
    ("2", "⚖️", "Comparer", "Régression logistique, Random Forest, SVM : exactitude, précision, rappel, F1 et AUC."),
    ("3", "🔮", "Prédire", "Saisir un profil, obtenir la probabilité de diabète et l'explication SHAP."),
]
html = "<div class='steps'>" + "".join(
    f"<div class='step'><div class='step-top'><span class='step-num'>{n}</span>"
    f"<span class='step-ico'>{ico}</span></div><div class='step-title'>{t}</div>"
    f"<div class='step-text'>{d}</div></div>"
    for n, ico, t, d in steps) + "</div>"
st.markdown(html, unsafe_allow_html=True)

n1, n2, n3 = st.columns(3)
n1.page_link("pages/1_Exploration.py", label="Explorer les données", icon="📊", use_container_width=True)
n2.page_link("pages/2_Performances.py", label="Voir les performances", icon="📈", use_container_width=True)
n3.page_link("pages/3_Prediction.py", label="Faire une prédiction", icon="🔮", use_container_width=True)

st.write("")

# ---------- Graphiques ----------
left, right = st.columns([1, 1.3], gap="large")

with left:
    section("Répartition des patientes")
    counts = df["Outcome"].map({0: "Non diabétique", 1: "Diabétique"}).value_counts().reset_index()
    counts.columns = ["Classe", "Nombre"]
    fig = px.pie(counts, names="Classe", values="Nombre", hole=0.62, color="Classe",
                 color_discrete_map={"Non diabétique": "#14B8A6", "Diabétique": "#EF4444"})
    fig.update_traces(textinfo="percent", textfont_size=14)
    fig.add_annotation(text=f"<b>{len(df)}</b><br>patientes", showarrow=False, font=dict(size=16))
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)

with right:
    section("Ce qui distingue les patientes diabétiques")
    diab = df[df["Outcome"] == 1][FEATURES].mean()
    non = df[df["Outcome"] == 0][FEATURES].mean()
    diff = ((diab / non - 1) * 100).round(1).sort_values()
    fig = px.bar(x=diff.values, y=[LABELS_FR[i] for i in diff.index], orientation="h",
                 text=[f"{v:+.0f} %" for v in diff.values],
                 labels={"x": "Écart de la moyenne (%)", "y": ""})
    fig.update_traces(marker_color=["#EF4444" if v > 0 else "#14B8A6" for v in diff.values],
                      textposition="outside", cliponaxis=False)
    st.plotly_chart(style_fig(fig, 380), use_container_width=True)
    st.markdown("<div class='insight'>Écart entre la moyenne des patientes diabétiques et celle "
                "des non diabétiques, pour chaque variable.</div>", unsafe_allow_html=True)



st.markdown("<div class='notice'><span style='font-size:1.3rem'>⚠️</span><div><b>Outil pédagogique.</b> "
            "Les prédictions de ce dashboard ne constituent pas un avis médical : consultez "
            "un professionnel de santé pour tout diagnostic.</div></div>", unsafe_allow_html=True)