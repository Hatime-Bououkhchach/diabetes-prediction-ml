# Projet Prédiction du Diabète (ML + XAI + Dashboard Streamlit)

Projet académique (Sujet n°15) : prédiction du diabète sur le dataset **Pima Indians Diabetes** (768 patientes, 8 variables cliniques) avec explicabilité **XAI** et interface **Streamlit**.

## Organisation des équipes

| Équipe | Membres | Mission |
|---|---|---|
| **Équipe B** | Hatime, Mohamed | Données, modèles ML, XAI (`src/diabete/`, `notebooks/`, export dans `data/`) |
| **Équipe A** | Iqbal, Chaimae | Dashboard interactif Streamlit (`app/`) qui lit uniquement `data/` |

## Architecture du dépôt

```text
.
├── README.md
├── requirements.txt           # Dépendances avec versions figées
├── .gitignore
├── Makefile                   # make train | make app | make test
├── data/                      # Zone d'échange (contrat B -> A)
│   ├── diabetes.csv           # Dataset brut Pima (768 patientes)
│   ├── clean_data.csv         # Dataset nettoyé (0 impossibles -> médiane)
│   ├── model.pkl              # Meilleur modèle entraîné (priorité Recall)
│   ├── scaler.pkl             # StandardScaler ajusté sur le train uniquement
│   ├── metrics.csv            # Comparatif : model,accuracy,precision,recall,f1,auc
│   ├── shap_explainer.pkl     # Explainer SHAP (équipe B - Mohamed)
│   └── images/
│       ├── confusion_matrix.png
│       └── shap_summary.png
├── src/diabete/               # Code Python réutilisable (équipe B)
│   ├── config.py              # Source unique de vérité (FEATURES, chemins, seed)
│   ├── data.py                # Chargement, nettoyage, split, scaling (Hatime)
│   ├── models.py              # Définition des modèles ML (Hatime)
│   ├── evaluate.py            # Métriques, CV 5 plis, matrice de confusion (Hatime)
│   ├── explain.py             # SHAP / LIME (Mohamed - à compléter)
│   └── export.py              # Export des artefacts vers data/
├── scripts/
│   └── train.py               # Pipeline complet reproductible en une commande
├── notebooks/
│   └── diabete_ml_xai.ipynb   # Exploration, résultats et présentation
├── app/                       # Dashboard Streamlit (équipe A - squelette)
├── tests/                     # Tests unitaires et contrat d'interface data/
└── report/                    # Rapport et présentation
```

## Installation

```bash
python -m venv .venv
# Windows PowerShell :
.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

pip install -r requirements.txt
```

## Lancement

- **Reproduire tout le pipeline ML (données -> modèles -> évaluation -> export `data/`)** :
  ```bash
  python scripts/train.py
  # ou : make train
  ```
- **Lancer les tests (intégrité des données, modèles et contrat `data/`)** :
  ```bash
  python -m pytest -v
  # ou : make test
  ```
- **Ouvrir le notebook** :
  ```bash
  jupyter notebook notebooks/diabete_ml_xai.ipynb
  ```
- **Lancer le dashboard Streamlit (Équipe A)** :
  ```bash
  streamlit run app/app.py
  # ou : make app
  ```

## Bonnes pratiques

- **Source unique de vérité** : `src/diabete/config.py` définit l'ordre canonique des 8 variables (`FEATURES`) partagé entre l'équipe B et l'équipe A.
- **Zéro fuite de données (*data leakage*)** : les médianes d'imputation et le `StandardScaler` sont calculés uniquement sur le jeu d'entraînement puis appliqués au jeu de test.
- **Reproductibilité** : `RANDOM_STATE = 42` utilisé partout et dépendances figées dans `requirements.txt`.
- **Workflow Git recommandé** : une branche par membre (`feat/hatime-ml`, `feat/mohamed-xai`, `feat/iqbal-app`, `feat/chaimae-pred`) et pull request avant fusion dans `main`.
