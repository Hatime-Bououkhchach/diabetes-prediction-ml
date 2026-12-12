# Parties « Méthodologie » et « Résultats » — Contribution de Hatime (Équipe B)

> Document prêt à intégrer dans le rapport final du projet (Sujet n°15 : Prédiction du diabète avec ML + XAI).

---

## 1. Méthodologie

### 1.1 Architecture logicielle et bonnes pratiques d'ingénierie

Afin de garantir la maintenabilité, la testabilité et la reproductibilité des expériences, la logique métier n'a pas été concentrée dans un unique notebook monolithique. Le dépôt suit une séparation claire des responsabilités :

- **Source unique de vérité (`src/diabete/config.py`)** : centralise les chemins du contrat `data/`, l'ordre canonique des 8 variables (`FEATURES`), la liste des variables à zéros impossibles (`ZERO_AS_MISSING`), la graine aléatoire (`RANDOM_STATE = 42`) et la proportion de découpage (`TEST_SIZE = 0.2`). Cet ordre strict garantit l'alignement exact entre les modèles entraînés (Équipe B) et le formulaire de saisie du dashboard Streamlit (Équipe A).
- **Modules réutilisables (`src/diabete/`)** :
  - `data.py` : chargement, diagnostic des valeurs impossibles, imputation, séparation stratifiée et normalisation.
  - `models.py` : instanciation homogène des modèles candidats (`LogReg`, `RandomForest`, `SVM`).
  - `evaluate.py` : évaluation multi-métriques, validation croisée stratifiée à 5 plis, sélection du modèle et tracé de la matrice de confusion.
- **Reproductibilité en une commande** : `scripts/train.py` exécute l'intégralité du pipeline de bout en bout, tandis que `notebooks/diabete_ml_xai.ipynb` sert à l'exploration visuelle et à la présentation des résultats.
- **Vérification automatisée (`tests/`)** : une suite de tests `pytest` vérifie l'intégrité des données, l'absence de fuite de données, la reproductibilité des prédictions et le respect du contrat d'artefacts dans `data/`.

### 1.2 Jeu de données et diagnostic de qualité

Le dataset **Pima Indians Diabetes** (`data/diabetes.csv`) comprend **768 patientes**, décrites par **8 variables cliniques** et une variable cible binaire `Outcome` :
- `0` (non diabétique) : **500 patientes** (65,10 %)
- `1` (diabétique) : **268 patientes** (34,90 %)

Bien qu'aucune valeur `NaN` explicite ne soit présente, l'analyse exploratoire révèle des valeurs `0` physiologiquement impossibles qui codent en réalité des mesures manquantes :

| Variable | Valeurs `0` impossibles | Pourcentage |
|---|---:|---:|
| `Glucose` | 5 | 0,65 % |
| `BloodPressure` | 35 | 4,56 % |
| `SkinThickness` | 227 | 29,56 % |
| `Insulin` | 374 | 48,70 % |
| `BMI` | 11 | 1,43 % |

*(Remarque : la valeur `0` pour `Pregnancies` est physiologiquement valide et a donc été conservée intacte.)*

### 1.3 Prétraitement sans fuite de données (*Data Leakage Prevention*)

Pour éviter toute fuite d'information du jeu de test vers l'entraînement, le pipeline applique strictement l'ordre suivant :

1. **Séparation stratifiée Train / Test (80 % / 20 %)** via `train_test_split(..., stratify=y, random_state=42)` avant toute transformation : **614 patientes** en entraînement et **154 patientes** en test, conservant exactement le ratio ~34,9 % de cas positifs.
2. **Imputation par la médiane calculée sur le train uniquement** : les zéros de `ZERO_AS_MISSING` sont convertis en `NaN` puis remplacés par les médianes apprises exclusivement sur `X_train` (`Glucose: 117.0`, `BloodPressure: 72.0`, `SkinThickness: 29.0`, `Insulin: 125.0`, `BMI: 32.4`).
3. **Normalisation (`StandardScaler`)** : ajustée uniquement sur `X_train` imputé, puis appliquée à `X_test` et exportée dans `data/scaler.pkl`.
4. **Validation croisée 5 plis sans fuite** : à l'intérieur de `cross_validate_model()`, un `Pipeline` scikit-learn enchaîne un imputeur personnalisé (`ZeroMedianImputer` restreint à `ZERO_AS_MISSING`), un `StandardScaler` et le classifieur. Chaque pli recalcule donc ses propres médianes et paramètres de normalisation sans contaminer le pli de validation.

*(Parallèlement, `data/clean_data.csv` est exporté pour alimenter la page Exploration du dashboard Streamlit.)*

### 1.4 Modèles comparés et critère de sélection

Trois familles de modèles complémentaires ont été entraînées avec `random_state=42` :
- **Régression logistique (`LogReg`, `max_iter=1000`)** : baseline linéaire interprétable et rapide.
- **Random Forest (`RandomForest`, `n_estimators=200`)** : modèle ensembliste non linéaire robuste aux interactions entre variables cliniques.
- **SVM à noyau RBF (`SVM`, `probability=True`)** : séparateur à vaste marge adapté aux frontières non linéaires après standardisation.

En dépistage médical, un **faux négatif** (patiente diabétique classée saine) retarde la prise en charge et expose à des complications graves, tandis qu'un **faux positif** conduit simplement à un test sanguin de confirmation. Le critère prioritaire de sélection est donc le **Recall (sensibilité)**, suivi du **F1-score** et de l'**AUC-ROC**.

---

## 2. Résultats

### 2.1 Comparaison sur le jeu de test (154 patientes)

| Modèle | Accuracy | Précision | Recall | F1-score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| `LogReg` | 0,7078 | 0,6000 | 0,5000 | 0,5455 | 0,8130 |
| **`RandomForest`** | **0,7468** | **0,6596** | **0,5741** | **0,6139** | **0,8165** |
| `SVM` | 0,7403 | 0,6522 | 0,5556 | 0,6000 | 0,7964 |

### 2.2 Validation croisée stratifiée à 5 plis (sur le jeu d'entraînement)

| Modèle | Accuracy (moy. ± écart-type) | Précision | Recall (moy. ± écart-type) | F1-score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| `LogReg` | 0,7882 ± 0,0191 | 0,7638 ± 0,0598 | 0,5748 ± 0,0227 | 0,6545 ± 0,0244 | 0,8434 ± 0,0186 |
| **`RandomForest`** | 0,7736 ± 0,0268 | 0,7100 ± 0,0679 | **0,6075 ± 0,0158** | 0,6528 ± 0,0251 | 0,8195 ± 0,0220 |
| `SVM` | 0,7801 ± 0,0136 | 0,7415 ± 0,0644 | 0,5842 ± 0,0572 | 0,6485 ± 0,0187 | 0,8333 ± 0,0228 |

**Analyse des résultats :**
- Sur le jeu de test, **`RandomForest`** obtient les meilleures performances sur les 5 métriques simultanément (`Recall = 0,5741`, `F1 = 0,6139`, `AUC = 0,8165`, `Accuracy = 0,7468`).
- En validation croisée 5 plis, **`RandomForest`** reste également le modèle au **Recall le plus élevé et le plus stable** (`0,6075 ± 0,0158`, soit l'écart-type le plus faible sur le recall parmi les trois modèles).
- La différence entre `LogReg` en CV (`AUC = 0,8434`) et sur le test (`AUC = 0,8130`) montre l'importance d'évaluer à la fois sur un hold-out stratifié et par validation croisée sur un dataset de taille modeste (768 observations).

### 2.3 Matrice de confusion du modèle retenu (`RandomForest`)

Sur les 154 patientes du jeu de test (100 non diabétiques, 54 diabétiques) :
- **Vrais Négatifs (TN)** : **84**
- **Faux Positifs (FP)** : **16**
- **Faux Négatifs (FN)** : **23**
- **Vrais Positifs (TP)** : **31**

*(Figure correspondante exportée dans `data/images/confusion_matrix.png`.)*

### 2.4 Analyse du seuil de décision et pertinence pour l'XAI

Par défaut, `predict()` utilise un seuil de probabilité de `0,50`, ce qui laisse 23 faux négatifs. L'analyse de sensibilité sur les probabilités retournées par `RandomForest` (`predict_proba`) montre qu'un ajustement du seuil améliore fortement la détection :

| Seuil de décision | Précision | Recall | F1-score |
|---:|---:|---:|---:|
| `0,50` (défaut) | 0,6596 | 0,5741 | 0,6139 |
| `0,40` | 0,5938 | 0,7037 | 0,6441 |
| `0,35` | 0,5882 | 0,7407 | 0,6557 |
| **`0,30`** | **0,5844** | **0,8333** | **0,6870** |

Abaisser le seuil à `0,30` permet de faire passer le **Recall de 57,4 % à 83,3 %** tout en augmentant le **F1-score à 0,6870**, offrant une piste concrète pour un outil de pré-dépistage.

Enfin, le choix de **`RandomForest`** facilite directement le travail d'explicabilité XAI (Mohamed) et la réactivité du dashboard (Équipe A) : contrairement à un SVM qui impose un `KernelExplainer` coûteux en temps de calcul, `RandomForest` est compatible avec **`shap.TreeExplainer`**, rapide et exact sur les modèles à base d'arbres.

### 2.5 Conclusion et limites

- **Conclusion** : Le pipeline reproductible livré par l'équipe B exporte un `RandomForest` entraîné sans fuite de données (`Recall = 0,5741` au seuil `0,50`, `0,6075` en CV 5 plis), accompagné de son `StandardScaler`, de `metrics.csv`, de `clean_data.csv` et de la matrice de confusion.
- **Limites et perspectives** : Le jeu de données reste limité (768 patientes issues d'une population spécifique, avec près de 49 % de valeurs manquantes sur `Insulin`). L'optimisation des hyperparamètres (`GridSearchCV`), la calibration des probabilités et l'ajustement du seuil clinique en fonction du coût des faux négatifs constituent les principales pistes d'amélioration.
