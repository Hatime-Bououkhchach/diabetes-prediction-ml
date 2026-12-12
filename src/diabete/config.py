"""Configuration centrale du projet (source unique de vérité)."""

from pathlib import Path

# Racine du dépôt
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"

# Fichiers du contrat d'échange (Équipe B -> Équipe A)
RAW_DATA_PATH = DATA_DIR / "diabetes.csv"
CLEAN_DATA_PATH = DATA_DIR / "clean_data.csv"
MODEL_PATH = DATA_DIR / "model.pkl"
SCALER_PATH = DATA_DIR / "scaler.pkl"
METRICS_PATH = DATA_DIR / "metrics.csv"
SHAP_EXPLAINER_PATH = DATA_DIR / "shap_explainer.pkl"
CONFUSION_MATRIX_PATH = IMAGES_DIR / "confusion_matrix.png"
SHAP_SUMMARY_PATH = IMAGES_DIR / "shap_summary.png"

# Ordre canonique des 8 variables explicatives (partagé entre B et A)
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# Variables où la valeur 0 est physiologiquement impossible (donnée manquante)
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Reproductibilité et séparation train/test
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Colonnes attendues dans data/metrics.csv
METRICS_COLUMNS = ["model", "accuracy", "precision", "recall", "f1", "auc"]
