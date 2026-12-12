"""Tests d'intégrité des données et d'absence de fuite de données."""

from src.diabete.config import FEATURES, TARGET, ZERO_AS_MISSING
from src.diabete.data import clean, impute_train_test, load_raw, scale, split


def test_load_raw_shape_and_columns():
    df = load_raw()
    assert df.shape == (768, 9)
    assert list(df.columns) == FEATURES + [TARGET]
    assert df.isna().sum().sum() == 0


def test_clean_removes_impossible_zeros():
    df = load_raw()
    df_clean = clean(df)
    assert list(df_clean.columns) == FEATURES + [TARGET]
    for col in ZERO_AS_MISSING:
        assert (df_clean[col] == 0).sum() == 0, f"Des valeurs 0 subsistent dans {col}"
    # Pregnancies == 0 doit être conservé (valeur physiologiquement valide)
    assert (df_clean["Pregnancies"] == 0).sum() > 0


def test_split_and_no_leakage_imputation_scaling():
    df = load_raw()
    X_train, X_test, y_train, y_test = split(df)
    assert len(X_train) == 614
    assert len(X_test) == 154
    assert list(X_train.columns) == FEATURES
    assert list(X_test.columns) == FEATURES

    X_train_imp, X_test_imp, medians = impute_train_test(X_train, X_test)
    for col in ZERO_AS_MISSING:
        assert (X_train_imp[col] == 0).sum() == 0
        assert (X_test_imp[col] == 0).sum() == 0
        assert medians[col] > 0

    X_train_s, X_test_s, _ = scale(X_train_imp, X_test_imp)
    assert list(X_train_s.columns) == FEATURES
    assert list(X_test_s.columns) == FEATURES
    # La moyenne sur le train normalisé doit être ~0
    assert (X_train_s.mean().abs() < 1e-9).all()


def test_impute_train_test_has_zero_leakage():
    """Vérifie que les valeurs du jeu de test n'influencent jamais les médianes du train."""
    df = load_raw()
    X_train, X_test, _, _ = split(df)
    X_train_imp_a, _, med_a = impute_train_test(X_train, X_test)

    X_test_perturbed = X_test.copy()
    X_test_perturbed["Glucose"] = 9999.0
    X_train_imp_b, _, med_b = impute_train_test(X_train, X_test_perturbed)

    assert med_a.equals(med_b)
    assert X_train_imp_a.equals(X_train_imp_b)
