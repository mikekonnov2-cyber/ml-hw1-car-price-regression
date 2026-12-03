"""Предобработка данных для инференса — повторяет шаги из ноутбука.

Используется в Streamlit-приложении (app.py): на вход может прийти как «сырой» CSV
в формате исходного датасета ('23.4 kmpl', '1248 CC', '74 bhp', столбец torque),
так и уже очищенные числа.
"""
import numpy as np
import pandas as pd

UNIT_COLUMNS = ['mileage', 'engine', 'max_power']
TARGET = 'selling_price'


def to_number(series: pd.Series) -> pd.Series:
    """Достаёт число из строк вида '23.4 kmpl', '1248 CC', '74 bhp'. Нет числа -> NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    extracted = series.astype(str).str.extract(r'(\d+\.?\d*)')[0]
    return pd.to_numeric(extracted, errors='coerce').astype(float)


def clean_dataset(df: pd.DataFrame, medians: dict, deduplicate: bool = False) -> pd.DataFrame:
    """Очистка исходного датасета для EDA: как в ноутбуке (задания 2–4)."""
    df = df.copy()
    if deduplicate:
        feature_cols = [c for c in df.columns if c != TARGET]
        df = df.drop_duplicates(subset=feature_cols, keep='first').reset_index(drop=True)
    for col in UNIT_COLUMNS:
        df[col] = to_number(df[col])
    df = df.drop(columns='torque', errors='ignore')
    df = df.fillna({k: v for k, v in medians.items() if k in df.columns})
    for col in ['engine', 'seats']:
        df[col] = df[col].round().astype(int)
    return df


def model_categories(artifact: dict) -> dict:
    """Категории, которые видел OneHotEncoder при обучении: {признак: [значения]}."""
    encoder = artifact['pipeline'].named_steps['prep'].named_transformers_['cat']
    return {f: list(c) for f, c in zip(artifact['cat_features'], encoder.categories_)}


def model_reference(artifact: dict) -> dict:
    """Базовые (выброшенные при OHE) категории — самые частые в train."""
    encoder = artifact['pipeline'].named_steps['prep'].named_transformers_['cat']
    return {f: cats[i] for f, cats, i in zip(artifact['cat_features'], encoder.categories_, encoder.drop_idx_)}


def prepare_features(df: pd.DataFrame, artifact: dict):
    """Готовит признаки для pipeline из model.pickle.

    Возвращает (X, notes): X — DataFrame в нужном порядке столбцов,
    notes — список предупреждений для пользователя (заполненные пропуски, неизвестные категории).
    Бросает ValueError, если не хватает обязательных столбцов.
    """
    features = artifact['feature_order']
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"В данных не хватает столбцов: {', '.join(missing)}")

    X = df[features].copy()
    notes = []

    for col in UNIT_COLUMNS:
        X[col] = to_number(X[col])
    for col in ['year', 'km_driven', 'seats']:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    numeric_cols = artifact['num_features'] + ['seats']
    medians = artifact['train_medians']
    n_missing = X[numeric_cols].isna().sum()
    for col, n in n_missing[n_missing > 0].items():
        notes.append(f'`{col}`: {n} пропусков/нечисловых значений заполнено медианой train ({medians[col]:g})')
    X[numeric_cols] = X[numeric_cols].fillna({c: medians[c] for c in numeric_cols})
    X['seats'] = X['seats'].round().astype(int)

    categories = model_categories(artifact)
    reference = model_reference(artifact)
    for col in artifact['cat_features']:
        if col != 'seats':
            X[col] = X[col].astype('string').str.strip().astype(object)
        n_na = X[col].isna().sum()
        if n_na:
            notes.append(f'`{col}`: {n_na} пропусков заполнено базовой категорией «{reference[col]}»')
            X[col] = X[col].fillna(reference[col])
        unknown = sorted(set(X[col]) - set(categories[col]), key=str)
        if unknown:
            notes.append(f'`{col}`: неизвестные модели значения {unknown} — модель считает их базовой категорией «{reference[col]}»')
    return X, notes


def business_metric(y_true, y_pred, threshold: float = 0.1) -> float:
    """Доля прогнозов, отличающихся от реальной цены не более чем на threshold (относительно реальной цены)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true) / y_true <= threshold))
