"""Очистка и признаки для одного/нескольких клиентов — Python-копия логики sql/layers.sql.

Используется API для онлайн-инференса. Совпадение с SQL проверяется тестом tests/test_features.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURES, MODELS_DIR

RAW_FIELDS = ["revolving_utilization", "age", "times_30_59_days_late", "debt_ratio", "monthly_income",
              "open_credit_lines", "times_90_days_late", "real_estate_loans", "times_60_89_days_late",
              "number_of_dependents"]


def load_params(path: Path = MODELS_DIR / "preprocessing.json") -> dict:
    return json.loads(Path(path).read_text())


def clean(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    d = df.copy()
    for c in RAW_FIELDS:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan   # None из JSON → NaN
    d["revolving_utilization"] = d["revolving_utilization"].clip(upper=params["utilization_cap"])
    for c in ["times_30_59_days_late", "times_60_89_days_late", "times_90_days_late"]:
        d[c] = d[c].where(d[c] < 96, 0)
    missing_income = d["monthly_income"].isna() | (d["monthly_income"] == 0)
    d["debt_ratio"] = np.where(missing_income, d["debt_ratio"] / params["income_median"], d["debt_ratio"])
    d["debt_ratio"] = np.minimum(d["debt_ratio"], params["debt_ratio_cap"])
    d["monthly_income"] = np.where(missing_income, params["income_median"],
                                   np.minimum(d["monthly_income"], params["income_p999"]))
    d["income_missing"] = missing_income.astype(int)
    d["number_of_dependents"] = d["number_of_dependents"].fillna(0).astype(int)
    return d


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    late = ["times_30_59_days_late", "times_60_89_days_late", "times_90_days_late"]
    d["total_past_due"] = d[late].sum(axis=1)
    d["has_any_delinquency"] = (d["total_past_due"] > 0).astype(int)
    d["weighted_past_due"] = d[late[0]] * 1.0 + d[late[1]] * 2.0 + d[late[2]] * 3.0
    d["monthly_debt_payment"] = d["debt_ratio"] * d["monthly_income"]
    d["log_monthly_income"] = np.log1p(d["monthly_income"])
    d["income_per_person"] = d["monthly_income"] / (1 + d["number_of_dependents"])
    d["other_credit_lines"] = (d["open_credit_lines"] - d["real_estate_loans"]).clip(lower=0)
    d["lines_per_age"] = d["open_credit_lines"] / d["age"]
    d["high_utilization"] = (d["revolving_utilization"] > 0.8).astype(int)
    return d


def build_features(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Сырые поля клиента → матрица признаков в порядке FEATURES."""
    params = params or load_params()
    return add_features(clean(df, params))[FEATURES].astype(float)
