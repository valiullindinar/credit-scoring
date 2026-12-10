"""Настройки проекта: берутся из переменных окружения (см. .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg2://credit:credit@localhost:5432/credit_scoring")
RAW_CSV = Path(os.getenv("RAW_CSV", ROOT / "data" / "raw" / "cs-training.csv"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
SQL_DIR = ROOT / "sql"
RANDOM_STATE = 42

TARGET = "serious_dlqin2yrs"

# Признаки модели (порядок важен — так модель обучена)
FEATURES = [
    "revolving_utilization", "age", "times_30_59_days_late", "times_60_89_days_late", "times_90_days_late",
    "debt_ratio", "monthly_income", "open_credit_lines", "real_estate_loans", "number_of_dependents",
    "income_missing", "total_past_due", "has_any_delinquency", "weighted_past_due", "monthly_debt_payment",
    "log_monthly_income", "income_per_person", "other_credit_lines", "lines_per_age", "high_utilization",
]

# Защищённый признак (возраст) и производный от него признак не используются финальной моделью
# (требование справедливости). Возраст остаётся в данных для аудита справедливости.
PROTECTED = ["age", "lines_per_age"]
MODEL_FEATURES = [f for f in FEATURES if f not in PROTECTED]
