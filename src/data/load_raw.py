"""Загрузка исходного CSV (Kaggle «Give Me Some Credit») в слой raw."""
import io

import pandas as pd

from src.config import DATABASE_URL, RAW_CSV
from src.utils.db import get_engine

COLUMN_MAP = {
    "Unnamed: 0": "row_id",
    "SeriousDlqin2yrs": "serious_dlqin2yrs",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "times_30_59_days_late",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "times_90_days_late",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "times_60_89_days_late",
    "NumberOfDependents": "number_of_dependents",
}


def read_raw_csv(path=RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=COLUMN_MAP)
    missing = set(COLUMN_MAP.values()) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV нет колонок: {missing}")
    return df[list(COLUMN_MAP.values())]


def load_raw(path=RAW_CSV, url: str = DATABASE_URL) -> int:
    """Быстрая загрузка через COPY. Возвращает число загруженных строк."""
    df = read_raw_csv(path)
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    engine = get_engine(url)
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute("TRUNCATE raw.credit_applications CASCADE")
            cur.copy_expert(
                f"COPY raw.credit_applications ({', '.join(df.columns)}) FROM STDIN WITH (FORMAT csv, NULL '')", buf)
            cur.execute("INSERT INTO ml.etl_runs(layer, rows) VALUES ('raw', %s)", (len(df),))
        raw.commit()
    finally:
        raw.close()
        engine.dispose()
    return len(df)
