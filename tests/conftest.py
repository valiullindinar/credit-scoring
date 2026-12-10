import os
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
TEST_DB_URL = os.getenv("TEST_DATABASE_URL", "postgresql+psycopg2://credit:credit@localhost:5432/credit_scoring_test")


def db_available(url=TEST_DB_URL) -> bool:
    try:
        from sqlalchemy import create_engine, text
        e = create_engine(url)
        with e.connect() as c:
            c.execute(text("SELECT 1"))
        e.dispose()
        return True
    except Exception:
        return False


requires_db = pytest.mark.skipif(not db_available(), reason="PostgreSQL для интеграционных тестов недоступен")


@pytest.fixture
def client_payload():
    return {"revolving_utilization": 0.35, "age": 41, "times_30_59_days_late": 1, "debt_ratio": 0.42,
            "monthly_income": 5200, "open_credit_lines": 7, "times_90_days_late": 0, "real_estate_loans": 1,
            "times_60_89_days_late": 0, "number_of_dependents": 2}


@pytest.fixture
def params():
    return {"income_median": 5400.0, "income_p999": 80000.0, "debt_ratio_cap": 2.5, "utilization_cap": 1.0,
            "past_due_codes": [96, 98]}


@pytest.fixture(scope="session")
def etl_db():
    """Интеграционная БД: ETL на выборке data/samples/sample.csv."""
    from src.etl_pipeline import run
    counts = run(csv=ROOT / "data" / "samples" / "sample.csv", url=TEST_DB_URL)
    return counts
