"""Подключение к PostgreSQL."""
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import create_engine, text

from src.config import DATABASE_URL


def get_engine(url: str = DATABASE_URL):
    return create_engine(url, pool_pre_ping=True)


@contextmanager
def connect(url: str = DATABASE_URL):
    engine = get_engine(url)
    with engine.begin() as conn:
        yield conn
    engine.dispose()


def run_sql_file(path, url: str = DATABASE_URL) -> None:
    """Выполняет SQL-скрипт целиком (несколько операторов)."""
    engine = get_engine(url)
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(open(path, encoding="utf-8").read())
        raw.commit()
    finally:
        raw.close()
        engine.dispose()


def read_sql(query: str, url: str = DATABASE_URL, **params) -> pd.DataFrame:
    with connect(url) as conn:
        return pd.read_sql(text(query), conn, params=params)
