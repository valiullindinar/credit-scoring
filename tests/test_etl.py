import pandas as pd

from src.data.load_raw import COLUMN_MAP, read_raw_csv
from tests.conftest import ROOT, TEST_DB_URL, requires_db


def test_read_raw_csv_renames_columns():
    df = read_raw_csv(ROOT / "data" / "samples" / "sample.csv")
    assert list(df.columns) == list(COLUMN_MAP.values())


@requires_db
def test_layers_counts(etl_db):
    raw_n = len(pd.read_csv(ROOT / "data" / "samples" / "sample.csv"))
    assert etl_db["raw"] == raw_n
    assert etl_db["cleaned"] == etl_db["features"] == etl_db["enriched"]
    assert etl_db["cleaned"] < raw_n          # дубликаты и age<18 удалены


@requires_db
def test_cleaned_layer_rules(etl_db):
    from src.utils.db import read_sql
    r = read_sql("""SELECT MIN(age) a, MAX(revolving_utilization) u, MAX(times_90_days_late) l,
                           COUNT(*) FILTER (WHERE monthly_income IS NULL) mi, MAX(debt_ratio) dr
                    FROM cleaned.credit_applications""", TEST_DB_URL).iloc[0]
    assert r.a >= 18 and r.u <= 1 and r.l < 96 and r.mi == 0


@requires_db
def test_enriched_split_and_features(etl_db):
    from src.config import FEATURES
    from src.utils.db import read_sql
    d = read_sql("SELECT split, features FROM enriched.model_dataset", TEST_DB_URL)
    assert set(d.split) == {"train", "test"} and 0.7 < (d.split == "train").mean() < 0.9
    assert set(d.features.iloc[0].keys()) == set(FEATURES)


@requires_db
def test_load_dataset(etl_db):
    from src.models.train import load_dataset
    X_tr, X_te, y_tr, y_te = load_dataset(TEST_DB_URL)
    assert len(X_tr) + len(X_te) == etl_db["enriched"] and X_tr.shape[1] == 20
