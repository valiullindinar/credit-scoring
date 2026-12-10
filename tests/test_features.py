import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.features import add_features, build_features, clean
from tests.conftest import TEST_DB_URL, requires_db


def test_clean_fixes_codes_caps_and_missing(params):
    df = pd.DataFrame([{"revolving_utilization": 5.0, "age": 30, "times_30_59_days_late": 98, "debt_ratio": 2700,
                        "monthly_income": None, "open_credit_lines": 3, "times_90_days_late": 98,
                        "real_estate_loans": 0, "times_60_89_days_late": 98, "number_of_dependents": None}])
    d = clean(df, params)
    assert d.loc[0, "revolving_utilization"] == 1.0
    assert d.loc[0, ["times_30_59_days_late", "times_60_89_days_late", "times_90_days_late"]].sum() == 0
    assert d.loc[0, "monthly_income"] == params["income_median"]
    assert d.loc[0, "income_missing"] == 1
    assert d.loc[0, "debt_ratio"] == pytest.approx(min(2700 / 5400, params["debt_ratio_cap"]))
    assert d.loc[0, "number_of_dependents"] == 0


def test_zero_income_treated_as_missing(params):
    d = clean(pd.DataFrame([{"revolving_utilization": .1, "age": 50, "debt_ratio": 540, "monthly_income": 0,
                             "open_credit_lines": 2}]), params)
    assert d.loc[0, "income_missing"] == 1 and d.loc[0, "debt_ratio"] == pytest.approx(0.1)


def test_income_capped(params):
    d = clean(pd.DataFrame([{"revolving_utilization": .1, "age": 50, "debt_ratio": .1, "monthly_income": 3e6,
                             "open_credit_lines": 2}]), params)
    assert d.loc[0, "monthly_income"] == params["income_p999"]


def test_engineered_features():
    d = add_features(pd.DataFrame([{"revolving_utilization": .9, "age": 40, "times_30_59_days_late": 1,
                                    "times_60_89_days_late": 2, "times_90_days_late": 1, "debt_ratio": .5,
                                    "monthly_income": 4000, "open_credit_lines": 8, "real_estate_loans": 3,
                                    "number_of_dependents": 3, "income_missing": 0}]))
    r = d.iloc[0]
    assert r.total_past_due == 4 and r.has_any_delinquency == 1 and r.weighted_past_due == 1 + 4 + 3
    assert r.monthly_debt_payment == 2000 and r.income_per_person == 1000 and r.other_credit_lines == 5
    assert r.lines_per_age == pytest.approx(0.2) and r.high_utilization == 1
    assert r.log_monthly_income == pytest.approx(np.log1p(4000))


def test_build_features_order_and_types(client_payload, params):
    X = build_features(pd.DataFrame([client_payload]), params)
    assert list(X.columns) == FEATURES and X.dtypes.eq(float).all() and not X.isna().any().any()


@requires_db
def test_python_features_match_sql(etl_db):
    """Онлайн-признаки (Python) совпадают с признаками слоя features (SQL) — нет training/serving skew."""
    from src.etl_pipeline import compute_preprocessing_params
    from src.utils.db import read_sql
    params = compute_preprocessing_params(TEST_DB_URL)
    raw = read_sql("SELECT r.* FROM raw.credit_applications r JOIN features.credit_features f USING (row_id) "
                   "ORDER BY row_id", TEST_DB_URL)
    sql = read_sql("SELECT * FROM features.credit_features ORDER BY row_id", TEST_DB_URL)
    py = build_features(raw, params)
    for col in FEATURES:
        np.testing.assert_allclose(py[col].values, sql[col].astype(float).values, rtol=1e-6, atol=1e-6, err_msg=col)
