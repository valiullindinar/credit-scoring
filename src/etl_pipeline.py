"""ETL: CSV → raw → cleaned → features → enriched (PostgreSQL) + параметры предобработки для онлайн-инференса.

Запуск:  python -m src.etl_pipeline
"""
import json
import logging

from src.config import DATABASE_URL, MODELS_DIR, RAW_CSV, SQL_DIR
from src.data.load_raw import load_raw
from src.utils.db import read_sql, run_sql_file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("etl")


def compute_preprocessing_params(url: str = DATABASE_URL) -> dict:
    """Параметры очистки, вычисленные на данных: нужны API, чтобы готовить признаки так же, как SQL."""
    p = read_sql("""
        WITH d AS (SELECT DISTINCT ON (serious_dlqin2yrs, revolving_utilization, age, times_30_59_days_late,
                                       debt_ratio, monthly_income, open_credit_lines, times_90_days_late,
                                       real_estate_loans, times_60_89_days_late, number_of_dependents) *
                   FROM raw.credit_applications WHERE age >= 18)
        SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY monthly_income) FILTER (WHERE monthly_income > 0) AS income_median,
               percentile_cont(0.999) WITHIN GROUP (ORDER BY monthly_income) FILTER (WHERE monthly_income > 0) AS income_p999
        FROM d""", url).iloc[0]
    dr = read_sql("SELECT MAX(debt_ratio) AS dr_p99 FROM cleaned.credit_applications", url).iloc[0]
    return {"income_median": float(p.income_median), "income_p999": float(p.income_p999),
            "debt_ratio_cap": float(dr.dr_p99), "utilization_cap": 1.0, "past_due_codes": [96, 98]}


def run(csv=RAW_CSV, url: str = DATABASE_URL) -> dict:
    log.info("1/4 Схемы и таблицы")
    run_sql_file(SQL_DIR / "schema.sql", url)
    log.info("2/4 Загрузка raw из %s", csv)
    n_raw = load_raw(csv, url)
    log.info("    raw: %s строк", n_raw)
    log.info("3/4 Слои cleaned → features → enriched")
    run_sql_file(SQL_DIR / "layers.sql", url)
    counts = read_sql("""SELECT 'raw' layer, COUNT(*) n FROM raw.credit_applications
                         UNION ALL SELECT 'cleaned', COUNT(*) FROM cleaned.credit_applications
                         UNION ALL SELECT 'features', COUNT(*) FROM features.credit_features
                         UNION ALL SELECT 'enriched', COUNT(*) FROM enriched.model_dataset""", url)
    result = dict(zip(counts.layer, counts.n.astype(int)))
    log.info("    %s", result)
    log.info("4/4 Параметры предобработки → models/preprocessing.json")
    params = compute_preprocessing_params(url)
    MODELS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "preprocessing.json").write_text(json.dumps(params, indent=2))
    return result


if __name__ == "__main__":
    run()
