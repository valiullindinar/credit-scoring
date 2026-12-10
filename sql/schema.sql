-- =====================================================================
-- Схемы и таблицы логических слоёв данных (PostgreSQL)
--   raw       — исходные данные «как есть» из CSV
--   cleaned   — очищенные данные (дубликаты, аномалии, пропуски)
--   features  — признаки для ML (вычисляемые столбцы)
--   enriched  — отобранный набор признаков + целевая переменная + разбиение train/test
--   ml        — служебные таблицы: журнал запусков ETL и предсказаний
-- =====================================================================
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS ml;

-- ---------- RAW: точная копия cs-training.csv ----------
DROP TABLE IF EXISTS raw.credit_applications CASCADE;
CREATE TABLE raw.credit_applications (
    row_id                                  INTEGER PRIMARY KEY,   -- безымянная первая колонка CSV
    serious_dlqin2yrs                       SMALLINT,              -- целевая: просрочка 90+ дней за 2 года
    revolving_utilization                   DOUBLE PRECISION,      -- RevolvingUtilizationOfUnsecuredLines
    age                                     INTEGER,
    times_30_59_days_late                   INTEGER,               -- NumberOfTime30-59DaysPastDueNotWorse
    debt_ratio                              DOUBLE PRECISION,      -- DebtRatio
    monthly_income                          DOUBLE PRECISION,      -- MonthlyIncome (есть пропуски)
    open_credit_lines                       INTEGER,               -- NumberOfOpenCreditLinesAndLoans
    times_90_days_late                      INTEGER,               -- NumberOfTimes90DaysLate
    real_estate_loans                       INTEGER,               -- NumberRealEstateLoansOrLines
    times_60_89_days_late                   INTEGER,               -- NumberOfTime60-89DaysPastDueNotWorse
    number_of_dependents                    DOUBLE PRECISION,      -- NumberOfDependents (есть пропуски)
    loaded_at                               TIMESTAMP DEFAULT now()
);

-- ---------- CLEANED ----------
DROP TABLE IF EXISTS cleaned.credit_applications CASCADE;
CREATE TABLE cleaned.credit_applications (
    row_id                  INTEGER PRIMARY KEY REFERENCES raw.credit_applications(row_id),
    serious_dlqin2yrs       SMALLINT NOT NULL CHECK (serious_dlqin2yrs IN (0, 1)),
    revolving_utilization   DOUBLE PRECISION NOT NULL,
    age                     INTEGER NOT NULL CHECK (age BETWEEN 18 AND 110),
    times_30_59_days_late   INTEGER NOT NULL,
    debt_ratio              DOUBLE PRECISION NOT NULL,
    monthly_income          DOUBLE PRECISION NOT NULL,
    open_credit_lines       INTEGER NOT NULL,
    times_90_days_late      INTEGER NOT NULL,
    real_estate_loans       INTEGER NOT NULL,
    times_60_89_days_late   INTEGER NOT NULL,
    number_of_dependents    INTEGER NOT NULL,
    -- флаги очистки (сохраняем информацию о том, что значение было восстановлено)
    income_missing          SMALLINT NOT NULL,
    dependents_missing      SMALLINT NOT NULL,
    past_due_code_9x        SMALLINT NOT NULL,     -- в исходнике стояли служебные коды 96/98
    utilization_outlier     SMALLINT NOT NULL      -- RevolvingUtilization > 1 (обрезано)
);

-- ---------- FEATURES ----------
DROP TABLE IF EXISTS features.credit_features CASCADE;
CREATE TABLE features.credit_features (
    row_id                  INTEGER PRIMARY KEY REFERENCES cleaned.credit_applications(row_id),
    -- исходные (очищенные) признаки
    revolving_utilization   DOUBLE PRECISION,
    age                     INTEGER,
    times_30_59_days_late   INTEGER,
    times_60_89_days_late   INTEGER,
    times_90_days_late      INTEGER,
    debt_ratio              DOUBLE PRECISION,
    monthly_income          DOUBLE PRECISION,
    open_credit_lines       INTEGER,
    real_estate_loans       INTEGER,
    number_of_dependents    INTEGER,
    income_missing          SMALLINT,
    -- вычисляемые признаки
    total_past_due          INTEGER,           -- все просрочки
    has_any_delinquency     SMALLINT,          -- была хоть одна просрочка
    weighted_past_due       DOUBLE PRECISION,  -- просрочки с весом по тяжести (1/2/3)
    monthly_debt_payment    DOUBLE PRECISION,  -- debt_ratio * доход (ежемесячные выплаты)
    log_monthly_income      DOUBLE PRECISION,
    income_per_person       DOUBLE PRECISION,  -- доход на члена семьи
    other_credit_lines      INTEGER,           -- кредитные линии кроме ипотеки
    lines_per_age           DOUBLE PRECISION,  -- «кредитная активность» относительно возраста
    high_utilization        SMALLINT,          -- использование лимита > 80 %
    age_group               TEXT               -- для анализа справедливости (не для модели)
);

-- ---------- ENRICHED: готовый датасет для обучения ----------
DROP TABLE IF EXISTS enriched.model_dataset CASCADE;
CREATE TABLE enriched.model_dataset (
    row_id      INTEGER PRIMARY KEY REFERENCES features.credit_features(row_id),
    target      SMALLINT NOT NULL,
    split       TEXT NOT NULL CHECK (split IN ('train', 'test')),
    features    JSONB NOT NULL         -- отобранные признаки (версионируемый набор)
);

-- ---------- ML: служебные таблицы ----------
CREATE TABLE IF NOT EXISTS ml.etl_runs (
    run_id      SERIAL PRIMARY KEY,
    started_at  TIMESTAMP DEFAULT now(),
    layer       TEXT,
    rows        INTEGER
);

CREATE TABLE IF NOT EXISTS ml.predictions (
    prediction_id   SERIAL PRIMARY KEY,
    created_at      TIMESTAMP DEFAULT now(),
    model_version   TEXT,
    request         JSONB,
    probability     DOUBLE PRECISION,
    decision        TEXT,
    latency_ms      DOUBLE PRECISION
);
