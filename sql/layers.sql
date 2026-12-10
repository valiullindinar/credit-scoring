-- =====================================================================
-- Построение слоёв cleaned → features → enriched из raw (PostgreSQL)
-- Запускается после загрузки raw.credit_applications (src/etl_pipeline.py)
-- =====================================================================

-- ---------------------------------------------------------------------
-- 1. CLEANED: очистка
--   • дубликаты (одинаковые значения всех полей, кроме row_id) — оставляем первую запись
--   • age < 18 — ошибочные записи, удаляем
--   • служебные коды 96/98 в счётчиках просрочек → 0 + флаг past_due_code_9x
--   • revolving_utilization > 1 → обрезаем до 1 + флаг (значения > 10 — явные ошибки ввода)
--   • monthly_income пустой или 0 → медиана + флаг income_missing;
--     у таких записей debt_ratio содержит СУММУ долга, а не долю → делим на медианный доход
--   • debt_ratio и доход обрезаем по 99-му / 99.9-му перцентилю (выбросы)
--   • number_of_dependents пустой → 0 + флаг
-- ---------------------------------------------------------------------
TRUNCATE cleaned.credit_applications CASCADE;

WITH dedup AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY serious_dlqin2yrs, revolving_utilization, age, times_30_59_days_late, debt_ratio,
                     monthly_income, open_credit_lines, times_90_days_late, real_estate_loans,
                     times_60_89_days_late, number_of_dependents
        ORDER BY row_id) AS rn
    FROM raw.credit_applications
    WHERE age >= 18
),
stats AS (
    SELECT
        percentile_cont(0.5) WITHIN GROUP (ORDER BY monthly_income)
            FILTER (WHERE monthly_income > 0)                                  AS income_median,
        percentile_cont(0.999) WITHIN GROUP (ORDER BY monthly_income)
            FILTER (WHERE monthly_income > 0)                                  AS income_p999
    FROM dedup WHERE rn = 1
),
base AS (
    SELECT d.row_id, d.serious_dlqin2yrs,
           LEAST(d.revolving_utilization, 1.0)                                 AS revolving_utilization,
           d.age,
           CASE WHEN d.times_30_59_days_late >= 96 THEN 0 ELSE d.times_30_59_days_late END AS times_30_59_days_late,
           CASE WHEN d.monthly_income IS NULL OR d.monthly_income = 0
                THEN d.debt_ratio / s.income_median ELSE d.debt_ratio END       AS debt_ratio_fixed,
           CASE WHEN d.monthly_income IS NULL OR d.monthly_income = 0
                THEN s.income_median ELSE LEAST(d.monthly_income, s.income_p999) END AS monthly_income,
           d.open_credit_lines,
           CASE WHEN d.times_90_days_late >= 96 THEN 0 ELSE d.times_90_days_late END AS times_90_days_late,
           d.real_estate_loans,
           CASE WHEN d.times_60_89_days_late >= 96 THEN 0 ELSE d.times_60_89_days_late END AS times_60_89_days_late,
           COALESCE(d.number_of_dependents, 0)::INTEGER                        AS number_of_dependents,
           (d.monthly_income IS NULL OR d.monthly_income = 0)::INT             AS income_missing,
           (d.number_of_dependents IS NULL)::INT                               AS dependents_missing,
           (d.times_90_days_late >= 96)::INT                                   AS past_due_code_9x,
           (d.revolving_utilization > 1)::INT                                  AS utilization_outlier
    FROM dedup d CROSS JOIN stats s
    WHERE d.rn = 1
),
dr AS (
    SELECT percentile_cont(0.99) WITHIN GROUP (ORDER BY debt_ratio_fixed) AS dr_p99 FROM base
)
INSERT INTO cleaned.credit_applications
SELECT b.row_id, b.serious_dlqin2yrs, b.revolving_utilization, b.age, b.times_30_59_days_late,
       LEAST(b.debt_ratio_fixed, dr.dr_p99), b.monthly_income, b.open_credit_lines, b.times_90_days_late,
       b.real_estate_loans, b.times_60_89_days_late, b.number_of_dependents,
       b.income_missing, b.dependents_missing, b.past_due_code_9x, b.utilization_outlier
FROM base b CROSS JOIN dr;

INSERT INTO ml.etl_runs(layer, rows) SELECT 'cleaned', COUNT(*) FROM cleaned.credit_applications;

-- ---------------------------------------------------------------------
-- 2. FEATURES: вычисляемые признаки (та же логика — в src/features.py для онлайн-инференса)
-- ---------------------------------------------------------------------
TRUNCATE features.credit_features CASCADE;

INSERT INTO features.credit_features
SELECT row_id,
       revolving_utilization, age, times_30_59_days_late, times_60_89_days_late, times_90_days_late,
       debt_ratio, monthly_income, open_credit_lines, real_estate_loans, number_of_dependents, income_missing,
       times_30_59_days_late + times_60_89_days_late + times_90_days_late               AS total_past_due,
       ((times_30_59_days_late + times_60_89_days_late + times_90_days_late) > 0)::INT    AS has_any_delinquency,
       times_30_59_days_late * 1.0 + times_60_89_days_late * 2.0 + times_90_days_late * 3.0 AS weighted_past_due,
       debt_ratio * monthly_income                                                        AS monthly_debt_payment,
       LN(1 + monthly_income)                                                             AS log_monthly_income,
       monthly_income / (1 + number_of_dependents)                                        AS income_per_person,
       GREATEST(open_credit_lines - real_estate_loans, 0)                                 AS other_credit_lines,
       open_credit_lines::DOUBLE PRECISION / age                                          AS lines_per_age,
       (revolving_utilization > 0.8)::INT                                                 AS high_utilization,
       CASE WHEN age < 30 THEN '18-29' WHEN age < 45 THEN '30-44'
            WHEN age < 60 THEN '45-59' ELSE '60+' END                                     AS age_group
FROM cleaned.credit_applications;

INSERT INTO ml.etl_runs(layer, rows) SELECT 'features', COUNT(*) FROM features.credit_features;

-- ---------------------------------------------------------------------
-- 3. ENRICHED: отобранные признаки + target + детерминированное разбиение 80/20
--    (age_group не входит в признаки модели — он нужен только для аудита справедливости)
-- ---------------------------------------------------------------------
TRUNCATE enriched.model_dataset;

INSERT INTO enriched.model_dataset
SELECT f.row_id,
       c.serious_dlqin2yrs,
       CASE WHEN (hashtext(f.row_id::TEXT) & 2147483647) % 100 < 80 THEN 'train' ELSE 'test' END,
       jsonb_build_object(
           'revolving_utilization', f.revolving_utilization, 'age', f.age,
           'times_30_59_days_late', f.times_30_59_days_late, 'times_60_89_days_late', f.times_60_89_days_late,
           'times_90_days_late', f.times_90_days_late, 'debt_ratio', f.debt_ratio,
           'monthly_income', f.monthly_income, 'open_credit_lines', f.open_credit_lines,
           'real_estate_loans', f.real_estate_loans, 'number_of_dependents', f.number_of_dependents,
           'income_missing', f.income_missing, 'total_past_due', f.total_past_due,
           'has_any_delinquency', f.has_any_delinquency, 'weighted_past_due', f.weighted_past_due,
           'monthly_debt_payment', f.monthly_debt_payment, 'log_monthly_income', f.log_monthly_income,
           'income_per_person', f.income_per_person, 'other_credit_lines', f.other_credit_lines,
           'lines_per_age', f.lines_per_age, 'high_utilization', f.high_utilization)
FROM features.credit_features f
JOIN cleaned.credit_applications c USING (row_id);

INSERT INTO ml.etl_runs(layer, rows) SELECT 'enriched', COUNT(*) FROM enriched.model_dataset;

-- Индексы для типовых запросов
CREATE INDEX IF NOT EXISTS ix_enriched_split ON enriched.model_dataset(split);
CREATE INDEX IF NOT EXISTS ix_features_age_group ON features.credit_features(age_group);
