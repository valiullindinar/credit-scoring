-- Аналитические запросы к слоям данных (используются в EDA и в отчёте)

-- 1. Сколько строк на каждом слое (контроль потерь при очистке)
SELECT 'raw' AS layer, COUNT(*) FROM raw.credit_applications
UNION ALL SELECT 'cleaned', COUNT(*) FROM cleaned.credit_applications
UNION ALL SELECT 'features', COUNT(*) FROM features.credit_features
UNION ALL SELECT 'enriched', COUNT(*) FROM enriched.model_dataset;

-- 2. Баланс целевой переменной
SELECT serious_dlqin2yrs, COUNT(*) AS n, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
FROM cleaned.credit_applications GROUP BY 1 ORDER BY 1;

-- 3. Доля дефолтов по возрастным группам (аудит справедливости)
SELECT f.age_group, COUNT(*) AS n, ROUND(AVG(c.serious_dlqin2yrs)::NUMERIC * 100, 2) AS default_rate_pct
FROM features.credit_features f JOIN cleaned.credit_applications c USING (row_id)
GROUP BY 1 ORDER BY 1;

-- 4. Доля дефолтов в зависимости от наличия просрочек 90+ дней (гипотеза H1)
SELECT (times_90_days_late > 0) AS had_90_late, COUNT(*) AS n,
       ROUND(AVG(serious_dlqin2yrs)::NUMERIC * 100, 2) AS default_rate_pct
FROM cleaned.credit_applications GROUP BY 1;

-- 5. Что сделала очистка
SELECT SUM(income_missing) AS income_imputed, SUM(dependents_missing) AS dependents_imputed,
       SUM(past_due_code_9x) AS past_due_codes_fixed, SUM(utilization_outlier) AS utilization_capped
FROM cleaned.credit_applications;

-- 6. Обучающая и тестовая выборки
SELECT split, COUNT(*) AS n, ROUND(AVG(target)::NUMERIC * 100, 2) AS default_rate_pct
FROM enriched.model_dataset GROUP BY 1;

-- 7. Журнал загрузок
SELECT * FROM ml.etl_runs ORDER BY run_id DESC LIMIT 10;
