# Кредитный скоринг: от сырых данных до REST API

Итоговый проект курса «Инженер-архитектор в сфере искусственного интеллекта» (Университет Иннополис).
**Вариант В — банковская сфера:** система оценки кредитоспособности заёмщика для решения о выдаче кредита.

> Репозиторий: https://github.com/valiullindinar/credit-scoring

## Бизнес-задача
Банк получает заявку → система оценивает **вероятность серьёзной просрочки (90+ дней) в течение 2 лет** (PD) → решение «одобрить / отказать» + **объяснение причин** (требование регулятора).

| Требование | Цель | Результат |
|---|---|---|
| AUC-ROC | ≥ 0.75 | **0.862** (Gini 0.724) на отложенном тесте |
| Интерпретируемость | причины каждого решения | SHAP: топ-3 фактора в ответе API |
| Справедливость | без дискриминации по возрасту | возраст не используется моделью; min disparate impact **0.85** (≥ 0.8) |
| Время инференса | < 200 мс | медиана **8.5 мс** на клиента |

## Архитектура
![architecture](docs/architecture.png)

**Поток данных:** CSV → **PostgreSQL** (слои `raw → cleaned → features → enriched`) → обучение и эксперименты (LogReg, Random Forest, LightGBM, MLP) → артефакты модели → **FastAPI** → журнал решений `ml.predictions` → мониторинг.

## Данные
[Kaggle «Give Me Some Credit»](https://www.kaggle.com/c/GiveMeSomeCredit) — 150 000 заёмщиков, 10 признаков, целевая `SeriousDlqin2yrs` (6.7 % дефолтов). Файл: `data/raw/cs-training.csv`, словарь — `data/raw/data_dictionary.xls`.

**Очистка (`sql/layers.sql`):** 609 дубликатов и 1 запись с возрастом 0 удалены; служебные коды 96/98 в счётчиках просрочек → 0 + флаг; использование лимитов > 100 % обрезано; пропуски дохода (21 %) → медиана + флаг, а `debt_ratio` у таких клиентов (в нём сумма долга, а не доля) пересчитан; выбросы дохода и `debt_ratio` обрезаны по 99.9 / 99 перцентилю; пропуски иждивенцев → 0.

## Структура
```
credit-scoring/
├── README.md, requirements.txt, requirements-prod.txt, .env.example, docker-compose.yml
├── data/raw/              # исходный CSV и словарь данных
├── data/samples/          # выборка 2 000 строк для интеграционных тестов
├── sql/
│   ├── schema.sql         # схемы raw / cleaned / features / enriched / ml
│   ├── layers.sql         # очистка и построение слоёв
│   └── queries.sql        # аналитические запросы
├── notebooks/
│   ├── 01_data_preparation.ipynb   # загрузка в PostgreSQL, EDA, очистка, слои, гипотезы
│   ├── 02_baseline_model.ipynb     # логистическая регрессия, анализ ошибок
│   ├── 03_model_experiments.ipynb  # RF, LightGBM, MLP, подбор гиперпараметров (CV)
│   └── 04_final_model.ipynb        # финальная модель, оценка, SHAP, fairness, экспорт
├── src/
│   ├── config.py, features.py      # признаки для онлайн-инференса (= SQL-логике)
│   ├── data/load_raw.py            # CSV → raw (COPY)
│   ├── etl_pipeline.py             # весь ETL одной командой
│   ├── models/train.py             # модели, CV, подбор, метрики, порог, сохранение
│   ├── models/predict.py           # загрузка модели, прогноз, объяснение (SHAP)
│   └── utils/db.py
├── api/main.py            # FastAPI: /predict, /predict/batch, /model/info, /health
├── tests/                 # unit + интеграционные тесты (pytest, покрытие > 60 %)
├── deployment/Dockerfile
├── models/                # model.joblib, model_card.json, preprocessing.json, best_params.json
└── docs/                  # architecture.png, report.pdf, presentation.pdf
```

## Запуск

### Вариант 1 — Docker Compose (всё сразу)
```bash
docker compose up --build
```
Поднимаются PostgreSQL, ETL (заполняет все слои) и API.
- **Веб-интерфейс (демо):** http://localhost:8000/ui — анкета заёмщика → вероятность дефолта, решение и причины
- **Документация API (Swagger):** http://localhost:8000/docs

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "revolving_utilization": 0.35, "age": 41, "times_30_59_days_late": 1, "debt_ratio": 0.42,
  "monthly_income": 5200, "open_credit_lines": 7, "times_90_days_late": 0,
  "real_estate_loans": 1, "times_60_89_days_late": 0, "number_of_dependents": 2}'
```

### Вариант 2 — локально
```bash
pip install -r requirements.txt
cp .env.example .env                  # параметры PostgreSQL
python -m src.etl_pipeline            # CSV → слои в PostgreSQL
jupyter notebook notebooks/           # ноутбуки 01 → 04
python -m src.models.predict          # проверка загрузки модели
uvicorn api.main:app --reload         # API
```

### Тесты
```bash
pytest --cov=src --cov=api            # интеграционные тесты используют БД из TEST_DATABASE_URL
```

## Результаты
| Модель | ROC-AUC (5-fold CV) |
|---|---|
| Логистическая регрессия (базовая) | 0.8561 |
| Random Forest | 0.8637 |
| **LightGBM** | **0.8659** |
| MLP | 0.8598 |

**Финальная модель — LightGBM без защищённого признака (возраст)**: исключение возраста стоит −0.004 AUC, но поднимает min disparate impact с 0.80 до 0.85.
На тесте: **AUC 0.862**, одобрение 89 % заявок, дефолтов среди одобренных 3.4 % (во всём потоке 7.0 %), ожидаемая прибыль +3.3 % к базовой модели. Порог отказа (0.17) выбран по максимуму ожидаемой прибыли. Каждое решение объясняется через SHAP.

Подробно — в ноутбуках, `docs/report.pdf` и `docs/presentation.pdf`. Тесты: 32, покрытие 91 %.

## Технологии
Python 3.13 · PostgreSQL 16 · pandas · scikit-learn · LightGBM · SHAP · FastAPI · Pydantic · SQLAlchemy · Docker Compose · pytest
