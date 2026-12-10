"""Обучение и сравнение моделей кредитного скоринга.

Запуск полного цикла:  python -m src.models.train
"""
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATABASE_URL, FEATURES, MODEL_FEATURES, MODELS_DIR, RANDOM_STATE
from src.utils.db import read_sql

log = logging.getLogger("train")


# ------------------------------------------------------------------ данные
def load_dataset(url: str = DATABASE_URL):
    """Читает слой enriched и возвращает X_train, X_test, y_train, y_test (+ возраст для аудита справедливости)."""
    df = read_sql("SELECT row_id, target, split, features FROM enriched.model_dataset ORDER BY row_id", url)
    X = pd.json_normalize(df["features"])[FEATURES].astype(float)
    X.index = df["row_id"].values
    y = df["target"].astype(int).values
    tr = (df["split"] == "train").values
    return X[tr], X[~tr], y[tr], y[~tr]


# ------------------------------------------------------------------ модели
def model_zoo() -> dict:
    """Базовая модель + 3 альтернативных алгоритма (параметры по умолчанию, разумные для этих данных)."""
    return {
        "LogisticRegression": Pipeline([("scaler", StandardScaler()),
                                        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20, n_jobs=-1,
                                               class_weight="balanced_subsample", random_state=RANDOM_STATE),
        "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                                       random_state=RANDOM_STATE, verbose=-1),
        "MLP": Pipeline([("scaler", StandardScaler()),
                         ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                               max_iter=200, random_state=RANDOM_STATE))]),
    }


SEARCH_SPACES = {
    "LogisticRegression": {"clf__C": loguniform(1e-3, 1e2), "clf__penalty": ["l2"]},
    "RandomForest": {"n_estimators": randint(150, 400), "max_depth": [6, 10, 14, None],
                     "min_samples_leaf": randint(5, 80), "max_features": ["sqrt", 0.3, 0.5]},
    "LightGBM": {"n_estimators": randint(200, 900), "learning_rate": loguniform(0.01, 0.1),
                 "num_leaves": randint(8, 64), "min_child_samples": randint(20, 300),
                 "subsample": uniform(0.6, 0.4), "subsample_freq": [1], "colsample_bytree": uniform(0.5, 0.5),
                 "reg_lambda": loguniform(1e-3, 10)},
    "MLP": {"clf__hidden_layer_sizes": [(32,), (64, 32), (128, 64), (64, 32, 16)],
            "clf__alpha": loguniform(1e-5, 1e-1), "clf__learning_rate_init": loguniform(1e-4, 1e-2)},
}


def cv(seed=RANDOM_STATE, k=5):
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)


def cv_scores(model, X, y, k=5) -> np.ndarray:
    return cross_val_score(model, X, y, cv=cv(k=k), scoring="roc_auc", n_jobs=1)


def tune(name, X, y, n_iter=12, k=3, sample=None, seed=RANDOM_STATE):
    """RandomizedSearchCV по ROC-AUC. Для медленных моделей — на стратифицированной подвыборке."""
    if sample and sample < len(X):
        rng = np.random.default_rng(seed)
        idx = np.concatenate([rng.choice(np.where(y == c)[0], int(sample * (y == c).mean()), replace=False)
                              for c in (0, 1)])
        X, y = X.iloc[idx], y[idx]
    search = RandomizedSearchCV(model_zoo()[name], SEARCH_SPACES[name], n_iter=n_iter, scoring="roc_auc",
                                cv=cv(k=k), random_state=seed, n_jobs=-1 if name in ("LogisticRegression", "MLP") else 1,
                                refit=False)
    t0 = time.time()
    search.fit(X, y)
    return search.best_params_, search.best_score_, time.time() - t0, pd.DataFrame(search.cv_results_)


# ------------------------------------------------------------------ метрики
def threshold_for_precision_recall(y, p, min_recall=0.70):
    """Самый «строгий» порог, при котором recall дефолтов ещё не ниже min_recall."""
    for t in np.round(np.arange(0.95, 0.04, -0.01), 2):
        if recall_score(y, p >= t) >= min_recall:
            return float(t)
    return 0.5


# Экономика решения (допущения проекта): выданный «хороший» кредит приносит 10 % суммы,
# дефолт стоит 50 % суммы (LGD). Отказ — 0. Порог отказа = точка безубыточности по ожидаемой прибыли.
GAIN_GOOD, LOSS_BAD = 0.10, 0.50


def expected_profit(y, p, threshold) -> float:
    approved = p < threshold
    return float((approved & (y == 0)).sum() * GAIN_GOOD - (approved & (y == 1)).sum() * LOSS_BAD)


def profit_threshold(y, p) -> float:
    """Порог отказа, максимизирующий ожидаемую прибыль на out-of-fold прогнозах."""
    grid = np.round(np.arange(0.03, 0.60, 0.01), 2)
    return float(grid[int(np.argmax([expected_profit(y, p, t) for t in grid]))])


def evaluate(y, p, threshold=0.5) -> dict:
    pred = (p >= threshold).astype(int)
    auc = roc_auc_score(y, p)
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    return {"roc_auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(np.max(tpr - fpr)), 4),
            "pr_auc": round(average_precision_score(y, p), 4), "threshold": threshold,
            "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred), 4), "f1": round(f1_score(y, pred), 4),
            "approval_rate": round(float(1 - pred.mean()), 4),
            "default_rate_approved": round(float(y[pred == 0].mean()), 4)}


# ------------------------------------------------------------------ сохранение
def save_model(model, name, metrics, threshold, params, path=MODELS_DIR, features=None) -> dict:
    path.mkdir(exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    joblib.dump(model, path / "model.joblib")
    card = {
        "model_name": name, "version": version, "features": features or MODEL_FEATURES, "threshold": threshold,
        "hyperparameters": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                            for k, v in params.items()},
        "test_metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "lightgbm": lgb.__version__,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    (path / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    return card


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    X_tr, X_te, y_tr, y_te = load_dataset()
    log.info("train %s, test %s, default rate %.3f", X_tr.shape, X_te.shape, y_tr.mean())
    best = json.loads((MODELS_DIR / "best_params.json").read_text()) if (MODELS_DIR / "best_params.json").exists() else {}
    X_tr, X_te = X_tr[MODEL_FEATURES], X_te[MODEL_FEATURES]
    model = model_zoo()["LightGBM"].set_params(**best.get("LightGBM", {}))
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(model_zoo()["LightGBM"].set_params(**best.get("LightGBM", {})), X_tr, y_tr,
                            cv=cv(), method="predict_proba")[:, 1]
    thr = profit_threshold(y_tr, oof)
    m = evaluate(y_te, p, thr)
    log.info("test: %s", m)
    save_model(model, "LightGBM", m, thr, model.get_params())


if __name__ == "__main__":
    main()
