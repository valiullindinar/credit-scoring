import numpy as np
import pandas as pd

from src.models.train import (evaluate, expected_profit, model_zoo, profit_threshold, save_model,
                              threshold_for_precision_recall, tune)


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = (X.a + rng.normal(scale=.8, size=n) > 1.2).astype(int).values
    return X, y


def test_model_zoo_has_baseline_and_three_algorithms():
    assert set(model_zoo()) == {"LogisticRegression", "RandomForest", "LightGBM", "MLP"}


def test_evaluate_metrics():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .4, .35, .8])
    m = evaluate(y, p, .5)
    assert m["roc_auc"] == 0.75 and m["gini"] == 0.5 and m["recall"] == 0.5 and m["approval_rate"] == 0.75


def test_profit_threshold_and_profit():
    y = np.array([0] * 90 + [1] * 10); p = np.r_[np.full(90, .05), np.full(10, .6)]
    t = profit_threshold(y, p)
    assert .05 < t <= .6
    assert expected_profit(y, p, t) == 90 * 0.10
    assert threshold_for_precision_recall(y, p, .9) >= .5


def test_tune_small():
    X, y = _toy()
    params, score, sec, res = tune("LogisticRegression", X, y, n_iter=2, k=3, sample=400)
    assert "clf__C" in params and 0.5 < score <= 1 and len(res) == 2


def test_save_model(tmp_path):
    X, y = _toy()
    m = model_zoo()["LogisticRegression"].fit(X, y)
    card = save_model(m, "LogisticRegression", {"roc_auc": .9}, .3, {"C": 1.0}, tmp_path)
    assert (tmp_path / "model.joblib").exists() and card["threshold"] == .3
