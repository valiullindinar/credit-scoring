"""Загрузка финальной модели и предсказание для клиентов (используется API и тестами).

Проверка загрузки из командной строки:  python -m src.models.predict
"""
import json
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURES, MODELS_DIR
from src.features import build_features, load_params

FEATURE_RU = {
    "revolving_utilization": "использование кредитных лимитов", "age": "возраст",
    "times_30_59_days_late": "просрочки 30–59 дней", "times_60_89_days_late": "просрочки 60–89 дней",
    "times_90_days_late": "просрочки 90+ дней", "debt_ratio": "долговая нагрузка",
    "monthly_income": "месячный доход", "open_credit_lines": "открытые кредиты",
    "real_estate_loans": "ипотечные кредиты", "number_of_dependents": "иждивенцы",
    "income_missing": "доход не указан", "total_past_due": "всего просрочек",
    "has_any_delinquency": "есть просрочки", "weighted_past_due": "взвешенные просрочки",
    "monthly_debt_payment": "ежемесячные выплаты", "log_monthly_income": "доход (лог)",
    "income_per_person": "доход на члена семьи", "other_credit_lines": "кредиты кроме ипотеки",
    "lines_per_age": "кредитная активность к возрасту", "high_utilization": "лимиты использованы >80 %",
}


class CreditScoringModel:
    def __init__(self, models_dir: Path = MODELS_DIR):
        models_dir = Path(models_dir)
        self.model = joblib.load(models_dir / "model.joblib")
        self.card = json.loads((models_dir / "model_card.json").read_text())
        self.params = load_params(models_dir / "preprocessing.json")
        self.threshold = float(self.card["threshold"])
        self.features = list(self.card["features"])
        unknown = set(self.features) - set(FEATURES)
        if unknown:
            raise ValueError(f"Модель ожидает неизвестные признаки: {unknown}")

    @property
    def version(self) -> str:
        return f'{self.card["model_name"]}-{self.card["version"]}'

    def predict_proba(self, clients: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._X(clients))[:, 1]

    def _X(self, clients: pd.DataFrame) -> pd.DataFrame:
        return build_features(clients, self.params)[self.features]

    def decide(self, p: float) -> str:
        return "reject" if p >= self.threshold else "approve"

    @cached_property
    def _explainer(self):
        import shap
        return shap.TreeExplainer(self.model)

    def explain(self, clients: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """Главные факторы решения для каждого клиента (SHAP, вклад в log-odds дефолта)."""
        X = self._X(clients)
        sv = self._explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(sv[i]))[:top]
            out.append([{"feature": self.features[j], "description": FEATURE_RU[self.features[j]],
                         "value": round(float(X.iloc[i, j]), 4), "impact": round(float(sv[i][j]), 4),
                         "direction": "повышает риск" if sv[i][j] > 0 else "снижает риск"} for j in order])
        return out


if __name__ == "__main__":
    m = CreditScoringModel()
    demo = pd.DataFrame([{"revolving_utilization": 0.15, "age": 45, "times_30_59_days_late": 0, "debt_ratio": 0.3,
                          "monthly_income": 6000, "open_credit_lines": 6, "times_90_days_late": 0,
                          "real_estate_loans": 1, "times_60_89_days_late": 0, "number_of_dependents": 2}])
    p = m.predict_proba(demo)[0]
    assert 0 <= p <= 1, "вероятность вне [0, 1]"
    print(f"Модель {m.version} загружена. P(дефолт) = {p:.4f} → {m.decide(p)}")
