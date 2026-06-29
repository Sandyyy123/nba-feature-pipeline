"""
Model layer: a thin, clean classifier wrapper over the engineered features.

Default estimator is XGBoost when available (gradient-boosted trees handle the
mixed scale / interaction-heavy feature set well). If xgboost is not installed
the wrapper transparently falls back to sklearn's GradientBoostingClassifier,
so the demo runs regardless of the environment.

Interface
---------
    model = OutcomeModel()
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)   # -> P(target == 1), shape (n,)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_XGB = False

from sklearn.ensemble import GradientBoostingClassifier


class OutcomeModel:
    """Binary outcome classifier with a fit / predict_proba interface."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        if _HAS_XGB:
            self.clf = XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=1.0,
                random_state=random_state,
                eval_metric="logloss",
                n_jobs=2,
                tree_method="hist",
            )
            self.backend = "xgboost"
        else:
            self.clf = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                random_state=random_state,
            )
            self.backend = "sklearn_gbm"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "OutcomeModel":
        self.clf.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(target == 1) as a 1-D array."""
        proba = self.clf.predict_proba(np.asarray(X, dtype=float))
        return proba[:, 1]


if __name__ == "__main__":
    from ingest import load_play_by_play
    from features import build_features, FEATURE_COLS
    from sklearn.model_selection import train_test_split

    feats = build_features(load_play_by_play())
    X, y = feats[FEATURE_COLS], feats["target_next_score"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    m = OutcomeModel().fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    print(f"backend={m.backend}  mean_pred={p.mean():.3f}  n_test={len(p)}")
