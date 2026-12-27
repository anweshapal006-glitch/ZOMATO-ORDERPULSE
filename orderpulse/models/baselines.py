"""Baseline models: Linear Regression, Logistic Regression, and LightGBM."""

from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)


def evaluate_predictions(
    y_delay_true: npt.NDArray[np.float64],
    y_delay_pred: npt.NDArray[np.float64],
    y_cls_true: npt.NDArray[np.int64],
    y_cls_prob: npt.NDArray[np.float64],
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute regression and classification evaluation metrics."""
    y_cls_pred = (y_cls_prob >= threshold).astype(np.int64)
    return {
        "mae": float(mean_absolute_error(y_delay_true, y_delay_pred)),
        "rmse": float(root_mean_squared_error(y_delay_true, y_delay_pred)),
        "pr_auc": float(average_precision_score(y_cls_true, y_cls_prob)) if len(np.unique(y_cls_true)) > 1 else 0.0,
        "precision": float(precision_score(y_cls_true, y_cls_pred, zero_division=0)),
        "recall": float(recall_score(y_cls_true, y_cls_pred, zero_division=0)),
        "f1": float(f1_score(y_cls_true, y_cls_pred, zero_division=0)),
    }


def train_and_evaluate_baselines(
    x_train: npt.NDArray[np.float32],
    y_reg_train: npt.NDArray[np.float32],
    y_cls_train: npt.NDArray[np.int64],
    x_test: npt.NDArray[np.float32],
    y_reg_test: npt.NDArray[np.float32],
    y_cls_test: npt.NDArray[np.int64],
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Train Linear/Logistic Regression and LightGBM baselines on identical splits."""
    results: dict[str, dict[str, float]] = {}

    lin_reg = LinearRegression().fit(x_train, y_reg_train)
    log_reg = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed).fit(
        x_train, y_cls_train
    )
    results["linear_logistic"] = evaluate_predictions(
        y_reg_test.astype(np.float64),
        lin_reg.predict(x_test).astype(np.float64),
        y_cls_test,
        log_reg.predict_proba(x_test)[:, 1].astype(np.float64),
    )

    lgb_reg: Any = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=seed, verbose=-1)
    lgb_reg.fit(x_train, y_reg_train)
    lgb_cls: Any = lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, class_weight="balanced", random_state=seed, verbose=-1
    )
    lgb_cls.fit(x_train, y_cls_train)
    results["lightgbm"] = evaluate_predictions(
        y_reg_test.astype(np.float64),
        np.asarray(lgb_reg.predict(x_test), dtype=np.float64),
        y_cls_test,
        np.asarray(lgb_cls.predict_proba(x_test), dtype=np.float64)[:, 1],
    )
    return results
