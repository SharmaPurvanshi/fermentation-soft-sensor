"""Soft-sensor models, evaluated batch by batch and tracked in MLflow.

Rows inside one fermentation batch are highly correlated, so a random
train/test split would put neighbouring readings on both sides and report an
accuracy the model does not have.  Every split here is therefore by batch:
a batch is wholly in training or wholly in validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_models(seed: int = 42) -> dict:
    import lightgbm as lgb

    return {
        # A linear model is kept as a baseline: a tree model that cannot beat it
        # is not worth the extra complexity.
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed
        ),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, random_state=seed, verbose=-1,
        ),
    }


def safe_names(X: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to plain ASCII identifiers.

    The IndPenSim column names contain brackets, colons and braces, which
    LightGBM rejects outright, so every model is given sanitised names and the
    originals are kept for reporting.
    """
    import re

    seen, new = {}, []
    for c in X.columns:
        name = re.sub(r"[^0-9a-zA-Z_]+", "_", str(c)).strip("_") or "f"
        seen[name] = seen.get(name, 0) + 1
        new.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    out = X.copy()
    out.columns = new
    return out


def scores(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


@dataclass
class CVResult:
    name: str
    metrics: dict
    per_fold: list = field(default_factory=list)
    importances: pd.Series | None = None


def cross_validate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_splits: int = 5) -> CVResult:
    """Group k-fold cross-validation, holding out whole batches."""
    from sklearn.base import clone

    original_columns = list(X.columns)
    X = safe_names(X)
    n_splits = min(n_splits, groups.nunique())
    folds, oof = [], pd.Series(index=X.index, dtype=float)
    for i, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups)):
        fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred = fitted.predict(X.iloc[va])
        oof.iloc[va] = pred
        folds.append({"fold": i, **scores(y.iloc[va], pred)})

    imp = None
    if hasattr(fitted, "feature_importances_"):
        imp = pd.Series(fitted.feature_importances_, index=original_columns).sort_values(ascending=False)
    return CVResult("", {**scores(y, oof), "oof": oof}, folds, imp)


def run_experiment(models: dict, X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                   experiment: str | None = None, n_splits: int = 5) -> pd.DataFrame:
    """Cross-validate each model and log parameters and metrics to MLflow.

    MLflow is optional: without it the function still returns the comparison
    table, so the code can be tested outside Databricks.
    """
    try:
        import mlflow
        if experiment:
            mlflow.set_experiment(experiment)
    except Exception:
        mlflow = None

    rows = []
    for name, model in models.items():
        result = cross_validate(model, X, y, groups, n_splits)
        metrics = {k: v for k, v in result.metrics.items() if k != "oof"}
        rows.append({"model": name, **metrics})
        if mlflow is None:
            continue
        with mlflow.start_run(run_name=name):
            params = model.get_params()
            mlflow.log_params({k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))})
            mlflow.log_params({"n_features": X.shape[1], "n_batches": int(groups.nunique()),
                               "cv": f"GroupKFold({n_splits}) by batch"})
            mlflow.log_metrics(metrics)
            for fold in result.per_fold:
                mlflow.log_metrics({f"fold_{k}": v for k, v in fold.items() if k != "fold"}, step=fold["fold"])
            if result.importances is not None:
                path = "/tmp/feature_importance.csv"
                result.importances.head(40).to_csv(path, header=["importance"])
                mlflow.log_artifact(path)
    return pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
