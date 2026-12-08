"""Phase 1: predict a player's stat line for the next game and compare models.

Models (all trained on the same chronological split):
1. Baseline           — the player's average over the previous 5 games.
2. Linear Regression  — standardized features, ordinary least squares.
3. Random Forest      — nonlinear, interaction-aware.

Prediction intervals use split conformal prediction: hold out the most recent
slice of the training period, measure each model's residuals there per player
role, and widen point predictions by those residual quantiles. The test set
then tells us whether "80% intervals" really contain ~80% of outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hba.config import RANDOM_SEED
from hba.features.player import FEATURES

ROLE_BINS = [-np.inf, 8, 15, 22, np.inf]
ROLE_LABELS = ["bench (<8)", "rotation (8-15)", "starter (15-22)", "star (22+)"]


def player_role(frame: pd.DataFrame) -> pd.Series:
    return pd.cut(frame["pts_last_10"], ROLE_BINS, labels=ROLE_LABELS)


def chronological_split(df: pd.DataFrame, test_season: str | None = None, calib_frac: float = 0.2):
    """Train on earlier seasons, test on ``test_season`` (default: the latest).

    The last ``calib_frac`` of training dates are held out for interval calibration.
    """
    test_season = test_season or sorted(df["season"].unique())[-1]
    train_all = df[df["season"] < test_season]
    test = df[df["season"] == test_season]
    if train_all.empty:
        raise ValueError("Need at least one season before the test season.")
    cutoff = train_all["game_date"].quantile(1 - calib_frac)
    fit = train_all[train_all["game_date"] < cutoff]
    calib = train_all[train_all["game_date"] >= cutoff]
    return fit, calib, test


class BaselineModel:
    """Predict the recent average — the bar every real model must clear."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[self.column].to_numpy()


def make_models(target: str) -> dict[str, object]:
    return {
        "baseline_last5": BaselineModel(f"{target}_last_5"),
        "linear_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=RANDOM_SEED
            ),
        ),
    }


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))), "bias": float(err.mean())}


@dataclass
class StatModelReport:
    target: str
    test_season: str
    n_train: int
    n_test: int
    overall: pd.DataFrame
    by_role: pd.DataFrame
    predictions: pd.DataFrame
    feature_importance: pd.Series
    models: dict = field(repr=False, default_factory=dict)


def run_experiment(features: pd.DataFrame, target: str = "pts", coverage: float = 0.8,
                   test_season: str | None = None) -> StatModelReport:
    df = features.dropna(subset=[target, f"{target}_last_5"])
    fit, calib, test = chronological_split(df, test_season)
    models = make_models(target)
    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2

    out = test[["game_date", "game_id", "player_id", "player_name", "team", "opponent", "is_home", target]].copy()
    out["role"] = player_role(test)
    calib_role = player_role(calib)

    overall, by_role = [], []
    for name, model in models.items():
        model.fit(fit[FEATURES], fit[target])

        # Interval half-widths from calibration residuals, per role (fallback: all roles).
        resid = calib[target].to_numpy() - model.predict(calib[FEATURES])
        q_all = np.quantile(resid, [lo_q, hi_q])
        q_role = {r: np.quantile(resid[calib_role == r], [lo_q, hi_q]) if (calib_role == r).sum() > 50 else q_all
                  for r in ROLE_LABELS}

        # Refit on fit+calib so the final model has seen the most recent data.
        train_all = pd.concat([fit, calib])
        model.fit(train_all[FEATURES], train_all[target])
        pred = model.predict(test[FEATURES])
        lo = pred + np.array([q_role[r][0] for r in out["role"]])
        hi = pred + np.array([q_role[r][1] for r in out["role"]])
        out[f"pred_{name}"] = pred
        out[f"lo_{name}"] = np.maximum(lo, 0)
        out[f"hi_{name}"] = hi

        y = test[target].to_numpy()
        inside = (y >= out[f"lo_{name}"]) & (y <= hi)
        overall.append({"model": name, **_metrics(y, pred), "interval_coverage": float(inside.mean()),
                        "interval_width": float((hi - out[f"lo_{name}"]).mean())})
        roles = out["role"].to_numpy()
        for role in ROLE_LABELS:
            mask = roles == role
            if mask.any():
                by_role.append({"model": name, "role": role, **_metrics(y[mask], pred[mask])})

    rf = models["random_forest"][-1]
    importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)

    return StatModelReport(
        target=target,
        test_season=str(test["season"].iloc[0]),
        n_train=len(fit) + len(calib),
        n_test=len(test),
        overall=pd.DataFrame(overall).set_index("model"),
        by_role=pd.DataFrame(by_role).pivot(index="role", columns="model", values="mae")
        .reindex([r for r in ROLE_LABELS if r in {b["role"] for b in by_role}])[list(models)],
        predictions=out,
        feature_importance=importance,
        models=models,
    )
