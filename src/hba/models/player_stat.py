"""Phases 1–2: predict a player's stat line for the next game and compare models.

Models (all trained on the same chronological split):
1. baseline_last5       — the player's average over the previous 5 games.
2. linear_regression    — standardized features, ordinary least squares.
3. random_forest        — nonlinear, interaction-aware.
4. linear_minutes_first — (2) plus predicted minutes and rate × predicted minutes.
5. rf_minutes_first     — (3) plus the same minutes-first features.

Minutes-first: playing time drives box-score output, so a dedicated minutes
model runs first and its prediction becomes a feature. To avoid optimistic
leakage, every row's predicted minutes come from a minutes model that never
saw that row (out-of-fold on the training period, forward-fit elsewhere).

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
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hba.config import RANDOM_SEED
from hba.features.player import FEATURES, FEATURES_PRE_AVAILABILITY

STAT_TARGETS = ["pts", "reb", "ast", "fg3m"]
ROLE_BINS = [-np.inf, 8, 15, 22, np.inf]
ROLE_LABELS = ["bench (<8)", "rotation (8-15)", "starter (15-22)", "star (22+)"]


def player_role(frame: pd.DataFrame) -> pd.Series:
    """Role by recent scoring; players with under 10 games use their last-5 average."""
    recent = frame["pts_last_10"].fillna(frame["pts_last_5"])
    return pd.cut(recent, ROLE_BINS, labels=ROLE_LABELS)


@dataclass
class Split:
    fit: pd.DataFrame
    calib: pd.DataFrame
    test: pd.DataFrame
    test_season: str


def chronological_split(df: pd.DataFrame, test_season: str | None = None, calib_frac: float = 0.2) -> Split:
    """Train on earlier seasons, test on ``test_season`` (default: the latest).

    The last ``calib_frac`` of training dates are held out for interval calibration.
    """
    test_season = test_season or sorted(df["season"].unique())[-1]
    train_all = df[df["season"] < test_season]
    test = df[df["season"] == test_season]
    if train_all.empty:
        raise ValueError("Need at least one season before the test season.")
    cutoff = train_all["game_date"].quantile(1 - calib_frac)
    return Split(
        fit=train_all[train_all["game_date"] < cutoff].copy(),
        calib=train_all[train_all["game_date"] >= cutoff].copy(),
        test=test.copy(),
        test_season=str(test_season),
    )


# ---------------------------------------------------------------- minutes model


def make_minutes_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=150, min_samples_leaf=30, max_features=0.5, n_jobs=-1,
                              random_state=RANDOM_SEED),
    )


def add_predicted_minutes(split: Split, folds: int = 5) -> Split:
    """Attach ``pred_minutes`` to every row using a model that never saw that row."""
    fit, calib, test = split.fit, split.calib, split.test
    oof = np.empty(len(fit))
    for tr, va in KFold(folds, shuffle=False).split(fit):  # fit is date-sorted: blocked folds
        m = make_minutes_model().fit(fit.iloc[tr][FEATURES], fit.iloc[tr]["minutes"])
        oof[va] = m.predict(fit.iloc[va][FEATURES])
    fit["pred_minutes"] = oof
    calib["pred_minutes"] = make_minutes_model().fit(fit[FEATURES], fit["minutes"]).predict(calib[FEATURES])
    both = pd.concat([fit, calib])
    test["pred_minutes"] = make_minutes_model().fit(both[FEATURES], both["minutes"]).predict(test[FEATURES])
    return split


def minutes_first_features(target: str) -> list[str]:
    return [*FEATURES, "pred_minutes", f"exp_{target}"]


def add_expected(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rate × predicted minutes: the 'minutes-first' projection used as a feature."""
    frame = frame.copy()
    if target == "minutes":
        return frame
    frame[f"exp_{target}"] = frame[f"{target}_per_min_last_10"] * frame["pred_minutes"]
    return frame


# ---------------------------------------------------------------- stat models


class BaselineModel:
    """Predict the recent average — the bar every real model must clear."""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[self.column].to_numpy()


def _rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.5, n_jobs=-1,
                              random_state=RANDOM_SEED),
    )


def _linear():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())


def make_models(target: str, compare_phases: bool = False) -> dict[str, tuple[object, list[str]]]:
    """name -> (estimator, feature columns).

    ``compare_phases`` adds the best Phase 1-3 setup (random forest on the
    pre-availability features) so the Phase 4 gain can be measured.
    """
    models = {
        "baseline_last5": (BaselineModel(f"{target}_last_5"), [f"{target}_last_5"]),
        "linear_regression": (_linear(), FEATURES),
        "random_forest": (_rf(), FEATURES),
    }
    if target != "minutes":
        mf = minutes_first_features(target)
        models["linear_minutes_first"] = (_linear(), mf)
        models["rf_minutes_first"] = (_rf(), mf)
    if compare_phases:
        models["rf_pre_phase4"] = (_rf(), FEATURES_PRE_AVAILABILITY)
    return models


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))), "bias": float(err.mean())}


def _quantiles_by_role(resid: np.ndarray, roles: np.ndarray, lo_q: float, hi_q: float) -> dict[str, np.ndarray]:
    q_all = np.quantile(resid, [lo_q, hi_q])
    return {r: np.quantile(resid[roles == r], [lo_q, hi_q]) if (roles == r).sum() > 50 else q_all
            for r in ROLE_LABELS}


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
    best_model: str
    interval_quantiles: dict = field(repr=False, default_factory=dict)


def run_experiment(split: Split, target: str = "pts", coverage: float = 0.8,
                   compare_phases: bool = False) -> StatModelReport:
    """Evaluate all models for one target. ``split`` must already have ``pred_minutes``."""
    fit, calib, test = (add_expected(f, target).dropna(subset=[target, f"{target}_last_5"])
                        for f in (split.fit, split.calib, split.test))
    models = make_models(target, compare_phases)
    lo_q, hi_q = (1 - coverage) / 2, 1 - (1 - coverage) / 2
    train_all = pd.concat([fit, calib])

    out = test[["game_date", "game_id", "player_id", "player_name", "team", "opponent", "is_home", target]].copy()
    out["role"] = player_role(test).to_numpy()
    roles, calib_roles = out["role"].to_numpy(), player_role(calib).to_numpy()
    y = test[target].to_numpy()

    overall, by_role, quantiles = [], [], {}
    for name, (model, cols) in models.items():
        model.fit(fit[cols], fit[target])
        resid = calib[target].to_numpy() - model.predict(calib[cols])
        q_role = quantiles[name] = _quantiles_by_role(resid, calib_roles, lo_q, hi_q)

        # Refit on fit+calib so the final model has seen the most recent data.
        model.fit(train_all[cols], train_all[target])
        pred = model.predict(test[cols])
        lo = np.maximum(pred + np.array([q_role[r][0] for r in roles]), 0)
        hi = pred + np.array([q_role[r][1] for r in roles])
        out[f"pred_{name}"], out[f"lo_{name}"], out[f"hi_{name}"] = pred, lo, hi

        inside = (y >= lo) & (y <= hi)
        overall.append({"model": name, **_metrics(y, pred), "interval_coverage": float(inside.mean()),
                        "interval_width": float((hi - lo).mean())})
        for role in ROLE_LABELS:
            mask = roles == role
            if mask.any():
                by_role.append({"model": name, "role": role, **_metrics(y[mask], pred[mask])})

    overall_df = pd.DataFrame(overall).set_index("model")
    best = overall_df.drop(index=["baseline_last5", "rf_pre_phase4"], errors="ignore")["mae"].idxmin()
    best_model, best_cols = models[best]
    importance = pd.Series(dtype=float)
    if hasattr(best_model[-1], "feature_importances_"):
        importance = pd.Series(best_model[-1].feature_importances_, index=best_cols).sort_values(ascending=False)

    present_roles = [r for r in ROLE_LABELS if r in {b["role"] for b in by_role}]
    return StatModelReport(
        target=target,
        test_season=split.test_season,
        n_train=len(train_all),
        n_test=len(test),
        overall=overall_df,
        by_role=pd.DataFrame(by_role).pivot(index="role", columns="model", values="mae")
        .reindex(present_roles)[list(models)],
        predictions=out,
        feature_importance=importance,
        best_model=best,
        interval_quantiles=quantiles,
    )


# ---------------------------------------------------------------- production


def fit_production(features: pd.DataFrame, reports: dict[str, StatModelReport]) -> dict:
    """Refit on every completed game: a minutes model plus the best model per target."""
    df = features.dropna(subset=["minutes"]).copy()
    minutes_model = make_minutes_model().fit(df[FEATURES], df["minutes"])
    # Training rows need honest (out-of-fold) predicted minutes, as in evaluation.
    oof = np.empty(len(df))
    for tr, va in KFold(5, shuffle=False).split(df):
        oof[va] = make_minutes_model().fit(df.iloc[tr][FEATURES], df.iloc[tr]["minutes"]).predict(
            df.iloc[va][FEATURES])
    df["pred_minutes"] = oof

    bundle = {"minutes": minutes_model, "targets": {}}
    for target, report in reports.items():
        model, cols = make_models(target)[report.best_model]
        data = add_expected(df, target).dropna(subset=[target, f"{target}_last_5"])
        model.fit(data[cols], data[target])
        bundle["targets"][target] = {"name": report.best_model, "model": model, "cols": cols,
                                     "quantiles": report.interval_quantiles[report.best_model]}
    return bundle


def predict_players(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Predict stat lines (with intervals) for feature rows of upcoming games."""
    rows = rows.copy()
    rows["pred_minutes"] = bundle["minutes"].predict(rows[FEATURES])
    out = rows[["player_name", "team", "opponent", "is_home"]].copy()
    out["minutes"] = rows["pred_minutes"]
    roles = player_role(rows).to_numpy()
    for target, spec in bundle["targets"].items():
        data = add_expected(rows, target)
        pred = spec["model"].predict(data[spec["cols"]])
        q = spec["quantiles"]
        out[target] = pred
        out[f"{target}_lo"] = np.maximum(pred + np.array([q[r][0] if isinstance(r, str) else 0 for r in roles]), 0)
        out[f"{target}_hi"] = pred + np.array([q[r][1] if isinstance(r, str) else 0 for r in roles])
    return out
