"""Phase 3: game outcome model — win probability and projected score.

Win probability models, compared on the latest season:
* home_always      — predicts the home team with the league-wide home win rate.
* elo              — Elo probability alone.
* logistic_no_availability — logistic regression on Elo + form + rest (Phase 3).
* logistic         — the same plus who is missing for each side (Phase 4).

Score projection: two linear regressions, one for margin (home - away) and one
for total points; projected home score = (total + margin) / 2.

Probabilities are judged on log loss, Brier score and calibration (do 70%
predictions win ~70% of the time?), not only accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hba.features.team import GAME_FEATURES, GAME_FEATURES_PRE_AVAILABILITY, TOTAL_FEATURES


def _pipe(estimator):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def make_win_model():
    return _pipe(LogisticRegression(C=0.01, max_iter=1000))  # strong shrinkage: real data is noisy


def make_margin_model():
    return _pipe(LinearRegression())


def make_total_model():
    return _pipe(LinearRegression())


def _prob_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "accuracy": accuracy_score(y, p > 0.5),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
    }


@dataclass
class GameReport:
    test_season: str
    n_train: int
    n_test: int
    win_metrics: pd.DataFrame
    score_metrics: pd.DataFrame
    calibration: pd.DataFrame
    predictions: pd.DataFrame
    coefficients: pd.Series


def run_game_experiment(features: pd.DataFrame, test_season: str | None = None, n_bins: int = 10) -> GameReport:
    df = features.dropna(subset=["home_win"])
    test_season = test_season or sorted(df["season"].unique())[-1]
    train, test = df[df["season"] < test_season], df[df["season"] == test_season]
    if train.empty:
        raise ValueError("Need at least one season before the test season.")
    y_train, y_test = train["home_win"].to_numpy(), test["home_win"].to_numpy()

    win = make_win_model().fit(train[GAME_FEATURES], y_train)
    win_pre = make_win_model().fit(train[GAME_FEATURES_PRE_AVAILABILITY], y_train)
    probs = {
        "home_always": np.full(len(test), y_train.mean()),
        "elo": test["elo_prob_home"].to_numpy(),
        "logistic_no_availability": win_pre.predict_proba(test[GAME_FEATURES_PRE_AVAILABILITY])[:, 1],
        "logistic": win.predict_proba(test[GAME_FEATURES])[:, 1],
    }
    win_metrics = pd.DataFrame({name: _prob_metrics(y_test, p) for name, p in probs.items()}).T

    margin = make_margin_model().fit(train[GAME_FEATURES], train["margin"])
    total = make_total_model().fit(train[TOTAL_FEATURES], train["total"])
    pred_margin = margin.predict(test[GAME_FEATURES])
    pred_total = total.predict(test[TOTAL_FEATURES])
    pred_home, pred_away = (pred_total + pred_margin) / 2, (pred_total - pred_margin) / 2

    def mae(a, b):
        return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))

    # Naive score baseline: last-10 points for each side, league-average margin.
    naive_home = test["home_pts_for_last_10"].fillna(train["home_pts"].mean())
    naive_away = test["away_pts_for_last_10"].fillna(train["away_pts"].mean())
    score_metrics = pd.DataFrame(
        {
            "naive_last10": {
                "margin_mae": mae(naive_home - naive_away, test["margin"]),
                "total_mae": mae(naive_home + naive_away, test["total"]),
                "team_score_mae": (mae(naive_home, test["home_pts"]) + mae(naive_away, test["away_pts"])) / 2,
            },
            "linear": {
                "margin_mae": mae(pred_margin, test["margin"]),
                "total_mae": mae(pred_total, test["total"]),
                "team_score_mae": (mae(pred_home, test["home_pts"]) + mae(pred_away, test["away_pts"])) / 2,
            },
        }
    ).T

    frac_pos, mean_pred = calibration_curve(y_test, probs["logistic"], n_bins=n_bins, strategy="quantile")
    calibration = pd.DataFrame({"mean_predicted": mean_pred, "observed_home_win_rate": frac_pos})

    predictions = test[["game_date", "game_id", "home", "away", "home_pts", "away_pts", "home_win"]].copy()
    predictions["p_home_logistic"] = probs["logistic"]
    predictions["p_home_elo"] = probs["elo"]
    predictions["pred_home_pts"], predictions["pred_away_pts"] = pred_home, pred_away
    predictions["pred_margin"] = pred_margin

    coefs = pd.Series(win[-1].coef_[0], index=GAME_FEATURES).sort_values(key=np.abs, ascending=False)
    return GameReport(str(test_season), len(train), len(test), win_metrics, score_metrics, calibration,
                      predictions, coefs)


def fit_production(features: pd.DataFrame) -> dict:
    """Fit win / margin / total models on every completed game for live predictions."""
    df = features.dropna(subset=["home_win"])
    return {
        "win": make_win_model().fit(df[GAME_FEATURES], df["home_win"]),
        "margin": make_margin_model().fit(df[GAME_FEATURES], df["margin"]),
        "total": make_total_model().fit(df[TOTAL_FEATURES], df["total"]),
    }


def predict_games(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    margin = bundle["margin"].predict(rows[GAME_FEATURES])
    total = bundle["total"].predict(rows[TOTAL_FEATURES])
    p_home = bundle["win"].predict_proba(rows[GAME_FEATURES])[:, 1]
    return pd.DataFrame(
        {
            "game_date": rows["game_date"].dt.date.to_numpy(),
            "home": rows["home"].to_numpy(),
            "away": rows["away"].to_numpy(),
            "p_home_win": p_home,
            "p_away_win": 1 - p_home,
            "elo_p_home": rows["elo_prob_home"].to_numpy(),
            "pred_home_pts": (total + margin) / 2,
            "pred_away_pts": (total - margin) / 2,
            "pred_margin": margin,
        }
    )
