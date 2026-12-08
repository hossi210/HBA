"""Team-level, pre-game features for predicting game outcomes (Phase 3).

Built from the player-game table: team points are the sum of player points.
Every feature for a game uses only earlier games; future/upcoming games can be
appended with NaN scores and get valid features (``tests/test_team.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 70.0  # Elo points; ~ +2.5 pts of margin
ELO_SEASON_CARRY = 0.75  # regress 25% toward the mean between seasons
FORM_WINDOW = 10
MIN_PRIOR_GAMES = 5
MAX_REST_DAYS = 7


def build_team_games(games: pd.DataFrame) -> pd.DataFrame:
    """One row per game: date, season, home/away team and their scores."""
    team = (
        games.groupby(["game_id", "game_date", "season", "team", "opponent"], as_index=False)
        .agg(pts=("pts", "sum"), is_home=("is_home", "max"))
    )
    home = team[team["is_home"] == 1].rename(columns={"team": "home", "opponent": "away", "pts": "home_pts"})
    away = team[team["is_home"] == 0][["game_id", "team", "pts"]].rename(columns={"team": "away", "pts": "away_pts"})
    out = home.drop(columns="is_home").merge(away, on=["game_id", "away"], how="inner")
    return out.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def elo_probability(elo_home: np.ndarray, elo_away: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + 10 ** (-(elo_home + ELO_HOME_ADV - elo_away) / 400))


def add_elo(team_games: pd.DataFrame) -> pd.DataFrame:
    """Sequential Elo with margin-of-victory multiplier; stores *pre-game* ratings.

    Games with NaN scores (upcoming) get ratings but don't update them.
    """
    df = team_games.sort_values(["game_date", "game_id"]).copy()
    ratings: dict[str, float] = {}
    season_of: dict[str, str] = {}
    pre_home, pre_away = np.empty(len(df)), np.empty(len(df))

    for i, g in enumerate(df.itertuples(index=False)):
        for t in (g.home, g.away):
            if t not in ratings:
                ratings[t] = ELO_START
            elif season_of[t] != g.season:
                ratings[t] = ELO_SEASON_CARRY * ratings[t] + (1 - ELO_SEASON_CARRY) * ELO_START
            season_of[t] = g.season
        rh, ra = ratings[g.home], ratings[g.away]
        pre_home[i], pre_away[i] = rh, ra
        if np.isnan(g.home_pts) or np.isnan(g.away_pts):
            continue
        margin = g.home_pts - g.away_pts
        expected = elo_probability(rh, ra)
        actual = 1.0 if margin > 0 else 0.0
        winner_diff = (rh + ELO_HOME_ADV - ra) * (1 if margin > 0 else -1)
        mov_mult = (abs(margin) + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)
        delta = ELO_K * mov_mult * (actual - expected)
        ratings[g.home], ratings[g.away] = rh + delta, ra - delta

    df["elo_home"], df["elo_away"] = pre_home, pre_away
    df["elo_diff"] = df["elo_home"] + ELO_HOME_ADV - df["elo_away"]
    df["elo_prob_home"] = elo_probability(df["elo_home"].to_numpy(), df["elo_away"].to_numpy())
    return df


def _team_form(team_games: pd.DataFrame) -> pd.DataFrame:
    """Per team-game rolling form, using only earlier games."""
    long = pd.concat(
        [
            team_games.assign(team=team_games["home"], pts_for=team_games["home_pts"], pts_against=team_games["away_pts"]),
            team_games.assign(team=team_games["away"], pts_for=team_games["away_pts"], pts_against=team_games["home_pts"]),
        ]
    )[["game_id", "game_date", "season", "team", "pts_for", "pts_against"]]
    long = long.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)
    long["margin"] = long["pts_for"] - long["pts_against"]
    long["win"] = (long["margin"] > 0).astype(float).where(long["margin"].notna())

    by_team = long.groupby("team", sort=False)
    for col in ("pts_for", "pts_against", "margin", "win"):
        prev = by_team[col].shift(1)
        long[f"{col}_last_{FORM_WINDOW}"] = prev.groupby(long["team"]).transform(
            lambda s: s.rolling(FORM_WINDOW, min_periods=3).mean()
        )
    by_season = long.groupby(["team", "season"], sort=False)
    long["win_pct_season"] = by_season["win"].transform(lambda s: s.shift(1).expanding().mean())
    long["margin_season"] = by_season["margin"].transform(lambda s: s.shift(1).expanding().mean())
    long["prior_games"] = by_team.cumcount()
    prev_date = by_team["game_date"].shift(1)
    long["rest_days"] = (long["game_date"] - prev_date).dt.days.clip(upper=MAX_REST_DAYS).fillna(MAX_REST_DAYS)
    long["back_to_back"] = (long["rest_days"] <= 1).astype(int)
    return long.drop(columns=["game_date", "season", "pts_for", "pts_against", "margin", "win"])


FORM_COLS = [
    f"pts_for_last_{FORM_WINDOW}",
    f"pts_against_last_{FORM_WINDOW}",
    f"margin_last_{FORM_WINDOW}",
    f"win_last_{FORM_WINDOW}",
    "win_pct_season",
    "margin_season",
    "rest_days",
    "back_to_back",
]


def build_game_features(team_games: pd.DataFrame, drop_early: bool = True,
                        availability: pd.DataFrame | None = None) -> pd.DataFrame:
    """``availability``: output of ``features.availability.team_availability`` (Phase 4)."""
    df = add_elo(team_games)
    form = _team_form(team_games)
    for side in ("home", "away"):
        side_form = form.rename(columns={c: f"{side}_{c}" for c in [*FORM_COLS, "prior_games"]})
        df = df.merge(side_form.rename(columns={"team": side}), on=["game_id", side], how="left")
    for c in FORM_COLS[:6]:
        df[f"diff_{c}"] = df[f"home_{c}"] - df[f"away_{c}"]
    df["rest_diff"] = df["home_rest_days"] - df["away_rest_days"]
    for side in ("home", "away"):
        if availability is not None:
            a = availability.rename(columns={"team": side, "missing_pts": f"{side}_missing_pts",
                                             "missing_min": f"{side}_missing_min",
                                             "missing_players": f"{side}_missing_players"})
            df = df.merge(a, on=["game_id", side], how="left")
        else:
            df[f"{side}_missing_pts"] = df[f"{side}_missing_min"] = df[f"{side}_missing_players"] = 0.0
    df["missing_pts_diff"] = df["home_missing_pts"] - df["away_missing_pts"]
    df["home_win"] = (df["home_pts"] > df["away_pts"]).astype(float).where(df["home_pts"].notna())
    df["margin"] = df["home_pts"] - df["away_pts"]
    df["total"] = df["home_pts"] + df["away_pts"]
    if drop_early:
        df = df[(df["home_prior_games"] >= MIN_PRIOR_GAMES) & (df["away_prior_games"] >= MIN_PRIOR_GAMES)]
    return df.sort_values(["game_date", "game_id"]).reset_index(drop=True)


GAME_FEATURES_PRE_AVAILABILITY = [
    "elo_diff",
    *(f"diff_{c}" for c in FORM_COLS[:6]),
    "home_rest_days",
    "away_rest_days",
    "home_back_to_back",
    "away_back_to_back",
]
# Phase 4: how much scoring each side is missing tonight.
GAME_FEATURES = [*GAME_FEATURES_PRE_AVAILABILITY, "home_missing_pts", "away_missing_pts"]
# Scoring level matters for totals, not just the gap between teams.
TOTAL_FEATURES = [
    *GAME_FEATURES,
    f"home_pts_for_last_{FORM_WINDOW}",
    f"away_pts_for_last_{FORM_WINDOW}",
    f"home_pts_against_last_{FORM_WINDOW}",
    f"away_pts_against_last_{FORM_WINDOW}",
]
