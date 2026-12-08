"""Player-level features for predicting the next game's box score.

The one rule: every feature for a game uses only games strictly *before* it.
All rolling windows are computed on ``shift(1)``-ed series, and
``tests/test_features.py`` checks this by perturbing future rows.
"""

from __future__ import annotations

import pandas as pd

ROLL_WINDOWS = (5, 10)
ROLLED_STATS = ("pts", "minutes", "reb", "ast", "fg3m", "fga")
RATE_STATS = ("pts", "reb", "ast", "fg3m")
OPP_DEF_WINDOW = 15
MIN_PRIOR_GAMES = 5
MAX_REST_DAYS = 7


def team_points_allowed(games: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: points conceded, plus a pre-game rolling average of it.

    This is a simple, pace-unadjusted stand-in for defensive rating; swap in
    possessions-based DRtg once team box scores are ingested.
    """
    scored = games.groupby(["game_id", "game_date", "team", "opponent"], as_index=False)["pts"].sum()
    # Points a team scored are points its opponent allowed.
    allowed = scored[["game_id", "game_date", "opponent", "pts"]].rename(
        columns={"opponent": "team", "pts": "pts_allowed"}
    )
    allowed = allowed.sort_values(["team", "game_date", "game_id"])
    allowed["opp_pts_allowed_avg"] = allowed.groupby("team")["pts_allowed"].transform(
        lambda s: s.shift(1).rolling(OPP_DEF_WINDOW, min_periods=3).mean()
    )
    return allowed[["game_id", "team", "pts_allowed", "opp_pts_allowed_avg"]]


def build_player_features(games: pd.DataFrame) -> pd.DataFrame:
    """Return one row per player-game with pre-game features and the actual stats as targets."""
    df = games.sort_values(["player_id", "game_date", "game_id"]).copy()
    grouped = df.groupby("player_id", sort=False)

    for stat in ROLLED_STATS:
        prev = grouped[stat].shift(1)
        for w in ROLL_WINDOWS:
            df[f"{stat}_last_{w}"] = prev.groupby(df["player_id"]).transform(
                lambda s, w=w: s.rolling(w, min_periods=w).mean()
            )
    df["pts_season_avg"] = (
        df.groupby(["player_id", "season"])["pts"].transform(lambda s: s.shift(1).expanding().mean())
    )
    df["pts_std_last_10"] = grouped["pts"].shift(1).groupby(df["player_id"]).transform(
        lambda s: s.rolling(10, min_periods=5).std()
    )
    # Per-minute production: what a player does with the minutes they get.
    for stat in RATE_STATS:
        df[f"{stat}_per_min_last_10"] = df[f"{stat}_last_10"] / df["minutes_last_10"].where(df["minutes_last_10"] > 0)
    df["prior_games"] = grouped.cumcount()

    prev_date = grouped["game_date"].shift(1)
    df["rest_days"] = (df["game_date"] - prev_date).dt.days.clip(upper=MAX_REST_DAYS).fillna(MAX_REST_DAYS)
    df["back_to_back"] = (df["rest_days"] <= 1).astype(int)

    # Opponent defence: join the *opponent's* pre-game points-allowed average.
    defence = team_points_allowed(games)[["game_id", "team", "opp_pts_allowed_avg"]]
    df = df.merge(
        defence.rename(columns={"team": "opponent", "opp_pts_allowed_avg": "opp_def_pts_allowed"}),
        on=["game_id", "opponent"],
        how="left",
    )

    df = df[df["prior_games"] >= MIN_PRIOR_GAMES]
    return df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)


FEATURES = [
    *(f"{s}_last_{w}" for s in ROLLED_STATS for w in ROLL_WINDOWS),
    *(f"{s}_per_min_last_10" for s in RATE_STATS),
    "pts_season_avg",
    "pts_std_last_10",
    "is_home",
    "rest_days",
    "back_to_back",
    "opp_def_pts_allowed",
]
