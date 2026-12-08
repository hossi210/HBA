"""Player-level features for predicting the next game's box score.

The one rule: every feature for a game uses only games strictly *before* it.
All rolling windows are computed on ``shift(1)``-ed series, and
``tests/test_features.py`` checks this by perturbing future rows.
"""

from __future__ import annotations

import pandas as pd

from hba.features.availability import player_return_context, team_availability

ROLL_WINDOWS = (5, 10)
ROLLED_STATS = ("pts", "minutes", "reb", "ast", "fg3m", "fga")
RATE_STATS = ("pts", "reb", "ast", "fg3m")
OPP_DEF_WINDOW = 15
MIN_PRIOR_GAMES = 5
MAX_REST_DAYS = 7


DEF_STATS = ("pts", "reb", "ast", "fg3m")


def team_defence(games: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: pre-game rolling average of what the team *allows* (points, rebounds, …).

    Points allowed is a simple, pace-unadjusted stand-in for defensive rating; swap in
    possessions-based DRtg once team box scores are ingested. The other stats capture
    defensive tendencies: some teams give up threes, others give up boards.
    """
    scored = games.groupby(["game_id", "game_date", "team", "opponent"], as_index=False)[list(DEF_STATS)].sum(
        min_count=1)
    # What a team scored is what its opponent allowed.
    allowed = scored.drop(columns="team").rename(columns={"opponent": "team"})
    allowed = allowed.sort_values(["team", "game_date", "game_id"])
    out = allowed[["game_id", "team"]].copy()
    for stat in DEF_STATS:
        out[f"opp_def_{stat}_allowed"] = allowed.groupby("team")[stat].transform(
            lambda s: s.shift(1).rolling(OPP_DEF_WINDOW, min_periods=3).mean()
        )
    return out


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
    # Role change / minutes restriction: very recent minutes against the longer run.
    df["minutes_last_3"] = grouped["minutes"].shift(1).groupby(df["player_id"]).transform(
        lambda s: s.rolling(3, min_periods=3).mean())
    df["minutes_trend"] = df["minutes_last_3"] - df["minutes_last_10"]

    prev_date = grouped["game_date"].shift(1)
    df["rest_days"] = (df["game_date"] - prev_date).dt.days.clip(upper=MAX_REST_DAYS).fillna(MAX_REST_DAYS)
    df["back_to_back"] = (df["rest_days"] <= 1).astype(int)

    # Opponent defence: what the *opponent* has been allowing.
    df = df.merge(team_defence(games).rename(columns={"team": "opponent"}), on=["game_id", "opponent"], how="left")

    # Phase 4 — availability: missing teammates free up minutes and shots; a depleted
    # opponent changes the game; a player just back from injury may be restricted.
    avail = team_availability(games)
    df = df.merge(avail.rename(columns={"missing_players": "team_missing_players", "missing_min": "team_missing_min",
                                        "missing_pts": "team_missing_pts"}), on=["game_id", "team"], how="left")
    df = df.merge(avail[["game_id", "team", "missing_pts"]].rename(
        columns={"team": "opponent", "missing_pts": "opp_missing_pts"}), on=["game_id", "opponent"], how="left")
    df = df.merge(player_return_context(games), on=["game_id", "player_id"], how="left")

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
    *(f"opp_def_{s}_allowed" for s in DEF_STATS),
    # Phase 4: availability and role context
    "minutes_last_3",
    "minutes_trend",
    "team_missing_players",
    "team_missing_min",
    "team_missing_pts",
    "opp_missing_pts",
    "games_missed_before",
    "games_since_return",
]

# The Phase 1–3 feature set, kept so the Phase 4 gain can be measured.
FEATURES_PRE_AVAILABILITY = [f for f in FEATURES if f not in {
    "minutes_last_3", "minutes_trend", "team_missing_players", "team_missing_min", "team_missing_pts",
    "opp_missing_pts", "games_missed_before", "games_since_return",
    *(f"opp_def_{s}_allowed" for s in DEF_STATS if s != "pts")}]
