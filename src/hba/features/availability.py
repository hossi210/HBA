"""Phase 4: availability and role context.

Who is missing, how much they usually contribute, and whether a player is
just back from an absence. In the history, "missing" means a rotation player
(appeared in one of the team's previous ``ROTATION_LOOKBACK`` games) who did not
play. For upcoming games, it's whoever the user rules out.

Assumption: the list of who plays is known before tip-off. That's true in the
real world (official injury reports and inactive lists are published
pre-game), and it is the only same-game information used. Every *stat* still
comes from earlier games only.
"""

from __future__ import annotations

import pandas as pd

ROTATION_LOOKBACK = 5
ROLE_WINDOW = 10
MAX_GAMES_MISSED = 10
MAX_SINCE_RETURN = 10


def _team_game_index(games: pd.DataFrame) -> pd.DataFrame:
    """Number each team's games 0, 1, 2… in date order."""
    tg = games[["team", "game_id", "game_date"]].drop_duplicates(["team", "game_id"])
    tg = tg.sort_values(["team", "game_date", "game_id"])
    tg["team_k"] = tg.groupby("team").cumcount()
    return tg[["team", "game_id", "team_k"]]


def _appearances(games: pd.DataFrame) -> pd.DataFrame:
    """Player-team appearances with role averages *including* that game.

    Used only to describe absent players at a later game, so including the
    appearance's own stats is still strictly pre-game information there.
    """
    a = games.merge(_team_game_index(games), on=["team", "game_id"])
    a = a.sort_values(["player_id", "game_date", "game_id"])
    g = a.groupby("player_id", sort=False)
    a["role_min"] = g["minutes"].transform(lambda s: s.rolling(ROLE_WINDOW, min_periods=1).mean())
    a["role_pts"] = g["pts"].transform(lambda s: s.rolling(ROLE_WINDOW, min_periods=1).mean())
    return a


def team_availability(games: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: how many rotation players are missing and what they usually provide."""
    a = _appearances(games)  # every row is a player who played (or is listed to play, if upcoming)
    present = a[["team", "team_k", "player_id"]]
    by_player = a.groupby("player_id", sort=False)
    a["next_team"], a["next_date"] = by_player["team"].shift(-1), by_player["game_date"].shift(-1)

    # Rotation for team-game k: players with an appearance in k-1 … k-LOOKBACK (latest one wins).
    done = a[a["minutes"].notna()]  # role values only from completed games
    cand = pd.concat([done.assign(target_k=done["team_k"] + j) for j in range(1, ROTATION_LOOKBACK + 1)])
    cand = cand.sort_values("team_k").drop_duplicates(["team", "target_k", "player_id"], keep="last")
    # Already playing for another team by this game (trade, free agency) means moved, not missing.
    # Only moves that happened on or before the game's date count, so no future knowledge is used.
    dates = a.drop_duplicates(["team", "team_k"])[["team", "team_k", "game_date"]]
    cand = cand.merge(dates.rename(columns={"team_k": "target_k", "game_date": "target_date"}),
                      on=["team", "target_k"])
    moved = cand["next_team"].ne(cand["team"]) & cand["next_team"].notna() & (cand["next_date"] <= cand["target_date"])
    cand = cand[~moved]
    missing = cand.merge(present.rename(columns={"team_k": "target_k"}), on=["team", "target_k", "player_id"],
                         how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"]

    agg = missing.groupby(["team", "target_k"]).agg(
        missing_players=("player_id", "size"), missing_min=("role_min", "sum"), missing_pts=("role_pts", "sum"),
    ).reset_index().rename(columns={"target_k": "team_k"})
    out = _team_game_index(games).merge(agg, on=["team", "team_k"], how="left")
    cols = ["missing_players", "missing_min", "missing_pts"]
    out[cols] = out[cols].fillna(0)
    return out[["game_id", "team", *cols]]


def player_return_context(games: pd.DataFrame) -> pd.DataFrame:
    """Per player-game: team games missed right before this one, and games since returning."""
    a = games.merge(_team_game_index(games), on=["team", "game_id"])
    a = a.sort_values(["player_id", "game_date", "game_id"])
    prev_k = a.groupby(["player_id", "team"], sort=False)["team_k"].shift(1)
    gap = (a["team_k"] - prev_k - 1).fillna(0).clip(lower=0)
    a["games_missed_before"] = gap.clip(upper=MAX_GAMES_MISSED)
    # Games since the last absence of 2+ games (a fresh return gets 0).
    segment = (gap >= 2).groupby(a["player_id"]).cumsum()
    a["games_since_return"] = a.groupby([a["player_id"], segment]).cumcount().clip(upper=MAX_SINCE_RETURN)
    a.loc[segment == 0, "games_since_return"] = MAX_SINCE_RETURN  # no absence on record
    return a[["game_id", "player_id", "games_missed_before", "games_since_return"]]
