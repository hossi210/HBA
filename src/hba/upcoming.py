"""Build feature rows for games that haven't been played yet.

Upcoming games are appended to history with unknown (NaN) stats and pushed
through the *same* feature code used for training. Because every feature only
looks at earlier games, the unknown stats are never read, and predictions for
tonight are computed exactly the way the models were evaluated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hba.config import STAT_COLUMNS
from hba.features.player import build_player_features
from hba.features.team import build_game_features, build_team_games

ROTATION_LOOKBACK = 5  # a player is in the rotation if he played in one of the team's last N games


def _season_of(date: pd.Timestamp) -> str:
    start = date.year - (date.month < 8)
    return f"{start}-{(start + 1) % 100:02d}"


def default_date(games: pd.DataFrame) -> pd.Timestamp:
    return games["game_date"].max() + pd.Timedelta(days=1)


def current_rotation(games: pd.DataFrame, team: str) -> pd.DataFrame:
    """Players whose latest game was for ``team`` and who played in its last few games."""
    latest = games.sort_values("game_date").groupby("player_id").tail(1)
    on_team = latest[latest["team"] == team]
    recent_games = games[games["team"] == team].drop_duplicates("game_id").nlargest(ROTATION_LOOKBACK, "game_date")
    return on_team[on_team["game_id"].isin(recent_games["game_id"])][["player_id", "player_name", "team"]]


def player_rows(games: pd.DataFrame, home: str, away: str, date: pd.Timestamp) -> pd.DataFrame:
    game_id = f"UPCOMING_{date:%Y%m%d}_{home}_{away}"
    rows = []
    for team, opp, is_home in ((home, away, 1), (away, home, 0)):
        roster = current_rotation(games, team).assign(opponent=opp, is_home=is_home)
        rows.append(roster)
    new = pd.concat(rows).assign(game_id=game_id, game_date=date, season=_season_of(date))
    for col in STAT_COLUMNS:
        new[col] = np.nan
    feats = build_player_features(pd.concat([games, new[games.columns]], ignore_index=True))
    return feats[feats["game_id"] == game_id]


def game_rows(games: pd.DataFrame, matchups: list[tuple[str, str]], date: pd.Timestamp) -> pd.DataFrame:
    team_games = build_team_games(games)
    new = pd.DataFrame(
        {
            "game_id": [f"UPCOMING_{date:%Y%m%d}_{h}_{a}" for h, a in matchups],
            "game_date": date,
            "season": _season_of(date),
            "home": [h for h, _ in matchups],
            "away": [a for _, a in matchups],
            "home_pts": np.nan,
            "away_pts": np.nan,
        }
    )
    feats = build_game_features(pd.concat([team_games, new], ignore_index=True), drop_early=False)
    return feats[feats["game_id"].isin(new["game_id"])]
