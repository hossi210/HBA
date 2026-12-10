"""Build feature rows for games that haven't been played yet.

Upcoming games are appended to history with unknown (NaN) stats and pushed
through the *same* feature code used for training. Because every feature only
looks at earlier games, the unknown stats are never read, and predictions for
tonight are computed exactly the way the models were evaluated.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from hba.config import STAT_COLUMNS
from hba.features.availability import team_availability
from hba.features.player import build_player_features
from hba.features.team import build_game_features, build_team_games

ROTATION_LOOKBACK = 5  # in the rotation if he played in one of the team's last N games


def season_of(date: pd.Timestamp) -> str:
    start = date.year - (date.month < 8)
    return f"{start}-{(start + 1) % 100:02d}"


def default_date(games: pd.DataFrame) -> pd.Timestamp:
    return games["game_date"].max() + pd.Timedelta(days=1)


def upcoming_game_id(date: pd.Timestamp, home: str, away: str) -> str:
    return f"UPCOMING_{date:%Y%m%d}_{home}_{away}"


def current_rotation(games: pd.DataFrame, team: str, rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """The team's current rotation: players who played in roughly its last few games.

    With ``rosters`` (today's rosters from ESPN), membership follows the roster, so a player
    traded last week counts for their new team even though their history is with the old one.
    Without it, a player belongs to the team they last played for.
    """
    if rosters is not None and len(rosters):
        team_games = games[games["team"] == team].drop_duplicates("game_id").nlargest(ROTATION_LOOKBACK, "game_date")
        since = team_games["game_date"].min()
        last_played = games.groupby("player_id")["game_date"].max()
        on_roster = rosters[rosters["team"] == team][["player_id", "player_name"]]
        recent = on_roster[on_roster["player_id"].map(last_played) >= since]
        return recent.assign(team=team)[["player_id", "player_name", "team"]]
    latest = games.sort_values("game_date").groupby("player_id").tail(1)
    on_team = latest[latest["team"] == team]
    recent_games = games[games["team"] == team].drop_duplicates("game_id").nlargest(ROTATION_LOOKBACK, "game_date")
    return on_team[on_team["game_id"].isin(recent_games["game_id"])][["player_id", "player_name", "team"]]


def append_upcoming(games: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Append rows for unplayed games (stats unknown) to the history table."""
    new = new.copy()
    for col in STAT_COLUMNS:
        new[col] = np.nan
    if "season" not in new.columns:
        new["season"] = new["game_date"].map(season_of)
    return pd.concat([games, new[games.columns]], ignore_index=True)


def rotation_rows(games: pd.DataFrame, home: str, away: str, date: pd.Timestamp,
                  out: Iterable[int] = (), rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Unplayed player-game rows for both rotations, minus players ruled out."""
    out = set(out)
    rows = []
    for team, opp, is_home in ((home, away, 1), (away, home, 0)):
        roster = current_rotation(games, team, rosters)
        rows.append(roster[~roster["player_id"].isin(out)].assign(opponent=opp, is_home=is_home))
    return pd.concat(rows).assign(game_id=upcoming_game_id(date, home, away), game_date=date)


def player_rows(games: pd.DataFrame, home: str, away: str, date: pd.Timestamp,
                out: Iterable[int] = (), rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    new = rotation_rows(games, home, away, date, out, rosters)
    feats = build_player_features(append_upcoming(games, new))
    return feats[feats["game_id"] == new["game_id"].iloc[0]]


def single_player_row(games: pd.DataFrame, player_id: int, opponent: str, is_home: bool,
                      date: pd.Timestamp, out: Iterable[int] = (),
                      rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature row for one player against a chosen opponent (team = current roster, else latest team).

    Both full rotations are listed for the game, so teammates aren't mistaken for absentees.
    """
    last = games[games["player_id"] == player_id].sort_values("game_date").iloc[-1]
    team = last["team"]
    if rosters is not None and player_id in set(rosters["player_id"]):
        team = rosters.loc[rosters["player_id"] == player_id, "team"].iloc[0]
    home, away = (team, opponent) if is_home else (opponent, team)
    new = rotation_rows(games, home, away, date, set(out) - {player_id}, rosters)
    if player_id not in set(new["player_id"]):  # e.g. back from a long absence
        new = pd.concat([new, pd.DataFrame([{
            "player_id": player_id, "player_name": last["player_name"], "team": team, "opponent": opponent,
            "is_home": int(is_home), "game_id": new["game_id"].iloc[0], "game_date": date}])])
    feats = build_player_features(append_upcoming(games, new))
    return feats[(feats["game_id"] == new["game_id"].iloc[0]) & (feats["player_id"] == player_id)]


def game_rows(games: pd.DataFrame, matchups: list[tuple[str, str]], date: pd.Timestamp,
              out: Iterable[int] = (), rosters: pd.DataFrame | None = None) -> pd.DataFrame:
    """Game feature rows; players in ``out`` count as missing for their team."""
    team_games = build_team_games(games)
    listed = pd.concat([rotation_rows(games, h, a, date, out, rosters) for h, a in matchups])
    availability = team_availability(append_upcoming(games, listed))
    new = pd.DataFrame(
        {
            "game_id": [upcoming_game_id(date, h, a) for h, a in matchups],
            "game_date": date,
            "season": season_of(date),
            "home": [h for h, _ in matchups],
            "away": [a for _, a in matchups],
            "home_pts": np.nan,
            "away_pts": np.nan,
        }
    )
    feats = build_game_features(pd.concat([team_games, new], ignore_index=True), drop_early=False,
                                availability=availability)
    return feats[feats["game_id"].isin(new["game_id"])]
