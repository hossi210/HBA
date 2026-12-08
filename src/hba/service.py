"""One place that loads data and models and answers prediction questions.

Used by both the CLI and the dashboard, so they always agree.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import joblib
import pandas as pd

from hba.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from hba.models import game as game_model
from hba.models import player_stat
from hba.upcoming import game_rows, player_rows, single_player_row

GAMES_FILE = PROCESSED_DIR / "player_games.csv"
PLAYER_BUNDLE = MODELS_DIR / "players.joblib"
GAME_BUNDLE = MODELS_DIR / "games.joblib"


class NotReady(RuntimeError):
    """Data or models missing; message says which command to run."""


def load_games() -> pd.DataFrame:
    if not GAMES_FILE.exists():
        raise NotReady(f"No data at {GAMES_FILE}. Run `hba ingest`, `hba fetch` or `hba synth` first.")
    return pd.read_csv(GAMES_FILE, parse_dates=["game_date"])


def load_bundle(kind: str) -> dict:
    path, cmd = (GAME_BUNDLE, "hba games") if kind == "games" else (PLAYER_BUNDLE, "hba train")
    if not path.exists():
        raise NotReady(f"Missing {path.name}; run `{cmd}` first.")
    return joblib.load(path)


def load_report(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["game_date"] if "predictions" in name else None)


@dataclass
class MatchupPrediction:
    game: pd.Series
    players: pd.DataFrame
    context: pd.Series  # the pre-game team features the prediction was made from


def predict_matchup(games: pd.DataFrame, game_bundle: dict, player_bundle: dict, home: str, away: str,
                    date: pd.Timestamp, out: Iterable[int] = ()) -> MatchupPrediction:
    feats = game_rows(games, [(home, away)], date, out)
    g = game_model.predict_games(game_bundle, feats).iloc[0]
    rows = player_rows(games, home, away, date, out)
    players = player_stat.predict_players(player_bundle, rows) if len(rows) else pd.DataFrame()
    if len(players):
        players.insert(0, "player_id", rows["player_id"].to_numpy())
    return MatchupPrediction(g, players, feats.iloc[0])


def predict_player(games: pd.DataFrame, player_bundle: dict, player_id: int, opponent: str, is_home: bool,
                   date: pd.Timestamp, out: Iterable[int] = ()) -> pd.Series | None:
    row = single_player_row(games, player_id, opponent, is_home, date, out)
    if row.empty:
        return None  # not enough prior games
    return player_stat.predict_players(player_bundle, row).iloc[0]
