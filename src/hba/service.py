"""One place that loads data and models and answers prediction questions.

Used by both the CLI and the dashboard, so they always agree.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from hba.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from hba.data.espn import EASTERN
from hba.data.sync import INJURIES_FILE, ROSTERS_FILE, SCHEDULE_FILE, TEAMS_FILE, read_schedule
from hba.models import game as game_model
from hba.models import player_stat
from hba.upcoming import game_rows, player_rows, rotation_rows, single_player_row, upcoming_game_id

GAMES_FILE = PROCESSED_DIR / "player_games.csv"
OVERRIDES_FILE = PROCESSED_DIR / "overrides.json"
PLAYER_BUNDLE = MODELS_DIR / "players.joblib"
GAME_BUNDLE = MODELS_DIR / "games.joblib"

# Injury statuses treated as "not playing" unless you say otherwise.
OUT_STATUSES = ("out", "doubtful", "suspension")


class NotReady(RuntimeError):
    """Data or models missing; message says which command to run."""


# ---------------------------------------------------------------- loading


def load_games() -> pd.DataFrame:
    if not GAMES_FILE.exists():
        raise NotReady("No game data yet. Run `hba sync` (or use the Data page) to download it from ESPN.")
    return pd.read_csv(GAMES_FILE, parse_dates=["game_date"], dtype={"game_id": str})


def load_bundle(kind: str) -> dict:
    path, cmd = (GAME_BUNDLE, "hba games") if kind == "games" else (PLAYER_BUNDLE, "hba train")
    if not path.exists():
        raise NotReady(f"Models not trained yet: run `{cmd}` (or use the Data page).")
    return joblib.load(path)


def load_report(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["game_date"] if "predictions" in name else None,
                       dtype={"game_id": str} if "predictions" in name else None)


def load_teams(games: pd.DataFrame | None = None) -> pd.DataFrame:
    """Team abbreviations with full names. Falls back to abbreviations (e.g. synthetic data)."""
    if TEAMS_FILE.exists():
        return pd.read_csv(TEAMS_FILE, dtype={"espn_team_id": str})
    abbrs = sorted(games["team"].unique()) if games is not None else []
    return pd.DataFrame({"team": abbrs, "name": abbrs, "short_name": abbrs})


def load_schedule() -> pd.DataFrame | None:
    return read_schedule() if SCHEDULE_FILE.exists() else None


def load_rosters() -> pd.DataFrame | None:
    return pd.read_csv(ROSTERS_FILE) if ROSTERS_FILE.exists() else None


def load_injuries() -> pd.DataFrame:
    if not INJURIES_FILE.exists():
        return pd.DataFrame(columns=["player_id", "player_name", "team", "status", "injury", "return_date",
                                     "updated", "note"])
    df = pd.read_csv(INJURIES_FILE, parse_dates=["return_date", "updated"])
    df["player_id"] = pd.to_numeric(df["player_id"], errors="coerce").astype("Int64")
    return df


def today() -> pd.Timestamp:
    """Today's date in Eastern time, the NBA's calendar."""
    return pd.Timestamp(datetime.now(EASTERN).date())


# ---------------------------------------------------------------- availability


def load_overrides() -> dict:
    return json.loads(OVERRIDES_FILE.read_text()) if OVERRIDES_FILE.exists() else {}


def save_override(game_id: str, out: Iterable[int], playing: Iterable[int]) -> None:
    """Your corrections to the injury report for one game: extra players out, or reported-out players playing."""
    data = load_overrides()
    entry = {"out": sorted({int(p) for p in out}), "playing": sorted({int(p) for p in playing})}
    if entry["out"] or entry["playing"]:
        data[str(game_id)] = entry
    else:
        data.pop(str(game_id), None)
    OVERRIDES_FILE.parent.mkdir(parents=True, exist_ok=True)
    OVERRIDES_FILE.write_text(json.dumps(data, indent=2))


def is_reported_out(status: str) -> bool:
    return str(status).strip().lower().startswith(OUT_STATUSES)


def reported_unavailable(injuries: pd.DataFrame, teams: Iterable[str], date: pd.Timestamp) -> pd.DataFrame:
    """Injury-report entries for these teams that still apply on ``date``.

    An entry stops applying once its expected return date has passed.
    """
    rel = injuries[injuries["team"].isin(list(teams)) & injuries["player_id"].notna()].copy()
    still = rel["return_date"].isna() | (rel["return_date"] > date)
    rel = rel[still]
    rel["default_out"] = rel["status"].map(is_reported_out)
    return rel


def availability_for_game(game: pd.Series, injuries: pd.DataFrame, overrides: dict) -> tuple[set[int], pd.DataFrame]:
    """Who sits for an upcoming game: injury report (Out / Doubtful) adjusted by your overrides."""
    report = reported_unavailable(injuries, (game["home"], game["away"]), game["game_date"])
    out = {int(p) for p in report.loc[report["default_out"], "player_id"]}
    o = overrides.get(str(game["game_id"]), {})
    out = (out | set(o.get("out", []))) - set(o.get("playing", []))
    return out, report


def actual_absentees(history: pd.DataFrame, games: pd.DataFrame, game: pd.Series) -> set[int]:
    """For a finished game: rotation players (as of before the game) who didn't play."""
    rotation = rotation_rows(history, game["home"], game["away"], game["game_date"])
    played = set(games.loc[games["game_id"] == game["game_id"], "player_id"])
    return set(rotation["player_id"]) - played


# ---------------------------------------------------------------- predictions


@dataclass
class MatchupPrediction:
    game: pd.Series
    players: pd.DataFrame
    context: pd.Series  # the pre-game team features the prediction was made from


def predict_matchup(games: pd.DataFrame, game_bundle: dict, player_bundle: dict, home: str, away: str,
                    date: pd.Timestamp, out: Iterable[int] = (),
                    rosters: pd.DataFrame | None = None) -> MatchupPrediction:
    feats = game_rows(games, [(home, away)], date, out, rosters)
    g = game_model.predict_games(game_bundle, feats).iloc[0]
    rows = player_rows(games, home, away, date, out, rosters)
    players = player_stat.predict_players(player_bundle, rows) if len(rows) else pd.DataFrame()
    if len(players):
        players.insert(0, "player_id", rows["player_id"].to_numpy())
    return MatchupPrediction(g, players, feats.iloc[0])


def predict_player(games: pd.DataFrame, player_bundle: dict, player_id: int, opponent: str, is_home: bool,
                   date: pd.Timestamp, out: Iterable[int] = (),
                   rosters: pd.DataFrame | None = None) -> pd.Series | None:
    row = single_player_row(games, player_id, opponent, is_home, date, out, rosters)
    if row.empty:
        return None  # not enough prior games
    return player_stat.predict_players(player_bundle, row).iloc[0]


def games_on(schedule: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    day = schedule[(schedule["game_date"] == date) & ~schedule["status"].str.contains("Postponed|Canceled", na=False)]
    return day.sort_values(["tipoff_et", "game_id"]).reset_index(drop=True)


def predict_day(games: pd.DataFrame, schedule: pd.DataFrame, game_bundle: dict, date: pd.Timestamp,
                injuries: pd.DataFrame, overrides: dict, rosters: pd.DataFrame | None) -> pd.DataFrame:
    """Win probability and projected score for every game on ``date``.

    Each prediction uses only games before that day. Finished games use who actually sat
    (known before tip-off in real life); upcoming games use the injury report plus your overrides.
    """
    day = games_on(schedule, date)
    if day.empty:
        return day
    history = games[games["game_date"] < date]
    use_rosters = rosters if date >= today() else None  # today's rosters don't describe the past
    out_all: set[int] = set()
    outs = []
    for g in day.itertuples():
        row = pd.Series(g._asdict())
        out = actual_absentees(history, games, row) if g.completed else availability_for_game(row, injuries, overrides)[0]
        outs.append(out)
        out_all |= out
    feats = game_rows(history, list(zip(day["home"], day["away"])), date, out_all, use_rosters)
    pred = game_model.predict_games(game_bundle, feats)
    pred["key"] = [upcoming_game_id(date, h, a) for h, a in zip(pred["home"], pred["away"])]
    day["key"] = [upcoming_game_id(date, h, a) for h, a in zip(day["home"], day["away"])]
    out = day.merge(pred.drop(columns=["game_date", "home", "away"]), on="key").drop(columns="key")
    out["out_ids"] = outs
    out["home_win"] = np.where(out["completed"], (out["home_pts"] > out["away_pts"]).astype(float), np.nan)
    out["called_right"] = np.where(out["completed"], (out["p_home_win"] > 0.5) == (out["home_win"] == 1), None)
    return out
