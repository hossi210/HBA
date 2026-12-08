"""Load raw player game logs from any source into the canonical schema.

Sources supported:
* The Hugging Face "NBA player game logs" CSV (2021-22 onward).
* nba_api ``PlayerGameLogs`` output (same NBA.com column names).
* Anything else whose columns match one of the aliases below.

Whatever the source, the output has exactly ``config.PLAYER_GAME_COLUMNS``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hba.config import PLAYER_GAME_COLUMNS, STAT_COLUMNS

# canonical name -> possible source names (compared case-insensitively)
COLUMN_ALIASES: dict[str, list[str]] = {
    "game_id": ["game_id", "gameid"],
    "game_date": ["game_date", "date", "gamedate"],
    "season": ["season", "season_year", "season_id"],
    "player_id": ["player_id", "personid", "playerid"],
    "player_name": ["player_name", "player", "name"],
    "team": ["team", "team_abbreviation", "teamtricode", "tm"],
    "opponent": ["opponent", "opp", "opp_team", "opponent_abbreviation"],
    "is_home": ["is_home", "home", "home_game"],
    "matchup": ["matchup"],
    "minutes": ["minutes", "min", "mp"],
    "pts": ["pts", "points"],
    "reb": ["reb", "rebounds", "trb", "reboundstotal"],
    "ast": ["ast", "assists"],
    "fg3m": ["fg3m", "3pm", "threes", "fg3", "threepointersmade"],
    "fga": ["fga", "fieldgoalsattempted"],
    "fta": ["fta", "freethrowsattempted"],
    "tov": ["tov", "turnovers", "to"],
    "stl": ["stl", "steals"],
    "blk": ["blk", "blocks"],
}


def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower = {c.lower().replace(" ", "_"): c for c in df.columns}
    rename = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower:
                rename[lower[alias]] = canonical
                break
    return df.rename(columns=rename)


def _parse_minutes(series: pd.Series) -> pd.Series:
    """Minutes arrive as 34.5, "34", "34:12" or "PT34M12.00S"; return float minutes."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    def parse(value) -> float:
        if pd.isna(value):
            return np.nan
        s = str(value).strip()
        if s.startswith("PT"):  # ISO 8601 duration from newer NBA.com endpoints
            s = s[2:].replace("S", "")
            mins, _, secs = s.partition("M")
            return float(mins or 0) + float(secs or 0) / 60
        if ":" in s:
            mins, secs = s.split(":", 1)
            return float(mins) + float(secs) / 60
        return float(s) if s else np.nan

    return series.map(parse)


def _season_from_date(dates: pd.Series) -> pd.Series:
    """NBA seasons start in October: 2024-11-02 -> "2024-25"."""
    start_year = dates.dt.year - (dates.dt.month < 8).astype(int)
    return start_year.astype(str) + "-" + ((start_year + 1) % 100).astype(str).str.zfill(2)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Map an arbitrary game-log table onto the canonical schema and clean it."""
    df = _rename_columns(df.copy())

    # "LAL vs. BOS" = home game vs BOS, "LAL @ BOS" = away game at BOS.
    if "matchup" in df.columns:
        if "is_home" not in df.columns:
            df["is_home"] = df["matchup"].str.contains("vs", regex=False)
        if "opponent" not in df.columns:
            df["opponent"] = df["matchup"].str.split().str[-1]

    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed")
    if "season" not in df.columns or df["season"].astype(str).str.fullmatch(r"\d+").all():
        df["season"] = _season_from_date(df["game_date"])
    if "player_name" not in df.columns:
        df["player_name"] = df["player_id"].astype(str)
    if "game_id" not in df.columns:
        df["game_id"] = df["game_date"].dt.strftime("%Y%m%d") + "_" + df[["team", "opponent"]].min(axis=1)

    missing = [c for c in PLAYER_GAME_COLUMNS if c not in df.columns and c not in STAT_COLUMNS]
    if missing:
        raise ValueError(f"Cannot build canonical schema; missing columns: {missing}")
    for col in STAT_COLUMNS:  # optional stats may be absent from some sources
        if col not in df.columns:
            df[col] = np.nan

    df["minutes"] = _parse_minutes(df["minutes"])
    df["is_home"] = df["is_home"].astype(str).str.lower().isin(["true", "1", "home", "h", "yes"]).astype(int)
    for col in STAT_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[PLAYER_GAME_COLUMNS]
    # Did-not-play rows carry no information about scoring ability.
    df = df[df["minutes"].fillna(0) > 0]
    df = df.drop_duplicates(subset=["game_id", "player_id"])
    return df.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)


def load_csv(path: str | Path) -> pd.DataFrame:
    return normalize(pd.read_csv(path))


def fetch_nba_api(seasons: list[str], season_type: str = "Regular Season") -> pd.DataFrame:
    """Download player game logs from NBA.com via nba_api (``uv sync --extra fetch``)."""
    from nba_api.stats.endpoints import playergamelogs  # optional dependency

    frames = []
    for season in seasons:
        logs = playergamelogs.PlayerGameLogs(season_nullable=season, season_type_nullable=season_type, timeout=60)
        frame = logs.get_data_frames()[0]
        frame["SEASON"] = season
        frames.append(frame)
    return normalize(pd.concat(frames, ignore_index=True))
