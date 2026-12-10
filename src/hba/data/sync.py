"""Bring local data up to date from ESPN: ``hba sync``.

Writes, under data/processed/:
* teams.csv        — 30 teams, abbreviations and full names
* schedule.csv     — every regular-season game of the synced seasons, results so far
* rosters.csv      — current rosters (active players only)
* injuries.csv     — today's injury report
* player_games.csv — box-score lines for every completed game (the modelling table)
* sync.json        — when each piece was last refreshed

Box scores never change once a game is final, so only new games are downloaded.
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from hba.config import PROCESSED_DIR
from hba.data import espn
from hba.data.ingest import normalize

TEAMS_FILE = PROCESSED_DIR / "teams.csv"
SCHEDULE_FILE = PROCESSED_DIR / "schedule.csv"
ROSTERS_FILE = PROCESSED_DIR / "rosters.csv"
INJURIES_FILE = PROCESSED_DIR / "injuries.csv"
GAMES_FILE = PROCESSED_DIR / "player_games.csv"
SYNC_FILE = PROCESSED_DIR / "sync.json"


def read_games() -> pd.DataFrame:
    return pd.read_csv(GAMES_FILE, parse_dates=["game_date"], dtype={"game_id": str})


def read_schedule() -> pd.DataFrame:
    return pd.read_csv(SCHEDULE_FILE, parse_dates=["game_date"], dtype={"game_id": str, "tipoff_et": str})


def sync(seasons: int = 2, injuries_only: bool = False, log=print) -> dict:
    """Refresh everything from ESPN. ``seasons``: current season plus this many minus one before it."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    meta = json.loads(SYNC_FILE.read_text()) if SYNC_FILE.exists() else {}

    team_table = espn.teams() if injuries_only and not TEAMS_FILE.exists() else None
    if not injuries_only:
        log("Teams…")
        team_table = espn.teams()
        team_table.to_csv(TEAMS_FILE, index=False)
    if team_table is None:
        team_table = pd.read_csv(TEAMS_FILE, dtype={"espn_team_id": str})

    log("Injury report…")
    inj = espn.injuries(team_table)
    inj.to_csv(INJURIES_FILE, index=False)
    meta["injuries"] = stamp
    if injuries_only:
        SYNC_FILE.write_text(json.dumps(meta, indent=2))
        return {"injuries": len(inj)}

    log("Rosters…")
    espn.rosters(team_table).to_csv(ROSTERS_FILE, index=False)

    year = espn.current_season_year()
    sched = []
    for y in range(year - seasons + 1, year + 1):
        log(f"Schedule {espn.season_label(y)}…")
        sched.append(espn.schedule(team_table, y))
    schedule_df = pd.concat(sched, ignore_index=True)
    schedule_df.to_csv(SCHEDULE_FILE, index=False)

    existing = read_games() if GAMES_FILE.exists() else pd.DataFrame(columns=["game_id"])
    if not existing.empty and not existing["game_id"].isin(schedule_df["game_id"]).any():
        existing = existing.iloc[0:0]  # old data from another source (e.g. synthetic): start fresh
    have = set(existing["game_id"])
    todo = schedule_df[schedule_df["completed"] & ~schedule_df["game_id"].isin(have)]
    log(f"Box scores: {len(todo)} new games to download…")
    if len(todo):
        new = espn.box_scores(todo, progress=lambda i, n: log(f"  {i}/{n}"))
        combined = pd.concat([existing, normalize(new)], ignore_index=True) if len(existing) else normalize(new)
        normalize(combined).to_csv(GAMES_FILE, index=False)
    meta.update(full=stamp, season=espn.season_label(year))
    SYNC_FILE.write_text(json.dumps(meta, indent=2))
    return {"games": len(schedule_df), "new_box_scores": len(todo), "injuries": len(inj)}


def last_sync() -> dict:
    return json.loads(SYNC_FILE.read_text()) if SYNC_FILE.exists() else {}
