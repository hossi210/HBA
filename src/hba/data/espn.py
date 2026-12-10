"""ESPN's public JSON API: teams, rosters, schedule, box scores and injuries.

Unofficial and undocumented, so every parser is defensive: a field ESPN drops
becomes a missing value rather than a crash. Requests are small, cached where
it matters (box scores never change once final), and spaced out politely.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
EASTERN = ZoneInfo("America/New_York")  # NBA game days are Eastern-time days
HEADERS = {"User-Agent": "hba-personal-analytics/0.1", "Accept-Encoding": "gzip"}


def get_json(path: str, retries: int = 3, timeout: int = 30) -> dict:
    url = path if path.startswith("http") else f"{BASE}/{path}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def season_label(espn_year: int) -> str:
    """ESPN names a season by the year it ends: 2027 -> "2026-27"."""
    return f"{espn_year - 1}-{espn_year % 100:02d}"


def current_season_year() -> int:
    return int(get_json("scoreboard")["leagues"][0]["season"]["year"])


# ---------------------------------------------------------------- teams & rosters


def teams() -> pd.DataFrame:
    data = get_json("teams")["sports"][0]["leagues"][0]["teams"]
    rows = []
    for item in data:
        t = item["team"]
        rows.append({
            "espn_team_id": t["id"], "team": t["abbreviation"], "name": t["displayName"],
            "short_name": t.get("shortDisplayName", t["displayName"]), "location": t.get("location", ""),
            "color": "#" + t.get("color", "777777"),
        })
    return pd.DataFrame(rows).sort_values("name").reset_index(drop=True)


def _roster(team_row) -> list[dict]:
    data = get_json(f"teams/{team_row.espn_team_id}/roster")
    out = []
    for a in data.get("athletes", []):
        out.append({
            "player_id": int(a["id"]), "player_name": a.get("displayName") or a.get("fullName"),
            "team": team_row.team, "position": (a.get("position") or {}).get("abbreviation", ""),
            "jersey": a.get("jersey", ""), "status": (a.get("status") or {}).get("type", "active"),
        })
    return out


def rosters(team_table: pd.DataFrame) -> pd.DataFrame:
    """Current rosters: today's players only, so retired players never appear."""
    with ThreadPoolExecutor(4) as pool:
        rows = [r for chunk in pool.map(_roster, team_table.itertuples()) for r in chunk]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- schedule


def _parse_event(e: dict, season: str) -> dict | None:
    comp = e["competitions"][0]
    sides = {c["homeAway"]: c for c in comp["competitors"]}
    if "home" not in sides or "away" not in sides:
        return None
    status = comp.get("status") or e.get("status") or {}
    stype = status.get("type", {})
    tip = pd.Timestamp(e["date"]).tz_convert(EASTERN)

    def score(side):
        s = sides[side].get("score")
        if isinstance(s, dict):
            s = s.get("value")
        try:
            return float(s)
        except (TypeError, ValueError):
            return float("nan")

    completed = bool(stype.get("completed"))
    return {
        "game_id": str(e["id"]), "game_date": tip.normalize().tz_localize(None), "tipoff_et": tip.strftime("%H:%M"),
        "season": season, "home": sides["home"]["team"]["abbreviation"], "away": sides["away"]["team"]["abbreviation"],
        "home_pts": score("home") if completed else float("nan"), "away_pts": score("away") if completed else float("nan"),
        "status": stype.get("description", ""), "completed": completed,
        "venue": (comp.get("venue") or {}).get("fullName", ""),
        "note": "; ".join(n.get("headline", "") for n in comp.get("notes", []) if n.get("headline")),
    }


def schedule(team_table: pd.DataFrame, espn_year: int) -> pd.DataFrame:
    """Full regular-season schedule (with results so far) from each team's schedule."""
    season = season_label(espn_year)

    def one(team_id):
        return get_json(f"teams/{team_id}/schedule?season={espn_year}").get("events", [])

    with ThreadPoolExecutor(4) as pool:
        events = [e for chunk in pool.map(one, team_table["espn_team_id"]) for e in chunk]
    rows = [r for r in (_parse_event(e, season) for e in events) if r]
    df = pd.DataFrame(rows).drop_duplicates("game_id")
    return df.sort_values(["game_date", "tipoff_et", "game_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- box scores


def _made(value: str) -> float:
    try:
        return float(str(value).split("-")[0])
    except ValueError:
        return float("nan")


def _attempted(value: str) -> float:
    try:
        return float(str(value).split("-")[1])
    except (ValueError, IndexError):
        return float("nan")


def box_score(game: dict) -> list[dict]:
    """Player rows for one completed game, in the canonical player-game schema."""
    data = get_json(f"summary?event={game['game_id']}")
    rows = []
    for team_block in data.get("boxscore", {}).get("players", []):
        team = team_block["team"]["abbreviation"]
        is_home = int(team == game["home"])
        opp = game["away"] if is_home else game["home"]
        for stat_block in team_block.get("statistics", []):
            keys = stat_block.get("keys") or []
            for a in stat_block.get("athletes", []):
                if a.get("didNotPlay") or not a.get("stats"):
                    continue
                s = dict(zip(keys, a["stats"]))

                def num(k):
                    try:
                        return float(s.get(k, "nan"))
                    except ValueError:
                        return float("nan")

                fg = s.get("fieldGoalsMade-fieldGoalsAttempted", "")
                three = s.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "")
                ft = s.get("freeThrowsMade-freeThrowsAttempted", "")
                rows.append({
                    "game_id": game["game_id"], "game_date": game["game_date"], "season": game["season"],
                    "player_id": int(a["athlete"]["id"]), "player_name": a["athlete"].get("displayName", ""),
                    "team": team, "opponent": opp, "is_home": is_home,
                    "minutes": num("minutes"), "pts": num("points"), "reb": num("rebounds"),
                    "ast": num("assists"), "fg3m": _made(three), "fga": _attempted(fg), "fta": _attempted(ft),
                    "tov": num("turnovers"), "stl": num("steals"), "blk": num("blocks"),
                })
    return rows


def box_scores(games: pd.DataFrame, workers: int = 4, progress=None) -> pd.DataFrame:
    records = games.to_dict("records")
    rows: list[dict] = []
    with ThreadPoolExecutor(workers) as pool:
        for i, chunk in enumerate(pool.map(box_score, records), 1):
            rows.extend(chunk)
            if progress and (i % 50 == 0 or i == len(records)):
                progress(i, len(records))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- injuries


def injuries(team_table: pd.DataFrame) -> pd.DataFrame:
    """League injury report: status (Out, Day-To-Day, …), expected return, short note."""
    by_name = dict(zip(team_table["name"], team_table["team"]))
    rows = []
    for team_block in get_json("injuries").get("injuries", []):
        team = by_name.get(team_block.get("displayName"), "")
        for i in team_block.get("injuries", []):
            a = i.get("athlete", {})
            pid = None
            for link in a.get("links", []):
                parts = link.get("href", "").split("/id/")
                if len(parts) == 2:
                    pid = int(parts[1].split("/")[0])
                    break
            details = i.get("details") or {}
            rows.append({
                "player_id": pid, "player_name": a.get("displayName", ""), "team": team,
                "status": i.get("status", ""), "injury": " ".join(
                    x for x in (details.get("side"), details.get("type"), details.get("detail")) if x and x != "Not Specified"),
                "return_date": details.get("returnDate"), "updated": i.get("date"),
                "note": i.get("shortComment", ""),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["updated"] = pd.to_datetime(df["updated"], utc=True).dt.tz_convert(EASTERN).dt.tz_localize(None)
        df["return_date"] = pd.to_datetime(df["return_date"], errors="coerce")
    return df
