"""Synthetic player game logs with realistic structure, for development and tests.

Real effects are baked in (player skill, minutes role, home advantage,
opponent defence, back-to-back fatigue, slow form drift, multi-game injuries,
teammates absorbing missing minutes and shots, minutes restrictions on return) so a model trained
on this data has something genuine to find, and the pipeline can be exercised
without network access. Never use it for actual predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hba.config import RANDOM_SEED
from hba.data.ingest import normalize

TEAMS = [
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
]  # fmt: skip

ROSTER_MINUTES = [35, 33, 31, 29, 27, 22, 20, 17, 14, 12]


def generate(seasons: int = 3, games_per_team: int = 82, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    players = []
    pid = 1
    for team in TEAMS:
        for slot, base_min in enumerate(ROSTER_MINUTES):
            players.append(
                {
                    "player_id": pid,
                    "player_name": f"{team} Player {slot + 1}",
                    "team": team,
                    "base_min": base_min + rng.normal(0, 2),
                    "pts_per_min": rng.lognormal(np.log(0.45), 0.3) * (1.15 if slot < 3 else 1.0),
                    "reb_per_min": rng.lognormal(np.log(0.18), 0.35),
                    "ast_per_min": rng.lognormal(np.log(0.11), 0.45),
                    "three_share": rng.uniform(0.1, 0.45),
                }
            )
            pid += 1
    roster = pd.DataFrame(players)
    by_team = {t: g for t, g in roster.groupby("team")}

    rows = []
    game_no = 0
    for season_idx in range(seasons):
        start_year = 2021 + season_idx
        season_start = pd.Timestamp(f"{start_year}-10-20")
        def_strength = dict(zip(TEAMS, rng.normal(1.0, 0.06, len(TEAMS))))  # >1 = leaky defence
        form = dict(zip(roster["player_id"], np.ones(len(roster))))
        last_played: dict[str, pd.Timestamp] = {}
        injured = dict.fromkeys(roster["player_id"], 0)  # games still to miss
        since_return = dict.fromkeys(roster["player_id"], 99)  # games played since last absence

        # ~8 games a day, each team at most once per day (as in a real schedule).
        n_games = len(TEAMS) * games_per_team // 2
        matchups = []
        for day in range(1, n_games // 8 + 2):
            slate = rng.permutation(TEAMS)[:16]
            matchups += [(day, slate[i], slate[i + 1]) for i in range(0, 16, 2)]
        for day, home, away in matchups[:n_games]:
            date = season_start + pd.Timedelta(days=day)
            game_no += 1
            game_id = f"S{season_idx}G{game_no:06d}"

            for team, opp, is_home in ((home, away, 1), (away, home, 0)):
                rest = (date - last_played[team]).days if team in last_played else 3
                last_played[team] = date
                fatigue = 0.94 if rest <= 1 else 1.0
                # Availability: multi-game injuries, single rest nights, restrictions on return.
                active, planned = [], {}
                for p in by_team[team].itertuples():
                    pid = p.player_id
                    form[pid] = 0.9 * form[pid] + 0.1 * rng.normal(1.0, 0.25)
                    if injured[pid] > 0:
                        injured[pid] -= 1
                        since_return[pid] = 0
                        continue
                    if rng.random() < 0.025:  # new injury: out this game and a few more
                        injured[pid] = rng.geometric(0.25) - 1
                        since_return[pid] = 0
                        continue
                    if rng.random() < 0.02:  # rest night
                        continue
                    restriction = 0.75 if since_return[pid] < 2 else 1.0
                    since_return[pid] += 1
                    planned[pid] = max(rng.normal(p.base_min * fatigue * restriction, 4), 0)
                    active.append(p)

                # Teammates absorb missing minutes (team plays 240) and missing shots (usage).
                total = sum(planned.values())
                scale = 240 / total if total > 0 else 1.0
                team_rate = sum(p.pts_per_min * p.base_min for p in by_team[team].itertuples())
                missing_share = 1 - sum(p.pts_per_min * p.base_min for p in active) / team_rate
                usage_boost = 1 + 0.15 * max(missing_share, 0)  # partial: replacements are less efficient

                for p in active:
                    minutes = float(np.clip(planned[p.player_id] * scale, 0, 44))
                    if minutes < 1:
                        continue
                    mult = (form[p.player_id] * def_strength[opp] * (1.03 if is_home else 0.97)
                            * usage_boost)
                    pts = rng.poisson(max(p.pts_per_min * minutes * mult, 0.01))
                    fg3m = rng.binomial(pts // 3, p.three_share) if pts >= 3 else 0
                    rows.append(
                        {
                            "GAME_ID": game_id,
                            "GAME_DATE": date,
                            "PLAYER_ID": p.player_id,
                            "PLAYER_NAME": p.player_name,
                            "TEAM_ABBREVIATION": team,
                            "MATCHUP": f"{team} vs. {opp}" if is_home else f"{team} @ {opp}",
                            "MIN": round(minutes, 1),
                            "PTS": pts,
                            "REB": rng.poisson(p.reb_per_min * minutes),
                            "AST": rng.poisson(p.ast_per_min * minutes * form[p.player_id] * usage_boost),
                            "FG3M": fg3m,
                            "FGA": rng.poisson(pts * 0.8 + 1),
                            "FTA": rng.poisson(pts * 0.25),
                            "TOV": rng.poisson(0.05 * minutes),
                            "STL": rng.poisson(0.03 * minutes),
                            "BLK": rng.poisson(0.02 * minutes),
                        }
                    )
    return normalize(pd.DataFrame(rows))
