import numpy as np
import pandas as pd
import pytest

from hba.data.ingest import normalize
from hba.data.synthetic import generate
from hba.features.player import FEATURES, build_player_features


@pytest.fixture(scope="module")
def games():
    return generate(seasons=1, games_per_team=20, seed=1)


def test_no_leakage_from_current_or_future_games(games):
    """Scrambling a game's stats (and everything after it) must not change that game's features."""
    cutoff = games["game_date"].sort_values().iloc[len(games) // 2]
    before = build_player_features(games)

    tampered = games.copy()
    future = tampered["game_date"] >= cutoff
    for col in ["pts", "minutes", "reb", "ast", "fg3m", "fga"]:
        tampered.loc[future, col] = tampered.loc[future, col] * 3 + 7
    after = build_player_features(tampered)

    key = ["game_id", "player_id"]
    merged = before.merge(after, on=key, suffixes=("_a", "_b"))
    on_cutoff_day = merged["game_date_a"] == cutoff
    assert on_cutoff_day.any()
    for f in FEATURES:
        a, b = merged.loc[on_cutoff_day, f + "_a"], merged.loc[on_cutoff_day, f + "_b"]
        assert np.allclose(a, b, equal_nan=True), f"feature {f} leaks same-day information"


def test_rolling_average_matches_manual(games):
    feats = build_player_features(games)
    row = feats.iloc[len(feats) // 2]
    history = games[(games["player_id"] == row["player_id"]) & (games["game_date"] < row["game_date"])]
    assert row["pts_last_5"] == pytest.approx(history.sort_values("game_date")["pts"].tail(5).mean())


def test_normalize_nba_api_columns():
    raw = pd.DataFrame({
        "GAME_ID": ["1", "2"], "GAME_DATE": ["2024-11-02T00:00:00", "2025-01-10"],
        "PLAYER_ID": [7, 7], "PLAYER_NAME": ["X", "X"], "TEAM_ABBREVIATION": ["LAL", "LAL"],
        "MATCHUP": ["LAL vs. BOS", "LAL @ DEN"], "MIN": ["34:30", "0"], "PTS": [30, 0],
        "REB": [5, 0], "AST": [7, 0],
    })
    df = normalize(raw)
    assert len(df) == 1  # 0-minute game dropped
    r = df.iloc[0]
    assert (r["is_home"], r["opponent"], r["season"], r["minutes"]) == (1, "BOS", "2024-25", 34.5)
