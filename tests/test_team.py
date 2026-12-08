import numpy as np
import pandas as pd
import pytest

from hba.data.synthetic import generate
from hba.features.team import GAME_FEATURES, TOTAL_FEATURES, add_elo, build_game_features, build_team_games
from hba.upcoming import game_rows, player_rows


@pytest.fixture(scope="module")
def games():
    return generate(seasons=2, games_per_team=20, seed=3)


@pytest.fixture(scope="module")
def team_games(games):
    return build_team_games(games)


def test_team_games_one_row_per_game(games, team_games):
    assert team_games["game_id"].is_unique
    assert len(team_games) == games["game_id"].nunique()
    assert (team_games["home"] != team_games["away"]).all()


def test_game_features_do_not_leak(team_games):
    cutoff = team_games["game_date"].sort_values().iloc[len(team_games) // 2]
    before = build_game_features(team_games, drop_early=False)
    tampered = team_games.copy()
    future = tampered["game_date"] >= cutoff
    tampered.loc[future, "home_pts"] = tampered.loc[future, "home_pts"] + 40  # every future game a blowout
    after = build_game_features(tampered, drop_early=False)

    day = before["game_date"] == cutoff
    assert day.any()
    for f in {*GAME_FEATURES, *TOTAL_FEATURES, "elo_prob_home"}:
        assert np.allclose(before.loc[day, f], after.loc[day, f], equal_nan=True), f"{f} leaks"


def test_elo_is_zero_sum_and_rewards_winners():
    tg = pd.DataFrame({
        "game_id": ["a", "b"], "game_date": pd.to_datetime(["2024-11-01", "2024-11-03"]),
        "season": "2024-25", "home": ["X", "X"], "away": ["Y", "Y"], "home_pts": [120.0, np.nan],
        "away_pts": [100.0, np.nan],
    })
    elo = add_elo(tg)
    second = elo.iloc[1]
    assert second["elo_home"] > 1500 > second["elo_away"]
    assert second["elo_home"] + second["elo_away"] == pytest.approx(3000)


def test_upcoming_rows(games):
    date = games["game_date"].max() + pd.Timedelta(days=1)
    g = game_rows(games, [("BOS", "LAL")], date)
    assert len(g) == 1 and g[GAME_FEATURES].notna().all(axis=None)
    p = player_rows(games, "BOS", "LAL", date)
    assert set(p["team"]) == {"BOS", "LAL"}
    assert p["pts"].isna().all() and p["pts_last_5"].notna().all()
