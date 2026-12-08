import numpy as np
import pandas as pd
import pytest

from hba.data.synthetic import generate
from hba.features.availability import player_return_context, team_availability
from hba.upcoming import game_rows, player_rows


def _log(rows):
    """Tiny hand-made league: list of (game_no, team, opponent, player_id, minutes, pts)."""
    df = pd.DataFrame(rows, columns=["g", "team", "opponent", "player_id", "minutes", "pts"])
    df["game_id"] = "G" + df["g"].astype(str)
    df["game_date"] = pd.Timestamp("2024-11-01") + pd.to_timedelta(df["g"] * 2, unit="D")
    return df


def test_missing_rotation_player_is_counted_with_their_role():
    rows = []
    for g in range(1, 6):
        rows += [(g, "AAA", "BBB", 1, 30, 20), (g, "AAA", "BBB", 2, 20, 10)]
    rows += [(6, "AAA", "BBB", 2, 30, 15)]  # player 1 sits game 6
    avail = team_availability(_log(rows)).set_index("game_id")
    assert avail.loc["G5", "missing_players"] == 0
    assert avail.loc["G6", "missing_players"] == 1
    assert avail.loc["G6", "missing_min"] == pytest.approx(30)
    assert avail.loc["G6", "missing_pts"] == pytest.approx(20)


def test_traded_player_is_not_missing_but_future_trade_is_not_known():
    rows = []
    for g in range(1, 4):
        rows += [(g, "AAA", "BBB", 1, 30, 20), (g, "AAA", "BBB", 2, 20, 10)]
    rows += [(4, "AAA", "BBB", 2, 30, 15)]  # player 1 absent from AAA game 4…
    rows += [(5, "CCC", "DDD", 1, 30, 20)]  # …then appears for CCC later (traded after game 4)
    rows += [(6, "AAA", "BBB", 2, 30, 15)]  # by AAA game 6 the move is known
    avail = team_availability(_log(rows)).query("team == 'AAA'").set_index("game_id")
    assert avail.loc["G4", "missing_players"] == 1  # trade not known yet at game 4
    assert avail.loc["G6", "missing_players"] == 0  # already playing elsewhere


def test_return_context():
    rows = [(g, "AAA", "BBB", 1, 30, 20) for g in (1, 2, 3)]
    rows += [(g, "AAA", "BBB", 2, 25, 10) for g in range(1, 8)]
    rows += [(g, "AAA", "BBB", 1, 30, 20) for g in (6, 7)]  # player 1 missed games 4-5
    ctx = player_return_context(_log(rows)).query("player_id == 1").set_index("game_id")
    assert ctx.loc["G6", "games_missed_before"] == 2
    assert ctx.loc["G6", "games_since_return"] == 0
    assert ctx.loc["G7", "games_since_return"] == 1
    assert ctx.loc["G3", "games_since_return"] == 10  # never absent


@pytest.fixture(scope="module")
def games():
    return generate(seasons=1, games_per_team=30, seed=5)


def test_ruling_out_a_star_shifts_teammates_and_game(games):
    date = games["game_date"].max() + pd.Timedelta(days=1)
    base = player_rows(games, "BOS", "LAL", date)
    star = base[base["team"] == "BOS"].sort_values("pts_last_10").iloc[-1]["player_id"]
    without = player_rows(games, "BOS", "LAL", date, out=[star])
    assert star not in set(without["player_id"])
    mates = without[without["team"] == "BOS"]
    assert (mates["team_missing_pts"] > base.set_index("player_id").loc[mates["player_id"], "team_missing_pts"]
            .to_numpy()).all()
    assert (without[without["team"] == "LAL"]["opp_missing_pts"] > 0).all()

    g0 = game_rows(games, [("BOS", "LAL")], date).iloc[0]
    g1 = game_rows(games, [("BOS", "LAL")], date, out=[star]).iloc[0]
    assert g1["home_missing_pts"] > g0["home_missing_pts"]
    assert g1["away_missing_pts"] == pytest.approx(g0["away_missing_pts"])


def test_upcoming_availability_matches_history_definition(games):
    """Upcoming rows must get availability exactly the way past games did."""
    last_date = games["game_date"].max()
    last = games[games["game_date"] == last_date].iloc[0]
    team, opp, home = last["team"], last["opponent"], last["is_home"]
    history = games[games["game_date"] < last_date]
    actual = games[(games["game_id"] == last["game_id"]) & (games["team"] == team)]["player_id"]
    rotation = player_rows(history, *(team, opp) if home else (opp, team), last_date)
    out = set(rotation[rotation["team"] == team]["player_id"]) - set(actual)
    replay = player_rows(history, *(team, opp) if home else (opp, team), last_date, out=out)
    replay = replay[replay["team"] == team].set_index("player_id")
    real = team_availability(games).query("game_id == @last['game_id'] and team == @team").iloc[0]
    assert np.allclose(replay["team_missing_pts"], real["missing_pts"])


def test_single_player_row_does_not_treat_teammates_as_missing(games):
    from hba.upcoming import single_player_row

    date = games["game_date"].max() + pd.Timedelta(days=1)
    full = player_rows(games, "BOS", "LAL", date).set_index("player_id")
    pid = full[full["team"] == "BOS"].index[0]
    one = single_player_row(games, pid, "LAL", True, date).iloc[0]
    assert one["team_missing_pts"] == pytest.approx(full.loc[pid, "team_missing_pts"])
