"""A team at a glance: record, form, rating, upcoming games with predictions, roster."""

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import (BLUE, day_predictions, games, injuries, require, rosters, schedule, style,
                                  team_name, team_options, tipoff)
from hba.features.team import add_elo, build_team_games

g_all = require(games)
sched = schedule()
options = team_options()
qp = st.query_params.get("team")
team = st.selectbox("Team", options, index=options.index(qp) if qp in options else 0, format_func=team_name)
st.query_params["team"] = team
st.title(team_name(team))

season = sched["season"].max() if sched is not None else g_all["season"].max()
today = service.today()

# ---------------------------------------------------------------- record & form
if sched is not None:
    mine = sched[((sched["home"] == team) | (sched["away"] == team)) & (sched["season"] == season)].copy()
    mine["is_home"] = mine["home"] == team
    mine["opp"] = mine["away"].where(mine["is_home"], mine["home"])
    mine["for"] = mine["home_pts"].where(mine["is_home"], mine["away_pts"])
    mine["against"] = mine["away_pts"].where(mine["is_home"], mine["home_pts"])
    played = mine[mine["completed"]].sort_values("game_date")
    played["won"] = played["for"] > played["against"]

    def record(frame):
        return f"{int(frame['won'].sum())}–{int((~frame['won']).sum())}"

    m = st.columns(5)
    m[0].metric(f"Record {season}", record(played))
    m[1].metric("Last 10", record(played.tail(10)))
    m[2].metric("Home / away", f"{record(played[played['is_home']])} / {record(played[~played['is_home']])}")
    m[3].metric("Points scored per game", f"{played['for'].mean():.1f}")
    m[4].metric("Points allowed per game", f"{played['against'].mean():.1f}")

# ---------------------------------------------------------------- rating over time
elo = add_elo(build_team_games(g_all))
long = pd.concat([
    elo[["game_date", "season", "home", "elo_home"]].rename(columns={"home": "team", "elo_home": "elo"}),
    elo[["game_date", "season", "away", "elo_away"]].rename(columns={"away": "team", "elo_away": "elo"}),
])
latest = long.sort_values("game_date").groupby("team").tail(1).sort_values("elo", ascending=False)
rank = list(latest["team"]).index(team) + 1 if team in set(latest["team"]) else None
traj = long[(long["team"] == team) & (long["season"] == season)]

c1, c2 = st.columns([1, 2])
with c1:
    st.subheader("Team rating")
    if rank:
        st.metric("Elo rating", f"{latest.set_index('team').loc[team, 'elo']:.0f}", help="1500 is average. Wins raise "
                  "it, losses lower it, more so against strong teams.")
        st.caption(f"{rank}{'st' if rank == 1 else 'nd' if rank == 2 else 'rd' if rank == 3 else 'th'} of 30 teams")
with c2:
    chart = alt.Chart(traj).mark_line(color=BLUE, strokeWidth=2).encode(
        x=alt.X("game_date:T", title=None, axis=alt.Axis(format="%b %d")), y=alt.Y("elo:Q", title="Elo rating", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("game_date:T", title="Before game on"), alt.Tooltip("elo:Q", title="Rating", format=".0f")])
    avg = alt.Chart(pd.DataFrame({"y": [1500]})).mark_rule(color="#9c9c9c", strokeDash=[4, 4]).encode(y="y:Q")
    st.altair_chart(style(chart + avg, height=200), width="stretch")

# ---------------------------------------------------------------- upcoming
if sched is not None:
    st.subheader("Next games")
    nxt = mine[~mine["completed"] & (mine["game_date"] >= today)
               & ~mine["status"].str.contains("Postponed|Canceled", na=False)].sort_values("game_date").head(5)
    rows = []
    with st.spinner("Predicting…"):
        for r in nxt.itertuples():
            day = day_predictions(r.game_date)
            pr = day[day["game_id"] == r.game_id]
            p_win = None
            if len(pr):
                p_home = pr["p_home_win"].iloc[0]
                p_win = p_home if r.is_home else 1 - p_home
            rows.append({"game_id": r.game_id, "Date": r.game_date, "Time": tipoff(r._asdict()),
                         "Opponent": ("vs " if r.is_home else "@ ") + team_name(r.opp), "Chance to win": None if p_win is None else round(p_win * 100)})
    if rows:
        nt = pd.DataFrame(rows)
        sel = st.dataframe(nt, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                           column_config={"game_id": None, "Date": st.column_config.DateColumn(format="ddd D MMM"),
                                          "Chance to win": st.column_config.ProgressColumn(
                                              format="%d%%", min_value=0, max_value=100, color="#257de0")})
        st.caption("Click a row to open the game.")
        if sel.selection.rows:
            st.switch_page("views/game.py", query_params={"game": nt.iloc[sel.selection.rows[0]]["game_id"]})
    else:
        st.caption("No upcoming games scheduled.")

    st.subheader("Recent results")
    recent = played.tail(10).iloc[::-1]
    st.dataframe(pd.DataFrame({
        "Date": recent["game_date"], "Opponent": [("vs " if h else "@ ") + team_name(o) for h, o in
                                                  zip(recent["is_home"], recent["opp"])],
        "Result": ["W" if w else "L" for w in recent["won"]],
        "Score": [f"{f:.0f}–{a:.0f}" for f, a in zip(recent["for"], recent["against"])],
    }), hide_index=True, width="stretch", column_config={"Date": st.column_config.DateColumn(format="ddd D MMM")})

# ---------------------------------------------------------------- roster
st.subheader("Roster")
ro = rosters()
season_logs = g_all[g_all["season"] == season]
if ro is not None:
    roster = ro[ro["team"] == team][["player_id", "player_name", "position"]]
else:
    latest_team = g_all.sort_values("game_date").groupby("player_id").tail(1)
    roster = latest_team[latest_team["team"] == team][["player_id", "player_name"]].assign(position="")
avgs = season_logs.groupby("player_id").agg(Games=("game_id", "size"), MIN=("minutes", "mean"), PTS=("pts", "mean"),
                                            REB=("reb", "mean"), AST=("ast", "mean"), **{"3PM": ("fg3m", "mean")})
inj = injuries().dropna(subset=["player_id"]).astype({"player_id": int}).set_index("player_id")
table = roster.merge(avgs, left_on="player_id", right_index=True, how="left").fillna({"Games": 0})
table["Status"] = table["player_id"].map(lambda p: f"{inj.loc[p, 'status']}: {inj.loc[p, 'injury']}"
                                         if p in inj.index else "")
table = table.sort_values(["MIN"], ascending=False).rename(columns={"player_name": "Player", "position": "Pos"})
sel = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                   column_config={"player_id": None, "Games": st.column_config.NumberColumn(format="%d"),
                                  **{c: st.column_config.NumberColumn(format="%.1f")
                                     for c in ("MIN", "PTS", "REB", "AST", "3PM")}})
st.caption(f"Season averages, {season}. Click a player to open their page.")
if sel.selection.rows:
    st.switch_page("views/players.py", query_params={"player": str(table.iloc[sel.selection.rows[0]]["player_id"])})
