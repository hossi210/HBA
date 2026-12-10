"""One game: who's out, win probability, projected score, every player's projection."""

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import (BLUE, ORANGE, bundle, games, injuries, matchup, prob_bar, ranges_table, require,
                                  rosters, schedule, style, team_name, tipoff)
from hba.upcoming import current_rotation

require(games)
require(bundle, "games")
require(bundle, "players")
sched = schedule()
game_id = st.query_params.get("game")
if sched is None or game_id is None or game_id not in set(sched["game_id"]):
    st.title("Game")
    st.info("Pick a game from the Games page.", icon=":material/info:")
    st.page_link("views/today.py", label="Go to Games", icon=":material/scoreboard:")
    st.stop()

g = sched[sched["game_id"] == game_id].iloc[0]
home, away, date, done = g["home"], g["away"], g["game_date"], bool(g["completed"])
st.page_link("views/today.py", label=f"Back to {date:%A %d %B}", icon=":material/arrow_back:",
             query_params={"date": f"{date:%Y-%m-%d}"})
st.title(f"{team_name(away)} @ {team_name(home)}")
st.caption(" · ".join(x for x in (f"{date:%A %d %B %Y}", tipoff(g), g["venue"], g["note"]) if isinstance(x, str) and x))

all_games = games()
history = all_games[all_games["game_date"] < date]
use_rosters = rosters() if not done and date >= service.today() else None

# ---------------------------------------------------------------- who's out
if done:
    out = service.actual_absentees(history, all_games, g)
    report = None
else:
    out, report = service.availability_for_game(g, injuries(), service.load_overrides())

# ---------------------------------------------------------------- prediction
with st.spinner("Projecting…"):
    pred = matchup(home, away, date, out, history_before=date)
    full = matchup(home, away, date, (), history_before=date) if out and not done else pred
p, ctx, p_full = pred.game, pred.context, full.game

st.subheader("Prediction" if not done else "What we predicted before tip-off")
if done:
    st.markdown(f"**Final: {team_name(away, True)} {g['away_pts']:.0f} – {g['home_pts']:.0f} {team_name(home, True)}**")


def delta(now, before, fmt):
    return fmt.format(now - before) + " vs full strength" if out and not done and abs(now - before) > 1e-9 else None


m = st.columns(3)
m[0].metric(f"{team_name(home, True)} chance to win", f"{p.p_home_win:.0%}",
            delta(p.p_home_win * 100, p_full.p_home_win * 100, "{:+.0f} pts"))
m[1].metric(f"Projected score ({team_name(away, True)} – {team_name(home, True)})",
            f"{p.pred_away_pts:.0f} – {p.pred_home_pts:.0f}")
m[2].metric(f"Projected margin ({team_name(home, True)})", f"{p.pred_margin:+.1f}",
            delta(p.pred_margin, p_full.pred_margin, "{:+.1f}"))
st.altair_chart(prob_bar(home, away, p.p_home_win), width="stretch")


# ---------------------------------------------------------------- availability
name_of = dict(zip(all_games["player_id"], all_games["player_name"]))
if report is not None:
    name_of |= report.set_index("player_id")["player_name"].to_dict()


def names(ids) -> str:
    return ", ".join(sorted(name_of.get(p, str(p)) for p in ids)) or "nobody"


if done:
    st.markdown(f"**Didn't play:** {names(out)}")
else:
    doubtful = set(report.loc[~report["default_out"], "player_id"].astype(int)) - out if report is not None else set()
    st.markdown(f"**Out:** {names(out)}" + (f"  \n**Uncertain (counted as playing):** {names(doubtful)}"
                                             if doubtful else ""))
    with st.expander("Change who's playing", icon=":material/edit:"):
        st.caption("Starts from ESPN's injury report: Out and Doubtful players sit. Tick or untick; your changes "
                   "are saved for this game and the prediction updates.")
        reported = report.set_index("player_id")
        edited_out = set()
        for side, col in zip((away, home), st.columns(2)):
            rot = current_rotation(history, side, use_rosters)
            ids = list(dict.fromkeys([*rot["player_id"], *reported.index[reported["team"] == side]]))
            table = pd.DataFrame({
                "player_id": ids,
                "Player": [name_of.get(p, str(p)) for p in ids],
                "Report": [reported.loc[p, "status"] if p in reported.index else "" for p in ids],
                "Out": [p in out for p in ids],
            }).sort_values(["Out", "Report", "Player"], ascending=[False, False, True])
            col.markdown(f"**{team_name(side)}**")
            res = col.data_editor(table, hide_index=True, width="stretch", key=f"out_{game_id}_{side}",
                                  height=35 * (len(table) + 1) + 3, disabled=["Player", "Report"],
                                  column_config={"player_id": None,
                                                 "Out": st.column_config.CheckboxColumn("Out", width="small")})
            edited_out |= set(res.loc[res["Out"], "player_id"])
        if edited_out != out:
            default_out = {int(p) for p in report.loc[report["default_out"], "player_id"]}
            service.save_override(game_id, out=edited_out - default_out, playing=default_out - edited_out)
            st.rerun()
        notes = report[report["note"].fillna("") != ""]
        for r in notes.itertuples():
            back = f", expected back {r.return_date:%d %b}" if pd.notna(r.return_date) else ""
            st.caption(f"**{r.player_name}** ({r.status}{back}): {r.note}")

with st.expander("Why: the numbers behind it"):
    rows = {
        "Team rating (Elo)": ("elo_home", "elo_away", "{:.0f}"),
        "Record, last 10 games": ("home_win_last_10", "away_win_last_10", "{:.0%}"),
        "Average margin, last 10": ("home_margin_last_10", "away_margin_last_10", "{:+.1f}"),
        "Season win %": ("home_win_pct_season", "away_win_pct_season", "{:.0%}"),
        "Points scored per game, last 10": ("home_pts_for_last_10", "away_pts_for_last_10", "{:.1f}"),
        "Points allowed per game, last 10": ("home_pts_against_last_10", "away_pts_against_last_10", "{:.1f}"),
        "Days of rest": ("home_rest_days", "away_rest_days", "{:.0f}"),
        "Points per game of missing players": ("home_missing_pts", "away_missing_pts", "{:.1f}"),
    }
    table = pd.DataFrame(
        {team_name(home): [f.format(ctx[h]) if pd.notna(ctx[h]) else "–" for h, _, f in rows.values()],
         team_name(away): [f.format(ctx[a]) if pd.notna(ctx[a]) else "–" for _, a, f in rows.values()]},
        index=list(rows))
    st.dataframe(table, width="stretch")
    st.caption("Elo is a running team rating: winning raises it, losing lowers it, more so against strong "
               "opponents. 1500 is average.")

# ---------------------------------------------------------------- players
st.subheader("Players")
st.caption("Each cell: projection, then the range the result should land in about 8 times out of 10.")
players = pred.players
if players.empty:
    st.info("Not enough games yet to project these players.")
    st.stop()

actual = all_games[all_games["game_id"] == game_id].set_index("player_id") if done else None
base = full.players.set_index("player_id") if out and not done else None

for side in (away, home):
    t = players[players["team"] == side].sort_values("pts", ascending=False)
    extra = {}
    if base is not None:
        extra["Min change"] = (t["minutes"] - t["player_id"].map(base["minutes"])).round(1).to_numpy()
        extra["Pts change"] = (t["pts"] - t["player_id"].map(base["pts"])).round(1).to_numpy()
    if actual is not None:
        extra["Actual PTS"] = t["player_id"].map(actual["pts"]).to_numpy()
        extra["Actual REB"] = t["player_id"].map(actual["reb"]).to_numpy()
        extra["Actual AST"] = t["player_id"].map(actual["ast"]).to_numpy()
    table, config = ranges_table(t, extra)
    for c in ("Min change", "Pts change"):
        config[c] = st.column_config.NumberColumn(format="%+.1f", help="Change caused by tonight's absences")
    st.markdown(f"**{team_name(side)}**")
    st.dataframe(table, hide_index=True, width="stretch", column_config=config)

if actual is not None:
    proj = players.set_index("player_id")
    both = proj.join(actual[["pts"]].rename(columns={"pts": "actual"}), how="inner")
    inside = ((both["actual"] >= both["pts_lo"]) & (both["actual"] <= both["pts_hi"])).mean()
    st.caption(f"Points landed inside the range for {inside:.0%} of players who played "
               f"(about 80% is the target). Players with no projection had too few prior games.")

# Points chart for everyone in the game.
chart_df = players.assign(team_name=players["team"].map(lambda t: team_name(t, True)))
base_c = alt.Chart(chart_df).encode(
    y=alt.Y("player_name:N", sort=alt.EncodingSortField("pts", order="descending"), title=None,
            axis=alt.Axis(labelOverlap=False)),
    color=alt.Color("team_name:N", title=None,
                    scale=alt.Scale(domain=[team_name(home, True), team_name(away, True)], range=[BLUE, ORANGE])),
    tooltip=[alt.Tooltip("player_name:N", title="Player"), alt.Tooltip("team_name:N", title="Team"),
             alt.Tooltip("pts:Q", title="Projected points", format=".1f"),
             alt.Tooltip("pts_lo:Q", title="Low end", format=".0f"),
             alt.Tooltip("pts_hi:Q", title="High end", format=".0f")])
chart = (base_c.mark_rule(strokeWidth=3, opacity=0.45).encode(x=alt.X("pts_lo:Q", title="Projected points"),
                                                              x2="pts_hi:Q")
         + base_c.mark_circle(size=90, opacity=1, stroke="white", strokeWidth=2).encode(x="pts:Q"))
with st.expander("Points chart"):
    st.altair_chart(style(chart, height=max(240, 24 * len(chart_df))), width="stretch")
