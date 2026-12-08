"""Module A — predict an upcoming game: win probability, score, both rosters."""

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import BLUE, ORANGE, bundle, games, require, style, team_options
from hba.upcoming import current_rotation, default_date

st.title("Game predictions")

g_df = require(games)
game_bundle = require(bundle, "games")
player_bundle = require(bundle, "players")
teams = team_options(g_df)

c1, c2, c3 = st.columns([1, 1, 1])
home = c1.selectbox("Home team", teams, index=0)
away = c2.selectbox("Away team", [t for t in teams if t != home], index=0)
date = pd.Timestamp(c3.date_input("Game date", default_date(g_df)))

rotation = pd.concat([current_rotation(g_df, home), current_rotation(g_df, away)])
labels = {r.player_id: f"{r.player_name} ({r.team})" for r in rotation.itertuples()}
out = st.multiselect("Ruled out (injured / resting)", list(labels), format_func=labels.get,
                     help="Removed from the projections. Their absence shifts teammates' minutes and "
                          "shots, and the win probability.")

with st.spinner("Projecting…"):
    pred = service.predict_matchup(g_df, game_bundle, player_bundle, home, away, date, out=out)
    # Full-strength version, to show what the absences change.
    full = service.predict_matchup(g_df, game_bundle, player_bundle, home, away, date) if out else pred
g, ctx, g_full = pred.game, pred.context, full.game

st.subheader(f"{away} @ {home} · {date:%a %d %b %Y}")

# Headline numbers first; the bar below shows the same split visually.
def delta(now, before, fmt):
    return fmt.format(now - before) + " vs full strength" if out else None


m = st.columns(4)
m[0].metric(f"{home} win probability", f"{g.p_home_win:.0%}",
            delta(g.p_home_win * 100, g_full.p_home_win * 100, "{:+.0f} pts"))
m[1].metric(f"{away} win probability", f"{g.p_away_win:.0%}",
            delta(g.p_away_win * 100, g_full.p_away_win * 100, "{:+.0f} pts"))
m[2].metric("Projected score", f"{g.pred_home_pts:.0f} – {g.pred_away_pts:.0f}")
m[3].metric(f"Projected margin ({home})", f"{g.pred_margin:+.1f}", delta(g.pred_margin, g_full.pred_margin, "{:+.1f}"))

split = pd.DataFrame({
    "team": [home, away],
    "side": ["Home", "Away"],
    "p": [g.p_home_win, g.p_away_win],
    "start": [0.0, g.p_home_win],
})
split["end"] = split["start"] + split["p"]
split["label"] = split["team"] + " " + (split["p"] * 100).round().astype(int).astype(str) + "%"
bar = alt.Chart(split).encode(
    x=alt.X("start:Q", axis=None, scale=alt.Scale(domain=[0, 1])), x2="end:Q",
    tooltip=[alt.Tooltip("team:N", title="Team"), alt.Tooltip("p:Q", title="Win probability", format=".1%")],
)
bars = bar.mark_bar(height=34, cornerRadius=4, stroke="white", strokeWidth=2).encode(
    color=alt.Color("side:N", scale=alt.Scale(domain=["Home", "Away"], range=[BLUE, ORANGE]), legend=None))
text = alt.Chart(split).mark_text(color="white", fontWeight="bold", fontSize=13).encode(
    x=alt.X("mid:Q", scale=alt.Scale(domain=[0, 1])), text="label:N").transform_calculate(
    mid="(datum.start + datum.end) / 2")
st.altair_chart(style(bars + text, height=50), width="stretch")
st.caption(f"Elo alone gives {home} {g.elo_p_home:.0%}. The headline number is the logistic model, which "
           "adds recent form, season record, rest and who is missing.")

with st.expander("Why: the pre-game numbers behind this prediction"):
    rows = {
        "Elo rating": ("elo_home", "elo_away", "{:.0f}"),
        "Last-10 record (win %)": ("home_win_last_10", "away_win_last_10", "{:.0%}"),
        "Last-10 avg margin": ("home_margin_last_10", "away_margin_last_10", "{:+.1f}"),
        "Season win %": ("home_win_pct_season", "away_win_pct_season", "{:.0%}"),
        "Season avg margin": ("home_margin_season", "away_margin_season", "{:+.1f}"),
        "Last-10 points scored": ("home_pts_for_last_10", "away_pts_for_last_10", "{:.1f}"),
        "Last-10 points allowed": ("home_pts_against_last_10", "away_pts_against_last_10", "{:.1f}"),
        "Rest days": ("home_rest_days", "away_rest_days", "{:.0f}"),
        "Rotation players missing": ("home_missing_players", "away_missing_players", "{:.0f}"),
        "Their usual points (last 10)": ("home_missing_pts", "away_missing_pts", "{:.1f}"),
    }
    table = pd.DataFrame(
        {home: [f.format(ctx[h]) if pd.notna(ctx[h]) else "–" for h, _, f in rows.values()],
         away: [f.format(ctx[a]) if pd.notna(ctx[a]) else "–" for _, a, f in rows.values()]},
        index=list(rows))
    st.dataframe(table, width="stretch")

st.subheader("Player projections")
st.caption("Projection with 80% range: across many games, about 8 in 10 results should land inside it.")

players = pred.players
if players.empty:
    st.info("No rotation players with enough history.")
    st.stop()

# Points range chart for both teams: dot = projection, bar = 80% range.
pts = players.assign(player=players["player_name"]).sort_values("pts", ascending=False)
base = alt.Chart(pts).encode(
    y=alt.Y("player:N", sort=alt.EncodingSortField("pts", order="descending"), title=None,
            axis=alt.Axis(labelOverlap=False)),
    color=alt.Color("team:N", scale=alt.Scale(domain=[home, away], range=[BLUE, ORANGE])),
    tooltip=[alt.Tooltip("player:N", title="Player"), alt.Tooltip("team:N", title="Team"),
             alt.Tooltip("pts:Q", title="Projected points", format=".1f"),
             alt.Tooltip("pts_lo:Q", title="Range low", format=".0f"),
             alt.Tooltip("pts_hi:Q", title="Range high", format=".0f"),
             alt.Tooltip("minutes:Q", title="Projected minutes", format=".1f")],
)
ranges = base.mark_rule(strokeWidth=3, opacity=0.45).encode(x=alt.X("pts_lo:Q", title="Points"), x2="pts_hi:Q")
dots = base.mark_circle(size=90, opacity=1, stroke="white", strokeWidth=2).encode(x="pts:Q")
st.altair_chart(style(ranges + dots, height=max(220, 26 * len(pts))), width="stretch")

cols = {"player_name": st.column_config.TextColumn("Player"),
        "minutes": st.column_config.NumberColumn("MIN", format="%.1f")}
for s, label in (("pts", "PTS"), ("reb", "REB"), ("ast", "AST"), ("fg3m", "3PM")):
    cols[s] = st.column_config.NumberColumn(label, format="%.1f")
    cols[f"{s}_range"] = st.column_config.TextColumn(f"{label} range")

if out:
    base = full.players.set_index("player_id")[["minutes", "pts"]]
    players = players.assign(
        min_change=players["minutes"] - players["player_id"].map(base["minutes"]),
        pts_change=players["pts"] - players["player_id"].map(base["pts"]))
    cols["min_change"] = st.column_config.NumberColumn("MIN Δ", format="%+.1f",
                                                       help="Change vs full strength")
    cols["pts_change"] = st.column_config.NumberColumn("PTS Δ", format="%+.1f",
                                                       help="Change vs full strength")
    st.caption("Δ columns: change against the full-strength projection, so you can see who absorbs the "
               "missing minutes and shots.")

for team, col in zip((home, away), st.columns(2)):
    t = players[players["team"] == team].sort_values("pts", ascending=False).copy()
    for s in ("pts", "reb", "ast", "fg3m"):
        t[f"{s}_range"] = t[f"{s}_lo"].round().astype(int).astype(str) + "–" + t[f"{s}_hi"].round().astype(int).astype(str)
    col.markdown(f"**{team}** {'(home)' if team == home else '(away)'}")
    col.dataframe(t[list(cols)], column_config=cols, hide_index=True, width="stretch")
