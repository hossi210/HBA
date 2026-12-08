"""Modules B & C — one player's projection, history, splits and track record."""

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import (BAND, BLUE, MUTED, ORANGE, STATS, bundle, games, report, require, style,
                                  team_options)
from hba.upcoming import current_rotation, default_date

st.title("Players")

g_df = require(games)
latest = g_df.sort_values("game_date").groupby("player_id").tail(1).sort_values("player_name")
options = dict(zip(latest["player_id"], latest["player_name"] + " (" + latest["team"] + ")"))
# Start on the most recent season's top scorer rather than an empty page.
recent = g_df[g_df["season"] == g_df["season"].max()]
top_scorer = recent.groupby("player_id")["pts"].mean().idxmax()
ids = list(options)
player_id = st.selectbox("Player", ids, format_func=options.get, index=ids.index(top_scorer),
                         help="Type to search.")

log = g_df[g_df["player_id"] == player_id].sort_values("game_date").reset_index(drop=True)
team = log["team"].iloc[-1]
st.caption(f"{team} · {len(log)} games in the data · last played {log['game_date'].iloc[-1]:%d %b %Y}")

# ------------------------------------------------------------ recent averages
st.subheader("Recent form")
season_now = log["season"].iloc[-1]
form_stats = ["pts", "reb", "ast", "fg3m", "minutes"]
form = pd.DataFrame(
    {f"Last {n}": log[form_stats].tail(n).mean() for n in (5, 10, 20)}
    | {f"Season {season_now}": log[log["season"] == season_now][form_stats].mean()}
).T.rename(columns=STATS)
st.dataframe(form, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.1f") for c in form.columns})

stat = st.segmented_control("Stat", list(STATS), format_func=STATS.get, default="pts")
stat = stat or "pts"
label = STATS[stat]

tab_next, tab_log, tab_splits, tab_track = st.tabs(
    ["Next game", "Game log", "Splits", "Predicted vs actual"])

# ------------------------------------------------------------ next game
with tab_next:
    player_bundle = require(bundle, "players")
    teams = [t for t in team_options(g_df) if t != team]
    c1, c2, c3 = st.columns(3)
    opp = c1.selectbox("Opponent", teams)
    venue = c2.radio("Venue", ["Home", "Away"], horizontal=True)
    date = pd.Timestamp(c3.date_input("Date", default_date(g_df)))
    mates = current_rotation(g_df, team)
    mates = mates[mates["player_id"] != player_id]
    mate_names = dict(zip(mates["player_id"], mates["player_name"]))
    out = st.multiselect("Teammates ruled out", list(mate_names), format_func=mate_names.get,
                         help="Missing teammates free up minutes and shots.")
    p = service.predict_player(g_df, player_bundle, player_id, opp, venue == "Home", date, out)
    if p is None:
        st.info("Not enough games yet for a projection (needs 5).")
    else:
        st.markdown(f"**{'vs' if venue == 'Home' else '@'} {opp}** · {date:%d %b %Y} · "
                    f"projected **{p['minutes']:.1f} minutes**")
        cols = st.columns(4)
        last10 = log.tail(10)
        rows = []
        for col, s in zip(cols, ("pts", "reb", "ast", "fg3m")):
            col.metric(STATS[s], f"{p[s]:.1f}", f"{p[s] - last10[s].mean():+.1f} vs last 10")
            col.caption(f"80% range {p[s + '_lo']:.0f}–{p[s + '_hi']:.0f}")
            rows.append({"stat": STATS[s], "projection": p[s], "lo": p[s + "_lo"], "hi": p[s + "_hi"],
                         "last 10 avg": last10[s].mean()})
        # Unusually high or low vs normal output: compare to the player's own spread.
        spread = log[stat].tail(20).std()
        if stat in ("pts", "reb", "ast", "fg3m") and spread and spread > 0:
            z = (p[stat] - log[stat].tail(20).mean()) / spread
            verdict = ("unusually high" if z > 0.5 else "unusually low" if z < -0.5 else "about normal")
            st.caption(f"{label}: projection is **{verdict}** for this player "
                       f"({z:+.1f} standard deviations from their last-20 average).")
        df = pd.DataFrame(rows)
        base = alt.Chart(df).encode(y=alt.Y("stat:N", title=None, sort=None))
        chart = (
            base.mark_rule(strokeWidth=10, color=BAND, strokeCap="round").encode(
                x=alt.X("lo:Q", title="Projection, 80% range, and last-10 average"), x2="hi:Q",
                tooltip=[alt.Tooltip("lo:Q", title="Range low", format=".0f"),
                         alt.Tooltip("hi:Q", title="Range high", format=".0f")])
            + base.mark_tick(color=ORANGE, thickness=3, size=22).encode(
                x="last 10 avg:Q", tooltip=[alt.Tooltip("last 10 avg:Q", format=".1f")])
            + base.mark_circle(color=BLUE, size=110, opacity=1, stroke="white", strokeWidth=2).encode(
                x="projection:Q", tooltip=[alt.Tooltip("projection:Q", title="Projection", format=".1f")])
        )
        st.altair_chart(style(chart, height=200), width="stretch")
        st.caption("Blue dot: projection · light bar: 80% range · orange tick: last-10 average")

# ------------------------------------------------------------ game log
with tab_log:
    c1, c2 = st.columns([2, 1])
    seasons = sorted(log["season"].unique())
    pick = c1.multiselect("Seasons", seasons, default=seasons[-1:])
    window = c2.radio("Rolling average", [5, 10, 20], index=1, horizontal=True)
    view = log.copy()
    view["avg"] = view[stat].rolling(window, min_periods=1).mean()  # rolled on full history, then filtered
    view = view[view["season"].isin(pick)]
    view["venue"] = view["is_home"].map({1: "Home", 0: "Away"})
    hover = alt.selection_point(fields=["game_date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(view).encode(x=alt.X("game_date:T", title=None))
    tooltip = [alt.Tooltip("game_date:T", title="Date"), alt.Tooltip("opponent:N", title="Opponent"),
               alt.Tooltip("venue:N", title="Venue"), alt.Tooltip(f"{stat}:Q", title=label),
               alt.Tooltip("avg:Q", title=f"{window}-game avg", format=".1f"),
               alt.Tooltip("minutes:Q", title="Minutes", format=".1f")]
    chart = (
        base.mark_circle(color=MUTED, size=36, opacity=0.6).encode(y=alt.Y(f"{stat}:Q", title=label))
        + base.mark_line(color=BLUE, strokeWidth=2).encode(y="avg:Q")
        + base.mark_rule(color=MUTED, strokeWidth=1).encode(
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)), tooltip=tooltip).add_params(hover)
    )
    st.altair_chart(style(chart, height=320), width="stretch")
    st.caption(f"Grey dots: single games · blue line: {window}-game rolling average")
    show = view[["game_date", "opponent", "venue", "minutes", "pts", "reb", "ast", "fg3m"]].iloc[::-1]
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"game_date": st.column_config.DateColumn("Date"),
                                "minutes": st.column_config.NumberColumn("MIN", format="%.1f")})

# ------------------------------------------------------------ splits
with tab_splits:
    stats = ["minutes", "pts", "reb", "ast", "fg3m"]
    named = {s: STATS[s] for s in stats}

    def summary(frame, by):
        out = frame.groupby(by)[stats].mean().round(1).rename(columns=named)
        out.insert(0, "Games", frame.groupby(by).size())
        return out

    split_log = log.assign(Venue=log["is_home"].map({1: "Home", 0: "Away"}))
    rest = split_log["game_date"].diff().dt.days
    split_log["Rest"] = pd.cut(rest, [-1, 1, 2, 99], labels=["Back-to-back", "1 day", "2+ days"])

    c1, c2 = st.columns(2)
    c1.markdown("**Home vs away**")
    c1.dataframe(summary(split_log, "Venue"), width="stretch")
    c2.markdown("**By rest**")
    c2.dataframe(summary(split_log.dropna(subset=["Rest"]), "Rest"), width="stretch")
    st.markdown("**By season**")
    st.dataframe(summary(split_log, "season"), width="stretch")
    st.markdown(f"**Against each opponent** (sorted by {label.lower()})")
    vs = summary(split_log, "opponent").sort_values(label, ascending=False)
    st.dataframe(vs, width="stretch")

# ------------------------------------------------------------ predicted vs actual
with tab_track:
    preds = report(f"{stat}/test_predictions.csv")
    summary_df = report("player_summary.csv")
    if preds is None or summary_df is None:
        st.info("Run `hba train` to generate test-season predictions.")
    else:
        best = summary_df.set_index("target").loc[stat, "best_model"]
        mine = preds[preds["player_id"] == player_id].sort_values("game_date")
        if mine.empty:
            st.info("No test-season games for this player.")
        else:
            inside = ((mine[stat] >= mine[f"lo_{best}"]) & (mine[stat] <= mine[f"hi_{best}"])).mean()
            mae = (mine[stat] - mine[f"pred_{best}"]).abs().mean()
            base_mae = (mine[stat] - mine["pred_baseline_last5"]).abs().mean()
            c = st.columns(3)
            c[0].metric("Average miss (MAE)", f"{mae:.2f}")
            c[1].metric("Baseline average miss", f"{base_mae:.2f}", f"{mae - base_mae:+.2f}",
                        delta_color="inverse")
            c[2].metric("Inside 80% range", f"{inside:.0%}")
            long = pd.concat([
                mine[["game_date", "opponent", stat]].rename(columns={stat: "value"}).assign(series="Actual"),
                mine[["game_date", "opponent", f"pred_{best}"]].rename(columns={f"pred_{best}": "value"})
                .assign(series="Predicted"),
            ])
            band = alt.Chart(mine).mark_area(color=BAND, opacity=0.45).encode(
                x=alt.X("game_date:T", title=None), y=alt.Y(f"lo_{best}:Q", title=label), y2=f"hi_{best}:Q")
            lines = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
                x="game_date:T", y="value:Q",
                color=alt.Color("series:N", scale=alt.Scale(domain=["Actual", "Predicted"], range=[BLUE, ORANGE])),
                tooltip=[alt.Tooltip("game_date:T", title="Date"), alt.Tooltip("opponent:N", title="Opponent"),
                         alt.Tooltip("series:N", title="Series"), alt.Tooltip("value:Q", title=label, format=".1f")])
            st.altair_chart(style(band + lines, height=320), width="stretch")
            st.caption(f"Test season, model: {best}. Shaded band: 80% range.")
