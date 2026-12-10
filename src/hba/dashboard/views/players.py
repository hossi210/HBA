"""Modules B & C — one player's projection, history, splits and track record."""

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import (BAND, BLUE, MODEL_NAMES, MUTED, ORANGE, STATS, bundle, games, injuries, report,
                                  require, rosters, schedule, style, team_name, team_options)
from hba.upcoming import current_rotation, default_date

g_df = require(games)
ro = rosters()
# Today's players only: everyone on a current roster (falls back to everyone in the data).
if ro is not None:
    pool = ro[["player_id", "player_name", "team"]].drop_duplicates("player_id")
else:
    pool = g_df.sort_values("game_date").groupby("player_id").tail(1)[["player_id", "player_name", "team"]]
pool = pool.sort_values("player_name")
options = {int(r.player_id): f"{r.player_name} · {team_name(r.team)}" for r in pool.itertuples()}
ids = list(options)

season_logs = g_df[g_df["season"] == g_df["season"].max()]
qp = st.query_params.get("player")
if qp and qp.isdigit() and int(qp) in options:
    default = int(qp)
else:  # start on this season's top scorer rather than an empty page
    in_pool = season_logs[season_logs["player_id"].isin(ids)]
    default = int(in_pool.groupby("player_id")["pts"].mean().idxmax()) if len(in_pool) else ids[0]
player_id = st.selectbox("Player", ids, format_func=options.get, index=ids.index(default),
                         help="Type a name to search.")
st.query_params["player"] = str(player_id)

name = options[player_id].split(" · ")[0]
team = pool.set_index("player_id").loc[player_id, "team"]
st.title(name)
log = g_df[g_df["player_id"] == player_id].sort_values("game_date").reset_index(drop=True)
inj = injuries().dropna(subset=["player_id"]).astype({"player_id": int}).set_index("player_id")
status = (f" · :red[{inj.loc[player_id, 'status']}: {inj.loc[player_id, 'injury']}]"
          if player_id in inj.index else "")
if log.empty:
    st.caption(f"{team_name(team)}{status}")
    st.info("No games played yet in the data.")
    st.stop()
st.caption(f"{team_name(team)} · {len(log)} games in the data · last played {log['game_date'].iloc[-1]:%d %b %Y}"
           + status)
if player_id in inj.index and isinstance(inj.loc[player_id, "note"], str):
    st.caption(inj.loc[player_id, "note"])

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
    ["Next game", "Game log", "Splits", "Track record"])

# ------------------------------------------------------------ next game
with tab_next:
    player_bundle = require(bundle, "players")
    sched = schedule()
    nxt = None
    if sched is not None:
        upcoming = sched[((sched["home"] == team) | (sched["away"] == team)) & ~sched["completed"]
                         & (sched["game_date"] >= service.today())
                         & ~sched["status"].str.contains("Postponed|Canceled", na=False)].sort_values("game_date")
        nxt = upcoming.iloc[0] if len(upcoming) else None
    opponents = [t for t in team_options() if t != team]
    pick_own = st.toggle("Choose a different matchup", value=nxt is None)
    if nxt is not None and not pick_own:
        is_home = nxt["home"] == team
        opp, date = (nxt["away"] if is_home else nxt["home"]), nxt["game_date"]
        venue = "Home" if is_home else "Away"
    else:
        c1, c2, c3 = st.columns(3)
        opp = c1.selectbox("Opponent", opponents, format_func=team_name)
        venue = c2.radio("Venue", ["Home", "Away"], horizontal=True)
        date = pd.Timestamp(c3.date_input("Date", default_date(g_df)))
    mates = current_rotation(g_df, team, ro)
    mates = mates[mates["player_id"] != player_id]
    mate_names = dict(zip(mates["player_id"], mates["player_name"]))
    reported = {p for p in mate_names if p in inj.index and service.is_reported_out(inj.loc[p, "status"])}
    out = st.multiselect("Teammates out", list(mate_names), default=sorted(reported), format_func=mate_names.get,
                         help="Starts from the injury report. Missing teammates free up minutes and shots.")
    p = service.predict_player(g_df, player_bundle, player_id, opp, venue == "Home", date, out, ro)
    if p is None:
        st.info("Not enough games yet for a projection (needs 5).")
    else:
        st.markdown(f"**{'vs' if venue == 'Home' else '@'} {team_name(opp)}** · {date:%A %d %b} · "
                    f"projected **{p['minutes']:.0f} minutes**")
        if player_id in inj.index and service.is_reported_out(inj.loc[player_id, "status"]):
            st.warning(f"{name} is listed **{inj.loc[player_id, 'status']}** on the injury report. "
                       "This is what to expect if they do play.", icon=":material/personal_injury:")
        cols = st.columns(4)
        last10 = log.tail(10)
        rows = []
        for col, s in zip(cols, ("pts", "reb", "ast", "fg3m")):
            col.metric(STATS[s], f"{p[s]:.1f}", f"{p[s] - last10[s].mean():+.1f} vs last 10")
            col.caption(f"Likely range {p[s + '_lo']:.0f}–{p[s + '_hi']:.0f}")
            rows.append({"stat": STATS[s], "projection": p[s], "lo": p[s + "_lo"], "hi": p[s + "_hi"],
                         "last 10 avg": last10[s].mean()})
        # Unusually high or low vs normal output: compare to the player's own spread.
        spread = log[stat].tail(20).std()
        if stat in ("pts", "reb", "ast", "fg3m") and spread and spread > 0:
            z = (p[stat] - log[stat].tail(20).mean()) / spread
            verdict = ("unusually high" if z > 0.5 else "unusually low" if z < -0.5 else "about normal")
            st.caption(f"{label}: this projection is **{verdict}** for {name}, compared with how much "
                       f"their output usually swings game to game.")
        df = pd.DataFrame(rows)
        base = alt.Chart(df).encode(y=alt.Y("stat:N", title=None, sort=None))
        chart = (
            base.mark_rule(strokeWidth=10, color=BAND, strokeCap="round").encode(
                x=alt.X("lo:Q", title=None), x2="hi:Q",
                tooltip=[alt.Tooltip("lo:Q", title="Range low", format=".0f"),
                         alt.Tooltip("hi:Q", title="Range high", format=".0f")])
            + base.mark_tick(color=ORANGE, thickness=3, size=22).encode(
                x="last 10 avg:Q", tooltip=[alt.Tooltip("last 10 avg:Q", format=".1f")])
            + base.mark_circle(color=BLUE, size=110, opacity=1, stroke="white", strokeWidth=2).encode(
                x="projection:Q", tooltip=[alt.Tooltip("projection:Q", title="Projection", format=".1f")])
        )
        st.altair_chart(style(chart, height=200), width="stretch")
        st.caption("Blue dot: projection · light bar: likely range (8 times out of 10) · orange tick: "
                   "last-10-game average")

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
    show = view[["game_date", "opponent", "venue", "minutes", "pts", "reb", "ast", "fg3m"]].iloc[::-1].copy()
    show["opponent"] = show["opponent"].map(team_name)
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"game_date": st.column_config.DateColumn("Date"), "opponent": "Opponent",
                                "venue": "Venue", "minutes": st.column_config.NumberColumn("MIN", format="%.0f"),
                                "pts": "PTS", "reb": "REB", "ast": "AST", "fg3m": "3PM"})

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
    st.dataframe(summary(split_log, "season").rename_axis("Season"), width="stretch")
    st.markdown(f"**Against each opponent** (sorted by {label.lower()})")
    vs = summary(split_log.assign(Opponent=split_log["opponent"].map(team_name)), "Opponent").sort_values(
        label, ascending=False)
    st.dataframe(vs, width="stretch")

# ------------------------------------------------------------ predicted vs actual
with tab_track:
    preds = report(f"{stat}/test_predictions.csv")
    summary_df = report("player_summary.csv")
    if preds is None or summary_df is None:
        st.info("Train the player models on the Data page to see this.")
    else:
        best = summary_df.set_index("target").loc[stat, "best_model"]
        mine = preds[preds["player_id"] == player_id].sort_values("game_date")
        if mine.empty:
            st.info("No games this season yet.")
        else:
            inside = ((mine[stat] >= mine[f"lo_{best}"]) & (mine[stat] <= mine[f"hi_{best}"])).mean()
            mae = (mine[stat] - mine[f"pred_{best}"]).abs().mean()
            base_mae = (mine[stat] - mine["pred_baseline_last5"]).abs().mean()
            c = st.columns(3)
            c[0].metric("Average miss", f"{mae:.1f}", help=f"How far off the projection was, on average, in {label.lower()}.")
            c[1].metric("Average miss of a simple 5-game average", f"{base_mae:.1f}", f"{mae - base_mae:+.1f}",
                        delta_color="inverse")
            c[2].metric("Landed inside the likely range", f"{inside:.0%}", help="The target is about 80%.")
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
            st.caption(f"This season's games, predicted before each tip-off by the {MODEL_NAMES.get(best, best).lower()}. "
                       "Shaded band: likely range.")
