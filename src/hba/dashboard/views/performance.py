"""How accurate is it? Measured on this season's games, each predicted before tip-off."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from hba.dashboard.common import (AQUA, BLUE, MODEL_NAMES, MUTED, ORANGE, ROLE_NAMES, STATS, report, style,
                                  team_name)

st.title("How accurate is it?")
st.caption("Every number here comes from games the models had not seen: this season's games, each predicted "
           "using only what was known before tip-off.")
advanced = st.toggle("Show advanced details", help="Technical metrics and every model compared.")

summary = report("player_summary.csv")
game_preds = report("games/test_predictions.csv")
win_metrics = report("games/win_metrics.csv")
if summary is None and game_preds is None:
    st.info("Train the models on the Data page to see this.")
    st.stop()
wm = win_metrics.set_index(win_metrics.columns[0]).rename_axis(None) if win_metrics is not None else None

# ---------------------------------------------------------------- headline
t = st.columns(4)
if wm is not None:
    acc, home_acc = wm.loc["logistic", "accuracy"], wm.loc["home_always", "accuracy"]
    t[0].metric("Winners called correctly", f"{acc:.0%}",
                f"{(acc - home_acc) * 100:+.0f} pts vs picking home",
                help="Share of games where the team given the better chance won.")
if summary is not None:
    s = summary.set_index("target")
    for col, stat in zip(t[1:], ("pts", "reb", "ast")):
        if stat in s.index:
            col.metric(f"{STATS[stat]}: average miss", f"{s.loc[stat, 'best_mae']:.1f}",
                       f"{-s.loc[stat, 'improvement']:.0%} vs a simple 5-game average", delta_color="inverse",
                       help=f"How far off a player's {STATS[stat].lower()} projection is, on average.")

tab_games, tab_players = st.tabs(["Game predictions", "Player projections"])

# ---------------------------------------------------------------- games
with tab_games:
    if game_preds is None or wm is None:
        st.info("Train the game models on the Data page first.")
    else:
        gp = game_preds.sort_values("game_date").copy()
        gp["right"] = ((gp["p_home_logistic"] > 0.5) == (gp["home_win"] == 1)).astype(float)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**When it says 70%, does that team win about 70% of the time?**")
            q = pd.qcut(gp["p_home_logistic"], 6, duplicates="drop")
            cal = gp.groupby(q, observed=True).agg(predicted=("p_home_logistic", "mean"),
                                                   observed=("home_win", "mean"), games=("home_win", "size"))
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
            pts = alt.Chart(cal).encode(
                x=alt.X("predicted:Q", title="Chance we gave the home team", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                y=alt.Y("observed:Q", title="How often the home team won", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("predicted:Q", title="We said", format=".0%"),
                         alt.Tooltip("observed:Q", title="They won", format=".0%"),
                         alt.Tooltip("games:Q", title="Games")])
            st.altair_chart(style(diag + pts.mark_line(color=BLUE, strokeWidth=2)
                                  + pts.mark_circle(color=BLUE, size=80, opacity=1, stroke="white", strokeWidth=2),
                                  height=300), width="stretch")
            st.caption("Points near the dashed line mean the percentages can be taken at face value.")

        with c2:
            st.markdown("**Share of winners called, as the season goes on**")
            gp["Our pick"] = gp["right"]
            gp["Always the home team"] = gp["home_win"]
            gp["Higher Elo rating"] = ((gp["p_home_elo"] > 0.5) == (gp["home_win"] == 1)).astype(float)
            series = ["Our pick", "Higher Elo rating", "Always the home team"]
            daily = gp.groupby("game_date")[series].agg(["sum", "count"])
            run = pd.DataFrame({m: daily[(m, "sum")].cumsum() / daily[(m, "count")].cumsum() for m in series})
            run = run[daily[(series[0], "count")].cumsum() >= 50].reset_index()
            long = run.melt("game_date", var_name="method", value_name="accuracy")
            chart = alt.Chart(long).mark_line(strokeWidth=2).encode(
                x=alt.X("game_date:T", title=None),
                y=alt.Y("accuracy:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                color=alt.Color("method:N", scale=alt.Scale(domain=series, range=[BLUE, ORANGE, AQUA])),
                tooltip=[alt.Tooltip("game_date:T", title="Date"), alt.Tooltip("method:N", title="Method"),
                         alt.Tooltip("accuracy:Q", title="Called right", format=".0%")])
            st.altair_chart(style(chart, height=300), width="stretch")
            st.caption("Starts once 50 games have been played.")

        sm = report("games/score_metrics.csv")
        if sm is not None:
            sm = sm.set_index(sm.columns[0])
            st.markdown(f"**Scores:** the projected margin is off by **{sm.loc['linear', 'margin_mae']:.1f} points** "
                        f"on average, and each team's score by **{sm.loc['linear', 'team_score_mae']:.1f}**. "
                        "NBA games are noisy: even professional betting lines are typically off by around 9–10 points.")

        st.markdown("**Recent games**")
        recent = gp.iloc[::-1].head(40)
        fav_home = recent["p_home_logistic"] > 0.5
        st.dataframe(pd.DataFrame({
            "Date": recent["game_date"],
            "Game": [f"{team_name(a, True)} @ {team_name(h, True)}" for a, h in zip(recent["away"], recent["home"])],
            "Our favourite": [team_name(h if f else a, True) for h, a, f in zip(recent["home"], recent["away"], fav_home)],
            "Chance": 100 * np.where(fav_home, recent["p_home_logistic"], 1 - recent["p_home_logistic"]),
            "Final": [f"{a:.0f}–{h:.0f}" for a, h in zip(recent["away_pts"], recent["home_pts"])],
            "Right?": np.where(recent["right"] == 1, "✓", "✗"),
        }), hide_index=True, width="stretch",
            column_config={"Date": st.column_config.DateColumn(format="ddd D MMM"),
                           "Chance": st.column_config.NumberColumn(format="%.0f%%")})

        if advanced:
            st.markdown("**Advanced: win-probability methods compared**")
            st.dataframe(wm.rename(index={"home_always": "Always pick home", "elo": "Elo only",
                                          "logistic_no_availability": "Logistic, no injury info",
                                          "logistic": "Logistic with injury info (used)"})
                         .rename(columns={"accuracy": "Accuracy", "log_loss": "Log loss", "brier": "Brier score"}),
                         width="stretch", column_config={"Accuracy": st.column_config.NumberColumn(format="percent")})
            st.caption("Log loss and Brier score measure how good the percentages are, not just the picks; lower "
                       "is better.")
            if sm is not None:
                st.dataframe(sm.rename_axis(None).rename(
                    index={"naive_last10": "Last-10 averages", "linear": "Linear model (used)"},
                    columns={"margin_mae": "Margin miss", "total_mae": "Total points miss",
                             "team_score_mae": "Team score miss"}), width="stretch")

# ---------------------------------------------------------------- players
with tab_players:
    if summary is None:
        st.info("Train the player models on the Data page first.")
        st.stop()
    target = st.segmented_control("Stat", [x for x in STATS if x in set(summary["target"])],
                                  format_func=STATS.get, default="pts", key="perf_stat") or "pts"
    row = summary.set_index("target").loc[target]
    best = row["best_model"]
    st.markdown(f"Projections miss by **{row['best_mae']:.1f} {STATS[target].lower()}** on average, against "
                f"**{row['baseline_mae']:.1f}** for a simple 5-game average ({row['improvement']:.0%} better). "
                f"The likely range contained the real result **{row['interval_coverage']:.0%}** of the time "
                "(the target is 80%).")

    preds = report(f"{target}/test_predictions.csv")
    if preds is not None:
        st.markdown("**Average miss by type of player**")
        rows = []
        for model, name in (("baseline_last5", "Simple 5-game average"), (best, "HBA projection")):
            err = (preds[f"pred_{model}"] - preds[target]).abs()
            rows.append(preds.assign(err=err).groupby("role")["err"].agg(["mean", "size"]).reset_index()
                        .assign(method=name))
        by_role = pd.concat(rows)
        by_role["role"] = by_role["role"].map(ROLE_NAMES)
        chart = alt.Chart(by_role).mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2).encode(
            y=alt.Y("role:N", sort=list(ROLE_NAMES.values()), title=None),
            yOffset=alt.YOffset("method:N"),
            x=alt.X("mean:Q", title=f"Average miss ({STATS[target].lower()})"),
            color=alt.Color("method:N", scale=alt.Scale(domain=["Simple 5-game average", "HBA projection"],
                                                        range=[MUTED, BLUE])),
            tooltip=[alt.Tooltip("role:N", title="Players"), alt.Tooltip("method:N", title="Method"),
                     alt.Tooltip("mean:Q", title="Average miss", format=".1f"),
                     alt.Tooltip("size:Q", title="Player-games")])
        st.altair_chart(style(chart, height=240), width="stretch")
        st.caption("Stars are harder to predict in absolute terms simply because they score more.")

    if advanced:
        metrics = report(f"{target}/metrics.csv")
        if metrics is not None:
            st.markdown("**Advanced: every model compared**")
            st.dataframe(metrics.assign(model=metrics["model"].map(lambda m: MODEL_NAMES.get(m, m)))
                         .set_index("model").rename_axis(None).round(3).rename(columns={
                             "mae": "Average miss", "rmse": "RMSE", "bias": "Bias",
                             "interval_coverage": "Range coverage", "interval_width": "Range width"}),
                         width="stretch")
            st.caption(f"Used for projections: {MODEL_NAMES.get(best, best)}. RMSE weighs big misses more; bias "
                       "shows whether projections run high (+) or low (−).")
