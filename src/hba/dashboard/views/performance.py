"""Module D — how good are the models, and are their probabilities honest?"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from hba.dashboard.common import AQUA, BLUE, MUTED, ORANGE, STATS, report, style

st.title("Model performance")
st.caption("Everything here is measured on the held-out test season: games the models never trained on.")

summary = report("player_summary.csv")
game_preds = report("games/test_predictions.csv")
win_metrics = report("games/win_metrics.csv")
if summary is None and game_preds is None:
    st.info("No evaluation reports yet. Run `hba train` and `hba games`, or use the Data page.")
    st.stop()

# ------------------------------------------------------------ headline tiles
t = st.columns(4)
wm = win_metrics.set_index(win_metrics.columns[0]).rename_axis(None) if win_metrics is not None else None
if wm is not None:
    t[0].metric("Game winner accuracy", f"{wm.loc['logistic', 'accuracy']:.1%}",
                f"{(wm.loc['logistic', 'accuracy'] - wm.loc['home_always', 'accuracy']) * 100:+.1f} pts vs pick-home",
                help="Share of test-season games where the favourite won.")
    t[1].metric("Game log loss", f"{wm.loc['logistic', 'log_loss']:.3f}",
                f"{wm.loc['logistic', 'log_loss'] - wm.loc['elo', 'log_loss']:+.3f} vs Elo", delta_color="inverse",
                help="Lower is better. Punishes confident wrong calls.")
if summary is not None:
    s = summary.set_index("target")
    if "pts" in s.index:
        t[2].metric("Points: average miss", f"{s.loc['pts', 'best_mae']:.2f}",
                    f"{-s.loc['pts', 'improvement']:.1%} vs last-5 avg", delta_color="inverse")
        t[3].metric("Points: inside 80% range", f"{s.loc['pts', 'interval_coverage']:.0%}",
                    help="Should be close to 80%. Much lower means ranges are too narrow.")

tab_games, tab_players = st.tabs(["Game model", "Player models"])

# ------------------------------------------------------------ games
with tab_games:
    if game_preds is None or wm is None:
        st.info("Run `hba games` first.")
    else:
        gp = game_preds.sort_values("game_date").copy()
        st.markdown("**Win probability models**")
        st.dataframe(wm.rename(index={"home_always": "Always pick home", "elo": "Elo only",
                                      "logistic_no_availability": "Logistic: Elo + form + rest (Phase 3)",
                                      "logistic": "Logistic + who's missing (Phase 4)"})
                     .rename(columns={"accuracy": "Accuracy", "log_loss": "Log loss", "brier": "Brier score"}),
                     width="stretch",
                     column_config={"Accuracy": st.column_config.NumberColumn(format="percent")})

        c1, c2 = st.columns(2)
        # Calibration: bin predicted probability, compare with how often the home team actually won.
        with c1:
            st.markdown("**Calibration**: does 70% mean 70%?")
            bins = st.slider("Bins", 5, 15, 10, key="cal_bins")
            rows = []
            for name, col in (("Logistic", "p_home_logistic"), ("Elo", "p_home_elo")):
                q = pd.qcut(gp[col], bins, duplicates="drop")
                agg = gp.groupby(q, observed=True).agg(predicted=(col, "mean"), observed=("home_win", "mean"),
                                                       games=("home_win", "size"))
                rows.append(agg.assign(model=name))
            cal = pd.concat(rows).reset_index(drop=True)
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
            color = alt.Color("model:N", scale=alt.Scale(domain=["Logistic", "Elo"], range=[BLUE, ORANGE]))
            pts = alt.Chart(cal).encode(
                x=alt.X("predicted:Q", title="Predicted home win probability", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                y=alt.Y("observed:Q", title="Actual home win rate", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                color=color,
                tooltip=[alt.Tooltip("model:N", title="Model"),
                         alt.Tooltip("predicted:Q", title="Predicted", format=".0%"),
                         alt.Tooltip("observed:Q", title="Actual", format=".0%"),
                         alt.Tooltip("games:Q", title="Games")])
            chart = diag + pts.mark_line(strokeWidth=2) + pts.mark_circle(size=70, opacity=1, stroke="white",
                                                                          strokeWidth=2)
            st.altair_chart(style(chart, height=320), width="stretch")
            st.caption("Dashed line = perfect calibration. Points above it: the model was too pessimistic about "
                       "the home team.")

        # Running accuracy through the season.
        with c2:
            st.markdown("**Accuracy through the season**")
            gp["Logistic"] = ((gp["p_home_logistic"] > 0.5) == (gp["home_win"] == 1)).astype(float)
            gp["Elo only"] = ((gp["p_home_elo"] > 0.5) == (gp["home_win"] == 1)).astype(float)
            gp["Always pick home"] = gp["home_win"].astype(float)
            daily = gp.groupby("game_date")[["Logistic", "Elo only", "Always pick home"]].agg(["sum", "count"])
            run = pd.DataFrame({m: daily[(m, "sum")].cumsum() / daily[(m, "count")].cumsum()
                                for m in ("Logistic", "Elo only", "Always pick home")})
            run = run[daily[("Logistic", "count")].cumsum() >= 50].reset_index()  # too noisy before ~50 games
            long = run.melt("game_date", var_name="model", value_name="accuracy")
            hover = alt.selection_point(fields=["game_date"], nearest=True, on="pointerover", empty=False)
            base = alt.Chart(long).encode(
                x=alt.X("game_date:T", title=None),
                y=alt.Y("accuracy:Q", title="Cumulative accuracy", axis=alt.Axis(format="%"),
                        scale=alt.Scale(zero=False)),
                color=alt.Color("model:N", scale=alt.Scale(domain=["Logistic", "Elo only", "Always pick home"],
                                                           range=[BLUE, ORANGE, AQUA])))
            rule = alt.Chart(run).mark_rule(color=MUTED).encode(
                x="game_date:T", opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
                tooltip=[alt.Tooltip("game_date:T", title="Date")]
                + [alt.Tooltip(f"{m}:Q", format=".1%") for m in ("Logistic", "Elo only", "Always pick home")],
            ).add_params(hover)
            st.altair_chart(style(base.mark_line(strokeWidth=2) + rule, height=320), width="stretch")
            st.caption("Share of games called correctly so far, starting once 50 games have been played.")

        st.markdown("**Score projections**")
        sm = report("games/score_metrics.csv")
        if sm is not None:
            st.dataframe(sm.set_index(sm.columns[0]).rename_axis(None).rename(
                index={"naive_last10": "Naive (last-10 averages)", "linear": "Linear model"},
                columns={"margin_mae": "Margin MAE", "total_mae": "Total MAE", "team_score_mae": "Team score MAE"}),
                width="stretch")
        with st.expander("Every test-season game"):
            gp["correct"] = np.where(gp["Logistic"] == 1, "✓", "✗")
            st.dataframe(gp[["game_date", "away", "home", "away_pts", "home_pts", "p_home_logistic",
                             "pred_away_pts", "pred_home_pts", "correct"]].iloc[::-1],
                         hide_index=True, width="stretch",
                         column_config={"game_date": st.column_config.DateColumn("Date"),
                                        "p_home_logistic": st.column_config.NumberColumn("P(home win)",
                                                                                         format="percent"),
                                        "pred_away_pts": st.column_config.NumberColumn("Proj away", format="%.0f"),
                                        "pred_home_pts": st.column_config.NumberColumn("Proj home", format="%.0f")})

# ------------------------------------------------------------ players
with tab_players:
    if summary is None:
        st.info("Run `hba train` first.")
        st.stop()
    st.markdown("**Summary: best model vs the last-5-game baseline**")
    st.dataframe(summary.assign(target=summary["target"].map(STATS)).set_index("target").rename(columns={
        "best_model": "Best model", "baseline_mae": "Baseline MAE", "best_mae": "Best MAE",
        "improvement": "Improvement", "interval_coverage": "80% range coverage"}),
        width="stretch",
        column_config={"Improvement": st.column_config.NumberColumn(format="percent"),
                       "80% range coverage": st.column_config.NumberColumn(format="percent")})

    target = st.segmented_control("Stat", [t for t in STATS if t in set(summary["target"])],
                                  format_func=STATS.get, default="pts", key="perf_stat") or "pts"
    metrics = report(f"{target}/metrics.csv")
    preds = report(f"{target}/test_predictions.csv")
    best = summary.set_index("target").loc[target, "best_model"]
    if metrics is not None:
        if "rf_pre_phase4" in set(metrics["model"]):
            st.caption("rf_pre_phase4 is the random forest without the Phase 4 availability features, "
                       "kept to measure what they add.")
        st.dataframe(metrics.set_index("model").rename_axis(None).round(3).rename(columns={
            "mae": "MAE", "rmse": "RMSE", "bias": "Bias", "interval_coverage": "80% range coverage",
            "interval_width": "Range width"}), width="stretch")

    if preds is not None:
        st.markdown(f"**Average miss by player role**: baseline vs {best}")
        rows = []
        for model, name in (("baseline_last5", "Baseline (last 5)"), (best, f"Best ({best})")):
            err = (preds[f"pred_{model}"] - preds[target]).abs()
            rows.append(preds.assign(err=err).groupby("role")["err"].agg(["mean", "size"])
                        .reset_index().assign(model=name))
        by_role = pd.concat(rows)
        order = ["bench (<8)", "rotation (8-15)", "starter (15-22)", "star (22+)"]
        chart = alt.Chart(by_role).mark_bar(cornerRadiusEnd=4, stroke="white", strokeWidth=2).encode(
            y=alt.Y("role:N", sort=order, title=None),
            yOffset=alt.YOffset("model:N"),
            x=alt.X("mean:Q", title=f"Mean absolute error ({STATS[target].lower()})"),
            color=alt.Color("model:N", scale=alt.Scale(range=[MUTED, BLUE])),
            tooltip=[alt.Tooltip("role:N", title="Role"), alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip("mean:Q", title="MAE", format=".2f"), alt.Tooltip("size:Q", title="Games")])
        st.altair_chart(style(chart, height=260), width="stretch")

        st.markdown("**Predicted vs actual** (sample of 3,000 test games)")
        sample = preds.sample(min(3000, len(preds)), random_state=0)
        top = float(max(sample[target].max(), sample[f"pred_{best}"].max()))
        diag = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(
            color=MUTED, strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
        dots = alt.Chart(sample).mark_circle(color=BLUE, size=14, opacity=0.25).encode(
            x=alt.X(f"pred_{best}:Q", title=f"Predicted {STATS[target].lower()}"),
            y=alt.Y(f"{target}:Q", title=f"Actual {STATS[target].lower()}"),
            tooltip=[alt.Tooltip("player_name:N", title="Player"), alt.Tooltip("game_date:T", title="Date"),
                     alt.Tooltip(f"pred_{best}:Q", title="Predicted", format=".1f"),
                     alt.Tooltip(f"{target}:Q", title="Actual")])
        st.altair_chart(style(diag + dots, height=380), width="stretch")
