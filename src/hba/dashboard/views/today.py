"""Home: the day's games as cards. Pick a day; open any game for the full breakdown."""

import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import day_predictions, games, prob_bar, require, rosters, schedule, team_name, tipoff
from hba.data.sync import last_sync

require(games)
sched = schedule()
if sched is None:
    st.title("Games")
    st.info("No schedule yet. Download it from ESPN on the Data page.", icon=":material/info:")
    st.page_link("views/data.py", label="Go to Data & updates", icon=":material/database:")
    st.stop()

# ---------------------------------------------------------------- pick a day
today = service.today()
if "day" not in st.session_state:
    qp = st.query_params.get("date")
    st.session_state.day = pd.Timestamp(qp) if qp else today


def shift(days: int) -> None:
    st.session_state.day = st.session_state.day + pd.Timedelta(days=days)


def jump_today() -> None:
    st.session_state.day = today


day = st.session_state.day
labels = {today - pd.Timedelta(days=1): "Yesterday", today: "Today", today + pd.Timedelta(days=1): "Tomorrow"}
st.title(labels.get(day, "Games"))

c = st.columns([1, 1, 1, 2, 3])
c[0].button("← Previous", on_click=shift, args=(-1,), width="stretch")
c[1].button("Today", on_click=jump_today, width="stretch", disabled=day == today)
c[2].button("Next →", on_click=shift, args=(1,), width="stretch")
picked = c[3].date_input("Day", day, label_visibility="collapsed")
if pd.Timestamp(picked) != day:
    st.session_state.day = pd.Timestamp(picked)
    st.rerun()
st.query_params["date"] = f"{day:%Y-%m-%d}"

with st.spinner("Predicting the day's games…"):
    preds = day_predictions(day)

st.caption(f"{day:%A %d %B %Y}")
if preds.empty:
    upcoming = sched[(sched["game_date"] > day) & ~sched["completed"]]
    st.info("No games on this day." + (f" Next games: {upcoming['game_date'].min():%A %d %B}." if len(upcoming) else ""),
            icon=":material/event_busy:")
    st.stop()

done = preds[preds["completed"]]
summary = [f"**{len(preds)} games**"]
if len(done):
    right = int(done["called_right"].sum())
    summary.append(f"favourite won **{right} of {len(done)}** finished games")
if (~preds["completed"]).any():
    synced = last_sync().get("injuries")
    if synced:
        summary.append(f"injury report from {pd.Timestamp(synced):%-d %b, %-I:%M %p}")
st.markdown(" · ".join(summary))

# ---------------------------------------------------------------- game cards
# Which team each absent player belongs to: today's rosters, else the last team they played for.
team_of = games().sort_values("game_date").groupby("player_id")["team"].last().to_dict()
if rosters() is not None:
    team_of.update(dict(zip(rosters()["player_id"], rosters()["team"])))


def out_line(row) -> str:
    """'Out: Knicks 2, Hornets 1' with short team names."""
    counts = [(side, sum(team_of.get(p) == side for p in row["out_ids"])) for side in (row["away"], row["home"])]
    parts = [f"{team_name(side, True)} {n}" for side, n in counts if n]
    return "Out: " + ", ".join(parts) if parts else "No one out"


cols = st.columns(2, gap="medium")
for i, row in preds.iterrows():
    with cols[i % 2].container(border=True):
        away, home = team_name(row["away"]), team_name(row["home"])
        st.markdown(f"#### {away} @ {home}")
        if row["completed"]:
            verdict = "✓ favourite won" if row["called_right"] else "✗ upset"
            st.markdown(f"**Final: {team_name(row['away'], True)} {row['away_pts']:.0f} – "
                        f"{row['home_pts']:.0f} {team_name(row['home'], True)}** · {verdict}")
        else:
            st.caption(" · ".join(x for x in (tipoff(row), row["venue"], row["note"]) if isinstance(x, str) and x))
        st.altair_chart(prob_bar(row["home"], row["away"], row["p_home_win"], height=26), width="stretch")
        proj = (f"Projected score: {team_name(row['away'], True)} {row['pred_away_pts']:.0f} – "
                f"{row['pred_home_pts']:.0f} {team_name(row['home'], True)}")
        st.caption(proj + " · " + out_line(row) + (" (who actually sat)" if row["completed"] else ""))
        st.page_link("views/game.py", label="Open game", icon=":material/arrow_forward:",
                     query_params={"game": row["game_id"]})
