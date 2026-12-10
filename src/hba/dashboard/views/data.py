"""Data & updates: refresh from ESPN, retrain, and see what's loaded."""

import subprocess
import sys
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import games
from hba.data.sync import last_sync

st.title("Data & updates")


def run(args: list[str], label: str) -> bool:
    with st.status(label, expanded=False) as status:
        result = subprocess.run([sys.executable, "-m", "hba.cli", *args], capture_output=True, text=True)
        st.code((result.stdout + result.stderr)[-4000:] or "(no output)")
        ok = result.returncode == 0
        status.update(label=f"{label}: {'done' if ok else 'failed'}", state="complete" if ok else "error")
    st.cache_data.clear()
    st.cache_resource.clear()
    return ok


def when(stamp) -> str:
    return f"{pd.Timestamp(stamp):%A %d %b, %-I:%M %p}" if stamp else "never"


# ---------------------------------------------------------------- refresh
meta = last_sync()
st.subheader("Update from ESPN")
c = st.columns(2)
c[0].metric("Games, schedule & rosters", when(meta.get("full")))
c[1].metric("Injury report", when(meta.get("injuries")))
b1, b2 = st.columns(2)
if b1.button("Update everything", icon=":material/sync:", type="primary", width="stretch",
             help="New results and box scores, schedule changes, rosters and injuries. Usually under a minute."):
    run(["sync"], "Updating from ESPN")
if b2.button("Refresh injuries only", icon=":material/personal_injury:", width="stretch",
             help="A few seconds. Worth doing shortly before games."):
    run(["sync", "--injuries-only"], "Refreshing the injury report")

# ---------------------------------------------------------------- models
st.subheader("Models")
st.caption("Retrain after updating so the models learn from the newest games. Predictions work either way.")
model_rows = []
for name, path in (("Game predictions", service.GAME_BUNDLE), ("Player projections", service.PLAYER_BUNDLE)):
    trained = datetime.fromtimestamp(path.stat().st_mtime) if path.exists() else None
    stale = trained is not None and service.GAMES_FILE.exists() and \
        service.GAMES_FILE.stat().st_mtime > path.stat().st_mtime
    model_rows.append({"Model": name, "Last trained": trained,
                       "Status": "not trained" if trained is None else "newer games available" if stale else "up to date"})
st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch",
             column_config={"Last trained": st.column_config.DatetimeColumn(format="ddd D MMM, h:mm a")})
m1, m2 = st.columns(2)
if m1.button("Retrain game predictions", icon=":material/sports_basketball:", width="stretch",
             help="A few seconds."):
    run(["games"], "Training game predictions")
if m2.button("Retrain player projections", icon=":material/person:", width="stretch",
             help="Takes about 10 minutes; keep this tab open."):
    run(["train"], "Training player projections (about 10 minutes)")

# ---------------------------------------------------------------- what's loaded
st.subheader("What's loaded")
try:
    g = games()
except service.NotReady:
    g = None
    st.info("No game data yet. Click **Update everything** above.")
if g is not None:
    c = st.columns(4)
    c[0].metric("Player game lines", f"{len(g):,}")
    c[1].metric("Players", f"{g['player_id'].nunique():,}")
    c[2].metric("Seasons", g["season"].nunique())
    c[3].metric("Latest game", f"{g['game_date'].max():%d %b %Y}")
    per_season = g.groupby("season").agg(games=("game_id", "nunique"), players=("player_id", "nunique"),
                                         first=("game_date", "min"), last=("game_date", "max"))
    st.dataframe(per_season.rename_axis("Season"), width="stretch", column_config={
        "games": "Games", "players": "Players",
        "first": st.column_config.DateColumn("First game"), "last": st.column_config.DateColumn("Latest game")})
    if g["player_name"].str.contains(r" Player \d+$").all():
        st.warning("This is **synthetic** test data. Click **Update everything** to load the real league.",
                   icon=":material/science:")

# ---------------------------------------------------------------- other sources
with st.expander("Other data sources (offline testing)"):
    st.caption("These replace the ESPN data. Use **Update everything** to switch back.")
    upload = st.file_uploader("Game-log CSV", type="csv",
                              help="Any player game log with date, player, team, opponent/matchup, minutes and stats.")
    if upload is not None and st.button("Load this file"):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            f.write(upload.getbuffer())
        run(["ingest", f.name], f"Loading {upload.name}")
    n = st.number_input("Synthetic seasons", 2, 6, 3)
    if st.button("Generate synthetic data"):
        run(["synth", "--seasons", str(n)], "Generating synthetic data")
