"""Data management — what's loaded, how fresh the models are, and buttons to refresh both."""

import subprocess
import sys
import tempfile
from datetime import datetime

import pandas as pd
import streamlit as st

from hba import service
from hba.dashboard.common import games

st.title("Data & models")


def run(args: list[str], label: str) -> None:
    with st.status(label, expanded=False) as status:
        result = subprocess.run([sys.executable, "-m", "hba.cli", *args], capture_output=True, text=True)
        st.code((result.stdout + result.stderr)[-4000:] or "(no output)")
        if result.returncode == 0:
            status.update(label=f"{label}: done", state="complete")
            st.cache_data.clear()
            st.cache_resource.clear()
        else:
            status.update(label=f"{label}: failed", state="error")


# ------------------------------------------------------------ dataset
try:
    g = games()
except service.NotReady:
    g = None
    st.info("No data loaded yet. Upload a game-log CSV below, or generate synthetic data to try things out.")

if g is not None:
    c = st.columns(5)
    c[0].metric("Player-games", f"{len(g):,}")
    c[1].metric("Players", f"{g['player_id'].nunique():,}")
    c[2].metric("Teams", g["team"].nunique())
    c[3].metric("Seasons", g["season"].nunique())
    c[4].metric("Latest game", f"{g['game_date'].max():%Y-%m-%d}")
    per_season = g.groupby("season").agg(
        games=("game_id", "nunique"), player_games=("player_id", "size"), players=("player_id", "nunique"),
        first=("game_date", "min"), last=("game_date", "max"))
    st.dataframe(per_season.rename_axis("Season"), width="stretch", column_config={
        "games": "Games", "player_games": "Player-games", "players": "Players",
        "first": st.column_config.DateColumn("First game"), "last": st.column_config.DateColumn("Last game")})
    if g["player_name"].str.contains(r" Player \d+$").all():
        st.warning("This is **synthetic** data, for trying the app out. Load real game logs before trusting "
                   "any number.", icon=":material/science:")

# ------------------------------------------------------------ models
st.subheader("Models")
model_rows = []
for name, path, cmd in (("Game models", service.GAME_BUNDLE, "hba games"),
                        ("Player models", service.PLAYER_BUNDLE, "hba train")):
    trained = datetime.fromtimestamp(path.stat().st_mtime) if path.exists() else None
    stale = trained is not None and service.GAMES_FILE.exists() and \
        service.GAMES_FILE.stat().st_mtime > path.stat().st_mtime
    model_rows.append({"Model": name, "Last trained": trained,
                       "Status": "missing" if trained is None else "older than data" if stale else "up to date",
                       "Command": cmd})
st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch",
             column_config={"Last trained": st.column_config.DatetimeColumn(format="D MMM YYYY, HH:mm")})

c1, c2 = st.columns(2)
if c1.button("Retrain game models", icon=":material/sports_basketball:", disabled=g is None,
             help="Elo + logistic regression. Takes a few seconds."):
    run(["games"], "Training game models")
if c2.button("Retrain player models", icon=":material/person:", disabled=g is None,
             help="Minutes, points, rebounds, assists, threes. Takes several minutes."):
    run(["train"], "Training player models (several minutes)")

# ------------------------------------------------------------ load data
st.subheader("Load data")
st.caption("Replaces the current dataset. Retrain both models afterwards.")
tab_csv, tab_fetch, tab_synth = st.tabs(["Upload CSV", "Fetch from NBA.com", "Synthetic"])
with tab_csv:
    st.caption("A player game-log CSV: the Hugging Face dataset, an nba_api export, or anything with "
               "date, player, team, matchup/opponent, minutes and box-score columns.")
    upload = st.file_uploader("Game-log CSV", type="csv")
    if upload is not None and st.button("Load this file"):
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            f.write(upload.getbuffer())
        run(["ingest", f.name], f"Loading {upload.name}")
with tab_fetch:
    st.caption("Needs `uv sync --extra fetch` and internet access to stats.nba.com.")
    seasons = st.text_input("Seasons", "2022-23 2023-24 2024-25 2025-26")
    if st.button("Fetch"):
        run(["fetch", *seasons.split()], "Fetching from NBA.com")
with tab_synth:
    st.caption("Fake but realistic logs, for trying the app without real data.")
    n = st.number_input("Seasons", 2, 6, 3)
    if st.button("Generate"):
        run(["synth", "--seasons", str(n)], "Generating synthetic data")
