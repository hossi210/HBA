"""HBA dashboard. Launch with ``uv run hba dashboard``."""

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="HBA · Hossi's Basketball Analytics", page_icon=":material/sports_basketball:",
                   layout="wide")

views = Path(__file__).parent / "views"
nav = st.navigation(
    {
        "": [
            st.Page(views / "today.py", title="Games", icon=":material/scoreboard:", default=True),
            st.Page(views / "game.py", title="Game", url_path="game", visibility="hidden"),
            st.Page(views / "teams.py", title="Teams", url_path="teams", icon=":material/groups:"),
            st.Page(views / "players.py", title="Players", url_path="players", icon=":material/person:"),
            st.Page(views / "injuries.py", title="Injury report", url_path="injuries",
                    icon=":material/personal_injury:"),
        ],
        "About the predictions": [
            st.Page(views / "performance.py", title="How accurate is it?", url_path="accuracy",
                    icon=":material/insights:"),
            st.Page(views / "data.py", title="Data & updates", url_path="data", icon=":material/database:"),
        ],
    }
)
st.sidebar.caption("HBA · Hossi's Basketball Analytics")
nav.run()
