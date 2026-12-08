"""HBA dashboard. Launch with ``uv run hba dashboard``."""

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="HBA · Hossi's Basketball Analytics", page_icon=":material/sports_basketball:",
                   layout="wide")

views = Path(__file__).parent / "views"
nav = st.navigation(
    {
        "Predict": [
            st.Page(views / "games.py", title="Games", icon=":material/scoreboard:", default=True),
            st.Page(views / "players.py", title="Players", url_path="players", icon=":material/person:"),
        ],
        "Evaluate": [st.Page(views / "performance.py", title="Model performance", url_path="performance", icon=":material/insights:")],
        "Manage": [st.Page(views / "data.py", title="Data & models", url_path="data", icon=":material/database:")],
    }
)
st.sidebar.caption("HBA · Hossi's Basketball Analytics")
nav.run()
