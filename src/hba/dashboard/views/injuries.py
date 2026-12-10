"""League injury report from ESPN, with a quick refresh."""

import subprocess
import sys

import pandas as pd
import streamlit as st

from hba.dashboard.common import injuries, team_name, team_options
from hba.data.sync import last_sync

st.title("Injury report")
synced = last_sync().get("injuries")
c1, c2 = st.columns([3, 1])
c1.caption(f"From ESPN · updated {pd.Timestamp(synced):%A %d %b, %-I:%M %p}" if synced else "Not downloaded yet.")
if c2.button("Refresh now", icon=":material/refresh:", width="stretch"):
    with st.spinner("Fetching the latest report…"):
        r = subprocess.run([sys.executable, "-m", "hba.cli", "sync", "--injuries-only"], capture_output=True, text=True)
    if r.returncode != 0:
        st.error("Couldn't reach ESPN: " + (r.stderr or r.stdout)[-300:])
    st.cache_data.clear()
    st.rerun()

inj = injuries()
if inj.empty:
    st.info("No injury report yet. Refresh it above, or update everything on the Data page.")
    st.stop()

inj = inj.assign(Team=inj["team"].map(team_name))
c1, c2 = st.columns(2)
pick_teams = c1.multiselect("Teams", team_options(), format_func=team_name, placeholder="All teams")
statuses = sorted(inj["status"].dropna().unique())
pick_status = c2.multiselect("Status", statuses, placeholder="Any status")
view = inj
if pick_teams:
    view = view[view["team"].isin(pick_teams)]
if pick_status:
    view = view[view["status"].isin(pick_status)]

counts = view.groupby("status").size().sort_values(ascending=False)
st.markdown(" · ".join(f"**{n}** {s.lower()}" for s, n in counts.items()))
st.caption("Out and Doubtful players are treated as sitting in game predictions; you can override that on any "
           "game's page.")

view = view.sort_values(["Team", "status", "player_name"])
st.dataframe(
    view[["Team", "player_name", "status", "injury", "return_date", "note", "updated"]],
    hide_index=True, width="stretch",
    column_config={
        "player_name": "Player", "status": "Status", "injury": "Injury",
        "return_date": st.column_config.DateColumn("Expected back", format="ddd D MMM"),
        "note": st.column_config.TextColumn("Latest news", width="large"),
        "updated": st.column_config.DatetimeColumn("Reported", format="D MMM"),
    },
)
st.caption("A player counts as back once their expected return date has passed.")
