"""Shared dashboard pieces: cached loaders, palette, chart styling."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.config import REPORTS_DIR

# Reference categorical palette (fixed order — color follows the entity, never rank).
BLUE = "#257de0"     # slot 1: actual / home / primary
ORANGE = "#f47230"   # slot 2: predicted / away / comparison
AQUA = "#00b894"     # slot 3: third series
BAND = "#9dc8f7"     # light step of the blue ramp, for interval bands
MUTED = "#9c9c9c"    # recessive marks (individual games behind a trend line)

STATS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "Threes made", "minutes": "Minutes"}


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _games(_mtime_key: float) -> pd.DataFrame:
    return service.load_games()


def games() -> pd.DataFrame:
    """Player-game history; reloads automatically when the file changes."""
    return _games(_mtime(service.GAMES_FILE))


@st.cache_resource(show_spinner=False)
def _bundle(kind: str, _mtime_key: float) -> dict:
    return service.load_bundle(kind)


def bundle(kind: str) -> dict:
    path = service.GAME_BUNDLE if kind == "games" else service.PLAYER_BUNDLE
    return _bundle(kind, _mtime(path))


@st.cache_data(show_spinner=False)
def _report(name: str, _mtime_key: float) -> pd.DataFrame | None:
    return service.load_report(name)


def report(name: str) -> pd.DataFrame | None:
    return _report(name, _mtime(REPORTS_DIR / name))


def require(fn, *args):
    """Call a loader; on missing data/models show what to run and stop the page."""
    try:
        return fn(*args)
    except service.NotReady as e:
        st.info(str(e), icon=":material/info:")
        st.stop()


def style(chart: alt.Chart, height: int = 280) -> alt.Chart:
    """Recessive axes and grid, thin marks; text stays in theme text colors."""
    return (
        chart.properties(height=height)
        .configure_axis(grid=True, gridOpacity=0.35, domain=False, tickSize=0, labelPadding=6,
                        titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
        .configure_view(strokeWidth=0)
        .configure_legend(orient="top", title=None, labelFontSize=12, symbolSize=80)
    )


def team_options(games_df: pd.DataFrame) -> list[str]:
    return sorted(games_df["team"].unique())


def player_label(row) -> str:
    return f"{row.player_name} ({row.team})"
