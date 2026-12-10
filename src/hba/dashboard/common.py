"""Shared dashboard pieces: cached loaders, names, palette, chart styling, plain-language labels."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from hba import service
from hba.config import REPORTS_DIR
from hba.data import sync

# Reference categorical palette (fixed order — color follows the entity, never rank).
BLUE = "#257de0"     # slot 1: actual / home / primary
ORANGE = "#f47230"   # slot 2: predicted / away / comparison
AQUA = "#00b894"     # slot 3: third series
BAND = "#9dc8f7"     # light step of the blue ramp, for interval bands
MUTED = "#9c9c9c"    # recessive marks (individual games behind a trend line)

STATS = {"pts": "Points", "reb": "Rebounds", "ast": "Assists", "fg3m": "3-pointers made", "minutes": "Minutes"}
SHORT = {"pts": "PTS", "reb": "REB", "ast": "AST", "fg3m": "3PM", "minutes": "MIN"}

# Plain-language names for model internals.
MODEL_NAMES = {
    "baseline_last5": "Simple average (last 5 games)",
    "linear_regression": "Linear model",
    "random_forest": "Random forest",
    "linear_minutes_first": "Linear model, minutes first",
    "rf_minutes_first": "Random forest, minutes first",
    "rf_pre_phase4": "Random forest without injury info",
}
ROLE_NAMES = {"bench (<8)": "Bench (under 8 pts)", "rotation (8-15)": "Rotation (8–15 pts)",
              "starter (15-22)": "Starter (15–22 pts)", "star (22+)": "Star (22+ pts)"}


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _stamp() -> tuple:
    """Changes whenever data, models or your overrides change, so caches refresh."""
    return tuple(_mtime(p) for p in (service.GAMES_FILE, sync.SCHEDULE_FILE, sync.INJURIES_FILE, sync.ROSTERS_FILE,
                                     service.GAME_BUNDLE, service.PLAYER_BUNDLE, service.OVERRIDES_FILE))


# ---------------------------------------------------------------- cached loaders


@st.cache_data(show_spinner=False)
def _games(_k) -> pd.DataFrame:
    return service.load_games()


def games() -> pd.DataFrame:
    return _games(_mtime(service.GAMES_FILE))


@st.cache_resource(show_spinner=False)
def _bundle(kind: str, _k) -> dict:
    return service.load_bundle(kind)


def bundle(kind: str) -> dict:
    return _bundle(kind, _mtime(service.GAME_BUNDLE if kind == "games" else service.PLAYER_BUNDLE))


@st.cache_data(show_spinner=False)
def _report(name: str, _k) -> pd.DataFrame | None:
    return service.load_report(name)


def report(name: str) -> pd.DataFrame | None:
    return _report(name, _mtime(REPORTS_DIR / name))


@st.cache_data(show_spinner=False)
def _catalog(_k):
    g = service.load_games() if service.GAMES_FILE.exists() else None
    return (service.load_teams(g), service.load_schedule(), service.load_rosters(), service.load_injuries())


def teams() -> pd.DataFrame:
    return _catalog(_stamp())[0]


def schedule() -> pd.DataFrame | None:
    return _catalog(_stamp())[1]


def rosters() -> pd.DataFrame | None:
    return _catalog(_stamp())[2]


def injuries() -> pd.DataFrame:
    return _catalog(_stamp())[3]


@st.cache_data(show_spinner=False)
def _day(date: pd.Timestamp, _k) -> pd.DataFrame:
    return service.predict_day(games(), schedule(), bundle("games"), date, injuries(), service.load_overrides(),
                               rosters())


def day_predictions(date: pd.Timestamp) -> pd.DataFrame:
    return _day(date, _stamp())


@st.cache_data(show_spinner=False)
def _matchup(home, away, date, out, history_before, _k):
    g = games()
    history = g[g["game_date"] < history_before] if history_before is not None else g
    use_rosters = rosters() if date >= service.today() else None
    return service.predict_matchup(history, bundle("games"), bundle("players"), home, away, date, out, use_rosters)


def matchup(home: str, away: str, date: pd.Timestamp, out=(), history_before=None):
    return _matchup(home, away, date, tuple(sorted(out)), history_before, _stamp())


def require(fn, *args):
    """Call a loader; on missing data/models show what to do and stop the page."""
    try:
        return fn(*args)
    except service.NotReady as e:
        st.info(str(e), icon=":material/info:")
        st.page_link("views/data.py", label="Go to Data & updates", icon=":material/database:")
        st.stop()


# ---------------------------------------------------------------- names


def team_name(abbr: str, short: bool = False) -> str:
    t = teams().set_index("team")
    if abbr not in t.index:
        return abbr
    return t.loc[abbr, "short_name" if short else "name"]


def team_options() -> list[str]:
    return list(teams().sort_values("name")["team"])


def tipoff(row) -> str:
    """'7:30 PM ET' from '19:30'."""
    try:
        return pd.Timestamp(f"2000-01-01 {row['tipoff_et']}").strftime("%-I:%M %p") + " ET"
    except (ValueError, KeyError, TypeError):
        return ""


# ---------------------------------------------------------------- charts


def style(chart: alt.Chart, height: int = 280) -> alt.Chart:
    """Recessive axes and grid, thin marks; text stays in theme text colors."""
    return (
        chart.properties(height=height)
        .configure_axis(grid=True, gridOpacity=0.35, domain=False, tickSize=0, labelPadding=6,
                        titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
        .configure_view(strokeWidth=0)
        .configure_legend(orient="top", title=None, labelFontSize=12, symbolSize=80)
    )


def prob_bar(home: str, away: str, p_home: float, height: int = 34) -> alt.Chart:
    """Two-segment win-probability bar, away (orange) left and home (blue) right, like "Away @ Home"."""
    df = pd.DataFrame({"team": [team_name(away, True), team_name(home, True)], "side": ["Away", "Home"],
                       "p": [1 - p_home, p_home], "start": [0.0, 1 - p_home]})
    df["end"] = df["start"] + df["p"]
    df["label"] = df["team"] + " " + (df["p"] * 100).round().astype(int).astype(str) + "%"
    x = alt.X("start:Q", axis=None, scale=alt.Scale(domain=[0, 1]))
    bars = alt.Chart(df).mark_bar(height=height, cornerRadius=4, stroke="white", strokeWidth=2).encode(
        x=x, x2="end:Q",
        color=alt.Color("side:N", scale=alt.Scale(domain=["Home", "Away"], range=[BLUE, ORANGE]), legend=None),
        tooltip=[alt.Tooltip("team:N", title="Team"), alt.Tooltip("p:Q", title="Chance to win", format=".0%")])
    text = alt.Chart(df).mark_text(color="white", fontWeight="bold", fontSize=12).encode(
        x=alt.X("mid:Q", scale=alt.Scale(domain=[0, 1])), text="label:N").transform_calculate(
        mid="(datum.start + datum.end) / 2")
    return style(bars + text, height=height + 6)


def ranges_table(players: pd.DataFrame, extra: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Player projections as a readable table: '24.1 (18–31)' cells, full names."""
    t = players.sort_values("pts", ascending=False).copy()
    table = pd.DataFrame({"Player": t["player_name"].to_numpy(), "Minutes": t["minutes"].round(0).to_numpy()})
    for s in ("pts", "reb", "ast", "fg3m"):
        table[SHORT[s]] = [f"{v:.1f}  ({lo:.0f}–{hi:.0f})" for v, lo, hi in zip(t[s], t[f"{s}_lo"], t[f"{s}_hi"])]
    for col, values in (extra or {}).items():
        table[col] = t[values].to_numpy() if isinstance(values, str) else values
    config = {"Minutes": st.column_config.NumberColumn(format="%d")}
    return table, config
