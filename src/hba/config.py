"""Project paths and shared constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

# The canonical player-game table every other module relies on.
# One row = one player in one game.
PLAYER_GAME_COLUMNS = [
    "game_id",
    "game_date",
    "season",
    "player_id",
    "player_name",
    "team",
    "opponent",
    "is_home",
    "minutes",
    "pts",
    "reb",
    "ast",
    "fg3m",
    "fga",
    "fta",
    "tov",
    "stl",
    "blk",
]

STAT_COLUMNS = ["minutes", "pts", "reb", "ast", "fg3m", "fga", "fta", "tov", "stl", "blk"]

RANDOM_SEED = 42
