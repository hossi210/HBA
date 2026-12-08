# HBA — Hossi's Basketball Analytics

A personal NBA analytics and prediction engine. Simple models first, then prove they beat
a baseline, then make them smarter.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Player points: baseline vs Linear Regression vs Random Forest, with prediction intervals | **done** |
| 2 | Rebounds, assists, threes; predict minutes first and feed it into the stat models | targets wired up (`--target`), minutes-first not yet |
| 3 | Game outcomes: logistic regression, Elo, calibration (log loss, Brier) | next |
| 4 | Context: injuries, lineups, rotations | later |
| — | SQLite → FastAPI → Streamlit | added when they solve a real problem |

## Setup

```bash
uv sync                  # core
uv sync --extra fetch    # adds nba_api for downloading from NBA.com
```

## Usage

Get data (pick one):

```bash
uv run hba ingest path/to/nba_player_game_logs.csv   # Hugging Face CSV or any NBA.com-style export
uv run hba fetch 2022-23 2023-24 2024-25 2025-26       # nba_api
uv run hba synth                                      # synthetic data, offline development only
```

Train and evaluate (the latest season is the test set by default):

```bash
uv run hba train --target pts
uv run hba train --target reb --coverage 0.9
```

Outputs go to `reports/<target>/`: `metrics.csv`, `test_predictions.csv` (with interval bounds
per model), and `pred_vs_actual.png`.

Tests:

```bash
uv run pytest
```

## How it works

```
src/hba/
  data/ingest.py        any game-log CSV / nba_api -> one canonical player-game table
  data/synthetic.py     realistic fake logs (home edge, defence, back-to-backs, form) for dev/tests
  features/player.py    pre-game features: last 5/10 averages, season avg, rest, opponent defence
  models/player_stat.py chronological split, 3 models, conformal intervals, metrics by player role
  cli.py                `hba` command
```

**No leakage.** Every feature is computed from games strictly before the one being predicted
(`shift(1)` before every rolling window). `tests/test_features.py` enforces this by scrambling
all stats from a date onward and checking that features on that date don't change.

**Honest evaluation.** Train on earlier seasons, test on the latest season. Never a random split.

**Intervals.** Split conformal prediction: the last 20% of the training period is held out,
residual quantiles are measured per player role (bench / rotation / starter / star), and those
widen the point prediction. The test set reports actual coverage, so "80% interval" is checked,
not assumed.

**Opponent defence** is currently the opponent's average points allowed over its previous 15
games. It's pace-unadjusted; a possessions-based defensive rating comes with team box scores.

## Synthetic-data sanity check (not real NBA results)

| model | MAE | RMSE | 80% interval coverage |
|---|---|---|---|
| baseline (last 5 avg) | 3.53 | 4.60 | 0.81 |
| linear regression | 3.33 | 4.33 | 0.79 |
| random forest | 3.31 | 4.30 | 0.79 |

This only shows the pipeline works and the models find signal planted in the data. Real numbers
come once the actual dataset is ingested.
