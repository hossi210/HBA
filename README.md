# HBA — Hossi's Basketball Analytics

A personal NBA analytics and prediction engine. Simple models first, then prove they beat
a baseline, then make them smarter.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Player points: baseline vs Linear Regression vs Random Forest, with prediction intervals | done |
| 2 | Points, rebounds, assists, threes; minutes predicted first and fed into the stat models | done |
| 3 | Game outcomes: Elo + logistic regression, projected scores, calibration (log loss, Brier) | done |
| 4 | Context: who is missing, minutes restrictions on return, role changes, opponent tendencies | done |
| — | Streamlit dashboard | done |
| — | SQLite prediction log, FastAPI | added when they solve a real problem |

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
uv run hba train                  # minutes, pts, reb, ast, fg3m: 5 models each (~5 min)
uv run hba train --target pts     # one target, quicker (no production models saved)
uv run hba games                  # game outcome models
```

Predict an upcoming game (home team first); needs `train` and `games` to have run:

```bash
uv run hba predict BOS LAL --date 2025-01-15
```

This prints win probabilities, a projected score, and a projection with an 80% range for
every player in both teams' current rotations.

Outputs: `reports/<target>/` (metrics, every test prediction with interval bounds,
predicted-vs-actual plot), `reports/games/` (win and score metrics, test predictions,
`calibration.png`), and trained production models in `models/`.

Dashboard:

```bash
uv run hba dashboard              # opens http://localhost:8501
```

| Page | What it shows |
|---|---|
| Games | Pick home/away/date, rule players out; win probability, projected score, the pre-game numbers behind it, every player's projection with an 80% range |
| Players | Search a player: recent form, next-game projection vs their normal output, game log with rolling averages, home/away / rest / season / opponent splits, test-season predicted vs actual |
| Model performance | Game accuracy, log loss, Brier, calibration curve, accuracy through the season; per-stat error vs baseline and by player role |
| Data & models | What's loaded, model freshness, upload a CSV, fetch from NBA.com, retrain buttons |

Tests:

```bash
uv run pytest
```

## How it works

```
src/hba/
  data/ingest.py        any game-log CSV / nba_api -> one canonical player-game table
  data/synthetic.py     realistic fake logs (home edge, defence, back-to-backs, form) for dev/tests
  features/player.py    pre-game player features: last 5/10 averages, per-minute rates, rest, opponent defence
  features/team.py      team-game table, Elo, rolling form, season record, rest / back-to-backs
  features/availability.py  missing rotation players and their usual output; games since returning
  models/player_stat.py minutes model, 5 stat models per target, conformal intervals, metrics by role
  models/game.py        win probability (Elo, logistic) and score projection (margin + total)
  upcoming.py           feature rows for unplayed games, via the same feature code as training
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

**Minutes first.** A random forest predicts minutes, and the stat models get two extra
features: predicted minutes, and per-minute rate over the last 10 games × predicted minutes.
Training rows get *out-of-fold* predicted minutes, so the stat models never learn from
minutes predictions that are better than they would be on new data.

**Elo.** Starts at 1500, K = 20, 70-point home advantage, margin-of-victory multiplier,
and 25% regression to the mean between seasons. Ratings stored with each game are pre-game.

**Game probabilities** are judged on log loss, Brier score and a calibration curve, not just
accuracy. A model that says 70% should win about 70% of the time.

**Upcoming games** are appended to history with unknown stats and run through the same
feature code as training, so a prediction for tonight is built exactly the way the models
were evaluated.

**Availability (Phase 4).** For every team-game the model knows which rotation players are missing
(appeared in one of the team's previous 5 games but not this one) and what they usually provide
(last-10 minutes and points). Players get: teammates' missing minutes and points (who absorbs the
shots), the opponent's missing points, games missed right before this one, games since returning
(minutes restrictions), and last-3 vs last-10 minutes (role changes). The game model gets each side's
missing points. For upcoming games, absences are whoever you rule out (`--out` on the CLI, or the
dashboard).

The one piece of same-game information used is *who plays*, which is public before tip-off
(injury reports, inactive lists). A player who already appears for another team counts as moved,
not missing, but only if that happened before the game; no future trades leak in.

**Opponent defence** per stat: what the opponent has allowed in points, rebounds, assists and
threes over its last 15 games. It's pace-unadjusted; a possessions-based defensive rating comes
with team box scores.

## Synthetic-data sanity check (not real NBA results)

Player stats, test season, mean absolute error (`hba train --compare-phases`):

| target | baseline (last 5) | best Phase 1–3 model | Phase 4 (with availability) | Phase 4 gain | 80% range coverage |
|---|---|---|---|---|---|
| minutes | 4.40 | 4.27 | 3.81 | −10.7% | 0.81 |
| pts | 4.04 | 3.85 | 3.68 | −4.3% | 0.78 |
| reb | 2.04 | 1.95 | 1.92 | −1.4% | 0.80 |
| ast | 1.62 | 1.56 | 1.53 | −1.5% | 0.81 |
| fg3m | 0.84 | 0.81 | 0.80 | −0.7% | 0.79 |

Games, test season:

| model | accuracy | log loss | Brier |
|---|---|---|---|
| home team always | 0.624 | 0.665 | 0.236 |
| Elo | 0.745 | 0.526 | 0.176 |
| logistic, Phase 3 features | 0.746 | 0.521 | 0.173 |
| logistic + who's missing (Phase 4) | 0.742 | 0.513 | 0.171 |

These show the pipeline works and the models find the effects planted in the data (injuries,
minutes redistribution, restrictions on return). The synthetic league has bigger gaps between teams
than the real NBA, and its effect sizes were chosen by hand. Real numbers come once the actual
dataset is ingested.
