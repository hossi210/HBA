"""Command-line entry point: ``uv run hba <command>``.

    hba synth                       # generate synthetic logs (offline dev)
    hba ingest path/to/logs.csv     # normalize a downloaded CSV (e.g. Hugging Face dataset)
    hba fetch 2023-24 2024-25       # pull logs from NBA.com via nba_api
    hba train --target pts          # Phase 1: baseline vs LR vs RF
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hba.config import PROCESSED_DIR, REPORTS_DIR

GAMES_FILE = PROCESSED_DIR / "player_games.csv"


def _save_games(df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(GAMES_FILE, index=False)
    print(f"Saved {len(df):,} player-games, {df['player_id'].nunique():,} players, "
          f"seasons {', '.join(sorted(df['season'].unique()))} -> {GAMES_FILE}")


def cmd_synth(args) -> None:
    from hba.data.synthetic import generate

    _save_games(generate(seasons=args.seasons))


def cmd_ingest(args) -> None:
    from hba.data.ingest import load_csv

    _save_games(load_csv(args.csv))


def cmd_fetch(args) -> None:
    from hba.data.ingest import fetch_nba_api

    _save_games(fetch_nba_api(args.seasons))


def cmd_train(args) -> None:
    from hba.features.player import build_player_features
    from hba.models.player_stat import run_experiment

    games = pd.read_csv(GAMES_FILE, parse_dates=["game_date"])
    features = build_player_features(games)
    report = run_experiment(features, target=args.target, coverage=args.coverage, test_season=args.test_season)

    pd.set_option("display.width", 140)
    print(f"\n=== {args.target.upper()} | test season {report.test_season} | "
          f"train {report.n_train:,} rows, test {report.n_test:,} rows ===\n")
    print(report.overall.round(3).to_string())
    print("\nMAE by player role:")
    print(report.by_role.round(3).to_string())
    print("\nRandom forest feature importance (top 8):")
    print(report.feature_importance.head(8).round(3).to_string())

    out_dir = REPORTS_DIR / args.target
    out_dir.mkdir(parents=True, exist_ok=True)
    report.overall.to_csv(out_dir / "metrics.csv")
    report.predictions.to_csv(out_dir / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    sample = report.predictions.sample(min(3000, len(report.predictions)), random_state=0)
    ax.scatter(sample["pred_random_forest"], sample[args.target], s=4, alpha=0.3)
    lim = [0, max(sample[args.target].max(), sample["pred_random_forest"].max())]
    ax.plot(lim, lim, color="black", lw=1)
    ax.set(xlabel=f"Predicted {args.target}", ylabel=f"Actual {args.target}",
           title=f"Random forest, {report.test_season} (test)")
    fig.tight_layout()
    fig.savefig(out_dir / "pred_vs_actual.png", dpi=120)
    print(f"\nReports written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="hba", description="HBA — Hossi's Basketball Analytics")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("synth", help="generate synthetic game logs")
    p.add_argument("--seasons", type=int, default=3)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("ingest", help="normalize a game-log CSV into data/processed")
    p.add_argument("csv")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("fetch", help="download game logs via nba_api")
    p.add_argument("seasons", nargs="+", help='e.g. "2023-24"')
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("train", help="train and evaluate player stat models")
    p.add_argument("--target", default="pts", choices=["pts", "reb", "ast", "fg3m", "minutes"])
    p.add_argument("--coverage", type=float, default=0.8, help="prediction interval coverage")
    p.add_argument("--test-season", default=None)
    p.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
