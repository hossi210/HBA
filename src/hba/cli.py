"""Command-line entry point: ``uv run hba <command>``.

    hba sync                        # update everything from ESPN (real teams, players, schedule, injuries)
    hba synth                       # generate synthetic logs (offline dev)
    hba ingest path/to/logs.csv     # normalize a downloaded CSV (e.g. Hugging Face dataset)
    hba fetch 2023-24 2024-25       # pull logs from NBA.com via nba_api
    hba train                       # Phases 1-2: player stat models (minutes-first)
    hba games                       # Phase 3: game outcome models
    hba predict LAL BOS             # projections for an upcoming game (home first)
    hba dashboard                   # open the web dashboard
"""

from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hba.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from hba.service import GAME_BUNDLE, GAMES_FILE, PLAYER_BUNDLE

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def _load_games() -> pd.DataFrame:
    if not GAMES_FILE.exists():
        raise SystemExit(f"No data at {GAMES_FILE}. Run `hba ingest`, `hba fetch` or `hba synth` first.")
    return pd.read_csv(GAMES_FILE, parse_dates=["game_date"], dtype={"game_id": str})


def _save_games(df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(GAMES_FILE, index=False)
    print(f"Saved {len(df):,} player-games, {df['player_id'].nunique():,} players, "
          f"seasons {', '.join(sorted(df['season'].unique()))} -> {GAMES_FILE}")


def cmd_sync(args) -> None:
    from hba.data.sync import sync

    result = sync(seasons=args.seasons, injuries_only=args.injuries_only)
    print("Done:", ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in result.items()))


def cmd_synth(args) -> None:
    from hba.data.synthetic import generate

    _save_games(generate(seasons=args.seasons))


def cmd_ingest(args) -> None:
    from hba.data.ingest import load_csv

    _save_games(load_csv(args.csv))


def cmd_fetch(args) -> None:
    from hba.data.ingest import fetch_nba_api

    _save_games(fetch_nba_api(args.seasons))


def _pred_vs_actual_plot(report, path) -> None:
    col = f"pred_{report.best_model}"
    fig, ax = plt.subplots(figsize=(6, 6))
    sample = report.predictions.sample(min(3000, len(report.predictions)), random_state=0)
    ax.scatter(sample[col], sample[report.target], s=4, alpha=0.3)
    lim = [0, max(sample[report.target].max(), sample[col].max())]
    ax.plot(lim, lim, color="black", lw=1)
    ax.set(xlabel=f"Predicted {report.target}", ylabel=f"Actual {report.target}",
           title=f"{report.best_model}, {report.test_season} (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cmd_train(args) -> None:
    from hba.features.player import build_player_features
    from hba.models.player_stat import (STAT_TARGETS, add_predicted_minutes, chronological_split,
                                        fit_production, run_experiment)

    features = build_player_features(_load_games())
    split = add_predicted_minutes(chronological_split(features, args.test_season))
    targets = STAT_TARGETS if args.target == "all" else [args.target]

    reports, summary = {}, []
    for target in ["minutes", *targets] if args.target == "all" else targets:
        report = run_experiment(split, target=target, coverage=args.coverage, compare_phases=args.compare_phases)
        print(f"\n=== {target.upper()} | test season {report.test_season} | "
              f"train {report.n_train:,} rows, test {report.n_test:,} rows ===\n")
        print(report.overall.round(3).to_string())
        print("\nMAE by player role:")
        print(report.by_role.round(3).to_string())
        if not report.feature_importance.empty:
            print(f"\n{report.best_model} feature importance (top 6):")
            print(report.feature_importance.head(6).round(3).to_string())

        out_dir = REPORTS_DIR / target
        out_dir.mkdir(parents=True, exist_ok=True)
        report.overall.to_csv(out_dir / "metrics.csv")
        report.predictions.to_csv(out_dir / "test_predictions.csv", index=False)
        _pred_vs_actual_plot(report, out_dir / "pred_vs_actual.png")

        base = report.overall.loc["baseline_last5", "mae"]
        best = report.overall.loc[report.best_model]
        summary.append({"target": target, "best_model": report.best_model, "baseline_mae": base,
                        "best_mae": best["mae"], "improvement": 1 - best["mae"] / base,
                        "interval_coverage": best["interval_coverage"]})
        if target != "minutes":
            reports[target] = report

    print("\n=== SUMMARY ===")
    print(pd.DataFrame(summary).set_index("target").round(3).to_string())
    pd.DataFrame(summary).to_csv(REPORTS_DIR / "player_summary.csv", index=False)

    if args.target == "all":
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(fit_production(features, reports), PLAYER_BUNDLE)
        print(f"\nProduction player models (all seasons) saved to {PLAYER_BUNDLE}")


def cmd_games(args) -> None:
    from hba.features.availability import team_availability
    from hba.features.team import build_game_features, build_team_games
    from hba.models.game import fit_production, run_game_experiment

    games = _load_games()
    features = build_game_features(build_team_games(games), availability=team_availability(games))
    report = run_game_experiment(features, test_season=args.test_season)

    print(f"\n=== GAMES | test season {report.test_season} | train {report.n_train:,} games, "
          f"test {report.n_test:,} games ===\n")
    print("Win probability (lower log loss / Brier is better):")
    print(report.win_metrics.round(4).to_string())
    print("\nScore projection MAE (points):")
    print(report.score_metrics.round(2).to_string())
    print("\nCalibration of logistic model (predicted vs observed home win rate):")
    print(report.calibration.round(3).to_string(index=False))
    print("\nLogistic coefficients (standardized features):")
    print(report.coefficients.round(3).to_string())

    out_dir = REPORTS_DIR / "games"
    out_dir.mkdir(parents=True, exist_ok=True)
    report.win_metrics.to_csv(out_dir / "win_metrics.csv")
    report.score_metrics.to_csv(out_dir / "score_metrics.csv")
    report.predictions.to_csv(out_dir / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="perfect calibration")
    ax.plot(report.calibration["mean_predicted"], report.calibration["observed_home_win_rate"],
            marker="o", label="logistic")
    ax.set(xlabel="Predicted home win probability", ylabel="Observed home win rate",
           title=f"Calibration, {report.test_season} (test)", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration.png", dpi=120)
    plt.close(fig)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit_production(features), GAME_BUNDLE)
    print(f"\nReports in {out_dir}; production game models saved to {GAME_BUNDLE}")


def cmd_predict(args) -> None:
    from hba import service
    from hba.upcoming import default_date

    try:
        games = service.load_games()
        game_bundle, player_bundle = service.load_bundle("games"), service.load_bundle("players")
    except service.NotReady as e:
        raise SystemExit(str(e))
    home, away = args.home.upper(), args.away.upper()
    known = set(games["team"])
    for t in (home, away):
        if t not in known:
            raise SystemExit(f"Unknown team {t}. Known: {', '.join(sorted(known))}")
    date = pd.Timestamp(args.date) if args.date else default_date(games)
    names = games.drop_duplicates("player_id").set_index("player_name")["player_id"]
    unknown = [n for n in args.out if n not in names.index]
    if unknown:
        raise SystemExit(f"Unknown player(s) for --out: {', '.join(unknown)}")

    pred = service.predict_matchup(games, game_bundle, player_bundle, home, away, date,
                                   out=names[args.out].tolist())
    g = pred.game
    print(f"\n{away} @ {home} — {date:%Y-%m-%d}\n")
    print(f"  Win probability   {home} {g.p_home_win:.0%}  |  {away} {g.p_away_win:.0%}   (Elo alone: {home} "
          f"{g.elo_p_home:.0%})")
    print(f"  Projected score   {home} {g.pred_home_pts:.0f} - {g.pred_away_pts:.0f} {away}   "
          f"(margin {g.pred_margin:+.1f})")
    if args.out:
        print(f"  Ruled out         {', '.join(args.out)}")

    for team in (home, away):
        t = pred.players[pred.players["team"] == team].sort_values("pts", ascending=False)
        if t.empty:
            continue
        table = pd.DataFrame({
            "player": t["player_name"],
            "min": t["minutes"].round(1),
            **{s.upper(): [f"{v:.1f} ({lo:.0f}-{hi:.0f})" for v, lo, hi in zip(t[s], t[f"{s}_lo"], t[f"{s}_hi"])]
               for s in ("pts", "reb", "ast", "fg3m")},
        })
        print(f"\n  {team} (stat: projection, 80% range)")
        print(table.to_string(index=False))


def cmd_dashboard(args) -> None:
    import subprocess
    import sys
    from pathlib import Path

    app = Path(__file__).parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
                    "--browser.gatherUsageStats", "false"],
                   check=False)


def main() -> None:
    parser = argparse.ArgumentParser(prog="hba", description="HBA — Hossi's Basketball Analytics")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("sync", help="update teams, schedule, rosters, injuries and box scores from ESPN")
    p.add_argument("--seasons", type=int, default=2, help="current season plus previous ones (default 2)")
    p.add_argument("--injuries-only", action="store_true", help="just refresh the injury report (seconds)")
    p.set_defaults(func=cmd_sync)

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
    p.add_argument("--target", default="all", choices=["all", "pts", "reb", "ast", "fg3m", "minutes"])
    p.add_argument("--coverage", type=float, default=0.8, help="prediction interval coverage")
    p.add_argument("--test-season", default=None)
    p.add_argument("--compare-phases", action="store_true",
                   help="also train the Phase 1-3 feature set to measure the Phase 4 gain (slower)")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("games", help="train and evaluate game outcome models")
    p.add_argument("--test-season", default=None)
    p.set_defaults(func=cmd_games)

    p = sub.add_parser("predict", help="predict an upcoming game and both rosters")
    p.add_argument("home")
    p.add_argument("away")
    p.add_argument("--date", default=None, help="YYYY-MM-DD (default: day after latest data)")
    p.add_argument("--out", nargs="*", default=[], metavar="PLAYER", help="players ruled out (full names)")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("dashboard", help="open the Streamlit dashboard")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(func=cmd_dashboard)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
