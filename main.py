"""
End-to-end runner: ingest -> features -> model -> walk-forward backtest.

Run with no credentials:

    python main.py

It uses the deterministic synthetic play-by-play generator, builds features,
runs a time-ordered walk-forward backtest, and prints a metrics summary.
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from ingest import load_play_by_play          # noqa: E402
from features import build_features            # noqa: E402
from backtest import walk_forward_backtest     # noqa: E402


def _rule(width: int = 64) -> str:
    return "-" * width


def main() -> int:
    print(_rule())
    print("NBA play-by-play -> features -> model -> walk-forward backtest")
    print(_rule())

    # 1) ingest
    pbp = load_play_by_play(n_games=40, events_per_game=200, seed=42)
    print(f"[ingest]   {len(pbp):,} events across {pbp['game_id'].nunique()} games")

    # 2) features
    feats = build_features(pbp)
    print(
        f"[features] {len(feats):,} model-ready rows | "
        f"{len([c for c in feats.columns if c not in ('game_id','period','clock','team','player','target_next_score')])} features "
        f"| target base rate = {feats['target_next_score'].mean():.3f}"
    )

    # 3) + 4) model + walk-forward backtest
    res = walk_forward_backtest(feats, n_folds=5, threshold=0.55)
    print(f"[model]    backend = {res['backend']}")
    print(f"[backtest] walk-forward, {res['n_oos_rows']:,} out-of-sample rows")

    # ---- metrics summary table ----
    print()
    print(_rule())
    print("METRICS SUMMARY (out-of-sample, pooled across folds)")
    print(_rule())
    rows = [
        ("Base rate (P[target=1])", f"{res['base_rate']:.4f}"),
        ("Log loss", f"{res['log_loss']:.4f}"),
        ("Brier score", f"{res['brier']:.4f}"),
        ("ROI (profit per unit staked)", f"{res['roi']:+.4f}"),
        ("Bets placed", f"{res['n_bets']:,}"),
        ("Max drawdown (units)", f"{res['max_drawdown']:.2f}"),
    ]
    for name, val in rows:
        print(f"  {name:<32} {val:>12}")

    # ---- per-fold table ----
    print()
    print("PER-FOLD (time-ordered, train = all earlier games):")
    print(f"  {'fold':>4} {'n_train':>9} {'n_test':>8} {'log_loss':>10} {'brier':>8}")
    for fr in res["fold_reports"]:
        print(
            f"  {fr['fold']:>4} {fr['n_train']:>9,} {fr['n_test']:>8,} "
            f"{fr['log_loss']:>10.4f} {fr['brier']:>8.4f}"
        )

    # ---- calibration / reliability table ----
    print()
    print("CALIBRATION (reliability bins):")
    print(f"  {'bin':>6} {'mean_pred':>10} {'mean_actual':>12} {'n':>7}")
    for _, r in res["calibration"].iterrows():
        mp = "-" if r["n"] == 0 else f"{r['mean_pred']:.3f}"
        ma = "-" if r["n"] == 0 else f"{r['mean_actual']:.3f}"
        print(f"  {r['bin_center']:>6.2f} {mp:>10} {ma:>12} {int(r['n']):>7,}")

    print()
    print(_rule())
    print("Done. All metrics computed on time-ordered out-of-sample folds (no leakage).")
    print(_rule())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
