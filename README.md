> **⚠️ Proprietary — All Rights Reserved.** © 2026 Sandeep Grover. This repository is licensed to Sandeep Grover and may **not** be used, run, copied, modified, distributed, or used to train models without prior written permission. Public visibility does not grant a license. See [LICENSE](LICENSE).

---

# nba-feature-pipeline

NBA play-by-play to model-ready features, plus a walk-forward backtest that
reports calibration, log loss, Brier score, ROI, and max drawdown.

The repository runs end-to-end with no external credentials: a deterministic
synthetic play-by-play generator stands in for a live feed, so you can clone,
install, and `python main.py` in under a minute. The schema and the
feature/model/backtest code are identical for synthetic and live data, so
wiring a real source (nba_api or Snowflake) is a localized change in
`src/ingest.py`.

## What it does

1. Ingests play-by-play events (game_id, period, clock, team, player,
   event_type, home_score, away_score).
2. Engineers model-ready features per event with no look-ahead.
3. Trains a gradient-boosted classifier (XGBoost, with an sklearn fallback).
4. Backtests with a time-ordered walk-forward split and reports the metrics a
   trading-style workflow cares about.

## Architecture

```
  +-----------+      +------------+      +---------+      +------------+
  |  ingest   | ---> |  features  | ---> |  model  | ---> |  backtest  |
  +-----------+      +------------+      +---------+      +------------+
  play-by-play       no-leakage         XGBoost /         walk-forward,
  events             features           sklearn GBM       calibration,
  (synthetic or      (game-state +      fit /             log loss, Brier,
   nba_api /         player context)    predict_proba     ROI, drawdown
   Snowflake)
```

- `src/ingest.py`    load or simulate play-by-play. Synthetic generator is
  seeded for reproducibility; nba_api and Snowflake hooks are documented stubs.
- `src/features.py`  rolling player minutes / fatigue proxy, lineup/rotation
  indicator, foul-trouble flag (>= 4 fouls), rest days, game-state (score
  differential, time remaining), home/away. All shifted to avoid leakage.
- `src/model.py`     `OutcomeModel` with a clean `fit` / `predict_proba`
  interface. XGBoost by default, sklearn `GradientBoostingClassifier` fallback.
- `src/backtest.py`  time-ordered walk-forward evaluation. No future data ever
  reaches training.
- `main.py`          ties it all together and prints a metrics summary.

## Features engineered

| Feature                | Meaning                                                  |
| ---------------------- | -------------------------------------------------------- |
| player_minutes_proxy   | cumulative prior actions by the player in the game       |
| fatigue                | normalized minutes proxy (smooth fatigue signal)         |
| on_court               | rotation indicator (player acted within recent window)   |
| player_fouls           | running foul count for the player                        |
| foul_trouble           | 1 if player_fouls >= 4                                   |
| rest_days              | days of rest going into the game                         |
| score_diff             | home_score - away_score                                  |
| time_remaining         | seconds left in the game (period + clock)                |
| is_home                | 1 if the acting team is home                             |

Target: `target_next_score` is 1 if the next scoring event in the game is by
the team currently in possession, else 0. A clean, well-defined, no-leakage
binary outcome.

## Metrics explained

- Log loss: penalizes confident wrong probabilities. Lower is better. From
  `sklearn.metrics.log_loss`.
- Brier score: mean squared error between predicted probability and outcome.
  Lower is better. Computed by hand.
- Calibration (reliability bins): groups predictions into probability bins and
  compares mean predicted probability vs mean actual outcome per bin. A
  well-calibrated model has mean_pred close to mean_actual in every bin.
- ROI: profit per unit staked under a transparent flat-stake market rule (back
  the side the model favours past a threshold, payout from assumed decimal
  odds). Swapping in real closing odds is a one-line change.
- Max drawdown: largest peak-to-trough drop of the cumulative bankroll over the
  backtest, the standard downside-risk measure.

## Setup and run

```bash
pip install -r requirements.txt
python main.py
```

That prints a metrics summary table, a per-fold table, and a calibration table.
No API keys or credentials are needed for the demo.

## Wiring a real data source

`src/ingest.py` ships documented hooks for nba_api and Snowflake that are
stubbed for the demo (calling them raises `NotImplementedError` so the pipeline
cannot silently run on empty live data). Map the live source into the schema at
the top of `ingest.py` and the rest of the pipeline runs unchanged.

## Notes

- The synthetic feed is intentionally near-random on the demo target, so the
  reported numbers reflect an honest baseline rather than an inflated result.
  On real play-by-play with informative features, the same pipeline produces
  meaningful separation; the code path is identical.
- Everything is deterministic given the seeds, so runs are reproducible.
