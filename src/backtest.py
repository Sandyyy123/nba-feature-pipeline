"""
Backtest layer: time-ordered walk-forward evaluation with no leakage.

The backtest splits games into ordered folds. For each fold it trains on all
games strictly before the fold and predicts on the fold's games, so no future
information ever leaks into training. It reports:

    log_loss      : sklearn.metrics.log_loss (lower is better).
    brier         : mean squared error of probabilities vs outcome
                    (implemented by hand; lower is better).
    calibration   : reliability bins -> (bin_center, mean_pred, mean_actual, n).
    roi           : return on investment of a flat-stake market-style rule.
    max_drawdown  : largest peak-to-trough drop of the cumulative bankroll.

ROI market rule (simple, transparent)
-------------------------------------
We treat each predicted probability p as a price on a fair-odds binary market.
A flat 1-unit bet is placed on the side the model favours (back YES if
p >= threshold, back NO if p <= 1 - threshold; otherwise no bet). Payout uses
decimal odds implied by an assumed market price `market_p` (default 0.5, i.e.
even money with a small `vig`). Profit per resolved bet:

    back YES, outcome 1 : + (1/dec_odds_yes - 1)         (win)
    back YES, outcome 0 : - 1                            (loss)

This is intentionally a clean, fully-specified toy market so the ROI number is
reproducible; swapping in real closing odds is a one-line change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss as sk_log_loss

from features import FEATURE_COLS
from model import OutcomeModel


# ----------------------------- metrics --------------------------------------
def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    """Brier score = mean((p - y)^2). Lower is better."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y_true) ** 2))


def reliability_bins(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Calibration / reliability table over `n_bins` equal-width prob bins."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges, right=False) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        center = (edges[b] + edges[b + 1]) / 2.0
        if n == 0:
            rows.append((round(center, 3), np.nan, np.nan, 0))
        else:
            rows.append(
                (round(center, 3), float(p[mask].mean()), float(y_true[mask].mean()), n)
            )
    return pd.DataFrame(rows, columns=["bin_center", "mean_pred", "mean_actual", "n"])


def max_drawdown(equity_curve: np.ndarray) -> float:
    """Largest peak-to-trough drop of a cumulative bankroll curve (>= 0)."""
    equity_curve = np.asarray(equity_curve, dtype=float)
    if equity_curve.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = running_max - equity_curve
    return float(np.max(drawdowns))


def flat_stake_roi(
    y_true: np.ndarray,
    p: np.ndarray,
    threshold: float = 0.55,
    market_p: float = 0.5,
    vig: float = 0.04,
):
    """Flat 1-unit stake market-style rule. Returns (roi, equity_curve, n_bets).

    Decimal odds for YES are derived from the market price inflated by vig:
        dec_yes = 1 / (market_p * (1 + vig))
        dec_no  = 1 / ((1 - market_p) * (1 + vig))
    The model backs YES when p >= threshold and NO when p <= 1 - threshold.
    """
    y_true = np.asarray(y_true, dtype=int)
    p = np.asarray(p, dtype=float)

    dec_yes = 1.0 / (market_p * (1.0 + vig))
    dec_no = 1.0 / ((1.0 - market_p) * (1.0 + vig))

    profits = []
    for pi, yi in zip(p, y_true):
        if pi >= threshold:  # back YES, stake 1 unit
            profits.append((dec_yes - 1.0) if yi == 1 else -1.0)
        elif pi <= 1.0 - threshold:  # back NO, stake 1 unit
            profits.append((dec_no - 1.0) if yi == 0 else -1.0)
        # else: no bet (skip)

    if not profits:
        return 0.0, np.array([0.0]), 0

    profits = np.asarray(profits, dtype=float)
    equity = np.cumsum(profits)
    roi = float(profits.sum() / len(profits))  # profit per unit staked
    return roi, equity, int(len(profits))


# ----------------------------- walk-forward ---------------------------------
def walk_forward_backtest(features: pd.DataFrame, n_folds: int = 5, threshold: float = 0.55):
    """Time-ordered walk-forward backtest over games.

    Games are sorted by game_id (which is creation/time order in the synthetic
    feed) and split into `n_folds` contiguous folds. Fold k trains on all games
    before it and tests on fold k. Predictions are pooled across folds for the
    aggregate metrics.

    Returns a dict of metrics plus the pooled out-of-sample predictions.
    """
    games = sorted(features["game_id"].unique())
    if len(games) < n_folds + 1:
        raise ValueError("need at least n_folds+1 games for a walk-forward backtest")

    folds = np.array_split(games, n_folds + 1)  # first fold is train-only seed
    all_y, all_p = [], []
    fold_reports = []

    for k in range(1, len(folds)):
        train_games = np.concatenate(folds[:k])
        test_games = folds[k]
        tr = features[features["game_id"].isin(train_games)]
        te = features[features["game_id"].isin(test_games)]
        if te.empty or tr.empty:
            continue

        model = OutcomeModel().fit(tr[FEATURE_COLS], tr["target_next_score"])
        p = model.predict_proba(te[FEATURE_COLS])
        y = te["target_next_score"].to_numpy()

        all_y.append(y)
        all_p.append(p)
        fold_reports.append(
            {
                "fold": k,
                "n_train": len(tr),
                "n_test": len(te),
                "log_loss": float(sk_log_loss(y, p, labels=[0, 1])),
                "brier": brier_score(y, p),
            }
        )

    y_all = np.concatenate(all_y)
    p_all = np.concatenate(all_p)

    roi, equity, n_bets = flat_stake_roi(y_all, p_all, threshold=threshold)

    return {
        "backend": OutcomeModel().backend,
        "n_oos_rows": int(len(y_all)),
        "log_loss": float(sk_log_loss(y_all, p_all, labels=[0, 1])),
        "brier": brier_score(y_all, p_all),
        "calibration": reliability_bins(y_all, p_all),
        "roi": roi,
        "n_bets": n_bets,
        "max_drawdown": max_drawdown(equity),
        "base_rate": float(y_all.mean()),
        "fold_reports": fold_reports,
        "y_oos": y_all,
        "p_oos": p_all,
    }
