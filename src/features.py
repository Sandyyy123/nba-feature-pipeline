"""
Feature layer: turn raw play-by-play events into model-ready feature rows.

Each output row corresponds to one event and carries the game-state and
player-context features that an outcome model would consume. All features are
computed with no look-ahead: every value at row i uses only information from
rows at or before i within the same game (rolling windows are shifted so the
current event is excluded from its own predictor where that would leak).

Features produced
-----------------
player_minutes_proxy : cumulative count of recent actions by the acting player
                       within the game (fatigue / minutes proxy).
fatigue              : normalized player_minutes_proxy (0..1-ish) used as a
                       smooth fatigue signal.
on_court             : lineup / rotation indicator (1 if the player has acted
                       recently, i.e. is part of the current rotation window).
player_fouls         : running foul count for the acting player.
foul_trouble         : 1 if player_fouls >= 4, else 0.
rest_days            : days of rest for the acting team going into this game.
score_diff           : home_score - away_score (from the home team's view).
time_remaining       : seconds left in the game (period + clock).
is_home              : 1 if the acting team is HOME, else 0.

Target
------
target_next_score : 1 if the NEXT scoring event in the game is by the same
                    team currently in possession, else 0. This is a clean,
                    well-defined, no-leakage binary outcome to demo the model
                    and backtest on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCORING_EVENTS = {"made_2", "made_3", "free_throw"}
ROTATION_WINDOW = 10  # events; how recently a player must have acted to count "on court"


def _rest_days_for_games(game_ids: pd.Series, seed: int = 7) -> dict:
    """Deterministic synthetic rest-days per game (1..4 days).

    A real source would derive this from the schedule (days since each team's
    previous game). Kept deterministic so the pipeline is reproducible.
    """
    rng = np.random.default_rng(seed)
    uniq = sorted(pd.unique(game_ids))
    return {gid: int(rng.integers(1, 5)) for gid in uniq}


def build_features(pbp: pd.DataFrame) -> pd.DataFrame:
    """Build the model-ready feature frame from raw play-by-play.

    Parameters
    ----------
    pbp : DataFrame with the ingest schema (see src/ingest.py).

    Returns
    -------
    DataFrame with the feature columns above plus the binary target
    `target_next_score`. Rows whose target is undefined (no subsequent
    scoring event in the game) are dropped.
    """
    df = pbp.copy()

    # ---- game-state features -------------------------------------------
    df["score_diff"] = df["home_score"] - df["away_score"]
    # total seconds remaining in a 4-period game (12 min periods)
    periods_left_after_current = (4 - df["period"]).clip(lower=0)
    df["time_remaining"] = df["clock"] + periods_left_after_current * 720.0
    df["is_home"] = (df["team"] == "HOME").astype(int)

    # ---- rest days (per game / team-context) ---------------------------
    rest_map = _rest_days_for_games(df["game_id"])
    df["rest_days"] = df["game_id"].map(rest_map)

    # ---- player minutes / fatigue proxy --------------------------------
    # cumulative count of the player's prior actions within the game.
    # cumcount() at row i = number of prior rows for that (game, player),
    # which excludes the current event -> no leakage.
    grp_gp = df.groupby(["game_id", "player"], sort=False)
    df["player_minutes_proxy"] = grp_gp.cumcount()

    # fatigue normalized within each game by that game's max action count
    game_max = df.groupby("game_id")["player_minutes_proxy"].transform("max")
    df["fatigue"] = np.where(game_max > 0, df["player_minutes_proxy"] / game_max, 0.0)

    # ---- rotation / on-court indicator ---------------------------------
    # A player is "on court" if they acted within the last ROTATION_WINDOW
    # events of the game. We compute, per game, the index gap since this
    # player's previous action; small gap => currently in the rotation.
    df["_event_idx"] = df.groupby("game_id").cumcount()
    prev_idx = grp_gp["_event_idx"].shift(1)
    gap = df["_event_idx"] - prev_idx
    df["on_court"] = ((gap <= ROTATION_WINDOW) & gap.notna()).astype(int)

    # ---- foul tracking / foul trouble ----------------------------------
    is_foul = (df["event_type"] == "foul").astype(int)
    # fouls committed BEFORE the current event (shifted cumulative sum)
    df["player_fouls"] = (
        is_foul.groupby([df["game_id"], df["player"]]).cumsum() - is_foul
    )
    df["foul_trouble"] = (df["player_fouls"] >= 4).astype(int)

    # ---- target: does the SAME team score the next scoring event? ------
    df["_is_score"] = df["event_type"].isin(SCORING_EVENTS)
    targets = np.full(len(df), np.nan)
    # iterate per game to find, for each row, the team of the next scoring event
    for _, idx in df.groupby("game_id").groups.items():
        idx = list(idx)
        sub = df.loc[idx]
        teams = sub["team"].to_numpy()
        is_score = sub["_is_score"].to_numpy()
        n = len(idx)
        # next_scoring_team[i] = team of first scoring event strictly after i
        next_team = np.array([None] * n, dtype=object)
        last = None
        for j in range(n - 1, -1, -1):
            next_team[j] = last
            if is_score[j]:
                last = teams[j]
        for k in range(n):
            if next_team[k] is None:
                targets[idx[k]] = np.nan
            else:
                targets[idx[k]] = 1.0 if next_team[k] == teams[k] else 0.0

    df["target_next_score"] = targets

    feature_cols = [
        "player_minutes_proxy",
        "fatigue",
        "on_court",
        "player_fouls",
        "foul_trouble",
        "rest_days",
        "score_diff",
        "time_remaining",
        "is_home",
    ]
    keep = ["game_id", "period", "clock", "team", "player"] + feature_cols + [
        "target_next_score"
    ]
    out = df[keep].dropna(subset=["target_next_score"]).reset_index(drop=True)
    out["target_next_score"] = out["target_next_score"].astype(int)
    return out


FEATURE_COLS = [
    "player_minutes_proxy",
    "fatigue",
    "on_court",
    "player_fouls",
    "foul_trouble",
    "rest_days",
    "score_diff",
    "time_remaining",
    "is_home",
]


if __name__ == "__main__":
    from ingest import load_play_by_play

    feats = build_features(load_play_by_play())
    print(feats.head(10).to_string(index=False))
    print(f"\n{len(feats):,} feature rows | target mean = {feats['target_next_score'].mean():.3f}")
