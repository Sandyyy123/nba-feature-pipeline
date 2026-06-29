"""
Ingest layer: load NBA play-by-play events into a tidy DataFrame.

For the demo this module ships a deterministic synthetic play-by-play
generator (seeded numpy RNG) so the whole pipeline runs end-to-end with no
external credentials. The schema it emits is the same one a real source would
populate, so the downstream feature/model/backtest code is identical for
synthetic and live data.

Real-source hooks (left as documented stubs for the demo):

    # --- nba_api hook ---------------------------------------------------
    # from nba_api.stats.endpoints import playbyplayv2
    # raw = playbyplayv2.PlayByPlayV2(game_id="0022300001").get_data_frames()[0]
    # return _normalize_nba_api(raw)   # map to the schema below
    #
    # --- Snowflake hook -------------------------------------------------
    # import snowflake.connector
    # conn = snowflake.connector.connect(
    #     account=os.environ["SNOWFLAKE_ACCOUNT"],
    #     user=os.environ["SNOWFLAKE_USER"],
    #     password=os.environ["SNOWFLAKE_PASSWORD"],
    #     warehouse="PBP_WH", database="NBA", schema="PUBLIC",
    # )
    # return pd.read_sql("SELECT * FROM play_by_play WHERE season = %s", conn, params=[season])
    # --------------------------------------------------------------------

Emitted columns:
    game_id     str    e.g. "G0001"
    period      int    1..4 (overtime would be 5+)
    clock       float  seconds remaining in the period (720.0 -> 0.0)
    team        str    team in possession ("HOME" / "AWAY")
    player      str    acting player id, e.g. "HOME_P3"
    event_type  str    one of EVENT_TYPES
    home_score  int    running home score after the event
    away_score  int    running away score after the event
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPES = ["made_2", "made_3", "miss", "rebound", "foul", "turnover", "free_throw"]

# probability weights per event (sum need not be 1; normalized internally)
_EVENT_WEIGHTS = np.array([0.30, 0.12, 0.28, 0.10, 0.08, 0.07, 0.05])

PLAYERS_PER_TEAM = 8  # active rotation size per team


def _simulate_game(rng: np.random.Generator, game_id: str, n_events: int) -> pd.DataFrame:
    """Simulate one game's play-by-play as a list of event rows."""
    rows = []
    home_score = 0
    away_score = 0
    weights = _EVENT_WEIGHTS / _EVENT_WEIGHTS.sum()

    # 4 periods, distribute events roughly evenly across them
    events_per_period = max(1, n_events // 4)

    for period in range(1, 5):
        clock = 720.0  # 12 minutes in seconds
        for _ in range(events_per_period):
            # time elapsed for this event (seconds), keep clock non-negative
            elapsed = float(rng.uniform(2.0, 24.0))
            clock = max(0.0, clock - elapsed)

            team = "HOME" if rng.random() < 0.5 else "AWAY"
            player_idx = int(rng.integers(0, PLAYERS_PER_TEAM))
            player = f"{team}_P{player_idx}"
            event_type = EVENT_TYPES[int(rng.choice(len(EVENT_TYPES), p=weights))]

            if event_type == "made_2":
                pts = 2
            elif event_type == "made_3":
                pts = 3
            elif event_type == "free_throw":
                pts = 1 if rng.random() < 0.78 else 0
            else:
                pts = 0

            if team == "HOME":
                home_score += pts
            else:
                away_score += pts

            rows.append(
                {
                    "game_id": game_id,
                    "period": period,
                    "clock": round(clock, 1),
                    "team": team,
                    "player": player,
                    "event_type": event_type,
                    "home_score": home_score,
                    "away_score": away_score,
                }
            )
            if clock <= 0.0:
                break

    return pd.DataFrame(rows)


def load_play_by_play(
    n_games: int = 40,
    events_per_game: int = 200,
    seed: int = 42,
    source: str = "synthetic",
) -> pd.DataFrame:
    """Load play-by-play events.

    Parameters
    ----------
    n_games : number of games to generate (synthetic mode).
    events_per_game : approximate number of events per game.
    seed : RNG seed for deterministic output.
    source : "synthetic" (default). "nba_api" / "snowflake" are documented
             stubs above and raise NotImplementedError in the demo so the
             pipeline cannot silently run on empty live data.

    Returns
    -------
    pandas.DataFrame with the schema documented at module level, ordered by
    game and game-time (period asc, clock desc).
    """
    if source != "synthetic":
        raise NotImplementedError(
            f"source={source!r} is a documented stub in the demo. "
            "Wire the nba_api / Snowflake hook in src/ingest.py to enable it."
        )

    rng = np.random.default_rng(seed)
    frames = []
    for g in range(n_games):
        gid = f"G{g:04d}"
        # vary event count a little per game, deterministically
        n_ev = int(events_per_game + rng.integers(-20, 21))
        frames.append(_simulate_game(rng, gid, n_ev))

    df = pd.concat(frames, ignore_index=True)
    # canonical ordering: game, then game time (period up, clock down)
    df = df.sort_values(
        ["game_id", "period", "clock"], ascending=[True, True, False]
    ).reset_index(drop=True)
    return df


if __name__ == "__main__":
    pbp = load_play_by_play()
    print(pbp.head(10).to_string(index=False))
    print(f"\n{len(pbp):,} events across {pbp['game_id'].nunique()} games")
