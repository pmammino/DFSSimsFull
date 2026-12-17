import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_stints as D  # noqa: E402


def _pitches(pid, start, n_games, velo, k_rate, bb_rate, rng, pa_per_game=18):
    rows = []
    for g in range(n_games):
        day = pd.Timestamp(start) + pd.Timedelta(days=5 * g)
        for _ in range(pa_per_game):
            r = rng.random()
            ev = ("strikeout" if r < k_rate else
                  "walk" if r < k_rate + bb_rate else "field_out")
            rows.append({"Season": 2025, "pitcher": pid, "batter": 1,
                         "game_date": day, "events": ev, "pitch_type": "FF",
                         "release_speed": rng.normal(velo, 1.5),
                         "launch_speed": np.nan})
    return rows


def test_a_gap_of_three_weeks_starts_a_new_stint():
    d = pd.Series(pd.to_datetime(["2025-04-01", "2025-04-06", "2025-05-20",
                                  "2025-05-25"]))
    ids = D.stint_ids(d)
    assert list(ids) == [0, 0, 1, 1]


def test_a_real_velocity_and_strikeout_change_is_flagged_and_noise_is_not():
    rng = np.random.default_rng(1)
    changed = (_pitches(10, "2025-04-01", 8, 95.0, 0.30, 0.06, rng)
               + _pitches(10, "2025-07-01", 8, 92.5, 0.18, 0.09, rng))
    steady = (_pitches(11, "2025-04-01", 8, 94.0, 0.25, 0.08, rng)
              + _pitches(11, "2025-07-01", 8, 94.0, 0.25, 0.08, rng))
    df = pd.DataFrame(changed + steady)
    st = D.build_stints(df, "pitcher")
    assert st.groupby("PlayerId")["stint"].nunique().to_dict() == {10: 2, 11: 2}
    br = D.find_breaks(st, "pitcher").set_index("PlayerId")
    assert bool(br.loc[10, "flagged"]) and "fb_velo" in br.loc[10, "flags"]
    assert not bool(br.loc[11, "flagged"])
    assert br.loc[10, "d_fb_velo"] < -2.0


def test_the_backtest_pits_full_season_against_last_stint():
    rng = np.random.default_rng(2)
    rows = []
    for pid in range(20, 40):      # true change that persists into next year
        rows += _pitches(pid, "2025-04-01", 8, 95, 0.30, 0.06, rng)
        rows += _pitches(pid, "2025-07-01", 8, 92, 0.15, 0.09, rng)
        later = _pitches(pid, "2026-04-01", 12, 92, 0.15, 0.09, rng)
        for r in later:
            r["Season"] = 2026
        rows += later
    df = pd.DataFrame(rows)
    st = D.build_stints(df, "pitcher")
    br = D.find_breaks(st, "pitcher")
    bt = D.backtest(st, br)
    f = bt[bt["flagged"]]
    assert len(f) >= 15
    assert (f["last"] - f["target"]).abs().mean() < \
        (f["full"] - f["target"]).abs().mean()
    assert "flagged break" in D.backtest_table(bt)


def test_seasonal_drift_is_removed_from_a_pitcher_who_only_follows_the_league():
    rng = np.random.default_rng(5)
    rows = []
    for pid in range(100, 140):          # everyone ramps +2 mph April -> August
        for g in range(8):
            day = pd.Timestamp("2025-04-01") + pd.Timedelta(days=17 * g)
            ramp = 2.0 * g / 7
            for _ in range(40):
                rows.append({"Season": 2025, "pitcher": pid, "batter": 1,
                             "game_date": day, "events": None,
                             "pitch_type": "FF",
                             "release_speed": rng.normal(93 + ramp, 1.0),
                             "launch_speed": np.nan})
    df = pd.DataFrame(rows)
    adj, tab = D.add_drift(df)
    early = adj[adj["game_date"] < "2025-05-01"]["fb_adj"].mean()
    late = adj[adj["game_date"] > "2025-07-15"]["fb_adj"].mean()
    assert abs(late - early) < 0.3                  # raw gap is ~1.8 mph
    assert df[df["game_date"] > "2025-07-15"]["release_speed"].mean() \
        - df[df["game_date"] < "2025-05-01"]["release_speed"].mean() > 1.4
