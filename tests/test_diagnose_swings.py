import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_swings as S  # noqa: E402


def _frame(n_players=80, pa=420, seed=0, trend=0.0):
    """Pitchers with a true K% that can trend through the season."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_players):
        base = rng.normal(0.14, 0.05)          # true K%-BB% level, stable
        for season in (2025, 2026):
            for i in range(pa):
                day = pd.Timestamp(f"{season}-04-01") + pd.Timedelta(days=int(i / 2.4))
                t = base + trend * (i / pa - 0.5)
                r = rng.random()
                k = np.clip(0.22 + t, 0.02, 0.6)
                ev = "strikeout" if r < k else "walk" if r < k + 0.08 else "field_out"
                rows.append({"Season": season, "pitcher": pid, "batter": 5000 + pid,
                             "game_date": day, "game_pk": i, "events": ev,
                             "estimated_woba_using_speedangle":
                                 rng.normal(0.33, 0.2) if ev == "field_out" else np.nan})
    return pd.DataFrame(rows)


def test_blocks_are_equal_pa_in_date_order():
    b = S.pa_blocks(_frame(5), "pitcher", 3)
    assert set(b["block"]) == {0, 1, 2}
    assert (b.groupby(["Season", "PlayerId"])["PA"].apply(lambda s: s.max() - s.min()) <= 1).all()


def test_pure_noise_gives_chance_level_heterogeneity():
    H = S.heterogeneity(S.pa_blocks(_frame(80, seed=1), "pitcher", 3))
    assert 1.5 < H["Q"].mean() < 2.7                 # chi-square 2 df averages 2


def test_a_real_in_season_trend_shows_up_as_excess_heterogeneity_and_swing():
    f = _frame(80, seed=2, trend=0.20)               # K%-BB% climbs 0.2 over a year
    H = S.heterogeneity(S.pa_blocks(f, "pitcher", 3))
    assert H["Q"].mean() > 3.5
    sw = S.halves_swing(S.pa_blocks(f, "pitcher", 2))
    assert sw["swing"].mean() > 0.08


def test_the_direction_backtest_runs_and_reports_groups():
    j = S.direction_backtest(S.pa_blocks(_frame(120, seed=3), "pitcher", 2),
                             "pitcher", "kbb")
    assert len(j) > 50
    txt = "\n".join(S.direction_table(j, "K%-BB%"))
    assert "|z| >= 2" in txt and "all" in txt
