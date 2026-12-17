import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import backtest_bands as B  # noqa: E402

Z25 = 0.6745      # the 25th/75th percentile of a standard normal


def _world(sd_true, sd_band, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.uniform(300, 650, n)
    proj = pd.DataFrame({"PlayerId": np.arange(n), "Tier": "projected", "PA": m,
                         "HR": m / 25, "HR_floor": m / 25 - Z25 * sd_band,
                         "HR_ceil": m / 25 + Z25 * sd_band})
    # lower-is-better stat: floor is the HIGH number
    proj["SO"] = m / 5
    proj["SO_floor"] = m / 5 + Z25 * sd_band
    proj["SO_ceil"] = m / 5 - Z25 * sd_band
    act = pd.DataFrame({"PlayerId": np.arange(n), "PA": m,
                        "HR": proj["HR"] + rng.normal(0, sd_true, n),
                        "SO": proj["SO"] + rng.normal(0, sd_true, n)})
    return proj, act


def _row(res, stat):
    return res[res["stat"] == stat].iloc[0]


def test_a_calibrated_band_covers_half_and_has_width_one():
    proj, act = _world(5.0, 5.0)
    res = B.score_group(proj, act, ["HR", "SO"], {}, "PA", 100, "h")
    for s in ("HR", "SO"):
        r = _row(res, s)
        assert abs(r["inside"] - 0.5) < 0.04
        assert abs(r["below"] - 0.25) < 0.04 and abs(r["above"] - 0.25) < 0.04
        assert abs(r["width_x"] - 1.0) < 0.07


def test_a_band_that_is_too_narrow_is_caught_and_sized():
    proj, act = _world(10.0, 5.0)                    # reality twice as wide
    r = _row(B.score_group(proj, act, ["HR"], {}, "PA", 100, "h"), "HR")
    assert r["inside"] < 0.30
    assert 1.8 < r["width_x"] < 2.2


def test_a_band_that_is_too_wide_reads_below_one():
    proj, act = _world(2.5, 5.0)
    r = _row(B.score_group(proj, act, ["HR"], {}, "PA", 100, "h"), "HR")
    assert r["inside"] > 0.75 and 0.4 < r["width_x"] < 0.6


def test_a_biased_projection_shows_in_bias_not_only_width():
    proj, act = _world(5.0, 5.0)
    act["HR"] = act["HR"] + 6.0
    r = _row(B.score_group(proj, act, ["HR"], {}, "PA", 100, "h"), "HR")
    assert r["bias"] > 0.2 and r["above"] > 0.5


def test_players_who_never_appeared_count_as_zero_not_as_missing():
    proj, act = _world(5.0, 5.0, n=400)
    act = act.iloc[:200]                              # half never played
    r = _row(B.score_group(proj, act, ["HR"], {}, "PA", 100, "h"), "HR")
    assert r["n"] == 400 and r["below"] > 0.45


def test_floor_tier_rows_are_skipped():
    proj, act = _world(5.0, 5.0, n=400)
    proj.loc[:99, "Tier"] = "floor"
    r = _row(B.score_group(proj, act, ["HR"], {}, "PA", 100, "h"), "HR")
    assert r["n"] == 300


def test_ip_notation_and_rate_derivation():
    assert abs(B._ip("187.2") - (187 + 2 / 3)) < 1e-9
    a = pd.DataFrame({"PlayerId": [1], "IP": [10.0], "ER": [3], "H": [8],
                      "BB": [2], "SO": [12], "HR": [1]})
    f = B.finish_actuals(a, "pitching")
    assert abs(f.loc[0, "ERA"] - 2.7) < 1e-9 and abs(f.loc[0, "K9"] - 10.8) < 1e-9
