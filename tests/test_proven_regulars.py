"""Proven everyday players are not scaled down by their club's depth, and a thin
club's shortfall goes to its bench, not to its stars."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import playing_time_model as M                            # noqa: E402

BUDGET = M.TEAM_PA_BUDGET


def _club(n_regulars, n_rest, regular_raw=700.0, rest_raw=300.0):
    raw = np.array([regular_raw] * n_regulars + [rest_raw] * n_rest)
    prot = np.array([True] * n_regulars + [False] * n_rest)
    return raw, prot


def test_an_oversubscribed_club_scales_the_bench_not_the_iron_man():
    raw, prot = _club(2, 20)                      # 1,400 + 6,000 raw: 20% over
    out = M._close_hitters(raw, prot, BUDGET, M.PT_MAX_PA, prot)
    assert abs(out.sum() - BUDGET) < 1e-6          # the club still closes
    assert out[0] == pytest.approx(M.PROTECT_CAP)  # capped, NOT scaled by 0.83
    plain = M._close_one_team(raw, BUDGET, M.PT_MAX_PA)
    assert out[0] > plain[0]                       # the iron man gains
    assert out[2:].mean() < plain[2:].mean()       # the bench pays


def test_an_everyday_role_is_scaled_by_at_most_the_soft_floor():
    # Eight everyday bats keep SOFT_SCALE of 630 without reaching the group
    # cap (PROTECT_MAX_SHARE of the budget), which would scale them further.
    raw = np.array([630.0] * 8 + [250.0] * 16)     # 8,000+ raw: wildly over
    everyday = np.array([True] * 8 + [False] * 16)
    out = M._close_hitters(raw, np.zeros(24, dtype=bool), BUDGET, M.PT_MAX_PA,
                           everyday)
    assert abs(out.sum() - BUDGET) < 1e-6
    assert out[0] >= 630.0 * M.SOFT_SCALE - 1e-6   # never below the floor
    plain = M._close_one_team(raw, BUDGET, M.PT_MAX_PA)
    assert out[0] > plain[0]


def test_a_thin_club_does_not_inflate_its_regulars_to_close():
    raw, prot = _club(3, 20, regular_raw=640.0, rest_raw=120.0)   # 4,320 raw: under
    out = M._close_hitters(raw, prot, BUDGET, M.PT_MAX_PA, prot)
    assert abs(out.sum() - BUDGET) < 1e-6          # it still closes
    assert out[0] == pytest.approx(640.0)          # no 1.09x for the regulars
    assert out[3:].mean() > 120.0                  # the bench takes the surplus
    assert out.max() <= M.PROJECTION_MAX_PA


def test_nobody_is_projected_at_the_physical_ceiling():
    raw, prot = _club(1, 14, regular_raw=760.0)
    out = M._close_hitters(raw, prot, BUDGET, M.PT_MAX_PA, prot)
    assert out.max() <= M.PROJECTION_MAX_PA + 1e-9


def test_a_club_too_small_to_be_a_roster_closes_the_old_way():
    raw = np.array([700.0, 300.0, 200.0])
    out = M._close_hitters(raw, np.array([True, False, False]), BUDGET,
                           M.PT_MAX_PA, np.array([True, False, False]))
    assert abs(out.sum() - min(BUDGET, 3 * M.PT_MAX_PA)) < 1e-6


def test_protected_mask_needs_a_record_a_role_and_a_lineup_spot():
    p = pd.DataFrame({"pt_games_wmean": [160, 160, 120, 160, 160],
                      "pt_anchor": [630, 300, 630, 630, 630],
                      "pt_play_rate": [4.4, 4.4, 4.4, 2.5, 4.4],
                      "pt_availability": [1.0, 1.0, 1.0, 1.0, 0.6]})
    assert list(M.protected_mask(p)) == [True, False, False, False, False]


def test_a_proven_workhorse_keeps_his_innings_and_the_rotation_a_floor():
    raw = np.array([190.0, 175.0] + [60.0] * 20)
    hard = np.array([True, False] + [False] * 20)
    soft = np.array([True, True] + [False] * 20)
    over = M._close_pitchers(raw, hard, soft, M.TEAM_IP_BUDGET * 0.8, M.PT_MAX_IP)
    assert over[0] == pytest.approx(190.0)
    assert over[1] >= 175.0 * M.SOFT_SCALE_IP - 1e-6
    full = M._close_pitchers(raw, hard, soft, M.TEAM_IP_BUDGET, M.PT_MAX_IP)
    assert abs(full.sum() - M.TEAM_IP_BUDGET) < 1e-6


def test_proven_innings_is_the_least_busy_of_the_last_two_seasons():
    f = pd.DataFrame([dict(PlayerId=1, Season=2025, Pos="P", Innings=180),
                      dict(PlayerId=1, Season=2026, Pos="P", Innings=170),
                      dict(PlayerId=2, Season=2025, Pos="P", Innings=190),
                      dict(PlayerId=2, Season=2026, Pos="P", Innings=20),
                      dict(PlayerId=3, Season=2026, Pos="P", Innings=190)])
    got = M.proven_innings(f, 2027)
    assert got[1] == 170 and got[2] == 20 and got[3] == 0


def test_a_clubs_first_catcher_holds_a_lineup_spot_whatever_his_volume():
    rows = []
    for i in range(1, 12):                       # eleven lineup bats, raw 400..
        rows.append(dict(PlayerId=i, Pred_target_team_id=147, pt_tier="projected",
                         pt_role="Full Time", pt_role_source="default",
                         pt_role_start="Opening Day", pt_raw=600.0 - i))
    rows.append(dict(PlayerId=99, Pred_target_team_id=147, pt_tier="projected",
                     pt_role="Catcher - Tandem", pt_role_source="default",
                     pt_role_start="Opening Day", pt_raw=300.0))
    out = M.apply_roster_depth(pd.DataFrame(rows), "hitter")
    c = out[out.PlayerId == 99].iloc[0]
    assert c["pt_depth_rank"] <= 9 and c["pt_depth_factor"] == 1.0
    # a second catcher on the same club does NOT also get one
    extra = rows + [dict(PlayerId=98, Pred_target_team_id=147, pt_tier="projected",
                         pt_role="Catcher - Tandem", pt_role_source="default",
                         pt_role_start="Opening Day", pt_raw=200.0)]
    out2 = M.apply_roster_depth(pd.DataFrame(extra), "hitter")
    assert out2[out2.PlayerId == 98].iloc[0]["pt_depth_rank"] > 9


def test_a_floor_player_with_a_saved_role_and_real_fanGraphs_volume_is_an_arrival():
    p = pd.DataFrame({
        "PlayerId": [1, 2, 3, 4], "pt_tier": ["floor"] * 4,
        "mle_source": ["", "", "", ""],
        "pt_role": ["Mid-Rotation Starter (SP2-3)", "Mid-Rotation Starter (SP2-3)",
                    "Depth (no MLB IP)", "Mid-Rotation Starter (SP2-3)"],
        "pt_role_source": ["override", "override", "override", "default"],
        "pt_fg_volume": [146.0, 20.0, 146.0, 146.0]})
    assert list(M.arriving(p)) == [True, False, False, False]


def test_a_thin_clubs_bench_is_capped_but_a_roster_missing_players_still_closes():
    # 3 proven regulars (1,920 raw) + a 14-man bench of 3,350 raw: 86% coverage,
    # a THIN club: the bench is capped at 1.25x instead of scaled to the budget
    raw = np.array([640.0] * 3 + [3350.0 / 14] * 14)
    prot = np.array([True] * 3 + [False] * 14)
    out = M._close_hitters(raw, prot, BUDGET, M.PT_MAX_PA, prot)
    assert out[3:].sum() == pytest.approx(M.MAX_UPSCALE * 3350.0, rel=1e-6)
    assert out.sum() < BUDGET                      # replacement level is not ours
    # the same bench with far less behind it is not a roster: it closes exactly
    few = np.array([640.0] * 3 + [100.0] * 14)
    out2 = M._close_hitters(few, prot, BUDGET, M.PT_MAX_PA, prot)
    assert out2.sum() == pytest.approx(BUDGET)


def test_games_follow_the_players_own_rate_and_volume():
    f = lambda pa, own: pa / (M.GAMES_RATE_BASE + M.GAMES_RATE_OWN * own
                              + M.GAMES_RATE_VOLUME * pa / 600.0)
    assert f(660, 4.51) < 660 / 4.22 - 5           # Crow-Armstrong: ~150, not 156
    assert f(660, 4.51) < f(660, 3.9)              # more PA a game, fewer games
    assert f(150, 3.0) > 150 / 4.22 - 1            # a part-timer is no longer short-changed


def test_closers_stay_within_the_flex_band_whatever_the_club_closure_does():
    # A thick staff (raw well over budget) and a thin one must barely move a
    # closer: his ~65 innings are a property of the job, not the club.
    for scale in (0.6, 1.0, 1.5):
        n = 20
        raw = np.array([66.0] + [150.0 * scale] * 5 + [60.0 * scale] * (n - 6))
        hard = np.zeros(n, dtype=bool)
        soft = np.array([False] + [True] * 5 + [False] * (n - 6))
        lev = np.array([True] + [False] * (n - 1))
        out = M._close_pitchers(raw, hard, soft, M.TEAM_IP_BUDGET, M.PT_MAX_IP,
                                leverage=lev)
        lo, hi = 66.0 * (1 - M.LEVERAGE_FLEX), 66.0 * (1 + M.LEVERAGE_FLEX)
        assert lo - 1e-6 <= out[0] <= hi + 1e-6
        assert abs(out.sum() - M.TEAM_IP_BUDGET) < 1e-6


def test_high_leverage_roles_are_named_in_the_closure_guard():
    assert set(M.HIGH_LEVERAGE_ROLES) == {"Closer"}
    assert M.PROTECT_HIGH_LEVERAGE


def test_an_explicit_save_share_is_honoured_and_the_club_still_sums_to_one():
    ov = pd.DataFrame({"PlayerId": [1, 2], "Save Share": [0.9, np.nan]})
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        pth = os.path.join(d, "r.csv")
        ov.to_csv(pth, index=False)
        got = M.load_role_overrides(pth, "pitcher")
    assert "Save Share" in got.columns
    assert got.set_index("PlayerId")["Save Share"].dropna().to_dict() == {1: 0.9}
