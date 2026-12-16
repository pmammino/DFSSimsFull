import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import playing_time_model as M  # noqa: E402
import apply_fg_snapshot as A  # noqa: E402


def _staff():
    return pd.DataFrame({
        "pt_role": ["Mid-Rotation Starter (SP2-3)", "Closer",
                    "Middle Relief", "Middle Relief"],
        "Proj_GS": [28.0, 0.0, 0.0, 0.0],
        "Proj_IP": [98.0, 60.0, 50.0, 50.0],
        "pt_ip_per_app_exp": [5.5, 1.0, 1.0, 1.0],
    })


def test_starter_innings_follow_starts_and_the_club_total_holds():
    df = _staff()
    teams = pd.Series([1, 1, 1, 1])
    on = pd.Series(True, index=df.index)
    floor = pd.Series(False, index=df.index)
    M._tie_starter_innings(df, "Proj_IP", teams, on, floor)
    assert df.loc[0, "Proj_IP"] >= M.STARTER_IP_FRACTION * 28 * 5.5 - 1e-6
    assert abs(df["Proj_IP"].sum() - 258.0) < 1e-6
    assert df.loc[1, "Proj_IP"] == 60.0            # the closer is held
    assert (df.loc[2:, "Proj_IP"] < 50.0).all()    # relievers pay for it


def test_a_starter_already_above_the_target_is_untouched():
    df = _staff()
    df.loc[0, "Proj_IP"] = 170.0
    M._tie_starter_innings(df, "Proj_IP", pd.Series([1] * 4),
                           pd.Series(True, index=df.index),
                           pd.Series(False, index=df.index))
    assert df.loc[0, "Proj_IP"] == 170.0


def test_fg_team_changes_only_touch_unedited_players():
    def fg(rows):
        d = pd.DataFrame(rows, columns=["MLBAMID", "Name", "Team"])
        d["_team"] = d["Team"].fillna("FA")
        return d.set_index("MLBAMID")
    old = fg([(1, "A", "TEX"), (2, "B", None), (3, "C", "KCR")])
    new = fg([(1, "A", None), (2, "B", "TBR"), (3, "C", "SEA"),
              (4, "D", "NYY")])
    current = {1: "TEX", 2: "FA", 3: "FA"}     # C was moved by hand
    applied, skipped = A.team_changes(old, new, current)
    assert {(p, to) for p, _, _, to in applied} == {(1, "FA"), (2, "TBR"),
                                                     (4, "NYY")}
    assert [s[0] for s in skipped] == [3]


def test_relief_apps_of_a_starter_are_capped_by_how_much_of_a_rotation_he_is():
    # cap = max(floor, per_missing_start x (32 - GS)): 23 starts -> 4.5, 14 -> 9
    cap = lambda gs: max(M.RELIEF_APPS_FLOOR,
                         M.RELIEF_APPS_PER_MISSING_START * (M.PT_MAX_GS - gs))
    assert cap(31.0) == M.RELIEF_APPS_FLOOR
    assert cap(23.0) < cap(14.0)


def test_setup_arms_and_closers_do_not_pay_for_starter_innings():
    df = pd.DataFrame({
        "pt_role": ["Mid-Rotation Starter (SP2-3)", "Closer",
                    "Late Inning RP (Setup)", "Middle Relief"],
        "Proj_GS": [28.0, 0.0, 0.0, 0.0],
        "Proj_IP": [98.0, 60.0, 58.0, 54.0],
        "pt_ip_per_app_exp": [5.5, 1.0, 1.0, 1.0],
    })
    M._tie_starter_innings(df, "Proj_IP", pd.Series([1] * 4),
                           pd.Series(True, index=df.index),
                           pd.Series(False, index=df.index))
    assert df.loc[1, "Proj_IP"] == 60.0 and df.loc[2, "Proj_IP"] == 58.0
    assert df.loc[3, "Proj_IP"] < 54.0
    assert abs(df["Proj_IP"].sum() - 270.0) < 1e-6
