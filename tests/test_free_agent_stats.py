"""Unsigned pitchers are projected as members of an AVERAGE club."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import importlib
import team_wins as T                      # noqa: E402
from team_context import FREE_AGENT_TEAM_ID  # noqa: E402


def test_the_production_default_holds_room_for_the_unsigned_class():
    import playing_time_model as M
    importlib.reload(M)                    # undo the conftest's test default
    assert M.FREE_AGENT_PLAYING_TIME == "share"


def _league():
    rows, pools = [], []
    for t in range(1, 5):
        pools.append(dict(team_id=t, expected_wins=81.0, rs_per_game=4.5,
                          ra_per_game=4.5))
        for i in range(5):
            rows.append(dict(team_id=t, Proj_IP=170.0, Proj_G=32, Proj_GS=32,
                             ERA=4.0, RA9=4.3))
        for i in range(6):
            rows.append(dict(team_id=t, Proj_IP=60.0, Proj_G=60, Proj_GS=0,
                             ERA=3.8, RA9=4.0))
    # a free-agent starter and reliever, same lines as the club ones
    rows.append(dict(team_id=FREE_AGENT_TEAM_ID, Proj_IP=170.0, Proj_G=32,
                     Proj_GS=32, ERA=4.0, RA9=4.3))
    rows.append(dict(team_id=FREE_AGENT_TEAM_ID, Proj_IP=60.0, Proj_G=60,
                     Proj_GS=0, ERA=3.8, RA9=4.0))
    return pd.DataFrame(rows), pd.DataFrame(pools)


def test_a_free_agent_gets_decisions_like_his_club_twin():
    p, pools = _league()
    d = T.project_decisions(p, pools)
    fa_sp, fa_rp = d.iloc[-2], d.iloc[-1]
    club_sp, club_rp = d.iloc[0], d.iloc[5]
    assert not fa_sp.isna().any() and not fa_rp.isna().any()
    assert abs(fa_sp["W"] - club_sp["W"]) < 0.6
    assert abs(fa_sp["L"] - club_sp["L"]) < 0.6
    assert abs(fa_rp["W"] - club_rp["W"]) < 0.4
    # the club pool is shared between the clubs' staffs and the unsigned
    # class, in proportion to the innings each holds; league wins stay put
    assert d.iloc[:-2]["W"].sum() < 4 * 81.0
    assert abs(d["W"].sum() - 4 * 81.0) < 0.05 * 4 * 81.0
