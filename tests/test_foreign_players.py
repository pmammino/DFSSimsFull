"""Players arriving from NPB / KBO / CPBL (Teruaki Sato, Hiromi Itoh).

They have no MLB history and no statsapi minor-league line, so MLE never saw
them. They are now translated from `minors_inputs/foreign_<season>.csv`.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import data_acquisition as D          # noqa: E402
import mle_translations as M          # noqa: E402
import playing_time_model as PT       # noqa: E402
from pipeline_config import (          # noqa: E402
    FOREIGN_LEVELS, MLE_HITTER_FACTORS, MLE_PITCHER_FACTORS,
    MLE_PA_CREDIBILITY)

CSV = """level,role,mlbam_id,player,team,birth_year,games,pa,ab,h,2b,3b,hr,bb,so,hbp,sf,sb,cs,ip,tbf,gs,er
NPB,hitter,900001,Slugger San,CHC,1998,130,560,500,150,25,2,30,50,110,5,5,8,2,,,,
KBO,pitcher,900002,Ace Kim,SF,1999,28,,,160,,,15,40,170,,,,,180.667,740,28,70
XXX,hitter,900003,Bad League,SF,,100,400,360,90,,,5,30,80,,,,,,,,
NPB,hitter,,No Id,SF,,100,400,360,90,,,5,30,80,,,,,,,,
NPB,hitter,900004,No Time,SF,,,,,,,,,,,,,,,,,,
"""


@pytest.fixture
def feed(tmp_path):
    p = tmp_path / "foreign_2026.csv"
    p.write_text(CSV)
    return D.load_foreign_feed(2026, p)


def test_loader_keeps_good_rows_and_drops_bad_ones(feed):
    assert set(feed) == {"NPB", "KBO"}                # unknown league dropped
    assert len(feed["NPB"]["hitters"]) == 1           # no id / no time dropped
    h = feed["NPB"]["hitters"][0]
    assert h["mlbam_id"] == 900001 and h["pa"] == 560 and h["currentTeam"] == "CHC"
    assert h["birth_year"] == 1998


def test_decimal_innings_become_baseball_notation(feed):
    # 180.667 decimal innings = 180 and two outs. Read as "180.667" the parser
    # would have taken 667 outs.
    p = feed["KBO"]["pitchers"][0]
    assert p["ip"] == "180.2"
    assert M._ip_to_float(p["ip"]) == pytest.approx(180 + 2 / 3)


def test_missing_file_is_not_an_error(tmp_path):
    assert D.load_foreign_feed(2026, tmp_path / "nope.csv") == {}


def test_every_foreign_level_has_factors_and_credibility():
    for lv in FOREIGN_LEVELS:
        assert lv in MLE_HITTER_FACTORS and lv in MLE_PITCHER_FACTORS
        assert 0 < MLE_PA_CREDIBILITY[lv] <= 1
    # a league is not worth more than MLB itself, and the identity line is 1.0
    assert all(v == 1.0 for v in MLE_HITTER_FACTORS["FGMLE"].values())
    assert MLE_HITTER_FACTORS["KBO"]["HR"] < MLE_HITTER_FACTORS["NPB"]["HR"]


def test_foreign_players_are_translated_and_labelled(feed):
    chad = pd.DataFrame(columns=["key_mlbam", "birth_year"])
    levels = ("NPB", "KBO")
    rows, bip, stats = M.build_synthetic_rows(
        feed, "hitter", 2027, {}, chad, set(), levels=levels)
    assert stats["used"] == 1
    r = rows.iloc[0]
    assert r["mle_source"] == "Foreign" and r["PlayerId"] == 900001
    assert r["Age"] == 2026 - 1998                    # stated birth year used
    # the stated PA beat the AB+BB estimate, and credibility deflated it
    assert r["PA"] == pytest.approx(560 * MLE_PA_CREDIBILITY["NPB"])
    prow, _, pst = M.build_synthetic_rows(
        feed, "pitcher", 2027, {}, chad, set(), levels=levels)
    assert pst["used"] == 1 and prow.iloc[0]["mle_source"] == "Foreign"
    assert prow.iloc[0]["TBF"] == pytest.approx(740 * MLE_PA_CREDIBILITY["KBO"])


def test_a_player_with_mlb_history_is_left_to_his_mlb_record(feed):
    chad = pd.DataFrame(columns=["key_mlbam", "birth_year"])
    rows, _, stats = M.build_synthetic_rows(
        feed, "hitter", 2027, {}, chad, {900001}, levels=("NPB",))
    assert stats["skipped_existing"] == 1 and rows.empty


def test_a_seeded_fgmle_line_is_not_skipped_for_old_mlb_history():
    ln = {"mlbam_id": 900002, "player": "Old Cup", "team": "ATL", "games": 12,
          "pa": 50, "ab": 45, "h": 10, "2b": 2, "3b": 0, "hr": 1, "bb": 3,
          "so": 10, "hbp": 0, "sf": 0, "sb": 0, "cs": 0}
    feed = {"FGMLE": {"hitters": [ln], "pitchers": []}}
    chad = pd.DataFrame(columns=["key_mlbam", "birth_year"])
    rows, _, stats = M.build_synthetic_rows(
        feed, "hitter", 2027, {}, chad, {900002}, levels=("FGMLE",))
    assert stats["skipped_existing"] == 0 and len(rows) == 1


def test_minor_leaguers_keep_their_label():
    feed = {"AAA": {"hitters": [{
        "mlbam_id": 1, "player": "A", "ab": 300, "walks": 30, "strikes": 70,
        "hits": 80, "doubles": 15, "triples": 1, "hr": 8, "currentTeam": "LAD"}],
        "pitchers": []}}
    rows, _, _ = M.build_synthetic_rows(
        feed, "hitter", 2027, {}, pd.DataFrame(), set(), levels=("AAA",))
    assert rows.iloc[0]["mle_source"] == "MiLB"


def _frame(src, role, fgv, source="override"):
    return pd.DataFrame({
        "PlayerId": [1], "pt_role_source": [source], "pt_tier": ["floor"],
        "pt_role": [role], "mle_source": [src], "pt_fg_volume": [fgv]})


def test_a_foreign_arrival_with_a_real_saved_role_is_not_held_at_the_floor():
    assert PT.arriving(_frame("Foreign", "Strong Side Platoon", 480.0)).all()
    # ...but a foreign player nobody has given a job stays at the floor
    assert not PT.arriving(_frame("Foreign", "Depth (no MLB PA)", 0.0,
                                  source="default")).any()


def test_foreign_players_are_not_prospects():
    df = pd.DataFrame({"mle_source": ["Foreign", "FGMLE", "MiLB", ""]})
    assert PT._prospect_mask(df).tolist() == [False, False, True, False]


def test_an_fgmle_line_keeps_its_own_label_and_is_an_arrival_with_a_role():
    feed = {"FGMLE": {"hitters": [{
        "mlbam_id": 5, "player": "B", "pa": 300, "ab": 270, "hits": 70,
        "doubles": 12, "triples": 1, "hr": 9, "walks": 25, "strikes": 70,
        "currentTeam": "ATL"}], "pitchers": []}}
    rows, _, _ = M.build_synthetic_rows(
        feed, "hitter", 2027, {}, pd.DataFrame(), set(), levels=("FGMLE",))
    assert rows.iloc[0]["mle_source"] == "FGMLE"
    assert PT.arriving(_frame("FGMLE", "Bench Bat", 300.0)).all()


def test_the_seed_script_is_idempotent(tmp_path):
    import add_foreign_players as S
    hit = tmp_path / "h.csv"
    hit.write_text("Name,Team,G,PA,AB,H,1B,2B,3B,HR,BB,SO,HBP,SF,SB,CS,MLBAMID\n"
                   "Teruaki Sato,CHC,106,482,432,107,59,23,2,22,41,135,3,3,6,2,831664\n")
    pit = tmp_path / "p.csv"
    pit.write_text("Name,Team,G,GS,SV,HLD,IP,TBF,H,ER,HR,BB,SO,MLBAMID\n"
                   "Hiromi Itoh,CHC,26,26,0,0,147.7,630,158,72,21,36,114,808955\n")
    (tmp_path / "rosters").mkdir()
    args = ["--fg-hitters", str(hit), "--fg-pitchers", str(pit), "--players",
            "Teruaki Sato", "Hiromi Itoh", "--root", str(tmp_path),
            "--born", "Teruaki Sato=1999", "--date", "2026-12-10"]
    assert S.main(args) == 0
    assert S.main(args) == 0                          # a rerun replaces, not appends
    feed = D.load_foreign_feed(2026, tmp_path / "minors_inputs" / "foreign_2026.csv")
    assert len(feed["FGMLE"]["hitters"]) == 1 and len(feed["FGMLE"]["pitchers"]) == 1
    assert feed["FGMLE"]["hitters"][0]["birth_year"] == 1999
    roles = pd.read_csv(tmp_path / "rosters" / "player_roles_hitters_2027.csv")
    assert roles["PlayerId"].tolist() == [831664]
    assert roles.iloc[0]["Role"] == "Strong Side Platoon"
    prol = pd.read_csv(tmp_path / "rosters" / "player_roles_pitchers_2027.csv")
    assert prol.iloc[0]["Role"] == "Mid-Rotation Starter (SP2-3)"
    ta = json.loads((tmp_path / "rosters" / "team_assignments_2027.json").read_text())
    assert sorted(e["player_id"] for e in ta["assignments"]) == [808955, 831664]


def test_the_seed_script_reports_a_name_it_cannot_find(tmp_path):
    import add_foreign_players as S
    hit = tmp_path / "h.csv"
    hit.write_text("Name,Team,G,PA,AB,H,MLBAMID\nSomeone,CHC,100,400,360,90,1\n")
    assert S.main(["--fg-hitters", str(hit), "--players", "Nobody Here",
                   "--root", str(tmp_path)]) == 1


def test_a_nullable_player_id_and_fg_volume_do_not_leak_NA_into_the_arrival_mask():
    """The live run's frame has an Int64 PlayerId; the saved-volume map then
    comes back nullable and `NA >= 60` is NA. That NA reached np.where in
    allocate_playing_time ("boolean value of NA is ambiguous") and every hitter
    lost its Proj_PA."""
    df = pd.DataFrame({
        "PlayerId": pd.array([1, 2, 3], dtype="Int64"),
        "pt_role_source": ["override", "override", "default"],
        "pt_tier": ["floor", "floor", "floor"],
        "pt_role": ["Bench Bat", "Bench Bat", "Depth (no MLB PA)"],
        "mle_source": ["MiLB", "FGMLE", "MiLB"],
        "pt_fg_volume": pd.array([120.0, pd.NA, pd.NA], dtype="Float64")})
    m = PT.arriving(df)
    assert m.dtype == bool and m.tolist() == [True, True, False]
