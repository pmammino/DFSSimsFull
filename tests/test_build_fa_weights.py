import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import build_fa_weights as B  # noqa: E402


def test_weights_are_centred_on_one_and_bounded():
    room = pd.Series({"A": 500.0, "B": 200.0, "C": 0.0, "D": -300.0})
    w = B.weights(room, 0.5)
    assert w["A"] > w["B"] > w["C"] > w["D"]
    assert B.LO <= w.min() and w.max() <= B.HI
    assert abs(w.mean() - 1.0) < 0.15


def test_script_writes_weights_and_keeps_other_fields(tmp_path):
    (tmp_path / "rosters").mkdir()
    (tmp_path / "rosters" / "team_assignments_2027.json").write_text(json.dumps(
        {"assignments": [], "reserves": [{"team": "NYY", "pa_share": 0.1}]}))
    teams = ["NYY", "SD", "OAK"]
    hit = pd.DataFrame({"Team": teams * 2, "PA": [6000, 5500, 5000] * 2})
    pit = pd.DataFrame({"Team": teams * 2, "IP": [800, 700, 600] * 2})
    hit.to_csv(tmp_path / "h.csv", index=False)
    pit.to_csv(tmp_path / "p.csv", index=False)
    for _ in range(2):                      # idempotent
        assert B.main(["--fg-hitters", str(tmp_path / "h.csv"),
                       "--fg-pitchers", str(tmp_path / "p.csv"),
                       "--root", str(tmp_path), "--date", "2026-12-11"]) == 0
    out = json.loads((tmp_path / "rosters" /
                      "team_assignments_2027.json").read_text())["reserves"]
    assert len(out) == 3
    nyy = next(e for e in out if e["team"] == "NYY")
    oak = next(e for e in out if e["team"] == "OAK")
    assert nyy["pa_share"] == 0.1 and "fa_weight_pa" in nyy
    assert oak["fa_weight_pa"] > nyy["fa_weight_pa"]
