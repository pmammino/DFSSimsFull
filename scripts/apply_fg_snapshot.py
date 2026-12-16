#!/usr/bin/env python3
"""
apply_fg_snapshot.py — fold a NEW FanGraphs projections export into the repo,
touching only what FanGraphs changed since the OLD export.

    python scripts/apply_fg_snapshot.py \\
        --old-hitters old_h.csv --new-hitters new_h.csv \\
        --old-pitchers old_p.csv --new-pitchers new_p.csv \\
        [--label 2026-12-16] [--target-year 2027] [--dry-run]

Comparing OLD to NEW (not NEW to the repo) is the point: the repo carries
manual edits — free-agent moves, foreign seeds, a closer moved to FA — that a
fresh export knows nothing about, and re-deriving everything from it would
undo them.

* TEAM. A player whose FanGraphs team changed (a blank team means free agent)
  is re-assigned in `rosters/team_assignments_<year>.json`, but only if his
  current assignment still matches the OLD export's team, or he has none and
  was unlisted. A differing current value is a hand edit and is left alone
  (reported as SKIPPED).
* FG VOLUME. The `FG Volume` column of the saved role files is updated where
  the export's PA / IP moved by at least --min-change and the file still
  carries the OLD value (a hand-set one is left alone).

Players absent from the saved role files are reported, not invented.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

KINDS = {"hitters": ("PA", "player_roles_hitters_{y}.csv"),
         "pitchers": ("IP", "player_roles_pitchers_{y}.csv")}


def _read(path) -> pd.DataFrame:
    d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    d["MLBAMID"] = pd.to_numeric(d["MLBAMID"], errors="coerce")
    d = d.dropna(subset=["MLBAMID"]).drop_duplicates("MLBAMID")
    d["MLBAMID"] = d["MLBAMID"].astype(int)
    # FanGraphs' own abbreviations (KCR, SDP, TBR, ATH): that is how
    # team_assignments stores them. A blank team is a free agent.
    d["_team"] = d["Team"].map(
        lambda t: "FA" if pd.isna(t) or str(t).strip() in ("", "-", "- - -")
        else str(t).strip())
    return d.set_index("MLBAMID")


def team_changes(old: pd.DataFrame, new: pd.DataFrame, current: dict) -> tuple:
    applied, skipped = [], []
    for pid in new.index:
        nt = new.at[pid, "_team"]
        if pid in old.index:
            ot = old.at[pid, "_team"]
            if nt == ot:
                continue
        else:
            ot = None
        cur = current.get(pid)
        if ot is not None and cur is not None and cur != ot:
            skipped.append((pid, new.at[pid, "Name"], ot, cur, nt))
            continue
        if ot is None and cur == nt:
            continue
        applied.append((pid, new.at[pid, "Name"], ot or cur, nt))
    return applied, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("old-hitters", "new-hitters", "old-pitchers", "new-pitchers"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--target-year", type=int, default=2027)
    ap.add_argument("--min-change", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    y = a.target_year
    label = a.label or "new FanGraphs export"
    tpath = ROOT / "rosters" / f"team_assignments_{y}.json"
    doc = json.loads(tpath.read_text())
    ents = {int(e["player_id"]): e for e in doc["assignments"]}
    current = {pid: e["team"] for pid, e in ents.items()}

    for kind, (col, fn) in KINDS.items():
        old = _read(getattr(a, f"old_{kind}"))
        new = _read(getattr(a, f"new_{kind}"))
        applied, skipped = team_changes(old, new, current)
        print(f"\n== {kind}: {len(applied)} team changes, {len(skipped)} skipped"
              " (hand-edited)")
        for pid, name, was, to in applied:
            print(f"  {name:26s} {was} -> {to}")
            if not a.dry_run:
                note = f"FanGraphs {label}"
                if pid in ents:
                    ents[pid]["team"], ents[pid]["note"] = to, note
                else:
                    e = {"player_id": pid, "team": to, "note": note}
                    doc["assignments"].append(e)
                    ents[pid] = e
                current[pid] = to
        for pid, name, ot, cur, nt in skipped:
            print(f"  SKIPPED {name}: FG {ot} -> {nt}, repo has {cur}")

        rp = ROOT / "rosters" / fn.format(y=y)
        roles = pd.read_csv(rp, low_memory=False)
        have = roles.set_index("PlayerId").index
        ch = 0
        missing = []
        for pid in new.index.intersection(old.index):
            ov, nv = float(old.at[pid, col]), float(new.at[pid, col])
            if abs(nv - ov) < a.min_change:
                continue
            m = roles["PlayerId"] == pid
            if not m.any():
                missing.append((new.at[pid, "Name"], ov, nv))
                continue
            cur = pd.to_numeric(roles.loc[m, "FG Volume"], errors="coerce").iloc[0]
            if pd.notna(cur) and abs(cur - ov) > max(0.2, 0.01 * abs(ov)):
                continue   # hand-set value
            if not a.dry_run:
                roles.loc[m, "FG Volume"] = round(nv, 1)
            ch += 1
        print(f"  FG Volume updated for {ch} players; {len(missing)} changed"
              " but not in the role file")
        if not a.dry_run:
            roles.to_csv(rp, index=False)

    if not a.dry_run:
        tpath.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
