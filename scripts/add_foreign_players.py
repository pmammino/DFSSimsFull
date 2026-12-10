#!/usr/bin/env python3
"""
add_foreign_players.py — seed players arriving from NPB / KBO / CPBL.

A player who comes over from a foreign league has no MLB history and no
minor-league line in statsapi, so the pipeline could not see him: no baseline,
no row in the output (Teruaki Sato, Hiromi Itoh). Foreign players are now
translated through the MLE machinery (`mle_translations`, levels NPB / KBO /
CPBL) from a supplied file, `minors_inputs/foreign_<season>.csv`. This script
builds the pieces for the players you name, from a FanGraphs projection export:

    python scripts/add_foreign_players.py \\
        --fg-hitters  fg_hitters.csv --fg-pitchers fg_pitchers.csv \\
        --players "Teruaki Sato" "Hiromi Itoh" \\
        --born "Teruaki Sato=1999" --born "Hiromi Itoh=1998"

For each player it writes / updates (idempotently — a rerun replaces his rows):

  1. minors_inputs/foreign_<season>.csv   his baseline line, level FGMLE (a
     FanGraphs line is already an MLB-equivalent, so it is translated with
     identity factors and a middling credibility). When you have his REAL
     NPB/KBO line, put it there instead with level NPB / KBO / CPBL and the raw
     counts: the league factors in pipeline_config.py translate it.
  2. rosters/player_roles_{hitters,pitchers}_<year>.csv   a saved role (the
     role his projected PA / IP resembles) and the `FG Volume` prior, so the
     playing-time stage treats him as the regular he is rather than as a floor
     player. Without a role a translated player sits at one plate appearance.
  3. rosters/team_assignments_<year>.json   his club (the export's Team).

Then re-run run_pipeline.py (step 1). Players who already have MLB history are
skipped by the translation by design — they are projected from their MLB record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import role_feeds as RF  # noqa: E402

FOREIGN_COLS = ["level", "role", "mlbam_id", "player", "team", "birth_year",
                "games", "pa", "ab", "h", "2b", "3b", "hr", "bb", "so", "hbp",
                "sf", "sb", "cs", "ip", "tbf", "gs", "er"]
NOTE = "{d}: foreign-league arrival seeded from FanGraphs ({lvl})"


def _read(path: str | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["_id"] = pd.to_numeric(df.get("MLBAMID"), errors="coerce")
    return df


def _find(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if df.empty:
        return df
    key = name.strip().lower()
    cols = [c for c in ("Name", "NameASCII") if c in df.columns]
    m = pd.Series(False, index=df.index)
    for c in cols:
        m |= df[c].astype(str).str.strip().str.lower().eq(key)
    return df[m & df["_id"].notna()]


def _hitter_line(r: pd.Series, born: int | None) -> dict:
    g = lambda c: (None if c not in r or pd.isna(r[c]) else float(r[c]))
    return {"level": "FGMLE", "role": "hitter", "mlbam_id": int(r["_id"]),
            "player": r["Name"], "team": r.get("Team"), "birth_year": born,
            "games": g("G"), "pa": g("PA"), "ab": g("AB"), "h": g("H"),
            "2b": g("2B"), "3b": g("3B"), "hr": g("HR"), "bb": g("BB"),
            "so": g("SO"), "hbp": g("HBP"), "sf": g("SF"), "sb": g("SB"),
            "cs": g("CS")}


def _pitcher_line(r: pd.Series, born: int | None) -> dict:
    g = lambda c: (None if c not in r or pd.isna(r[c]) else float(r[c]))
    return {"level": "FGMLE", "role": "pitcher", "mlbam_id": int(r["_id"]),
            "player": r["Name"], "team": r.get("Team"), "birth_year": born,
            "games": g("G"), "gs": g("GS"), "ip": g("IP"), "tbf": g("TBF"),
            "h": g("H"), "hr": g("HR"), "bb": g("BB"), "so": g("SO"),
            "er": g("ER")}


def _upsert_csv(path: Path, rows: list[dict], cols: list[str], key: str) -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        ids = set(pd.to_numeric(new[key], errors="coerce"))
        old = old[~pd.to_numeric(old[key], errors="coerce").isin(ids)]
        new = pd.concat([old, new], ignore_index=True)
    for c in cols:
        if c not in new.columns:
            new[c] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    new[cols].to_csv(path, index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fg-hitters")
    ap.add_argument("--fg-pitchers")
    ap.add_argument("--players", nargs="+", required=True,
                    help="names exactly as the FanGraphs export spells them")
    ap.add_argument("--born", action="append", default=[],
                    help='"Name=YYYY" birth year (else aged as MLE_DEFAULT_AGE)')
    ap.add_argument("--target-year", type=int, default=2027)
    ap.add_argument("--root", default=str(ROOT), help="repo root to write into")
    ap.add_argument("--date", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    a = ap.parse_args(argv)
    root = Path(a.root)
    season = a.target_year - 1
    born = {k.strip().lower(): int(v) for k, v in
            (b.rsplit("=", 1) for b in a.born)}
    hit, pit = _read(a.fg_hitters), _read(a.fg_pitchers)
    usage_h = RF.read_fg_usage(a.fg_hitters, "hitter") if a.fg_hitters else {}
    usage_p = RF.read_fg_usage(a.fg_pitchers, "pitcher") if a.fg_pitchers else {}

    feed, roles_h, roles_p, teams = [], [], [], []
    missing = []
    for name in a.players:
        found = False
        for kind, df in (("hitter", hit), ("pitcher", pit)):
            m = _find(df, name)
            if m.empty:
                continue
            found = True
            r = m.sort_values("PA" if kind == "hitter" else "IP",
                              ascending=False).iloc[0]
            pid = int(r["_id"])
            b = born.get(name.strip().lower())
            usage = (usage_h if kind == "hitter" else usage_p).get(pid)
            role = RF.fg_hitter_role(usage) if kind == "hitter" \
                else RF.fg_pitcher_role(usage)
            feed.append((_hitter_line if kind == "hitter" else _pitcher_line)(r, b))
            if role:
                mix = RF._mix(role, 0.95, kind)
                row = {"PlayerId": pid, "Name": r["Name"], "Role": role,
                       "Role Mix": "|".join(f"{k}:{v:.2f}" for k, v in mix.items()),
                       "Role Start": "Opening Day",
                       "FG Volume": round(float(usage["fg_pa" if kind == "hitter"
                                                      else "fg_ip"]), 1),
                       "Note": NOTE.format(d=a.date, lvl="FGMLE")}
                (roles_h if kind == "hitter" else roles_p).append(row)
            if isinstance(r.get("Team"), str) and r["Team"].strip():
                teams.append({"player_id": pid, "team": r["Team"].strip(),
                              "note": f"foreign-league arrival ({a.date})"})
            print(f"  {r['Name']:<20} {kind:<8} id {pid}  "
                  f"{r.get('Team')}  role: {role}")
        if not found:
            missing.append(name)
    if missing:
        print(f"  NOT FOUND in the export(s): {missing}")
    if not feed:
        return 1

    _upsert_csv(root / "minors_inputs" / f"foreign_{season}.csv", feed,
                FOREIGN_COLS, "mlbam_id")
    rcols = ["PlayerId", "Name", "Role", "Role Mix", "Role Start", "FG Volume",
             "Note"]
    for kind, rows in (("hitters", roles_h), ("pitchers", roles_p)):
        if rows:
            _upsert_csv(root / "rosters" / f"player_roles_{kind}_{a.target_year}.csv",
                        rows, rcols, "PlayerId")
    if teams:
        tp = root / "rosters" / f"team_assignments_{a.target_year}.json"
        doc = json.loads(tp.read_text()) if tp.exists() else \
            {"target_year": a.target_year, "assignments": [], "reserves": []}
        ids = {t["player_id"] for t in teams}
        doc["assignments"] = [e for e in doc.get("assignments", [])
                              if e.get("player_id") not in ids] + teams
        tp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"  wrote minors_inputs/foreign_{season}.csv, role rows and teams "
          f"for {len(feed)} line(s). Re-run run_pipeline.py.")
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())
