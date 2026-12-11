#!/usr/bin/env python3
"""
build_fa_weights.py — set each club's free-agent weight from FanGraphs.

In the default "share" free-agent mode every club holds room open for the
unsigned class, and `fa_weight_pa` / `fa_weight_ip` (rosters/team_assignments_
<year>.json, `reserves` block) decide WHICH clubs hold more. FanGraphs shows it
directly: a club whose signed players' projected volume falls short of the
budget has room it expects to fill, a club that is already oversubscribed does
not.

    python scripts/build_fa_weights.py --fg-hitters fg_hitters.csv \\
        --fg-pitchers fg_pitchers.csv [--strength 0.5] [--target-year 2027]

For each club: room = budget - (sum of FanGraphs PA, or IP, over the players it
lists on that club). The room is turned into a relative weight with a z-score
across the thirty clubs:

    weight = clip(1 + strength * z(room), 0.25, 3.0)

so the average club is 1.0 and the weights are about the SPREAD, not the level
(FanGraphs oversubscribes innings everywhere, so only the spread is
informative there). Re-running replaces the same fields and leaves every
other `reserves` field (pa_share, ip_share, hand-set fa_weight) alone; use
--dry-run to print the table without writing.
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

from team_context import canonical_team, team_id_for_abbr  # noqa: E402

PA_BUDGET = 162.0 * 38.0
IP_BUDGET = 162.0 * 9.0
LO, HI = 0.25, 3.0


def club_volume(df: pd.DataFrame, col: str) -> pd.Series:
    d = df[df["Team"].notna()].copy()
    d["_t"] = d["Team"].map(canonical_team)
    d = d[d["_t"].notna() & d["Team"].map(team_id_for_abbr).notna()]
    return d.groupby("_t")[col].sum()


def weights(room: pd.Series, strength: float) -> pd.Series:
    sd = float(room.std(ddof=0))
    z = (room - room.mean()) / sd if sd > 0 else room * 0.0
    return (1.0 + strength * z).clip(LO, HI).round(2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2].strip())
    ap.add_argument("--fg-hitters", required=True)
    ap.add_argument("--fg-pitchers", required=True)
    ap.add_argument("--target-year", type=int, default=2027)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--strength", type=float, default=0.5,
                    help="weight change per standard deviation of room")
    ap.add_argument("--date", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    hit = pd.read_csv(a.fg_hitters)
    pit = pd.read_csv(a.fg_pitchers)
    pa_room = PA_BUDGET - club_volume(hit, "PA")
    ip_room = IP_BUDGET - club_volume(pit, "IP")
    clubs = sorted(set(pa_room.index) & set(ip_room.index))
    w_pa, w_ip = weights(pa_room[clubs], a.strength), weights(ip_room[clubs],
                                                              a.strength)
    table = pd.DataFrame({"PA room": pa_room[clubs].round(0),
                          "w_pa": w_pa, "IP room": ip_room[clubs].round(0),
                          "w_ip": w_ip})
    print(table.sort_values("w_pa", ascending=False).to_string())
    if a.dry_run:
        return 0

    path = Path(a.root) / "rosters" / f"team_assignments_{a.target_year}.json"
    payload = json.loads(path.read_text())
    entries = payload.setdefault("reserves", [])
    by_team = {team_id_for_abbr(e.get("team")): e for e in entries
               if e.get("team") is not None}
    stamp = a.date or pd.Timestamp.today().strftime("%Y-%m-%d")
    for club in clubs:
        tid = team_id_for_abbr(club)
        e = by_team.get(tid)
        if e is None:
            e = {"team": club}
            entries.append(e)
            by_team[tid] = e
        e["fa_weight_pa"] = float(w_pa[club])
        e["fa_weight_ip"] = float(w_ip[club])
        e["note"] = (f"{stamp}: free-agent weights from FanGraphs room "
                     f"(PA {pa_room[club]:.0f}, IP {ip_room[club]:.0f}); "
                     f"strength {a.strength}")
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(clubs)} clubs to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
