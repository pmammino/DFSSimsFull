"""Backtest the floor / ceiling columns against a season that has been played.

The export carries, beside every simulated stat, a FLOOR (25th percentile
outcome) and a CEILING (75th). If those are calibrated, half of real seasons
land between them, a quarter fall below the floor and a quarter above the
ceiling. This scores that: it joins a projection built BEFORE a season to the
season's actual totals and reports, per stat,

    below / inside / above   share of players under the floor, between the two,
                             over the ceiling  (target 25 / 50 / 25)
    width x                  median |z|, where z = (actual - median) divided by
                             the distance from the median to the band edge on
                             the side the actual landed. 1.0 = calibrated;
                             1.3 means real outcomes ran 30% wider than the
                             published band, 0.8 means the band is too wide.
    bias                     median (actual - projection) as a share of the
                             projection. This is the mean, not the spread:
                             a biased projection also fails the coverage test.

Floor-tier players are not simulated and are skipped. Count stats include
players who projected to play and then did not (actual = 0): an injury season
is exactly what the band is supposed to cover. Rate stats (AVG, ERA, K9 ...)
need a real denominator, so they use only players with enough actual playing
time, which understates the spread a little (the season lost is not seen).

Actuals come from statsapi.mlb.com (hitting and pitching season totals), the
same source the rate models use. Wins, saves and holds are included for
pitchers; statsapi does not carry quality starts, so QS is not scored.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# stat -> (minimum actual denominator for the stat to be scored, or 0 for a count)
HITTER_COUNTS = ["PA", "H", "HR", "R", "RBI", "SB", "BB", "SO", "TB"]
HITTER_RATES = {"AVG": ("AB", 100), "OBP": ("PA", 100), "SLG": ("AB", 100),
                "OPS": ("PA", 100)}
PITCHER_COUNTS = ["IP", "SO", "BB", "H", "HR", "ER", "W", "SV", "HLD", "GS", "G"]
PITCHER_RATES = {"ERA": ("IP", 30), "WHIP": ("IP", 30), "K9": ("IP", 30),
                 "BB9": ("IP", 30), "HR9": ("IP", 30)}

MIN_PROJ_PA = 100.0      # projected volume below this is not a real projection
MIN_PROJ_IP = 20.0


# ── actuals ──────────────────────────────────────────────────────────────────

def _ip(s) -> float:
    try:
        whole, _, frac = str(s).partition(".")
        return float(whole) + (int(frac[:1]) if frac else 0) / 3.0
    except Exception:
        return 0.0


def fetch_actuals(year: int, group: str) -> pd.DataFrame:
    """One row per player: the season's totals, summed over any team splits."""
    import requests
    from data_acquisition import HEADERS
    r = requests.get("https://statsapi.mlb.com/api/v1/stats", headers=HEADERS,
                     timeout=120,
                     params={"stats": "season", "season": year, "group": group,
                             "playerPool": "ALL", "sportId": 1, "limit": 5000})
    r.raise_for_status()
    splits = (r.json().get("stats") or [{}])[0].get("splits", [])
    rows = []
    for s in splits:
        st, p = s.get("stat", {}), s.get("player", {})
        rows.append({
            "PlayerId": p.get("id"),
            "G": st.get("gamesPlayed", 0), "GS": st.get("gamesStarted", 0),
            "PA": st.get("plateAppearances", 0), "AB": st.get("atBats", 0),
            "H": st.get("hits", 0), "2B": st.get("doubles", 0),
            "3B": st.get("triples", 0), "HR": st.get("homeRuns", 0),
            "BB": st.get("baseOnBalls", 0), "HBP": st.get("hitByPitch", 0),
            "SF": st.get("sacFlies", 0), "SO": st.get("strikeOuts", 0),
            "SB": st.get("stolenBases", 0), "R": st.get("runs", 0),
            "RBI": st.get("rbi", 0), "ER": st.get("earnedRuns", 0),
            "W": st.get("wins", 0), "SV": st.get("saves", 0),
            "HLD": st.get("holds", 0),
            "IP": _ip(st.get("inningsPitched")),
        })
    df = pd.DataFrame(rows).dropna(subset=["PlayerId"])
    return df.groupby("PlayerId", as_index=False).sum(numeric_only=True)


def finish_actuals(a: pd.DataFrame, group: str) -> pd.DataFrame:
    a = a.copy()
    if group == "hitting":
        a["TB"] = a["H"] + a["2B"] + 2 * a["3B"] + 3 * a["HR"]
        ab, pa = a["AB"].replace(0, np.nan), a["PA"].replace(0, np.nan)
        a["AVG"] = a["H"] / ab
        a["OBP"] = (a["H"] + a["BB"] + a["HBP"]) / pa
        a["SLG"] = a["TB"] / ab
        a["OPS"] = a["OBP"] + a["SLG"]
    else:
        ip = a["IP"].replace(0, np.nan)
        a["ERA"] = 9 * a["ER"] / ip
        a["WHIP"] = (a["H"] + a["BB"]) / ip
        a["K9"] = 9 * a["SO"] / ip
        a["BB9"] = 9 * a["BB"] / ip
        a["HR9"] = 9 * a["HR"] / ip
    return a


# ── scoring ──────────────────────────────────────────────────────────────────

def score_stat(proj: pd.DataFrame, act: pd.Series, stat: str) -> dict | None:
    """Coverage of one stat. `proj` needs <stat>, <stat>_floor, <stat>_ceil."""
    need = [stat, f"{stat}_floor", f"{stat}_ceil"]
    if any(c not in proj.columns for c in need):
        return None
    d = pd.DataFrame({"m": pd.to_numeric(proj[stat], errors="coerce"),
                      "f": pd.to_numeric(proj[f"{stat}_floor"], errors="coerce"),
                      "c": pd.to_numeric(proj[f"{stat}_ceil"], errors="coerce"),
                      "a": act}).dropna()
    if len(d) < 20:
        return None
    lo, hi = np.minimum(d.f, d.c), np.maximum(d.f, d.c)
    below, above = d.a < lo - 1e-9, d.a > hi + 1e-9
    up = (d.a - d.m)
    room = np.where(up >= 0, hi - d.m, d.m - lo)
    ok = room > 1e-9
    z = (up.abs()[ok] / room[ok])
    # A zero-width band cannot be tested; those rows are counted in coverage
    # (inside only if the actual equals the median) but not in the multiplier.
    return {
        "stat": stat, "n": len(d),
        "below": float(below.mean()), "inside": float((~below & ~above).mean()),
        "above": float(above.mean()),
        "width_x": float(z.median()) if len(z) else np.nan,
        "bias": float(up.median() / max(abs(d.m.median()), 1e-9)),
        "mean_actual": float(d.a.mean()), "mean_proj": float(d.m.mean()),
        "zero_width": int((~ok).sum()),
    }


def score_group(proj: pd.DataFrame, actual: pd.DataFrame, counts, rates,
                vol_col: str, min_vol: float, label: str) -> pd.DataFrame:
    p = proj[(proj["Tier"].astype(str) != "floor")
             & (pd.to_numeric(proj[vol_col], errors="coerce") >= min_vol)].copy()
    act = actual.rename(columns={c: f"{c}_act" for c in actual.columns
                                 if c != "PlayerId"})
    p = p.merge(act, on="PlayerId", how="left")
    rows = []
    for s in counts:
        # didn't appear at all -> a real zero for a count stat
        a = pd.to_numeric(p.get(f"{s}_act"), errors="coerce").fillna(0.0)
        r = score_stat(p, a, s)
        if r:
            rows.append({**r, "group": label, "kind": "count"})
    for s, (den, mn) in rates.items():
        have = pd.to_numeric(p.get(f"{den}_act"), errors="coerce").fillna(0) >= mn
        q = p[have]
        r = score_stat(q, pd.to_numeric(q[f"{s}_act"], errors="coerce"), s)
        if r:
            rows.append({**r, "group": label, "kind": "rate"})
    return pd.DataFrame(rows)


def _bucket(s: pd.Series, edges, names) -> pd.Series:
    return pd.cut(pd.to_numeric(s, errors="coerce"),
                  [-np.inf, *edges, np.inf], labels=names).astype(str)


def run(hit_proj, pit_proj, hit_act, pit_act) -> dict[str, pd.DataFrame]:
    out = {}
    out["hitters"] = score_group(hit_proj, hit_act, HITTER_COUNTS, HITTER_RATES,
                                 "PA", MIN_PROJ_PA, "hitters")
    out["pitchers"] = score_group(pit_proj, pit_act, PITCHER_COUNTS,
                                  PITCHER_RATES, "IP", MIN_PROJ_IP, "pitchers")
    # by volume bucket, on the stats people actually draft on
    hb = hit_proj.assign(_b=_bucket(hit_proj["PA"], [350, 550],
                                    ["<350 PA", "350-550 PA", "550+ PA"]))
    parts = []
    for b, g in hb.groupby("_b"):
        parts.append(score_group(g, hit_act, ["PA", "HR", "R", "RBI", "SB"],
                                 {"AVG": ("AB", 100), "OPS": ("PA", 100)},
                                 "PA", MIN_PROJ_PA, b))
    out["hitters_by_volume"] = pd.concat(parts, ignore_index=True) \
        if parts else pd.DataFrame()
    role = pit_proj.get("SP_RP", pd.Series("?", index=pit_proj.index))
    parts = []
    for b, g in pit_proj.assign(_b=role.astype(str)).groupby("_b"):
        parts.append(score_group(g, pit_act, ["IP", "SO", "ER", "W", "SV", "HLD"],
                                 {"ERA": ("IP", 30), "WHIP": ("IP", 30),
                                  "K9": ("IP", 30)},
                                 "IP", MIN_PROJ_IP, b))
    out["pitchers_by_role"] = pd.concat(parts, ignore_index=True) \
        if parts else pd.DataFrame()
    return out


# ── report ───────────────────────────────────────────────────────────────────

def _table(df: pd.DataFrame, with_group=False) -> list[str]:
    if df is None or df.empty:
        return ["(no rows)", ""]
    cols = (["group"] if with_group else []) + ["stat"]
    head = cols + ["n", "below", "inside", "above", "width x", "bias"]
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        cells = [str(r[c]) for c in cols]
        cells += [str(int(r["n"])), f"{r['below']:.0%}", f"{r['inside']:.0%}",
                  f"{r['above']:.0%}",
                  "-" if pd.isna(r["width_x"]) else f"{r['width_x']:.2f}",
                  f"{r['bias']:+.1%}"]
        L.append("| " + " | ".join(cells) + " |")
    return L + [""]


def report(res: dict[str, pd.DataFrame], year: int) -> str:
    L = [f"# Floor / ceiling backtest: {year}", "",
         "Projection built from data through the prior season, scored against "
         f"{year} actuals. Calibrated = **25% below / 50% inside / 25% above**, "
         "width x = 1.0. width x > 1 means real outcomes ran wider than the "
         "published floor-ceiling band (the band is too narrow); < 1 too wide. "
         "Bias is the median miss as a share of the projection.", "",
         "Binomial noise on the 50% coverage is about +/-3 points at n=250 and "
         "+/-2 at n=500.", ""]
    for key, title in (("hitters", "Hitters"), ("pitchers", "Pitchers")):
        df = res[key]
        L += [f"## {title}", ""]
        if not df.empty:
            for kind, nm in (("count", "Counting stats (zeros included)"),
                             ("rate", "Rate stats (enough actual playing time)")):
                L += [f"### {nm}", ""] + _table(df[df["kind"] == kind])
    L += ["## Hitters by projected volume", ""]
    L += _table(res["hitters_by_volume"], with_group=True)
    L += ["## Pitchers by role", ""]
    L += _table(res["pitchers_by_role"], with_group=True)
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--proj-dir", type=Path, required=True,
                    help="folder holding projections_{hitters,pitchers}_<year>.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "bt_report")
    ap.add_argument("--actuals-dir", type=Path, default=None,
                    help="use hitting.csv / pitching.csv here instead of statsapi")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))

    hp = pd.read_csv(a.proj_dir / f"projections_hitters_{a.year}.csv")
    pp = pd.read_csv(a.proj_dir / f"projections_pitchers_{a.year}.csv")
    if a.actuals_dir:
        ha = pd.read_csv(a.actuals_dir / "hitting.csv")
        pa_ = pd.read_csv(a.actuals_dir / "pitching.csv")
    else:
        ha = fetch_actuals(a.year, "hitting")
        pa_ = fetch_actuals(a.year, "pitching")
    a.out.mkdir(parents=True, exist_ok=True)
    ha.to_csv(a.out / "actual_hitting.csv", index=False)
    pa_.to_csv(a.out / "actual_pitching.csv", index=False)
    res = run(hp, pp, finish_actuals(ha, "hitting"), finish_actuals(pa_, "pitching"))
    for k, df in res.items():
        df.to_csv(a.out / f"coverage_{k}.csv", index=False)
    md = report(res, a.year)
    (a.out / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
