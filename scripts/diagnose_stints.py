#!/usr/bin/env python3
"""
diagnose_stints.py — do players change inside a season, and does it matter?

The projection pipeline reads whole seasons: a pitcher who came back from an
injury as a different pitcher (Kyle Harrison) is averaged into one line. This
is a DIAGNOSTIC for whether splitting a season at the injury gap would help.
It changes no projection.

    python scripts/diagnose_stints.py --years 2024 2025 2026 --out diag_stints
    python scripts/diagnose_stints.py --from-cache --out diag_stints   # no scrape

1. SCRAPE. Dated Statcast, day by day (the same chunked pybaseball scrape the
   pipeline uses), keeping what the pipeline throws away: game date, release
   speed, pitch type. Cached per year as cache/stints_<year>.parquet.
2. STINTS. A player's appearance dates are split wherever two consecutive
   appearances are GAP_DAYS or more apart. Pitchers: gaps in their own games.
   Hitters: only those with MIN_SEASON_PA plate appearances, because a bench bat's
   gap is his job, not an injury.
3. BREAKS. Between a player's first and last substantial stints (>= MIN_STINT_PA
   batters faced / PA), a break is flagged when a LOW-NOISE measure moved by
   more than chance: fastball velocity (pitchers) or average exit velocity
   (hitters) by a real margin with |z| >= 3, or K% / BB% with |z| >= 2.5.
4. BACKTEST. For players with a break in season Y and enough PA in Y+1, how
   well does each of these predict Y+1 K%-BB% — the full season Y, the LAST stint
   of Y, or an even blend — each shrunk toward the league with the same prior.
   If the last stint does not beat the full season for flagged players (and
   unflagged players are a control), splitting seasons does not earn its keep.

Outputs in --out: stints_{pitchers,hitters}.csv, breaks_{pitchers,hitters}.csv,
player_detail.csv (named players, default Kyle Harrison), summary.md.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GAP_DAYS = 21
MIN_STINT_PA = 60
MIN_SEASON_PA = 300          # hitters only
FB_TYPES = ("FF", "SI", "FA")
VELO_MIN_DIFF = 1.0          # mph, pitchers
EV_MIN_DIFF = 1.5            # mph, hitters
Z_STRONG = 3.0
Z_RATE = 2.5
PRIOR_PA = 150.0             # shrinkage prior for the backtest
BACKTEST_MIN_NEXT_PA = 150

KEEP = ["game_date", "game_pk", "game_type", "pitcher", "batter", "p_throws",
        "stand", "pitch_type", "release_speed", "events", "launch_speed",
        "estimated_woba_using_speedangle"]
K_EVENTS = ("strikeout", "strikeout_double_play")
BB_EVENTS = ("walk",)


# ── scrape ───────────────────────────────────────────────────────────────────

def scrape_year(year: int, cache_dir: Path, force: bool = False) -> pd.DataFrame:
    path = cache_dir / f"stints_{year}.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    import time
    import warnings
    import pybaseball as pb
    from pipeline_config import SAVANT_DAYS_PER_CHUNK, STATCAST_REGULAR_SEASON
    warnings.filterwarnings("ignore")
    cur = date(year, 3, 1)
    end = date.today() if year == date.today().year else date(year, 11, 1)
    frames = []
    while cur <= end:
        stop = min(cur + timedelta(days=SAVANT_DAYS_PER_CHUNK - 1), end)
        try:
            d = pb.statcast(start_dt=cur.isoformat(), end_dt=stop.isoformat(),
                            verbose=False)
            if d is not None and len(d):
                d = d[d["game_type"].astype(str) == STATCAST_REGULAR_SEASON]
                frames.append(d[[c for c in KEEP if c in d.columns]].copy())
        except Exception as e:            # keep going: one bad chunk is a gap
            print(f"  {cur}: FAILED {e}", file=sys.stderr)
        cur = stop + timedelta(days=1)
        time.sleep(1)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=KEEP)
    out["Season"] = year
    cache_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    return out


# ── stints ───────────────────────────────────────────────────────────────────

def stint_ids(dates: pd.Series, gap_days: int = GAP_DAYS) -> pd.Series:
    """0,1,2.. for each appearance date, a new id after a gap >= gap_days."""
    d = pd.to_datetime(dates)
    order = d.sort_values()
    new = order.diff().dt.days.fillna(0) >= gap_days
    ids = new.cumsum()
    return ids.reindex(dates.index)


def build_stints(df: pd.DataFrame, who: str) -> pd.DataFrame:
    """One row per (Season, player, stint).

    who: "pitcher" or "batter". PA = rows with an `events` value.
    """
    df = df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["is_pa"] = df["events"].notna()
    df["K"] = df["events"].isin(K_EVENTS)
    df["BB"] = df["events"].isin(BB_EVENTS)
    df["HR"] = df["events"].eq("home_run")
    df["fb"] = (df["pitch_type"].isin(FB_TYPES) & df["release_speed"].notna()
                if "pitch_type" in df else False)
    rows = []
    for (season, pid), g in df.groupby(["Season", who]):
        days = g.groupby("game_date").size()
        sid = stint_ids(pd.Series(days.index, index=days.index))
        g = g.assign(stint=g["game_date"].map(sid))
        for s, h in g.groupby("stint"):
            pa = h[h["is_pa"]]
            fb = h[h["fb"]]["release_speed"] if who == "pitcher" else \
                pd.Series(dtype=float)
            ev = pa["launch_speed"].dropna() if who == "batter" else \
                pd.Series(dtype=float)
            rows.append({
                "Season": season, "PlayerId": pid, "stint": int(s),
                "start": h["game_date"].min().date(),
                "end": h["game_date"].max().date(),
                "games": h["game_date"].nunique(),
                "PA": len(pa), "K": int(pa["K"].sum()), "BB": int(pa["BB"].sum()),
                "HR": int(pa["HR"].sum()),
                "fb_n": len(fb), "fb_velo": fb.mean() if len(fb) else np.nan,
                "fb_sd": fb.std() if len(fb) > 1 else np.nan,
                "ev_n": len(ev), "ev": ev.mean() if len(ev) else np.nan,
                "ev_sd": ev.std() if len(ev) > 1 else np.nan,
            })
    out = pd.DataFrame(rows)
    if len(out):
        out["K%"] = out["K"] / out["PA"].replace(0, np.nan)
        out["BB%"] = out["BB"] / out["PA"].replace(0, np.nan)
    return out


# ── breaks ───────────────────────────────────────────────────────────────────

def _two_prop_z(x1, n1, x2, n2) -> float:
    if min(n1, n2) <= 0:
        return np.nan
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(max(p * (1 - p), 1e-12) * (1 / n1 + 1 / n2))
    return (x2 / n2 - x1 / n1) / se


def _mean_z(m1, s1, n1, m2, s2, n2) -> float:
    if min(n1, n2) < 2 or not np.isfinite([s1, s2]).all():
        return np.nan
    se = np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    return (m2 - m1) / se if se > 0 else np.nan


def find_breaks(stints: pd.DataFrame, who: str) -> pd.DataFrame:
    """Compare each player-season's FIRST and LAST substantial stints."""
    rows = []
    metric, mdiff = ("fb_velo", VELO_MIN_DIFF) if who == "pitcher" \
        else ("ev", EV_MIN_DIFF)
    n_col, sd_col = ("fb_n", "fb_sd") if who == "pitcher" else ("ev_n", "ev_sd")
    for (season, pid), g in stints.groupby(["Season", "PlayerId"]):
        total = g["PA"].sum()
        if who == "batter" and total < MIN_SEASON_PA:
            continue
        sub = g[g["PA"] >= MIN_STINT_PA].sort_values("stint")
        if len(sub) < 2:
            continue
        a, b = sub.iloc[0], sub.iloc[-1]
        zv = _mean_z(a[metric], a[sd_col], a[n_col], b[metric], b[sd_col],
                     b[n_col])
        zk = _two_prop_z(a["K"], a["PA"], b["K"], b["PA"])
        zb = _two_prop_z(a["BB"], a["PA"], b["BB"], b["PA"])
        dv = b[metric] - a[metric]
        flags = []
        if np.isfinite(zv) and abs(dv) >= mdiff and abs(zv) >= Z_STRONG:
            flags.append(metric)
        if np.isfinite(zk) and abs(zk) >= Z_RATE:
            flags.append("K%")
        if np.isfinite(zb) and abs(zb) >= Z_RATE:
            flags.append("BB%")
        rows.append({
            "Season": season, "PlayerId": pid, "stints": len(g),
            "gap_days": (b["start"] - a["end"]).days,
            "pre_PA": int(a["PA"]), "post_PA": int(b["PA"]),
            f"pre_{metric}": a[metric], f"post_{metric}": b[metric],
            f"d_{metric}": dv, f"z_{metric}": zv,
            "pre_K%": a["K%"], "post_K%": b["K%"], "z_K": zk,
            "pre_BB%": a["BB%"], "post_BB%": b["BB%"], "z_BB": zb,
            "flagged": bool(flags), "flags": "|".join(flags),
        })
    return pd.DataFrame(rows)


# ── backtest ─────────────────────────────────────────────────────────────────

def _shrunk(rate, n, mu, prior=PRIOR_PA):
    return (n * rate + prior * mu) / (n + prior)


def backtest(stints: pd.DataFrame, breaks: pd.DataFrame) -> pd.DataFrame:
    """Predict next season's K%-BB% from: full season, last stint, 50/50."""
    s = stints.copy()
    s["kbb"] = (s["K"] - s["BB"])
    season = s.groupby(["Season", "PlayerId"]).agg(
        PA=("PA", "sum"), kbb=("kbb", "sum")).reset_index()
    season["rate"] = season["kbb"] / season["PA"].replace(0, np.nan)
    tot = season.groupby("Season")[["kbb", "PA"]].sum()
    mu = (tot["kbb"] / tot["PA"]).to_dict()
    last = (s[s["PA"] >= MIN_STINT_PA].sort_values("stint")
            .groupby(["Season", "PlayerId"]).tail(1)
            [["Season", "PlayerId", "PA", "kbb"]].rename(
                columns={"PA": "lPA", "kbb": "lkbb"}))
    last["lrate"] = last["lkbb"] / last["lPA"]
    rows = []
    for _, r in breaks.iterrows():
        y, pid = r["Season"], r["PlayerId"]
        nxt = season[(season["Season"] == y + 1) & (season["PlayerId"] == pid)]
        cur = season[(season["Season"] == y) & (season["PlayerId"] == pid)]
        ls = last[(last["Season"] == y) & (last["PlayerId"] == pid)]
        if nxt.empty or cur.empty or ls.empty or \
                nxt["PA"].iloc[0] < BACKTEST_MIN_NEXT_PA:
            continue
        m = mu[y]
        full = _shrunk(cur["rate"].iloc[0], cur["PA"].iloc[0], m)
        lst = _shrunk(ls["lrate"].iloc[0], ls["lPA"].iloc[0], m)
        rows.append({"Season": y, "PlayerId": pid, "flagged": r["flagged"],
                     "target": nxt["rate"].iloc[0], "next_PA": nxt["PA"].iloc[0],
                     "full": full, "last": lst, "blend": (full + lst) / 2})
    return pd.DataFrame(rows)


def backtest_table(bt: pd.DataFrame) -> str:
    if bt.empty:
        return "(no backtest rows)"
    lines = ["| group | n | full season MAE | last stint MAE | 50/50 MAE |",
             "|---|---|---|---|---|"]
    for lab, d in (("flagged break", bt[bt["flagged"]]),
                   ("long gap, no break (control)", bt[~bt["flagged"]])):
        if d.empty:
            continue
        w = d["next_PA"]
        f = lambda c: np.average((d[c] - d["target"]).abs(), weights=w)
        lines.append(f"| {lab} | {len(d)} | {f('full'):.4f} | {f('last'):.4f} "
                     f"| {f('blend'):.4f} |")
    return "\n".join(lines)


# ── report ───────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    ap.add_argument("--out", default="diag_stints")
    ap.add_argument("--cache-dir", default=str(ROOT / "cache"))
    ap.add_argument("--from-cache", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--players", nargs="*", default=["690986"],
                    help="MLBAM ids to print stint-by-stint (default Kyle Harrison)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache_dir)

    frames = []
    for y in a.years:
        p = cache / f"stints_{y}.parquet"
        frames.append(pd.read_parquet(p) if a.from_cache and p.exists()
                      else scrape_year(y, cache, a.force))
    df = pd.concat(frames, ignore_index=True)

    summary = ["# Within-season stint diagnostic", "",
               f"Years {a.years}; gap >= {GAP_DAYS} days splits a stint; "
               f"substantial stint >= {MIN_STINT_PA} PA.", ""]
    detail = []
    for who, name in (("pitcher", "pitchers"), ("batter", "hitters")):
        st = build_stints(df, who)
        st.to_csv(out / f"stints_{name}.csv", index=False)
        br = find_breaks(st, who)
        br.to_csv(out / f"breaks_{name}.csv", index=False)
        bt = backtest(st, br)
        bt.to_csv(out / f"backtest_{name}.csv", index=False)
        n = len(br)
        nf = int(br["flagged"].sum()) if n else 0
        summary += [f"## {name.title()}", "",
                    f"- player-seasons with 2+ substantial stints: **{n}**",
                    f"- with a statistically real break: **{nf}**", ""]
        if n:
            by = br.groupby("Season")["flagged"].agg(["size", "sum"])
            summary += ["| season | with 2+ stints | flagged |", "|---|---|---|"]
            summary += [f"| {s} | {int(r['size'])} | {int(r['sum'])} |"
                        for s, r in by.iterrows()]
            summary += ["", "Backtest, next-season K%-BB% (PA-weighted MAE, "
                        "lower is better):", "", backtest_table(bt), ""]
        for pid in a.players:
            m = st[st["PlayerId"] == int(pid)]
            if len(m):
                detail.append(m.assign(role=name))
    if detail:
        d = pd.concat(detail)
        d.to_csv(out / "player_detail.csv", index=False)
        summary += ["## Named players", "", "```", d.drop(columns=["role"]).to_string(
            index=False, float_format=lambda v: f"{v:.3f}"), "```", ""]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
