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


# ── seasonal drift ───────────────────────────────────────────────────────────

DRIFT_BIN_DAYS = 14
DRIFT_MIN_PITCHES = 1500


def add_drift(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add `fb_adj`: fastball velocity net of the league's seasonal drift.

    Velocity climbs through the spring for EVERYONE (cold April starts), so a
    pitcher whose second stint is later in the year looks faster for free. The
    drift is measured WITHIN pitchers: each pitch's speed minus that pitcher's
    own season mean, averaged by two-week bin of the season. Subtracting it puts
    every stint on the same footing. Returns (df, drift table).
    """
    df = df.copy()
    d = pd.to_datetime(df["game_date"])
    fbm = (df["pitch_type"].isin(FB_TYPES) & df["release_speed"].notna())
    df["_bin"] = ((d - pd.to_datetime(df["Season"].astype(str) + "-03-01"))
                  .dt.days // DRIFT_BIN_DAYS)
    fb = df[fbm].copy()
    fb["_res"] = fb["release_speed"] - fb.groupby(
        ["Season", "pitcher"])["release_speed"].transform("mean")
    tab = fb.groupby(["Season", "_bin"])["_res"].agg(["mean", "size"]) \
        .rename(columns={"mean": "drift", "size": "pitches"}).reset_index()
    tab.loc[tab["pitches"] < DRIFT_MIN_PITCHES, "drift"] = 0.0
    df = df.merge(tab[["Season", "_bin", "drift"]], on=["Season", "_bin"],
                  how="left")
    df["fb_adj"] = np.where(fbm.to_numpy(),
                            df["release_speed"] - df["drift"].fillna(0.0),
                            np.nan)
    return df.drop(columns=["_bin", "drift"]), tab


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
            fa = h[h["fb"]]["fb_adj"] if (who == "pitcher"
                                          and "fb_adj" in h) else \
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
                "fb_adj": fa.mean() if len(fa) else np.nan,
                "fb_adj_sd": fa.std() if len(fa) > 1 else np.nan,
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


def find_breaks(stints: pd.DataFrame, who: str, pitcher_metric: str = "fb_velo",
                velo_min: float = VELO_MIN_DIFF) -> pd.DataFrame:
    """Compare each player-season's FIRST and LAST substantial stints."""
    rows = []
    metric, mdiff = (pitcher_metric, velo_min) if who == "pitcher" \
        else ("ev", EV_MIN_DIFF)
    n_col, sd_col = (("fb_n", {"fb_velo": "fb_sd", "fb_adj": "fb_adj_sd"}[metric])
                     if who == "pitcher" else ("ev_n", "ev_sd"))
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



# ── refinement: drift-adjusted velocity ──────────────────────────────────────

REFINE_VELO_MIN = 0.6


def season_velo(stints: pd.DataFrame, col: str = "fb_adj") -> pd.DataFrame:
    g = stints[stints[col].notna() & (stints["fb_n"] > 0)]
    f = g.groupby(["Season", "PlayerId"]).apply(
        lambda h: pd.Series({"v": np.average(h[col], weights=h["fb_n"]),
                             "n": h["fb_n"].sum()}), include_groups=False)
    return f.reset_index()


def velo_persistence(stints: pd.DataFrame, br: pd.DataFrame) -> pd.DataFrame:
    """Next-season adjusted velocity from: full season / last stint / blend."""
    sv = season_velo(stints)
    last = (stints[(stints["PA"] >= MIN_STINT_PA) & stints["fb_adj"].notna()]
            .sort_values("stint").groupby(["Season", "PlayerId"]).tail(1)
            [["Season", "PlayerId", "fb_adj"]].rename(columns={"fb_adj": "lv"}))
    rows = []
    for _, r in br.iterrows():
        y, pid = r["Season"], r["PlayerId"]
        nx = sv[(sv.Season == y + 1) & (sv.PlayerId == pid)]
        cu = sv[(sv.Season == y) & (sv.PlayerId == pid)]
        ls = last[(last.Season == y) & (last.PlayerId == pid)]
        if nx.empty or cu.empty or ls.empty or nx["n"].iloc[0] < 150:
            continue
        d = r["d_fb_adj"]
        grp = ("down" if d <= -REFINE_VELO_MIN and r["flagged"] else
               "up" if d >= REFINE_VELO_MIN and r["flagged"] else "none")
        rows.append({"Season": y, "PlayerId": pid, "group": grp, "d": d,
                     "target": nx["v"].iloc[0], "full": cu["v"].iloc[0],
                     "last": ls["lv"].iloc[0]})
    return pd.DataFrame(rows)


def velocity_effect(stints: pd.DataFrame) -> dict:
    """K%-BB% points per +1 mph of adjusted velocity, two ways."""
    out = {}
    sv = season_velo(stints)
    tot = stints.groupby(["Season", "PlayerId"])[["K", "BB", "PA"]].sum() \
        .reset_index()
    tot["kbb"] = (tot["K"] - tot["BB"]) / tot["PA"].replace(0, np.nan)
    m = tot.merge(sv, on=["Season", "PlayerId"])
    nxt = m.assign(Season=m["Season"] - 1)
    j = m.merge(nxt, on=["Season", "PlayerId"], suffixes=("", "_n"))
    j = j[(j["PA"] >= 200) & (j["PA_n"] >= 200)]
    if len(j) >= 10:
        dv, dk = j["v_n"] - j["v"], j["kbb_n"] - j["kbb"]
        w = 1 / (1 / j["PA"] + 1 / j["PA_n"])
        out["across_seasons"] = (float((w * dv * dk).sum() / (w * dv * dv).sum()),
                                 len(j))
    two = stints[(stints["PA"] >= MIN_STINT_PA) & stints["fb_adj"].notna()]
    rows = []
    for _, g in two.groupby(["Season", "PlayerId"]):
        if len(g) < 2:
            continue
        g = g.sort_values("stint")
        a, b = g.iloc[0], g.iloc[-1]
        rows.append((b["fb_adj"] - a["fb_adj"],
                     (b["K"] - b["BB"]) / b["PA"] - (a["K"] - a["BB"]) / a["PA"],
                     1 / (1 / a["PA"] + 1 / b["PA"])))
    if len(rows) >= 10:
        r = np.array(rows)
        out["within_season"] = (float((r[:, 2] * r[:, 0] * r[:, 1]).sum()
                                      / (r[:, 2] * r[:, 0] ** 2).sum()), len(r))
    return out


def kbb_velo_backtest(stints: pd.DataFrame, br: pd.DataFrame) -> pd.DataFrame:
    """Next-season K%-BB%: shrunk full season vs full season + slope x velo gap.

    The slope (K%-BB% per mph of last-stint velocity above the season's) is
    fitted leaving the player's own season out, so it is not graded on itself.
    """
    sv = season_velo(stints)
    last = (stints[(stints["PA"] >= MIN_STINT_PA) & stints["fb_adj"].notna()]
            .sort_values("stint").groupby(["Season", "PlayerId"]).tail(1)
            [["Season", "PlayerId", "fb_adj"]].rename(columns={"fb_adj": "lv"}))
    tot = stints.groupby(["Season", "PlayerId"])[["K", "BB", "PA"]].sum() \
        .reset_index()
    tot["rate"] = (tot["K"] - tot["BB"]) / tot["PA"].replace(0, np.nan)
    mu = ((tot["K"] - tot["BB"]).groupby(tot["Season"]).sum()
          / tot["PA"].groupby(tot["Season"]).sum()).to_dict()
    rows = []
    for _, r in br.iterrows():
        y, pid = r["Season"], r["PlayerId"]
        cu = tot[(tot.Season == y) & (tot.PlayerId == pid)]
        nx = tot[(tot.Season == y + 1) & (tot.PlayerId == pid)]
        v = sv[(sv.Season == y) & (sv.PlayerId == pid)]
        ls = last[(last.Season == y) & (last.PlayerId == pid)]
        if cu.empty or nx.empty or v.empty or ls.empty or \
                nx["PA"].iloc[0] < BACKTEST_MIN_NEXT_PA:
            continue
        base = _shrunk(cu["rate"].iloc[0], cu["PA"].iloc[0], mu[y])
        rows.append({"Season": y, "PlayerId": pid, "flagged": r["flagged"],
                     "gap_v": ls["lv"].iloc[0] - v["v"].iloc[0],
                     "d": r["d_fb_adj"], "base": base,
                     "target": nx["rate"].iloc[0], "next_PA": nx["PA"].iloc[0]})
    bt = pd.DataFrame(rows)
    if bt.empty:
        return bt
    bt["resid"] = bt["target"] - bt["base"]
    pred = []
    for i, r in bt.iterrows():
        o = bt[bt["Season"] != r["Season"]]
        den = float((o["next_PA"] * o["gap_v"] ** 2).sum())
        slope = float((o["next_PA"] * o["gap_v"] * o["resid"]).sum() / den) \
            if den > 0 else 0.0
        pred.append(r["base"] + slope * r["gap_v"])
    bt["velo_pred"] = pred
    return bt


def refine_report(st: pd.DataFrame, br_adj: pd.DataFrame, drift: pd.DataFrame
                  ) -> list[str]:
    L = ["## Refinement: seasonal drift removed", ""]
    t = drift[drift["pitches"] >= DRIFT_MIN_PITCHES]
    L += ["League fastball drift within pitchers (mph vs own season mean), "
          f"{DRIFT_BIN_DAYS}-day bins from Mar 1:", "",
          "| season | first bin | mid-season | last bin |", "|---|---|---|---|"]
    for y, g in t.groupby("Season"):
        g = g.sort_values("_bin")
        L.append(f"| {y} | {g['drift'].iloc[0]:+.2f} | "
                 f"{g['drift'].iloc[len(g) // 2]:+.2f} | {g['drift'].iloc[-1]:+.2f} |")
    L.append("")
    f = br_adj[br_adj["flagged"] & br_adj["flags"].str.contains("fb_adj", na=False)]
    L += [f"Drift-adjusted velocity breaks (>= {REFINE_VELO_MIN} mph, |z|>=3): "
          f"**{len(f)}** of {len(br_adj)} — down **{int((f['d_fb_adj'] < 0).sum())}**"
          f", up **{int((f['d_fb_adj'] > 0).sum())}**.", ""]
    vp = velo_persistence(st, br_adj)
    if len(vp):
        L += ["Next-season adjusted velocity, mean abs error (mph):", "",
              "| group | n | full season | last stint | 50/50 |", "|---|---|---|---|---|"]
        for g, d in vp.groupby("group"):
            L.append(f"| {g} | {len(d)} | {(d['full'] - d['target']).abs().mean():.3f} | "
                     f"{(d['last'] - d['target']).abs().mean():.3f} | "
                     f"{((d['full'] + d['last']) / 2 - d['target']).abs().mean():.3f} |")
        L.append("")
    ve = velocity_effect(st)
    L += ["K%-BB% points per +1 mph (adjusted velocity): "
          + ", ".join(f"{k.replace('_', ' ')} **{v * 100:+.2f}** (n={n})"
                      for k, (v, n) in ve.items()), ""]
    kb = kbb_velo_backtest(st, br_adj)
    if len(kb):
        L += ["Next-season K%-BB% (PA-weighted MAE; velocity-informed = shrunk "
              "full season + leave-season-out slope x (last-stint velo - season "
              "velo)):", "",
              "| group | n | shrunk full season | velocity-informed |", "|---|---|---|---|"]
        sets = [("all 2+ stint pitchers", kb),
                ("flagged velocity DOWN", kb[kb["flagged"] & (kb["d"] <= -REFINE_VELO_MIN)]),
                ("flagged velocity UP", kb[kb["flagged"] & (kb["d"] >= REFINE_VELO_MIN)]),
                ("velocity down >= 0.6, any z", kb[kb["d"] <= -REFINE_VELO_MIN])]
        for lab, d in sets:
            if d.empty:
                continue
            w = d["next_PA"]
            L.append(f"| {lab} | {len(d)} | "
                     f"{np.average((d['base'] - d['target']).abs(), weights=w):.4f} | "
                     f"{np.average((d['velo_pred'] - d['target']).abs(), weights=w):.4f} |")
        L.append("")
    return L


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
    df, drift = add_drift(df)
    drift.to_csv(out / "drift.csv", index=False)

    summary = ["# Within-season stint diagnostic", "",
               f"Years {a.years}; gap >= {GAP_DAYS} days splits a stint; "
               f"substantial stint >= {MIN_STINT_PA} PA.", ""]
    detail = []
    for who, name in (("pitcher", "pitchers"), ("batter", "hitters")):
        st = build_stints(df, who)
        st.to_csv(out / f"stints_{name}.csv", index=False)
        if who == "pitcher":
            bra = find_breaks(st, who, "fb_adj", REFINE_VELO_MIN)
            bra.to_csv(out / "breaks_pitchers_adj.csv", index=False)
            refine_lines = refine_report(st, bra, drift)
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
    summary += refine_lines
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
