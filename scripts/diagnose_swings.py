#!/usr/bin/env python3
"""
diagnose_swings.py — large skill gaps ACROSS a season, injury or not.

diagnose_stints.py asked whether splitting at an injury gap helps. This asks
the broader question: when a player's skill is very different in one part of
a season than another — whatever the reason — does that carry information the
projection is missing?

    python scripts/diagnose_swings.py --years 2024 2025 2026 --out diag_swings
    python scripts/diagnose_swings.py --from-cache --out diag_swings

Uses the dated-Statcast cache diagnose_stints.py builds (cache/stints_<y>.parquet).
Every qualifying player-season is cut into equal-PA blocks in date order.

A. DIRECTION (halves). Does the second half minus the first half predict the
   next season beyond the full-season rate? K%-BB% and xwOBA on contact, each
   shrunk to the league; the slope on the swing is fitted leaving the player's
   own season out. Reported by swing size (|z| < 1, 1-2, >= 2) and sign.
B. SPREAD (thirds). Heterogeneity Q = sum n_i (r_i - rbar)^2 / v across the
   three blocks (chi-square, 2 df, under pure chance). Is Q persistent from
   one year to the next (a "volatile" type exists)? And is the next season's
   standardized miss larger for high-Q players (a width the projection lacks)?
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_stints import K_EVENTS, BB_EVENTS, scrape_year  # noqa: E402

MIN_PA = {"pitcher": 250, "batter": 350}
NEXT_MIN_PA = {"pitcher": 150, "batter": 200}
PRIOR_PA = 150.0
PRIOR_BIP = 100.0


def pa_blocks(df: pd.DataFrame, who: str, n_blocks: int) -> pd.DataFrame:
    """One row per (Season, PlayerId, block), PAs in date order, equal counts."""
    pa = df[df["events"].notna()].copy()
    pa["game_date"] = pd.to_datetime(pa["game_date"])
    sort = ["game_date"] + (["game_pk"] if "game_pk" in pa else [])
    pa = pa.sort_values(sort, kind="stable")
    pa["k"] = pa["events"].isin(K_EVENTS).astype(float)
    pa["bb"] = pa["events"].isin(BB_EVENTS).astype(float)
    pa["xw"] = pd.to_numeric(pa.get("estimated_woba_using_speedangle"),
                             errors="coerce")
    rows = []
    for (season, pid), g in pa.groupby(["Season", who]):
        if len(g) < MIN_PA[who]:
            continue
        for b, idx in enumerate(np.array_split(np.arange(len(g)), n_blocks)):
            h = g.iloc[idx]
            x = h["xw"].dropna()
            rows.append({"Season": season, "PlayerId": pid, "block": b,
                         "PA": len(h), "K": h["k"].sum(), "BB": h["bb"].sum(),
                         "bip": len(x), "xw": x.mean() if len(x) else np.nan,
                         "xw_sd": x.std() if len(x) > 1 else np.nan})
    out = pd.DataFrame(rows)
    if len(out):
        out["kbb"] = (out["K"] - out["BB"]) / out["PA"]
    return out


def _outcome_var(k: float, bb: float, n: float) -> float:
    """Per-PA variance of (K - BB), outcome values +1 / -1 / 0."""
    pk, pb = k / n, bb / n
    return max(pk + pb - (pk - pb) ** 2, 1e-6)


def season_table(blocks: pd.DataFrame) -> pd.DataFrame:
    t = blocks.groupby(["Season", "PlayerId"]).agg(
        PA=("PA", "sum"), K=("K", "sum"), BB=("BB", "sum"),
        bip=("bip", "sum")).reset_index()
    t["rate"] = (t["K"] - t["BB"]) / t["PA"]
    t["v"] = [_outcome_var(r.K, r.BB, r.PA) for r in t.itertuples()]
    xw = blocks.assign(w=blocks["xw"] * blocks["bip"]).groupby(
        ["Season", "PlayerId"])["w"].sum().reset_index()
    t = t.merge(xw, on=["Season", "PlayerId"])
    t["xw"] = t["w"] / t["bip"].replace(0, np.nan)
    return t.drop(columns="w")


def _shrunk(rate, n, mu, prior):
    return (n * rate + prior * mu) / (n + prior)


def halves_swing(blocks2: pd.DataFrame) -> pd.DataFrame:
    """Per player-season: H2 - H1 on K%-BB% (with z) and xwOBAcon."""
    rows = []
    for (s, p), g in blocks2.groupby(["Season", "PlayerId"]):
        if len(g) != 2:
            continue
        a, b = g.sort_values("block").iloc[0], g.iloc[1]
        v = _outcome_var(a["K"] + b["K"], a["BB"] + b["BB"], a["PA"] + b["PA"])
        z = (b["kbb"] - a["kbb"]) / np.sqrt(v / a["PA"] + v / b["PA"])
        rows.append({"Season": s, "PlayerId": p, "h1": a["kbb"], "h2": b["kbb"],
                     "n1": a["PA"], "n2": b["PA"], "swing": b["kbb"] - a["kbb"],
                     "z": z, "xw1": a["xw"], "xw2": b["xw"],
                     "b1": a["bip"], "b2": b["bip"]})
    return pd.DataFrame(rows)


def direction_backtest(blocks2: pd.DataFrame, who: str, metric: str) -> pd.DataFrame:
    """Next-season `metric` from the shrunk full season vs + slope x swing."""
    sw = halves_swing(blocks2)
    tab = season_table(blocks2)
    nx = tab.assign(Season=tab["Season"] - 1)
    j = sw.merge(tab, on=["Season", "PlayerId"]).merge(
        nx, on=["Season", "PlayerId"], suffixes=("", "_n"))
    n_col = "PA" if metric == "kbb" else "bip"
    j = j[(j["PA_n"] >= NEXT_MIN_PA[who])]
    if metric == "xw":
        j = j[(j["b1"] >= 20) & (j["b2"] >= 20) & (j["bip_n"] >= 60)
              & j["xw"].notna() & j["xw_n"].notna()]
        full = "xw"
        mu = {}
        for s, g in tab.groupby("Season"):
            ok = g[g["xw"].notna() & (g["bip"] > 0)]
            if len(ok):
                mu[s] = float(np.average(ok["xw"], weights=ok["bip"]))
        swing = (j["xw2"] - j["xw1"])
        prior, n_use, tgt = PRIOR_BIP, j["bip"], j["xw_n"]
        w_next = j["bip_n"]
    else:
        mu = {s: float((g["K"] - g["BB"]).sum() / g["PA"].sum())
              for s, g in tab.groupby("Season")}
        swing = j["swing"]
        prior, n_use, tgt = PRIOR_PA, j["PA"], j["rate_n"]
        w_next = j["PA_n"]
        full = "rate"
    j = j.assign(base=[_shrunk(r[full], n, mu[r["Season"]], prior)
                       for (_, r), n in zip(j.iterrows(), n_use)],
                 swing_use=swing.to_numpy(), target=tgt.to_numpy(),
                 w=w_next.to_numpy())
    # a swing of ~0 carries no information: scale by how much of the player's
    # sample each half is, i.e. shrink the swing the same way as the rate
    j["resid"] = j["target"] - j["base"]
    pred = []
    for _, r in j.iterrows():
        o = j[j["Season"] != r["Season"]]
        den = float((o["w"] * o["swing_use"] ** 2).sum())
        slope = float((o["w"] * o["swing_use"] * o["resid"]).sum() / den) \
            if den > 0 else 0.0
        pred.append(r["base"] + slope * r["swing_use"])
    j["pred"] = pred
    j["slope_all"] = float((j["w"] * j["swing_use"] * j["resid"]).sum()
                           / max((j["w"] * j["swing_use"] ** 2).sum(), 1e-12))
    return j


def direction_table(j: pd.DataFrame, label: str) -> list[str]:
    if j.empty:
        return [f"({label}: no rows)"]
    L = [f"**{label}** — slope on (H2 - H1) swing, fitted on everyone: "
         f"{j['slope_all'].iloc[0]:+.3f}", "",
         "| swing group | n | shrunk full season MAE | + swing MAE | mean next-yr resid |",
         "|---|---|---|---|---|"]
    z = j["z"].abs()
    sets = [("all", j), ("|z| < 1", j[z < 1]), ("1 <= |z| < 2", j[(z >= 1) & (z < 2)]),
            ("|z| >= 2, H2 better", j[(z >= 2) & (j["z"] > 0)]),
            ("|z| >= 2, H2 worse", j[(z >= 2) & (j["z"] < 0)])]
    for lab, d in sets:
        if d.empty:
            continue
        w = d["w"]
        L.append(f"| {lab} | {len(d)} | "
                 f"{np.average((d['base'] - d['target']).abs(), weights=w):.4f} | "
                 f"{np.average((d['pred'] - d['target']).abs(), weights=w):.4f} | "
                 f"{np.average(d['resid'], weights=w):+.4f} |")
    return L + [""]


def heterogeneity(blocks3: pd.DataFrame) -> pd.DataFrame:
    """Q across the three blocks (chi-square 2 df under chance)."""
    rows = []
    for (s, p), g in blocks3.groupby(["Season", "PlayerId"]):
        if len(g) != 3:
            continue
        n = g["PA"].to_numpy(float)
        v = _outcome_var(g["K"].sum(), g["BB"].sum(), n.sum())
        rbar = float((g["K"].sum() - g["BB"].sum()) / n.sum())
        q = float((n * (g["kbb"].to_numpy() - rbar) ** 2).sum() / v)
        rows.append({"Season": s, "PlayerId": p, "Q": q, "PA": n.sum(),
                     "rate": rbar, "v": v})
    return pd.DataFrame(rows)


def spread_report(blocks3: pd.DataFrame, who: str) -> list[str]:
    H = heterogeneity(blocks3)
    if H.empty:
        return ["(no spread rows)"]
    L = [f"Under pure chance Q averages 2.0; observed mean **{H['Q'].mean():.2f}** "
         f"(n={len(H)}); share with Q > 5.99 (p<.05): "
         f"**{(H['Q'] > 5.99).mean() * 100:.1f}%** (5% expected).", ""]
    nx = H.assign(Season=H["Season"] - 1)
    j = H.merge(nx, on=["Season", "PlayerId"], suffixes=("", "_n"))
    if len(j) >= 20:
        rho = j[["Q", "Q_n"]].corr(method="spearman").iloc[0, 1]
        L += [f"Q persistence, year to year (Spearman): **{rho:+.3f}** "
              f"(n={len(j)}) — positive means a 'volatile' type exists.", ""]
    tab = season_table(blocks3)
    mu = {s: float((g["K"] - g["BB"]).sum() / g["PA"].sum())
          for s, g in tab.groupby("Season")}
    m = H.merge(tab[["Season", "PlayerId", "PA", "rate"]]
                .assign(Season=lambda d: d["Season"] - 1),
                on=["Season", "PlayerId"], suffixes=("", "_n"))
    m = m[m["PA_n"] >= NEXT_MIN_PA[who]]
    if len(m) >= 30:
        m["base"] = [_shrunk(r.rate, r.PA, mu[r.Season], PRIOR_PA)
                     for r in m.itertuples()]
        m["err"] = m["rate_n"] - m["base"]
        m["z_err"] = m["err"] / np.sqrt(m["v"] / m["PA_n"])
        m["bucket"] = pd.qcut(m["Q"], 3, labels=["low Q", "mid Q", "high Q"])
        L += ["Next-season miss of the shrunk full-season projection, by this "
              "season's swing size (SD of the miss in standard errors; a wider "
              "miss for high Q means width the projection does not carry):", "",
              "| Q tercile | n | mean Q | mean abs miss | SD of miss / SE | mean miss |",
              "|---|---|---|---|---|---|"]
        for b, d in m.groupby("bucket", observed=True):
            L.append(f"| {b} | {len(d)} | {d['Q'].mean():.2f} | "
                     f"{d['err'].abs().mean():.4f} | {d['z_err'].std():.2f} | "
                     f"{d['err'].mean():+.4f} |")
        L.append("")
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025, 2026])
    ap.add_argument("--out", default="diag_swings")
    ap.add_argument("--cache-dir", default=str(ROOT / "cache"))
    ap.add_argument("--from-cache", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache_dir)
    frames = []
    for y in a.years:
        p = cache / f"stints_{y}.parquet"
        frames.append(pd.read_parquet(p) if p.exists() or a.from_cache
                      else scrape_year(y, cache))
    df = pd.concat(frames, ignore_index=True)
    L = ["# Skill swings across a season (any cause)", "",
         f"Years {a.years}. Players cut into equal-PA blocks in date order; "
         f"minimum PA pitchers {MIN_PA['pitcher']}, hitters {MIN_PA['batter']}.", ""]
    for who, name in (("pitcher", "Pitchers"), ("batter", "Hitters")):
        b2, b3 = pa_blocks(df, who, 2), pa_blocks(df, who, 3)
        b2.to_csv(out / f"blocks2_{name.lower()}.csv", index=False)
        L += [f"## {name}", "", "### A. Direction: does H2 - H1 predict next season?", ""]
        L += direction_table(direction_backtest(b2, who, "kbb"), "K%-BB%")
        L += direction_table(direction_backtest(b2, who, "xw"), "xwOBA on contact")
        L += ["### B. Spread: do big swings mean more variance?", ""]
        L += spread_report(b3, who)
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
