"""
data_acquisition.py
===================
Fetches the raw data the pipeline needs:

1. K%/BB%/HBP%/SF% rate tables from statsapi.mlb.com (hitters and pitchers,
   one row per player-season).
2. The current target-year minus one season of Statcast BIP data from
   baseballsavant (the equivalent of scrape_statcast_savant in the R script).
3. Sprint speed leaderboards from baseballsavant (player_id → speed for each
   year).

Cached fetches are reused on subsequent runs.
"""

from __future__ import annotations

import io
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

from pipeline_config import (
    CACHE_DIR, STATSAPI_TIMEOUT, SAVANT_TIMEOUT, SAVANT_DAYS_PER_CHUNK,
    RATE_HIST_START, STATCAST_REGULAR_SEASON,
)
from slate_config import canonical_team
from team_context import abbr_for_team_id


def _team_code(team: dict) -> str:
    """Canonical abbreviation for a statsapi team object.

    Resolution order, most reliable first:
      1. the MLBAM team id (durable across relocations and rebrands)
      2. the feed's own `abbreviation`, canonicalized
      3. the full team name, canonicalized

    Previously this was `team.get("abbreviation") or team.get("name", "")[:3]`.
    When statsapi omitted `abbreviation` — which it does on the stats endpoints
    used here — the name slice collapsed 30 franchises into 26 labels: "Chi"
    merged the Cubs and White Sox, "Los" the Dodgers and Angels, "New" the
    Yankees and Mets, "San" the Padres and Giants, plus junk codes like "St."
    and "Kan".

    That broke two things at once. Team-level aggregation could not separate
    two clubs sharing a city, and on the daily side `matchup.resolve_collisions`
    canonicalizes this column to disambiguate same-name players — "NEW" is not
    a valid canonical code, so a Yankees/Mets name pair could neither be
    matched nor eliminated, and got dropped from the slate.

    Returns "" when nothing resolves, so callers can treat it as missing.
    """
    abbr = abbr_for_team_id(team.get("id"))
    if abbr:
        return abbr
    return (canonical_team(team.get("abbreviation"))
            or canonical_team(team.get("name"))
            or "")


# statsapi.mlb.com and baseballsavant return 403 to the default python-requests
# User-Agent on some networks; present a browser-like UA for every request.
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36"}


# ─────────────────────────────────────────────────────────────────────────────
# statsapi.mlb.com — counting stats for K%/BB%/HBP%/SF%
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_statsapi_one(year: int, group: str) -> pd.DataFrame:
    """Pull one season of hitting (or pitching) stats from statsapi.

    Group is 'hitting' or 'pitching'. Returns a flat dataframe with one row
    per player who appeared that season.
    """
    url = "https://statsapi.mlb.com/api/v1/stats"
    params = {
        "stats":      "season",
        "season":     year,
        "group":      group,
        "playerPool": "ALL",
        "sportId":    1,
        "limit":      5000,
    }
    r = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT, headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    if not data.get("stats"):
        return pd.DataFrame()
    splits = data["stats"][0].get("splits", [])
    rows = []
    for s in splits:
        p = s.get("player", {})
        st = s.get("stat", {})
        team = s.get("team", {})
        rows.append({
            "Season":   year,
            "PlayerId": p.get("id"),
            "Name":     p.get("fullName"),
            "Team":     _team_code(team),
            "TeamId":   team.get("id"),
            "Age":      st.get("age"),
            "PA":       st.get("plateAppearances", 0),
            "AB":       st.get("atBats", 0),
            "K":        st.get("strikeOuts", 0),
            "BB":       st.get("baseOnBalls", 0),
            "IBB":      st.get("intentionalWalks", 0),
            "HBP":      st.get("hitByPitch", 0),
            "SF":       st.get("sacFlies", 0),
            "SH":       st.get("sacBunts", 0),
            "H":        st.get("hits", 0),
            "HR":       st.get("homeRuns", 0),
            "2B":       st.get("doubles", 0),
            "3B":       st.get("triples", 0),
            "SB":       st.get("stolenBases", 0),
            "CS":       st.get("caughtStealing", 0),
            "R":        st.get("runs", 0),
            "RBI":      st.get("rbi", 0),
            "G":        st.get("gamesPlayed", 0),
            "TBF":      st.get("battersFaced", 0),    # pitching-only
            "IP_str":   st.get("inningsPitched"),     # pitching-only; "X.Y" notation
            "WP":       st.get("wildPitches", 0),     # pitching-only
            "BK":       st.get("balks", 0),           # pitching-only
            "ER":       st.get("earnedRuns", 0),      # pitching-only
            "RA":       st.get("runs", 0) if group == "pitching" else 0,  # runs allowed (pitching)
        })
    df = pd.DataFrame(rows)
    if not df.empty and "IP_str" in df.columns:
        # Convert MLB's "X.Y" notation (Y = 0/1/2 outs past X innings) to a
        # real float. E.g., "187.2" → 187 + 2/3 = 187.667.
        def _ip_to_float(s):
            if s is None or (isinstance(s, float) and pd.isna(s)):
                return 0.0
            try:
                ip_str = str(s)
                if "." in ip_str:
                    whole, frac = ip_str.split(".", 1)
                    outs = int(frac[:1]) if frac else 0
                    return float(whole) + outs / 3.0
                return float(ip_str)
            except Exception:
                return 0.0
        df["IP"] = df["IP_str"].apply(_ip_to_float)
    return df


# Minor-league sportIds on statsapi. The same /stats endpoint the MLB rate
# fetch already uses serves every affiliated level — only sportId changes.
MINORS_SPORT_IDS = {
    "AAA": 11,   # Triple-A
    "AA":  12,   # Double-A
    "A+":  13,   # High-A
    "A":   14,   # Single-A
    "R":   16,   # Rookie / complex
}


# Columns of minors_inputs/foreign_<season>.csv (case-insensitive). One row per
# player-season. `level` is NPB / KBO / CPBL (or FGMLE for a line that is already
# an MLB-equivalent projection), `role` is hitter / pitcher, `mlbam_id` is the
# MLBAM id (required), and `team` is the MLB club that signed him (an
# abbreviation or full name). Everything else is the season's counting line
# (`ip` in DECIMAL innings, 147.667 = 147 and two outs); blanks are fine, `pa` / `tbf` are optional and estimated from the rest when
# absent, and `birth_year` stops him being aged as if 24.
FOREIGN_HITTER_COLS = {
    "games": "games", "pa": "pa", "ab": "ab", "h": "hits", "2b": "doubles",
    "3b": "triples", "hr": "hr", "bb": "walks", "so": "strikes", "hbp": "hbp",
    "sf": "sf", "sb": "steals", "cs": "caught", "r": "runs", "rbi": "rbi"}
FOREIGN_PITCHER_COLS = {
    "games": "games", "gs": "gs", "ip": "ip", "tbf": "tbf", "h": "h",
    "hr": "hr", "bb": "bb", "so": "k", "er": "er"}


def load_foreign_feed(season: int, path: str | Path | None = None) -> dict:
    """Stat lines for players arriving from NPB / KBO / CPBL, in MLE feed shape.

    Returns ``{level: {"hitters": [...], "pitchers": [...]}}`` — the same shape
    `fetch_minors_statsapi` returns, with a native `mlbam_id` on every record, so
    `mle_translations.build_synthetic_rows` consumes it unchanged. A missing file
    is not an error (returns {}): the feature is opt-in per refresh. A row with
    no usable id, an unknown level or no playing time is skipped and counted.
    """
    from pipeline_config import FOREIGN_LEVELS, FOREIGN_LOCAL_FEED
    p = Path(path) if path else Path(
        str(FOREIGN_LOCAL_FEED).replace("<season>", str(season)))
    if not p.exists():
        return {}
    try:
        df = pd.read_csv(p, encoding="utf-8-sig")
    except Exception as e:
        print(f"  foreign feed {p.name} unreadable ({type(e).__name__}: {e})")
        return {}
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"level", "role", "mlbam_id"} <= set(df.columns):
        print(f"  foreign feed {p.name}: needs level, role, mlbam_id; ignored")
        return {}
    out: dict = {}
    skipped = 0
    for _, row in df.iterrows():
        level = str(row.get("level", "")).strip().upper()
        role = str(row.get("role", "")).strip().lower()
        mid = pd.to_numeric(row.get("mlbam_id"), errors="coerce")
        if level not in FOREIGN_LEVELS or role not in ("hitter", "pitcher") \
                or pd.isna(mid):
            skipped += 1
            continue
        cols = FOREIGN_HITTER_COLS if role == "hitter" else FOREIGN_PITCHER_COLS
        rec = {"mlbam_id": int(mid), "player": str(row.get("player", "")).strip()}
        for src, dst in cols.items():
            v = pd.to_numeric(row.get(src), errors="coerce")
            if pd.isna(v):
                continue
            if src == "ip":
                # The file carries DECIMAL innings (147.667); the MLE parser
                # reads baseball notation (147.2 = 147 and two outs).
                whole = int(v)
                rec[dst] = f"{whole}.{min(2, int(round((v - whole) * 3)))}"
            else:
                rec[dst] = float(v)
        team = row.get("team")
        if isinstance(team, str) and team.strip():
            rec["currentTeam"] = team.strip()
        by = pd.to_numeric(row.get("birth_year"), errors="coerce")
        if not pd.isna(by):
            rec["birth_year"] = int(by)
        # a record with no playing time says nothing
        vol = (rec.get("pa") or rec.get("ab") or 0.0) if role == "hitter" \
            else (rec.get("tbf") or rec.get("k") or rec.get("bb") or 0.0)
        if role == "pitcher" and not vol:
            vol = 1.0 if rec.get("ip") not in (None, "", "0.0") else 0.0
        if not vol:
            skipped += 1
            continue
        out.setdefault(level, {"hitters": [], "pitchers": []})[
            "hitters" if role == "hitter" else "pitchers"].append(rec)
    n = sum(len(v["hitters"]) + len(v["pitchers"]) for v in out.values())
    print(f"  foreign feed {p.name}: {n} player-seasons"
          + (f" ({skipped} rows skipped)" if skipped else ""))
    return out


def fetch_minors_statsapi(season: int, levels: tuple[str, ...] = ("AAA", "AA"),
                          force: bool = False) -> dict:
    """Minor-league stat tables from statsapi, in the feed shape MLE parses.

    A better source than the RotoWire scrape `fetch_minors` uses, for three
    reasons:

    1. **It returns MLBAM player ids natively.** The RotoWire path keys players
       by a RotoWire id and has to resolve them to MLBAM through a Chadwick
       name lookup, which silently drops every ambiguous or unmatched name.
       Carrying `mlbam_id` skips that entirely — the biggest source of MLE
       coverage loss.
    2. **It is the endpoint already working in this pipeline**, so it needs no
       new host to be reachable and no HTML/JSON scraping contract to hold.
    3. **Every level is uniform**, including rookie ball, by changing one id.

    Returns ``{level: {"hitters": [...], "pitchers": [...]}}`` with keys
    matching the RotoWire record shape (`ab`, `walks`, `strikes`, `hits`,
    `doubles`, `triples`, `hr`, `steals`, `caught`, `runs`, `rbi`, `games`,
    `player`, `currentTeam`) plus `mlbam_id` and `position`, so
    `mle_translations` consumes it unchanged.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"minors_statsapi_{season}.json"
    if cache_path.exists() and not force:
        try:
            cached = json.loads(cache_path.read_text())
            # A cache written before parent-org resolution existed is
            # structurally valid JSON, so nothing downstream would notice it:
            # the run would just quietly go back to unresolved organizations,
            # which is the exact failure `parent_org_id` was added to fix.
            # Treat it as stale instead of serving it.
            if _feed_has_parent_orgs(cached):
                return cached
            print("  minors cache predates parent-org resolution; refetching")
        except Exception:
            pass

    feed: dict = {}
    for level in levels:
        sport_id = MINORS_SPORT_IDS.get(level)
        if sport_id is None:
            print(f"  minors {season} {level}: no sportId mapping; skipped")
            continue
        feed[level] = {"hitters": [], "pitchers": []}
        parent_map = _fetch_affiliate_parent_map(sport_id)
        for role, group in (("hitters", "hitting"), ("pitchers", "pitching")):
            try:
                recs = _fetch_minors_statsapi_one(season, sport_id, group,
                                                  parent_map)
                feed[level][role] = recs
                resolved = sum(1 for r in recs if r.get("parent_org_id"))
                print(f"  minors {season} {level} {role}: {len(recs)}"
                      f" ({resolved} with a parent org)")
            except Exception as e:
                print(f"  minors {season} {level} {role}: "
                      f"FAILED ({type(e).__name__})")
            time.sleep(0.4)

    total = sum(len(v.get("hitters", [])) + len(v.get("pitchers", []))
                for v in feed.values())
    if total == 0:
        print(f"  WARNING: statsapi returned no minor-league data for {season}. "
              "Every no-MLB-history player will be dropped, so debut rookies "
              "and prospects get NO baseline.")
        return {}
    cache_path.write_text(json.dumps(feed))
    return feed


def _feed_has_parent_orgs(feed: dict) -> bool:
    """Does a cached minors feed carry the parent-org key at all?

    Only the KEY's presence is checked, not whether it resolved: statsapi can
    legitimately return an affiliate with no parent club, and refetching would
    not change that. An absent key means the cache was written by an older
    build of this module.
    """
    if not isinstance(feed, dict) or not feed:
        return False
    for level in feed.values():
        if not isinstance(level, dict):
            continue
        for role in ("hitters", "pitchers"):
            for rec in (level.get(role) or []):
                if isinstance(rec, dict):
                    return "parent_org_id" in rec
    return False


def _fetch_affiliate_parent_map(sport_id: int) -> dict:
    """{affiliate team id: (parent org id, parent org name)} for one level.

    The /stats endpoint names only the AFFILIATE ("Round Rock Express"), and an
    affiliate name resolves to no MLB team id at all. The first populated-feed
    run showed the cost of leaving it at that: 1,950 hitters and 2,793 pitchers
    carried no `Pred_target_team_id`, so they got no park factor and no team
    context, and the affiliate names pushed the distinct-team-label count to
    150 (30 clubs + 120 affiliates).

    /teams?sportId=N does carry the parent club, so one extra request per level
    recovers the organization. Best-effort by design: on any failure or a
    response without the field this returns {} and the caller degrades to the
    previous "no org" behavior rather than guessing at an affiliation.
    """
    url = "https://statsapi.mlb.com/api/v1/teams"
    try:
        r = requests.get(url, params={"sportId": sport_id},
                         timeout=STATSAPI_TIMEOUT, headers=HEADERS)
        r.raise_for_status()
        teams = r.json().get("teams", []) or []
    except Exception as e:
        print(f"  affiliate->parent map for sportId {sport_id}: "
              f"FAILED ({type(e).__name__}); orgs will be unresolved")
        return {}

    out = {}
    for t in teams:
        tid = t.get("id")
        if tid is None:
            continue
        pid, pname = t.get("parentOrgId"), t.get("parentOrgName")
        # Keep the row if EITHER field is present. The id is preferred (it
        # needs no name resolution), but team_context.team_id_for_abbr also
        # resolves full club names — "Texas Rangers" -> 140 — so the name is a
        # working second path if this response carries only that. Skipping
        # unless both existed would have thrown away a usable answer.
        if pid is None and not pname:
            continue
        try:
            pid = int(pid) if pid is not None else None
        except (TypeError, ValueError):
            pid = None
        # int key: the /stats splits carry a numeric team id, and coercing both
        # sides means a stringified id still joins.
        out[int(tid)] = (pid, pname)
    if not out:
        print(f"  affiliate->parent map for sportId {sport_id}: "
              "no parentOrgId/parentOrgName in response; orgs unresolved")
    return out


def _fetch_minors_statsapi_one(season: int, sport_id: int, group: str,
                               parent_map: dict | None = None) -> list[dict]:
    """One (level, role) minor-league table, mapped to the MLE feed shape."""
    url = "https://statsapi.mlb.com/api/v1/stats"
    params = {
        "stats":      "season",
        "season":     season,
        "group":      group,
        "playerPool": "ALL",
        "sportId":    sport_id,
        "limit":      5000,
    }
    r = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT,
                     headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    if not data.get("stats"):
        return []

    out = []
    for s in data["stats"][0].get("splits", []):
        p = s.get("player", {}) or {}
        st = s.get("stat", {}) or {}
        team = s.get("team", {}) or {}
        pos = p.get("primaryPosition", {}) or {}
        # `team` here is the AFFILIATE. The parent organization comes from the
        # /teams?sportId=N map, which is the only place this endpoint's response
        # can be joined to an MLB club. `parent_org_id` is a native MLBAM team
        # id, so mle_translations._parent_org resolves it without a name lookup;
        # when the map is empty the record simply carries no parent and falls
        # back to the previous "no org" behavior.
        # Prefer the split's own team object when it carries the parent — it
        # costs nothing and removes the dependency on the /teams call entirely
        # for any level where statsapi inlines it. Fall back to the map.
        try:
            _tid = int(team.get("id")) if team.get("id") is not None else None
        except (TypeError, ValueError):
            _tid = None
        parent_id = team.get("parentOrgId")
        parent_name = team.get("parentOrgName")
        if parent_id is None and not parent_name:
            parent_id, parent_name = (parent_map or {}).get(_tid, (None, None))
        rec = {
            # The whole point: a native MLBAM id, so no name resolution.
            "mlbam_id":      p.get("id"),
            "player":        p.get("fullName"),
            # Present only when the endpoint hydrates the person object;
            # carried through rather than relied on, because a translated
            # player with no birth date falls back to MLE_DEFAULT_AGE and is
            # then aged as if 24 for the rest of the pipeline. Costs nothing
            # when absent and removes a whole class of defaulted age when not.
            "birth_date":    p.get("birthDate"),
            "position":      pos.get("abbreviation"),
            "team":          team.get("name"),
            "affiliate_id":  team.get("id"),
            "parent_org_id": parent_id,
            "currentTeam":   parent_name,
            "games":         st.get("gamesPlayed", 0),
        }
        if group == "hitting":
            rec.update({
                "ab":       st.get("atBats", 0),
                "walks":    st.get("baseOnBalls", 0),
                "strikes":  st.get("strikeOuts", 0),
                "hits":     st.get("hits", 0),
                "doubles":  st.get("doubles", 0),
                "triples":  st.get("triples", 0),
                "hr":       st.get("homeRuns", 0),
                "steals":   st.get("stolenBases", 0),
                "caught":   st.get("caughtStealing", 0),
                "runs":     st.get("runs", 0),
                "rbi":      st.get("rbi", 0),
            })
        else:
            rec.update({
                "ip":       st.get("inningsPitched"),
                "walks":    st.get("baseOnBalls", 0),
                "strikes":  st.get("strikeOuts", 0),
                "hits":     st.get("hits", 0),
                "hr":       st.get("homeRuns", 0),
                "er":       st.get("earnedRuns", 0),
                "bf":       st.get("battersFaced", 0),
                "starts":   st.get("gamesStarted", 0),
            })
        out.append(rec)
    return out


def _fetch_fielding_one(year: int) -> pd.DataFrame:
    """Pull one season of FIELDING stats from statsapi.

    Same endpoint and response shape as `_fetch_statsapi_one`, with
    ``group=fielding``. The important difference: the fielding group returns
    one row per (player, POSITION), so a player who logged time at shortstop
    and second base appears twice with separate innings and separate counting
    stats. That is exactly the granularity a fielding projection needs, because
    an assist at shortstop and an assist at first base are different events
    with different rates.

    It also carries ``position`` — the field the rest of the pipeline has never
    had, and which blocks depth charts, role assignment, and any per-position
    rate. Fielding is the cheapest place to pick it up, since it comes free
    with a fetch we want anyway.

    ``innings`` is the exposure denominator and the reason per-position rows
    matter: a rate per defensive inning AT THE POSITION is stable, whereas a
    per-game rate confounds playing time with position changes.

    NOTE: written against the documented statsapi shape but NOT yet exercised
    against the live API from this machine (statsapi is unreachable here), so
    every field is read defensively and a missing one degrades to 0 rather
    than raising. `scripts/verify_fielding.py` checks the result once a run
    with network access has populated the cache.
    """
    url = "https://statsapi.mlb.com/api/v1/stats"
    params = {
        "stats":      "season",
        "season":     year,
        "group":      "fielding",
        "playerPool": "ALL",
        "sportId":    1,
        "limit":      5000,
    }
    r = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT,
                     headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    if not data.get("stats"):
        return pd.DataFrame()

    rows = []
    for s in data["stats"][0].get("splits", []):
        p = s.get("player", {}) or {}
        st = s.get("stat", {}) or {}
        team = s.get("team", {}) or {}
        # statsapi reports the position on the split; fall back to the
        # player's primary position when a split omits it.
        pos = (st.get("position") or s.get("position")
               or p.get("primaryPosition") or {})
        rows.append({
            "Season":    year,
            "PlayerId":  p.get("id"),
            "Name":      p.get("fullName"),
            "Team":      _team_code(team),
            "TeamId":    team.get("id"),
            "Pos":       (pos.get("abbreviation") if isinstance(pos, dict)
                          else pos),
            "PosCode":   (pos.get("code") if isinstance(pos, dict) else None),
            "G":         st.get("games", 0),
            "GS":        st.get("gamesStarted", 0),
            "Innings":   _innings_to_float(st.get("innings")),
            "PO":        st.get("putOuts", 0),
            "A":         st.get("assists", 0),
            "E":         st.get("errors", 0),
            "DP":        st.get("doublePlays", 0),
            "TP":        st.get("triplePlays", 0),
            "Chances":   st.get("chances", 0),
            "PB":        st.get("passedBall", 0),
            "CI":        st.get("catcherInterference", 0),
            "SB_allowed": st.get("stolenBases", 0),
            "CS":        st.get("caughtStealing", 0),
            "FldPct":    st.get("fielding"),
        })
    return pd.DataFrame(rows)


def _innings_to_float(value) -> float:
    """Convert MLB's 'X.Y' innings notation (Y = outs past X) to a real float.

    Shared shape with the pitching IP parse: "187.2" is 187 + 2/3, not 187.2.
    Reimplemented here rather than reused because the pitching version is a
    closure inside `_fetch_statsapi_one`.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0.0
    try:
        s = str(value)
        if "." in s:
            whole, frac = s.split(".", 1)
            return float(whole) + (int(frac[:1]) if frac else 0) / 3.0
        return float(s)
    except Exception:
        return 0.0


def fetch_fielding_data(target_year: int, start_year: int = RATE_HIST_START,
                        force: bool = False) -> pd.DataFrame:
    """Fielding history for [start_year, target_year-1], cached as parquet.

    One row per (player, season, position). Returns an EMPTY frame rather than
    raising when every request fails: fielding is additive to the projection,
    so a blocked fetch should cost the fielding categories and nothing else.
    That is deliberately unlike `fetch_rate_data`, which raises, because
    without rates there is no projection at all.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = (CACHE_DIR
                / f"statsapi_fielding_{start_year}_to_{target_year - 1}.parquet")
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    frames = []
    for y in range(start_year, target_year):
        print(f"  statsapi {y}: fielding", end="", flush=True)
        try:
            fd = _fetch_fielding_one(y)
            frames.append(fd)
            print(f" ({len(fd)})", flush=True)
        except Exception as e:
            print(f" FAILED: {type(e).__name__}", flush=True)
        time.sleep(0.5)

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty or "PlayerId" not in df.columns:
        print("  WARNING: no fielding data fetched — the fielding categories "
              "will fall back to position baselines only.")
        return pd.DataFrame()

    df = df[df["PlayerId"].notna()].copy()
    df["PlayerId"] = df["PlayerId"].astype("Int64")
    for c in ("PO", "A", "E", "DP", "TP", "Chances", "PB", "CI",
              "SB_allowed", "CS", "G", "GS"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    # statsapi's `chances` is occasionally absent or inconsistent; the identity
    # PO + A + E is definitional, so prefer it and keep the reported value only
    # where it is at least as large (some feeds include additional chances).
    derived = df["PO"] + df["A"] + df["E"]
    df["Chances"] = np.maximum(df["Chances"], derived)
    df.to_parquet(out_path)
    return df


def fetch_rate_data(target_year: int, start_year: int = RATE_HIST_START,
                    force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (hitting_df, pitching_df) for [start_year, target_year-1].

    Always pulls fresh for the most recent year (it may still be in-progress).
    Caches older years.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hit_path = CACHE_DIR / f"statsapi_hitting_{start_year}_to_{target_year - 1}.parquet"
    pit_path = CACHE_DIR / f"statsapi_pitching_{start_year}_to_{target_year - 1}.parquet"

    if hit_path.exists() and pit_path.exists() and not force:
        return pd.read_parquet(hit_path), pd.read_parquet(pit_path)

    hit_rows, pit_rows = [], []
    for y in range(start_year, target_year):
        print(f"  statsapi {y}: hitting", end="", flush=True)
        try:
            hd = _fetch_statsapi_one(y, "hitting")
            hit_rows.append(hd)
            print(f" ({len(hd)})", end="", flush=True)
        except Exception as e:
            print(f" FAILED: {e}", flush=True)
        print(", pitching", end="", flush=True)
        try:
            pd_ = _fetch_statsapi_one(y, "pitching")
            pit_rows.append(pd_)
            print(f" ({len(pd_)})", flush=True)
        except Exception as e:
            print(f" FAILED: {e}", flush=True)
        time.sleep(0.5)  # be polite

    hit_df = pd.concat(hit_rows, ignore_index=True) if hit_rows else pd.DataFrame()
    pit_df = pd.concat(pit_rows, ignore_index=True) if pit_rows else pd.DataFrame()

    # Fail loudly (and don't poison the cache with empty tables) if statsapi gave
    # us nothing — otherwise this surfaces later as a cryptic KeyError('PlayerId').
    if hit_df.empty or pit_df.empty or "PlayerId" not in hit_df.columns:
        raise RuntimeError(
            f"statsapi returned no rate data for {start_year}-{target_year - 1}: "
            "every request failed (statsapi.mlb.com is likely blocked / returning "
            "403, or this machine is offline). Stage B cannot build projections "
            "without it. Verify statsapi.mlb.com is reachable from this machine.")

    # Derive rates. Guard against PA=0 to avoid div-by-zero.
    for df, denom_col in [(hit_df, "PA"), (pit_df, "TBF")]:
        if df.empty:
            continue
        # For pitchers, use TBF as the denominator (~PA-equivalent against);
        # statsapi reports battersFaced for pitchers.
        df["denom"] = df[denom_col].clip(lower=1)
        df["K%"]   = df["K"]   / df["denom"]
        df["BB%"]  = df["BB"]  / df["denom"]
        df["HBP%"] = df["HBP"] / df["denom"]
        df["SF%"]  = df["SF"]  / df["denom"]
        df.drop(columns=["denom"], inplace=True)

    hit_df.to_parquet(hit_path)
    pit_df.to_parquet(pit_path)
    return hit_df, pit_df


# ─────────────────────────────────────────────────────────────────────────────
# Team-level runs-per-game from statsapi (one team table per season)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_team_rpg(seasons: list[int], force: bool = False) -> pd.DataFrame:
    """Returns columns: Season, TeamId, Team, G, R, RPG.

    Used to apply a team-context adjustment to R/PA and RBI/PA projections.
    A 2025 Yankees hitter on a 5.2 RPG team should be projected with a
    different run environment than a 2025 Pirates hitter on a 3.6 RPG team.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not seasons:
        return pd.DataFrame()
    out_path = CACHE_DIR / f"team_rpg_{min(seasons)}_to_{max(seasons)}.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    rows = []
    for year in seasons:
        url = (
            f"https://statsapi.mlb.com/api/v1/teams/stats?stats=season"
            f"&group=hitting&season={year}&sportIds=1"
        )
        print(f"  team_rpg {year}...", end="", flush=True)
        try:
            r = requests.get(url, timeout=STATSAPI_TIMEOUT, headers=HEADERS)
            if r.status_code != 200:
                print(f" FAILED ({r.status_code})")
                continue
            data = r.json()
        except Exception as e:
            print(f" FAILED: {e}")
            continue
        splits = data.get("stats", [{}])[0].get("splits", [])
        for sp in splits:
            stat = sp.get("stat", {})
            team = sp.get("team", {})
            g = stat.get("gamesPlayed", 0)
            r_ = stat.get("runs", 0)
            if g <= 0:
                continue
            rows.append({
                "Season": year,
                "TeamId": team.get("id"),
                "Team":   _team_code(team),
                "TeamName": team.get("name"),
                "G":      g,
                "R":      r_,
                "RPG":    r_ / g,
            })
        print(f" {len(splits)} teams")
        time.sleep(0.5)
    df = pd.DataFrame(rows)
    df.to_parquet(out_path)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Platoon split rate tables from statsapi.mlb.com (vs LHP/RHP, vs LHH/RHH)
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_statsapi_splits_one(year: int, group: str, sit_code: str) -> pd.DataFrame:
    """Pull one year × group × split-side from statsapi's statSplits endpoint.

    sit_code is 'vl' (vs Left) or 'vr' (vs Right). For hitters this is vs LHP
    vs RHP; for pitchers it's vs LHB vs RHB.
    """
    url = "https://statsapi.mlb.com/api/v1/stats"
    params = {
        "stats":      "statSplits",
        "season":     year,
        "group":      group,
        "sitCodes":   sit_code,
        "playerPool": "ALL",
        "sportId":    1,
        "limit":      5000,
    }
    r = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT, headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    if not data.get("stats"):
        return pd.DataFrame()
    splits = data["stats"][0].get("splits", [])
    rows = []
    side = "vL" if sit_code == "vl" else "vR"
    for s in splits:
        p  = s.get("player", {})
        st = s.get("stat", {})
        # Pitcher splits return None for plateAppearances; use battersFaced
        pa = st.get("plateAppearances") or st.get("battersFaced", 0) or 0
        rows.append({
            "Season":   year,
            "PlayerId": p.get("id"),
            "Name":     p.get("fullName"),
            "Side":     side,        # 'vL' or 'vR'
            "PA":       pa,
            "AB":       st.get("atBats", 0),
            "K":        st.get("strikeOuts", 0),
            "BB":       st.get("baseOnBalls", 0),
            "IBB":      st.get("intentionalWalks", 0),
            "HBP":      st.get("hitByPitch", 0),
            "SF":       st.get("sacFlies", 0),
            "H":        st.get("hits", 0),
            "HR":       st.get("homeRuns", 0),
            "2B":       st.get("doubles", 0),
            "3B":       st.get("triples", 0),
        })
    return pd.DataFrame(rows)


def fetch_split_rates(target_year: int, start_year: int = RATE_HIST_START,
                      force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch vL and vR platoon splits for hitters and pitchers.

    Returns (hitter_splits_df, pitcher_splits_df) where each row is one
    player-season-side. The 'Side' column is 'vL' (vs Left) or 'vR' (vs Right).

    For hitters: 'vL' = facing LHP, 'vR' = facing RHP.
    For pitchers: 'vL' = facing LHB, 'vR' = facing RHB.

    Used by the splits projection module to project per-side per-PA event
    probabilities for daily/matchup-specific projections. The single-season
    sample sizes per side (~140 PA vL for everyday hitters, ~410 PA vR) are
    smaller than full-season totals, so heavy shrinkage is warranted.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hit_path = CACHE_DIR / f"statsapi_hitting_splits_{start_year}_to_{target_year-1}.parquet"
    pit_path = CACHE_DIR / f"statsapi_pitching_splits_{start_year}_to_{target_year-1}.parquet"
    if hit_path.exists() and pit_path.exists() and not force:
        return pd.read_parquet(hit_path), pd.read_parquet(pit_path)

    hit_rows, pit_rows = [], []
    for y in range(start_year, target_year):
        print(f"  splits {y}:", end="", flush=True)
        for grp, rows in [("hitting", hit_rows), ("pitching", pit_rows)]:
            print(f" {grp}", end="", flush=True)
            for sc in ("vl", "vr"):
                try:
                    d = _fetch_statsapi_splits_one(y, grp, sc)
                    rows.append(d)
                    print(f" {sc}({len(d)})", end="", flush=True)
                except Exception as e:
                    print(f" {sc}-FAIL", end="", flush=True)
                time.sleep(0.3)
        print()

    hit_df = pd.concat(hit_rows, ignore_index=True) if hit_rows else pd.DataFrame()
    pit_df = pd.concat(pit_rows, ignore_index=True) if pit_rows else pd.DataFrame()
    if not hit_df.empty:
        hit_df.to_parquet(hit_path)
    if not pit_df.empty:
        pit_df.to_parquet(pit_path)
    return hit_df, pit_df


# ─────────────────────────────────────────────────────────────────────────────
# Player handedness (BatSide / PitchHand)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_player_handedness(player_ids: list[int],
                             force: bool = False) -> pd.DataFrame:
    """Fetch BatSide ('L'/'R'/'S') and PitchHand ('L'/'R') for a set of players.

    Returns DataFrame with PlayerId, BatSide, PitchHand. Both can be None for
    players who only have one side recorded (e.g., a hitter has BatSide but
    not PitchHand). Switch-hitters have BatSide='S'.

    Used to identify the platoon advantage/disadvantage matchup, and to label
    daily projection outputs (a switch-hitter vs LHP is in their RH platoon
    profile by default — they bat from the side opposite the pitcher).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "player_handedness.parquet"
    if out_path.exists() and not force:
        cached = pd.read_parquet(out_path)
        missing = [int(pid) for pid in player_ids
                   if int(pid) not in set(cached["PlayerId"].astype(int))]
        if not missing:
            return cached
        # Append missing
        print(f"  handedness: fetching {len(missing)} new players...", flush=True)
        new_df = _fetch_handedness_batch(missing)
        out = pd.concat([cached, new_df], ignore_index=True).drop_duplicates("PlayerId")
        out.to_parquet(out_path)
        return out

    df = _fetch_handedness_batch(player_ids)
    df.to_parquet(out_path)
    return df


def _fetch_handedness_batch(player_ids: list[int]) -> pd.DataFrame:
    """Fetch handedness for a batch of player IDs via statsapi /people endpoint."""
    rows = []
    chunk_size = 200
    pid_list = sorted(set(int(p) for p in player_ids if p is not None))
    for i in range(0, len(pid_list), chunk_size):
        chunk = pid_list[i:i+chunk_size]
        ids_str = ",".join(str(p) for p in chunk)
        url = "https://statsapi.mlb.com/api/v1/people"
        params = {"personIds": ids_str}
        try:
            r = requests.get(url, params=params, timeout=STATSAPI_TIMEOUT, headers=HEADERS)
            data = r.json()
        except Exception:
            continue
        for p in data.get("people", []):
            rows.append({
                "PlayerId":  p.get("id"),
                "Name":      p.get("fullName"),
                "BatSide":   (p.get("batSide") or {}).get("code"),    # 'L','R','S'
                "PitchHand": (p.get("pitchHand") or {}).get("code"),  # 'L','R'
            })
        time.sleep(0.2)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Statcast park factors from baseballsavant.mlb.com/leaderboard/statcast-park-factors
# ─────────────────────────────────────────────────────────────────────────────

def fetch_park_factors(year: int, rolling: int = 3,
                       force: bool = False) -> pd.DataFrame:
    """Fetch Statcast park factors for venues.

    Returns a DataFrame with columns:
        venue_id, venue_name, main_team_id, team, year_range, n_pa,
        pf_HR, pf_1B, pf_2B, pf_3B, pf_BB, pf_SO, pf_runs, pf_OBP, pf_woba

    `rolling` is the number of years (typically 3 for stable estimates). When
    rolling=3, very new parks (e.g., Sahlen Field in 2024, Sutter Health Park
    in 2025) won't appear because they don't have 3 years of data. We fall
    back to rolling=1 for those.

    Park factors are indexed so 100 = league average. A factor of 127 for HR
    means 27% more HR rate at that park than at other parks (controlled for
    the batters and pitchers playing there).

    Source: https://baseballsavant.mlb.com/leaderboard/statcast-park-factors
    The data is embedded as a JSON array in the page HTML.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"park_factors_{year}_rolling_{rolling}.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    import json as _json
    import re as _re

    def _scrape(yr, roll):
        url = (
            f"https://baseballsavant.mlb.com/leaderboard/statcast-park-factors"
            f"?type=year&year={yr}&batSide=All&stat=index_HR"
            f"&condition=All&rolling={roll}&parks=mlb"
        )
        try:
            r = requests.get(url, timeout=STATSAPI_TIMEOUT,
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                return []
        except Exception:
            return []
        idx = r.text.find("venue_id")
        if idx < 0:
            return []
        start = idx
        for i in range(idx, max(0, idx - 200), -1):
            if r.text[i] == "[":
                start = i
                break
        depth = 0
        end = start
        for i, c in enumerate(r.text[start:], start=start):
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        try:
            return _json.loads(r.text[start:end])
        except Exception:
            return []

    print(f"  park_factors {year} (rolling={rolling})...", end="", flush=True)
    data = _scrape(year, rolling)
    print(f" {len(data)} venues", end="")

    # Fall back to 1-year rolling for new parks that didn't have 3 years
    if rolling > 1:
        data_1yr = _scrape(year, 1)
        existing_ids = {d["venue_id"] for d in data}
        missing = [d for d in data_1yr if d["venue_id"] not in existing_ids]
        if missing:
            print(f" + {len(missing)} from 1yr fallback", end="")
            data.extend(missing)
    print()

    rows = []
    for d in data:
        rows.append({
            "Season":       year,
            "venue_id":     int(d["venue_id"]),
            "venue_name":   d["venue_name"],
            "TeamId":       int(d["main_team_id"]) if d.get("main_team_id") else None,
            "team":         d.get("name_display_club"),
            "year_range":   d.get("year_range"),
            "n_pa":         int(d.get("n_pa", 0)),
            "pf_runs":      float(d.get("index_runs", 100)) / 100.0,
            "pf_HR":        float(d.get("index_hr", 100))   / 100.0,
            "pf_1B":        float(d.get("index_1b", 100))   / 100.0,
            "pf_2B":        float(d.get("index_2b", 100))   / 100.0,
            "pf_3B":        float(d.get("index_3b", 100))   / 100.0,
            "pf_BB":        float(d.get("index_bb", 100))   / 100.0,
            "pf_SO":        float(d.get("index_so", 100))   / 100.0,
            "pf_hits":      float(d.get("index_hits", 100)) / 100.0,
            "pf_obp":       float(d.get("index_obp", 100))  / 100.0,
            "pf_woba":      float(d.get("index_woba", 100)) / 100.0,
            "pf_bacon":     float(d.get("index_bacon", 100))/ 100.0,
        })
    df = pd.DataFrame(rows)
    df.to_parquet(out_path)
    time.sleep(0.5)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Sprint speed leaderboards from baseballsavant
# ─────────────────────────────────────────────────────────────────────────────

def fetch_sprint_speeds(years: list[int], force: bool = False) -> pd.DataFrame:
    """Returns columns: year, player_id, sprint_speed.

    Mirrors the R script's statcast_leaderboards(leaderboard='sprint_speed').
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"sprint_speed_{min(years)}_to_{max(years)}.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    frames = []
    for y in years:
        url = (
            "https://baseballsavant.mlb.com/leaderboard/sprint_speed"
            f"?year={y}&position=&team=&min-results=0&csv=true"
        )
        print(f"  sprint_speed {y}...", end="", flush=True)
        try:
            r = requests.get(url, timeout=SAVANT_TIMEOUT, headers=HEADERS)
            if r.status_code != 200 or len(r.content) < 200:
                print(f" FAILED ({r.status_code})")
                continue
            df = pd.read_csv(io.BytesIO(r.content))
            df["year"] = y
            # Pull only what we need
            keep = ["year", "player_id", "sprint_speed"]
            df = df[[c for c in keep if c in df.columns]].copy()
            df = df.dropna(subset=["player_id"])
            df["player_id"] = df["player_id"].astype(int)
            frames.append(df)
            print(f" {len(df)}")
        except Exception as e:
            print(f" FAILED: {e}")
        time.sleep(0.5)

    sp = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    sp.to_parquet(out_path)
    return sp


# ─────────────────────────────────────────────────────────────────────────────
# Statcast scraping for the target_year - 1 season (e.g., 2026 to predict 2027)
# ─────────────────────────────────────────────────────────────────────────────

def regular_season_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop spring training, exhibition and postseason rows from a Statcast
    frame.

    The savant search endpoint has no game_type filter of its own, so every
    scrape over a March-November window picks up all of them. Shared by
    `fetch_statcast_season` and the standalone `prefetch_bip.py`.

    A frame without a `game_type` column is returned untouched — some cached
    pulls predate the column being kept — so this can be applied anywhere
    without having to know the provenance of the frame.
    """
    if df is None or "game_type" not in df.columns:
        return df
    return df[df["game_type"].astype(str) == STATCAST_REGULAR_SEASON]


def fetch_statcast_season(year: int, force: bool = False) -> pd.DataFrame:
    """Scrape a full season of Statcast BIP data from baseballsavant.

    Returns the post-BIP-filter, post-spray-angle dataframe — same shape as
    the bip CSVs we generate from the RDS files.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / f"bip_{year}.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    # Use pybaseball for the day-by-day chunked scrape (equivalent to the R
    # while-loop in impute_observations.R)
    import pybaseball as pb
    import warnings
    warnings.filterwarnings("ignore")

    start = date(year, 3, 1)
    end   = date.today() if year == date.today().year else date(year, 11, 1)

    frames = []
    cur = start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=SAVANT_DAYS_PER_CHUNK - 1), end)
        print(f"  Statcast {cur} → {chunk_end}...", end="", flush=True)
        try:
            df = pb.statcast(start_dt=cur.isoformat(), end_dt=chunk_end.isoformat(),
                             verbose=False)
            if df is not None and len(df):
                # Regular season only, then filter to BIP immediately to
                # save memory. The scrape starts in March, so without the
                # first filter this pool is part spring training.
                df = regular_season_only(df)
                df = df[df["description"].isin(
                    ["hit_into_play", "hit_into_play_no_out", "hit_into_play_score"]
                )]
                if len(df):
                    frames.append(df[[
                        "batter", "pitcher", "events", "stand",
                        "launch_speed", "launch_angle", "hc_x", "hc_y", "home_team",
                    ]].copy())
            print(f" {len(df) if df is not None else 0} pitches")
        except Exception as e:
            print(f" FAILED: {e}")
        cur = chunk_end + timedelta(days=1)
        time.sleep(1)

    if not frames:
        out = pd.DataFrame(columns=["Season", "batter", "pitcher", "events", "stand",
                                    "launch_speed", "launch_angle", "adjusted_angle",
                                    "home_team"])
        out.to_parquet(out_path)
        return out

    df = pd.concat(frames, ignore_index=True)
    df["Season"] = year

    # Apply spray angle transformation (matches the R script)
    df["x"] = df["hc_x"] - 125.42
    df["y"] = 198.27 - df["hc_y"]
    df["spray_angle"] = np.degrees(np.arctan2(df["x"], df["y"]))
    df["adjusted_angle"] = np.where(df["stand"] == "L",
                                    -df["spray_angle"], df["spray_angle"])

    df = df[["Season", "batter", "pitcher", "events", "stand",
             "launch_speed", "launch_angle", "adjusted_angle", "home_team"]]
    df = df.drop_duplicates().reset_index(drop=True)

    # Coerce id types
    df["batter"]  = df["batter"].astype("Int64")
    df["pitcher"] = df["pitcher"].astype("Int64")

    df.to_parquet(out_path)
    print(f"  Saved {len(df)} BIP rows for {year}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Chadwick player registry (id → name lookup, for the final outputs)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_chadwick_lookup(force: bool = False) -> pd.DataFrame:
    """Returns columns: key_mlbam, name_first, name_last[, birth_year].

    Mirrors chadwick_player_lu() in baseballr. Falls back to an empty
    dataframe if the upstream is unavailable — the pipeline's primary name
    source is statsapi anyway, so this is only used to fill gaps. birth_year
    is included when the upstream register exposes it (used by the minor-league
    translation step to age debut players); it is optional and callers must
    treat it as best-effort.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "chadwick_lookup.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    try:
        import pybaseball as pb
        import warnings
        warnings.filterwarnings("ignore")
        df = pb.chadwick_register()
        keep = ["key_mlbam", "name_first", "name_last"]
        if "birth_year" in df.columns:
            keep.append("birth_year")
        df = df[keep].dropna(subset=["key_mlbam"])
        df["key_mlbam"] = df["key_mlbam"].astype(int)
        df.to_parquet(out_path)
        return df
    except Exception as e:
        print(f"  Warning: Chadwick lookup failed ({type(e).__name__}); "
              f"using statsapi names only")
        # Return an empty frame with the expected schema
        return pd.DataFrame({"key_mlbam": pd.Series(dtype="int64"),
                             "name_first": pd.Series(dtype="string"),
                             "name_last":  pd.Series(dtype="string")})


# ─────────────────────────────────────────────────────────────────────────────
# Minor-league stat tables (RotoWire) for MLE translations
# ─────────────────────────────────────────────────────────────────────────────

# Minor-league level → RotoWire "level" query value. Extend as new levels are
# added to MLE_LEVELS.
_MINORS_LEVEL_PARAM = {"AAA": "AAA", "AA": "AA", "A+": "A+", "A": "A"}
# Role → RotoWire "pos" query value (B = batters, P = pitchers).
_MINORS_ROLE_PARAM  = {"hitters": "B", "pitchers": "P"}
_MINORS_BASE_URL = "https://www.rotowire.com/baseball/tables/minors-player-stats.php"


def _fetch_minors_one(season: int, level: str, role: str) -> list[dict]:
    """Fetch one (level, role) minors table from RotoWire. Returns [] on failure.

    role is 'hitters' or 'pitchers'. The endpoint returns a JSON array of
    per-player dicts (see minors_inputs/sample_minors_2026.json for the shape).
    """
    params = {
        "pos":    _MINORS_ROLE_PARAM[role],
        "league": "ALL",
        "season": season,
        "level":  _MINORS_LEVEL_PARAM.get(level, level),
    }
    r = requests.get(_MINORS_BASE_URL, params=params,
                     timeout=STATSAPI_TIMEOUT, headers=HEADERS)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []


def fetch_minors(season: int, levels: tuple[str, ...] = ("AAA", "AA"),
                 local_feed: "Path | str | None" = None,
                 force: bool = False) -> dict:
    """Return minor-league stat tables as {level: {"hitters": [...], "pitchers": [...]}}.

    Resolution order for each (level, role):
      1. cached JSON (cache/minors_<season>.json) unless force
      2. live RotoWire fetch
      3. local fallback feed (local_feed, with '<season>' substituted) — used
         when the live host is blocked (e.g. the hosted web sandbox). The local
         file must already be in the {level: {hitters, pitchers}} shape.

    The result is cached to cache/minors_<season>.json. An empty dict is
    returned only when nothing at all could be loaded.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"minors_{season}.json"
    if cache_path.exists() and not force:
        try:
            return json.loads(cache_path.read_text())
        except Exception:
            pass  # fall through and refetch

    feed: dict = {}
    any_live = False
    for level in levels:
        feed[level] = {"hitters": [], "pitchers": []}
        for role in ("hitters", "pitchers"):
            try:
                recs = _fetch_minors_one(season, level, role)
                feed[level][role] = recs
                any_live = any_live or bool(recs)
                print(f"  minors {season} {level} {role}: {len(recs)}")
            except Exception as e:
                print(f"  minors {season} {level} {role}: FAILED ({type(e).__name__})")
            time.sleep(0.3)

    if not any_live:
        # Live fetch produced nothing — try the local fallback file.
        if local_feed is not None:
            p = Path(str(local_feed).replace("<season>", str(season)))
            if p.exists():
                try:
                    feed = json.loads(p.read_text())
                    print(f"  minors {season}: loaded local fallback {p} "
                          f"({sum(len(v.get('hitters', [])) + len(v.get('pitchers', [])) for v in feed.values())} records)")
                except Exception as e:
                    print(f"  minors {season}: local fallback {p} unreadable ({e})")
            else:
                print(f"  minors {season}: no live data and local fallback {p} not found")

    # Only cache non-empty feeds so a transient outage doesn't poison the cache.
    has_any = any((feed.get(lv, {}) or {}).get(role)
                  for lv in feed for role in ("hitters", "pitchers"))
    if has_any:
        cache_path.write_text(json.dumps(feed))
    return feed


if __name__ == "__main__":
    # Quick smoke test
    print("Testing data acquisition...")
    h, p = fetch_rate_data(2027, 2024)
    print(f"Hitting: {h.shape}  Pitching: {p.shape}")
    sp = fetch_sprint_speeds([2024, 2025])
    print(f"Sprint: {sp.shape}")
