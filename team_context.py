"""
team_context.py
===============
Team identity, roster assignment, and team run environment for the season-long
projection engine.

This is the first layer of the season engine. It sits ON TOP of the per-PA
projections in `out/` — it does not change how any per-PA rate is projected.
That separation is deliberate: the per-PA CSVs stay the single canonical skill
layer consumed by both the daily DFS path and the season path, so the daily
pipeline is unaffected by anything here.

Three jobs:

1. **Canonical team identity.** MLBAM team id <-> canonical abbreviation, with
   `slate_config.canonical_team` as the single source of truth for what a
   canonical code is. Replaces the `team["name"][:3]` fallback that collapsed
   30 franchises into 26 labels (Chi/Los/New/San each merged two teams).

2. **One team-assignment rule for hitters AND pitchers**, with support for
   players changing teams. Previously hitters used "most PA in the latest
   season" while pitchers used an unstable `groupby().last()`, and neither
   could express an offseason move.

3. **Bottom-up team run environment.** The team context a hitter's R/RBI is
   scaled by is derived from the talent of the players actually projected onto
   that roster, instead of extrapolating the team's own past runs-per-game.
   Because it is built from the roster, moving a player automatically updates
   BOTH the team he left and the team he joined.

Why bottom-up
-------------
The historical-RPG factor correlates only r = 0.67 with the talent of its own
roster, and is MORE dispersed (SD 0.073) than that talent (SD 0.048) — it
carries backward-looking noise. `runs_rbi_model`'s own docstring concedes that
applying it increases weighted MAE by 6-8% versus the neutral projection. It
also cannot represent a roster change at all: a team that lost its three best
hitters still carries last year's run environment.

A roster-derived factor fixes all three, and is the only formulation in which
"player changes teams" and "team context adjusts accordingly" are the same
operation.

What is deliberately still missing
----------------------------------
**Playing time.** There is no projected PA/G/IP model yet, so the roster
weighting used to aggregate a team's talent is a documented proxy (see
`PlayingTimeWeights`). Every function that needs playing time takes it as an
injectable weight source rather than computing one internally, so the real
model drops in without touching this module's logic. Until then, treat the
team factors as structurally correct but provisionally weighted.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from slate_config import canonical_team

# ─────────────────────────────────────────────────────────────────────────────
# Canonical team identity
# ─────────────────────────────────────────────────────────────────────────────
# MLBAM team ids are the durable join key — they survive relocations and
# rebrands that break abbreviation strings. The abbreviations here are the
# canonical codes `slate_config.canonical_team` produces, so ids, projection
# rows, and slate feeds all reconcile on one vocabulary.
#
# Note OAK: MLBAM id 133 is the Athletics, whose feeds now emit "ATH". The
# canonical code in this repo is "OAK" (see slate_config._CANON_ALIASES), so
# that is what we emit. Do not "fix" this to ATH without also updating
# slate_config — `team_alias_fingerprint` exists precisely because changing
# canonical codes invalidates cached sim keys.
TEAM_ABBR_BY_ID: dict[int, str] = {
    108: "LAA", 109: "ARI", 110: "BAL", 111: "BOS", 112: "CHC", 113: "CIN",
    114: "CLE", 115: "COL", 116: "DET", 117: "HOU", 118: "KC",  119: "LAD",
    120: "WSH", 121: "NYM", 133: "OAK", 134: "PIT", 135: "SD",  136: "SEA",
    137: "SF",  138: "STL", 139: "TB",  140: "TEX", 141: "TOR", 142: "MIN",
    143: "PHI", 144: "ATL", 145: "CWS", 146: "MIA", 147: "NYY", 158: "MIL",
}

TEAM_ID_BY_ABBR: dict[str, int] = {v: k for k, v in TEAM_ABBR_BY_ID.items()}

# Free agency. A free agent is NOT the same thing as a player whose team we
# failed to determine, and conflating them loses real information:
#
#   FREE_AGENT_TEAM_ID  we know he belongs to no club — an unsigned free agent
#                       at projection time. He still gets a full rate line and
#                       can be assigned playing time and a role, because he
#                       will sign somewhere; we just don't know where yet.
#   team_id = None      we could not resolve a team at all (unlinked id, bad
#                       data). Provenance unknown.
#
# The distinction matters for team budgets. A team expected to sign a free
# agent should be projected with its roster summing to LESS than the full
# playing-time budget, leaving room for the signing (see
# `load_roster_reserves`). If free agents were silently folded into "unknown",
# there would be no way to say "these 40 players' plate appearances are coming
# from somewhere, just not from a roster we can name".
#
# The id is negative so it can never collide with an MLBAM team id, and so any
# code that forgets to handle it fails a lookup loudly instead of quietly
# landing on a real club.
FREE_AGENT_TEAM_ID = -1
FREE_AGENT_ABBR = "FA"

assert len(TEAM_ABBR_BY_ID) == 30, "expected 30 MLB franchises"
assert len(TEAM_ID_BY_ABBR) == 30, "team abbreviations must be unique"


def abbr_for_team_id(team_id) -> str | None:
    """Canonical abbreviation for an MLBAM team id, or None if unknown.

    Returns "FA" for `FREE_AGENT_TEAM_ID`. Unknown ids return None rather than
    raising: minor-league affiliates and All-Star/exhibition team ids do appear
    in statsapi responses, and they should degrade to "no team" rather than
    kill a pipeline run.
    """
    if team_id is None or (isinstance(team_id, float) and np.isnan(team_id)):
        return None
    try:
        tid = int(team_id)
    except (TypeError, ValueError):
        return None
    if tid == FREE_AGENT_TEAM_ID:
        return FREE_AGENT_ABBR
    return TEAM_ABBR_BY_ID.get(tid)


def is_free_agent(team_id) -> bool:
    """True for an explicit free agent, False for a club or an unknown team."""
    if team_id is None or (isinstance(team_id, float) and np.isnan(team_id)):
        return False
    try:
        return int(team_id) == FREE_AGENT_TEAM_ID
    except (TypeError, ValueError):
        return False


def team_id_for_abbr(abbr) -> int | None:
    """MLBAM team id for any team code or full name the repo understands.

    Routes through `slate_config.canonical_team`, so Rotowire codes ("NY-A"),
    FantasyLabs variants ("CHW"), and full names ("New York Yankees") all
    resolve. "FA" / "free agent" resolve to `FREE_AGENT_TEAM_ID`. Returns None
    for anything unrecognized.
    """
    if abbr is None:
        return None
    raw = str(abbr).strip().upper()
    if raw in ("FA", "FREE AGENT", "FREE-AGENT", "FREEAGENT"):
        return FREE_AGENT_TEAM_ID
    canon = canonical_team(abbr)
    return TEAM_ID_BY_ABBR.get(canon) if canon else None


def team_label(team_id, fallback: str = "") -> str:
    """Display abbreviation for a team id, for output columns and printouts."""
    return abbr_for_team_id(team_id) or fallback


# ─────────────────────────────────────────────────────────────────────────────
# Roster assignment — one rule for hitters and pitchers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TeamAssignment:
    """Where a player is projected to play, and how confident we are.

    source is one of:
      "override"  — an explicit entry in the roster-override file (a signing,
                    trade, or manual correction). Highest authority.
      "history"   — inferred from the player's most recent playing time.
      "unknown"   — no signal; the player gets neutral team context.
    """
    player_id: int
    team_id: int | None
    source: str

    @property
    def team_abbr(self) -> str | None:
        return abbr_for_team_id(self.team_id)


ROSTER_DIR = Path(__file__).resolve().parent / "rosters"


def TEAM_OVERRIDE_PATH(target_year: int) -> Path:
    """Conventional location of the roster-override file for a target year.

    `rosters/team_assignments_<year>.json`. Absent by default — see
    `rosters/team_assignments.example.json` for the format.
    """
    return ROSTER_DIR / f"team_assignments_{int(target_year)}.json"


def load_team_overrides(path: str | Path) -> dict[int, int | None]:
    """Load a roster-override file: {PlayerId -> MLBAM team id}.

    The file expresses everything history cannot — offseason signings, trades,
    and manual corrections. Format (see rosters/team_assignments.example.json):

        {
          "target_year": 2027,
          "assignments": [
            {"player_id": 592450, "team": "SF",  "note": "signed 2026-12-01"},
            {"player_id": 660271, "team": "NYY", "note": "traded"},
            {"player_id": 111111, "team": null,  "note": "retired / unsigned"}
          ]
        }

    `team` accepts any code or full name `canonical_team` understands, or an
    explicit MLBAM id via `team_id`. A null team means "no team" — the player
    is carried with neutral context rather than silently keeping his old club.

    A missing file returns {} so the override layer is strictly optional.
    """
    p = Path(path)
    if not p.exists():
        return {}

    payload = json.loads(p.read_text())
    entries = payload.get("assignments", payload) if isinstance(payload, dict) else payload

    out: dict[int, int | None] = {}
    for entry in entries:
        try:
            pid = int(entry["player_id"])
        except (KeyError, TypeError, ValueError):
            warnings.warn(f"team override with no usable player_id: {entry!r}")
            continue

        if "team_id" in entry and entry["team_id"] is not None:
            tid = int(entry["team_id"])
            if tid not in TEAM_ABBR_BY_ID:
                warnings.warn(f"override for {pid} has unknown team_id {tid}; skipped")
                continue
            out[pid] = tid
            continue

        raw = entry.get("team")
        if raw is None:
            out[pid] = None          # explicit "no team"
            continue
        tid = team_id_for_abbr(raw)
        if tid is None:
            warnings.warn(f"override for {pid} has unresolvable team {raw!r}; skipped")
            continue
        out[pid] = tid
    return out


def load_roster_reserves(path: str | Path) -> dict[int, dict[str, float]]:
    """Load per-team playing-time reserved for expected signings.

    A team we expect to sign a free agent should be projected with its known
    roster summing to LESS than the full playing-time budget, leaving room for
    the player it has not signed yet. Without this, the allocator would spread
    the full ~6,150 PA across the players currently on hand and systematically
    over-project every one of them — the incumbent third baseman absorbs the
    plate appearances that will actually go to the free agent.

    Read from the same file as team overrides:

        {
          "target_year": 2027,
          "reserves": [
            {"team": "NYY", "pa_share": 0.10, "note": "expected corner OF"},
            {"team": "SD",  "ip_share": 0.12, "note": "expected #2 starter"}
          ]
        }

    A club may also carry `"fa_weight": 1.5` (relative, default 1.0): how much
    more likely than a typical club it is to fill its roster from the unsigned
    class. In "share" mode the room held for free agents is split across the
    clubs in proportion to it, for hitters and pitchers alike:

            {"team": "OAK", "fa_weight": 2.0, "note": "will buy a full staff"}

    Shares are fractions of that team's budget, clipped to [0, 0.5] — a team
    cannot sensibly reserve more than half its playing time for players it has
    not acquired. Hitters and pitchers reserve independently, since a team
    shopping for a starter is not necessarily shopping for a bat.

    IN THE DEFAULT MODE THIS FILE'S RESERVES DO NOTHING, and that is the
    point — see `FREE_AGENT_PLAYING_TIME`. No club is docked for a signing it
    has not made: each is projected at its full budget with the players it
    actually has, the unsigned sit beside the thirty, and the league total is
    a season plus an offseason that has not happened yet. Assign the player a
    club when he signs and it settles itself at that moment, with nothing
    here to edit either side of it.

    The modes that do dock the clubs read this file, and what they read is
    WHICH clubs give the playing time up and in what proportion — not how
    much, and not how much any unsigned player gets to play, which is settled
    by his own role anchor in `free_agent_pool`. Reading it the other way
    round is what made a full-time free agent's season depend on a number in
    this file: reserve 3.5% and eighteen everyday regulars split 6,464 plate
    appearances, which is nobody's projection of anything.
    """
    p = Path(path)
    if not p.exists():
        return {}
    payload = json.loads(p.read_text())
    entries = payload.get("reserves", []) if isinstance(payload, dict) else []

    out: dict[int, dict[str, float]] = {}
    for entry in entries:
        tid = (int(entry["team_id"]) if entry.get("team_id") is not None
               else team_id_for_abbr(entry.get("team")))
        if tid is None or tid not in TEAM_ABBR_BY_ID:
            warnings.warn(f"roster reserve for unknown team {entry!r}; skipped")
            continue
        rec = out.setdefault(tid, {"pa_share": 0.0, "ip_share": 0.0})
        for key in ("pa_share", "ip_share"):
            if entry.get(key) is not None:
                rec[key] = float(np.clip(float(entry[key]), 0.0, 0.5))
        # How much more (or less) likely than a typical club this one is to
        # fill its roster from the unsigned class: a relative weight, 1.0 =
        # typical. Applies to hitters and pitchers alike and only matters in
        # the "share" free-agent mode, where it decides WHICH clubs hold the
        # room open and in what proportion. Clubs not listed are 1.0.
        # `fa_weight_pa` / `fa_weight_ip` set hitters and pitchers apart
        # (a club can be thin in bats and full of arms); `fa_weight` is the
        # one-number form for both.
        for key in ("fa_weight", "fa_weight_pa", "fa_weight_ip"):
            if entry.get(key) is not None:
                rec[key] = float(np.clip(float(entry[key]), 0.0, 5.0))
    return out


def fa_weights(reserves: Mapping[int, Mapping[str, float]] | None,
               kind: str | None = None) -> dict[int, float]:
    """{team_id: relative weight} for the clubs that set one (others are 1.0).

    `kind` is "pa" or "ip" (or a `pa_share` / `ip_share` key); the specific
    `fa_weight_<kind>` wins over the general `fa_weight`.
    """
    k = (kind or "").replace("_share", "")
    out: dict[int, float] = {}
    for t, r in (reserves or {}).items():
        v = r.get(f"fa_weight_{k}") if k else None
        if v is None:
            v = r.get("fa_weight")
        if v is not None:
            out[int(t)] = float(v)
    return out


def attach_roster_reserves(
    factors: pd.DataFrame,
    reserves: Mapping[int, Mapping[str, float]] | None = None,
    *,
    team_col: str = "team_id",
) -> pd.DataFrame:
    """Add `pa_reserve_share` / `ip_reserve_share` to a team-context frame.

    Carried as metadata for the playing-time allocator to honour. It cannot be
    applied to the RATE projections, because the quality of a player a team has
    not signed is unknowable — a reserve says "this team's playing time is not
    all accounted for", not "this team is better than its roster looks".
    Consumers should read a non-zero reserve as: this club is deliberately
    under-projected, and its counting-stat totals will come in light.
    """
    out = factors.copy()
    reserves = reserves or {}
    out["pa_reserve_share"] = [
        float(reserves.get(int(t), {}).get("pa_share", 0.0)) for t in out[team_col]
    ]
    out["ip_reserve_share"] = [
        float(reserves.get(int(t), {}).get("ip_share", 0.0)) for t in out[team_col]
    ]
    return out


def assign_target_teams(
    history: pd.DataFrame,
    target_year: int,
    *,
    id_col: str = "PlayerId",
    volume_col: str = "PA",
    min_volume: float = 25.0,
    overrides: Mapping[int, int | None] | None = None,
) -> pd.DataFrame:
    """Assign every player in `history` to a target-year team.

    ONE rule, used for hitters (volume_col="PA") and pitchers
    (volume_col="TBF"). Previously the two sides disagreed: hitters took the
    team with the most PA in the latest season, pitchers took a
    `groupby().last()` on a season-sorted frame — an unstable tie-break that
    could pick either club for a mid-season trade depending on row order.

    The rule:
      1. An override wins outright (including an explicit "no team").
      2. Otherwise use the player's most recent season with `volume_col >=
         min_volume`, and within it the team he accumulated the most volume
         for. Ties break on the LOWER team id, so the result is deterministic
         regardless of input ordering.
      3. No qualifying season -> team_id None, source "unknown".

    Returns one row per player: [id_col, team_id, team_abbr, assign_source].
    """
    overrides = dict(overrides or {})
    required = {id_col, "Season", "TeamId", volume_col}
    missing = required - set(history.columns)
    if missing:
        raise KeyError(f"history frame missing columns: {sorted(missing)}")

    eligible = history[
        (history["Season"] < target_year) & history["TeamId"].notna()
    ]

    def _pick(frame: pd.DataFrame) -> dict[int, int]:
        if frame.empty:
            return {}
        latest = frame.groupby(id_col)["Season"].transform("max")
        final_season = frame[frame["Season"] == latest]
        volume = (final_season.groupby([id_col, "TeamId"])[volume_col]
                  .sum().reset_index())
        # Deterministic: most volume first, then lowest team id.
        volume = volume.sort_values(
            [id_col, volume_col, "TeamId"], ascending=[True, False, True],
        )
        picked = volume.groupby(id_col).first().reset_index()
        return {int(r[id_col]): int(r["TeamId"]) for _, r in picked.iterrows()}

    vol = eligible[volume_col].fillna(0)
    inferred = _pick(eligible[vol >= min_volume])
    # Fall back to ANY volume rather than giving up. `min_volume` exists to
    # stop a 3-PA cup of coffee outranking the club a player actually spent
    # the season with — it is a TIE-BREAK guard, and when nothing clears it
    # there is no tie to break, so refusing to assign just discards a known
    # team. That cost real coverage: an MLE-translated prospect carries one
    # row holding his parent organization, and a credibility-deflated sample
    # below 25 (any short-season line, or a full Single-A season at 0.12) left
    # him with NO team id — hence no park factor and no team context — even
    # though his org was never in doubt. Marked `low_volume` so the weaker
    # provenance stays visible.
    low_volume = {pid: tid for pid, tid in _pick(eligible[vol > 0]).items()
                  if pid not in inferred}

    rows = []
    for pid in pd.unique(history[id_col].dropna()):
        pid = int(pid)
        if pid in overrides:
            team_id, source = overrides[pid], "override"
        elif pid in inferred:
            team_id, source = inferred[pid], "history"
        elif pid in low_volume:
            team_id, source = low_volume[pid], "low_volume"
        else:
            team_id, source = None, "unknown"
        rows.append({
            id_col: pid,
            "team_id": team_id,
            "team_abbr": abbr_for_team_id(team_id),
            "assign_source": source,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Playing-time weights — the injection point for the future PA/IP model
# ─────────────────────────────────────────────────────────────────────────────

# A weight source maps a projection frame to per-row playing-time weights,
# used to aggregate individual talent into a team total. Anything satisfying
# this signature can be passed to `bottom_up_team_factors`, so the real
# playing-time model replaces the proxy without changing team logic.
PlayingTimeWeights = Callable[[pd.DataFrame], np.ndarray]


def career_pa_weights(df: pd.DataFrame, *, column: str = "Career_PA",
                      floor: float = 1.0) -> np.ndarray:
    """Playing-time weights, preferring real projected volume.

    Uses `Proj_PA` / `Proj_IP` where the playing-time layer has set it, and
    falls back to career volume for rows it has not. Two things make this
    correct rather than merely convenient:

      * A **floor-tier** player's explicit 1.0 survives — it is NOT replaced by
        his career total. That is what stops a thousand organizational-depth
        rows from dragging team aggregates around now that the projection set
        spans whole organizations.
      * A `projected`-tier player with no model yet carries NaN, so he falls
        back to career volume and team aggregates keep working.

    Known bias in the fallback: career volume skews veteran — a 33-year-old
    part-timer with 4000 career PA outweighs a 24-year-old everyday starter
    with 600. `Last_PA` is worse, since the committed artifacts were built from
    a partial season. Replacing the fallback with a real projected-PA model is
    the single highest-value upgrade to team-level accuracy.
    """
    n = len(df)
    for pt_col in ("Proj_PA", "Proj_IP"):
        if pt_col not in df.columns:
            continue
        w = pd.to_numeric(df[pt_col], errors="coerce").to_numpy(float)
        if column in df.columns:
            fb = pd.to_numeric(df[column], errors="coerce").fillna(0.0)
            # Fill ONLY where playing time is unknown (NaN). An explicit 1.0
            # from the floor is a real answer and must not be overwritten.
            w = np.where(np.isnan(w), fb.to_numpy(float), w)
        w = np.nan_to_num(w, nan=0.0)
        if w.sum() > 0:
            return np.maximum(w, 0.0)

    if column not in df.columns:
        return np.ones(n)
    w = pd.to_numeric(df[column], errors="coerce").fillna(0.0).to_numpy(float)
    return np.maximum(w, floor)


def roster_volume_weights(df: pd.DataFrame, *,
                          column: str = "Career_PA") -> np.ndarray:
    """Playing-time weights with floor-tier players zeroed out.

    This is the basis for NORMALIZING team factors, and it is deliberately not
    the same as `career_pa_weights`. A floor-tier player (organizational depth,
    injured, or MLE-translated — see playing_time.py) *receives* a team factor,
    so his own R/RBI are contextualized. But he must not *consume* a share of
    the team's plate appearances.

    Otherwise the arithmetic breaks: a real team bats about
    `162 x PA_PER_TEAM_GAME` ~ 6,150 times, so counting 200 farmhands at the
    1-PA floor would add 200 PA to a fixed budget and shift that club's share
    of the league. The 1-PA floor exists so a player is present, ranked and
    joinable — not so he takes playing time away from the major-league roster.

    Falls back to `career_pa_weights` when no tier column is present, so legacy
    frames behave as before.
    """
    if "pt_tier" not in df.columns:
        return career_pa_weights(df, column=column)
    w = career_pa_weights(df, column=column)
    is_floor = df["pt_tier"].astype(str).to_numpy() == "floor"
    return np.where(is_floor, 0.0, w)


def depth_weights(df: pd.DataFrame, *, column: str = "Career_PA",
                  top_n: int = 9) -> np.ndarray:
    """Weights that keep only a team's top `top_n` players by `column`.

    Approximates "who is actually in the lineup" for a team aggregate, so deep
    benches don't dilute a team's projected offense. Applied per-frame, so pass
    a single team's rows. Still a proxy — a real depth chart needs the position
    data the pipeline does not yet fetch.
    """
    base = career_pa_weights(df, column=column)
    if len(base) <= top_n:
        return base
    cutoff = np.sort(base)[-top_n]
    return np.where(base >= cutoff, base, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Bottom-up team run environment
# ─────────────────────────────────────────────────────────────────────────────

# Weight on the roster-derived factor when blending against the historical
# team-RPG prior.
#
# The roster-derived factor is causally correct — it is built from the players
# actually projected onto the team, and it is the only one that responds to a
# trade. The historical prior captures real things the roster aggregate
# currently misses: park, bullpen/defense quality, coaching, and the playing
# time we cannot yet project.
#
# 0.60 is a deliberate starting point, not a fitted value. With the extra-base
# blend bug fixed and a real playing-time model in place, the roster side
# should carry more weight; re-tune against a walk-forward backtest rather than
# trusting this number.
TEAM_CONTEXT_BOTTOM_UP_WEIGHT = 0.60

# Linear weights for runs per PA. Imported from pitcher_outputs so offense and
# defense are always measured on ONE scale — that agreement (+0.3% between the
# hitter and pitcher sides) is the property that makes league-level closure
# possible at all.
from pitcher_outputs import (  # noqa: E402
    LINEAR_WEIGHTS_RUNS,
    RUNS_INTERCEPT_DEFAULT,
)

# League-average PA per team-game, for converting R/PA to R/G.
PA_PER_TEAM_GAME = 38.0


def runs_per_pa(df: pd.DataFrame, weights: np.ndarray | None = None,
                suffix: str = "") -> float:
    """Volume-weighted R/PA implied by a group's per-PA event distribution."""
    if len(df) == 0:
        return float("nan")
    w = np.ones(len(df)) if weights is None else np.asarray(weights, float)
    if w.sum() <= 0:
        w = np.ones(len(df))
    total = 0.0
    for col, lw in LINEAR_WEIGHTS_RUNS.items():
        c = f"{col}{suffix}"
        if c in df.columns:
            total += lw * np.average(
                pd.to_numeric(df[c], errors="coerce").fillna(0.0), weights=w,
            )
    return float(total + RUNS_INTERCEPT_DEFAULT)


def mlb_clubs_only(df: pd.DataFrame, *, team_col: str = "team_id"
                   ) -> pd.DataFrame:
    """Rows belonging to one of the 30 clubs — free agents and unknowns out.

    Free agents must be excluded from team and league aggregates, or
    `FREE_AGENT_TEAM_ID` becomes a 31st "team": it would take a share of the
    normalization weight and pull every real club's factor off 1.0. They are
    still carried in the projection output with full rate lines — they just do
    not belong to anyone's roster until they sign.
    """
    if team_col not in df.columns:
        return df
    tid = pd.to_numeric(df[team_col], errors="coerce")
    return df[tid.notna() & (tid != FREE_AGENT_TEAM_ID)]


def _normalize_to_unit_mean(factors: np.ndarray,
                            team_weights: np.ndarray) -> np.ndarray:
    """Scale factors so their VOLUME-WEIGHTED mean is exactly 1.0.

    This is the league-closure constraint, and it must be volume-weighted
    rather than a simple average across teams. Total league runs are

        sum over players of  neutral_rate x team_factor x PA

    so preserving league runs requires the PA-weighted mean factor to be 1,
    not the unweighted mean across 30 clubs. Those differ whenever teams carry
    different roster volume — using the unweighted mean leaves a systematic
    league-wide drift (measured at +3% on the current artifacts).

    It is what makes the factors safe to apply after a roster change: players
    moving between teams redistribute talent, they do not create it.
    """
    w = np.asarray(team_weights, float)
    f = np.asarray(factors, float)
    if len(f) == 0:
        return f
    if w.sum() <= 0 or not np.isfinite(w).all():
        w = np.ones_like(f)
    mean = float(np.average(f, weights=w))
    return f / mean if mean > 0 else f


def bottom_up_team_factors(
    hitters: pd.DataFrame,
    *,
    team_col: str = "team_id",
    weight_fn: PlayingTimeWeights = depth_weights,
) -> pd.DataFrame:
    """Team offensive run-environment factor, built from the roster.

    For each team: aggregate its hitters' per-PA event distributions into a
    team R/PA via linear weights, then index against the league so 1.0 is
    average. `weight_fn` is applied PER TEAM, so a depth-chart-style weighting
    selects that team's top players rather than the league's.

    Normalized so the volume-weighted mean factor is exactly 1.0 — see
    `_normalize_to_unit_mean` for why that is a requirement and not a choice.

    Two different weightings are at play, and conflating them leaves a
    residual league-wide drift:

      `team_RPA`     uses `weight_fn` — WHO DEFINES the team's offense. A
                     depth-chart weighting should consider the lineup, not the
                     30th man.
      `team_weight`  uses `roster_volume_weights` — WHOSE PLAYING TIME the
                     factor is applied to. Normalization must be weighted by
                     that or league runs shift. Floor-tier players are excluded
                     because they receive a factor without consuming team plate
                     appearances; see `roster_volume_weights`.

    Returns [team_col, team_abbr, n_hitters, n_projected, team_weight,
    team_RPA, bottom_up_factor].
    """
    rows = []
    for team_id, g in mlb_clubs_only(hitters, team_col=team_col).groupby(team_col):
        n_projected = (int((g["pt_tier"].astype(str) != "floor").sum())
                       if "pt_tier" in g.columns else len(g))
        rows.append({
            team_col: int(team_id),
            "team_abbr": abbr_for_team_id(team_id),
            "n_hitters": len(g),
            "n_projected": n_projected,
            "team_weight": float(np.sum(roster_volume_weights(g))),
            "team_RPA": runs_per_pa(g, weight_fn(g)),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out.assign(n_projected=[], team_weight=[], team_RPA=[],
                          bottom_up_factor=[])

    league = float(np.average(out["team_RPA"], weights=out["team_weight"])) \
        if out["team_weight"].sum() > 0 else float(out["team_RPA"].mean())
    raw = (out["team_RPA"] / league).to_numpy(float) if league > 0 \
        else np.ones(len(out))
    out["bottom_up_factor"] = _normalize_to_unit_mean(raw, out["team_weight"])
    return out.sort_values("bottom_up_factor", ascending=False).reset_index(drop=True)


def blend_team_factors(
    bottom_up: pd.DataFrame,
    prior: Mapping[int, float] | None = None,
    *,
    team_col: str = "team_id",
    bottom_up_weight: float = TEAM_CONTEXT_BOTTOM_UP_WEIGHT,
) -> pd.DataFrame:
    """Blend the roster-derived factor with a historical team-RPG prior.

    `prior` maps team id -> historical factor (e.g. the existing
    `Pred_target_team_factor`). Teams absent from it fall back to the
    roster-derived value alone.

    The blend is renormalized to a volume-weighted mean of exactly 1.0, so
    blending can never shift league total runs regardless of the weight
    chosen — including `bottom_up_weight=0.0`, which reproduces the historical
    prior but closed.
    """
    out = bottom_up.copy()
    if out.empty:
        return out.assign(prior_factor=[], team_factor=[])

    w = float(np.clip(bottom_up_weight, 0.0, 1.0))
    out["prior_factor"] = (
        out[team_col].map(lambda t: (prior or {}).get(int(t), np.nan))
        if prior else np.nan
    )
    blended = np.where(
        out["prior_factor"].notna(),
        w * out["bottom_up_factor"] + (1.0 - w) * out["prior_factor"].fillna(1.0),
        out["bottom_up_factor"],
    )
    weights = (out["team_weight"] if "team_weight" in out.columns
               else pd.Series(np.ones(len(out))))
    out["team_factor"] = _normalize_to_unit_mean(blended, weights.to_numpy(float))
    return out


def apply_team_context(
    hitters: pd.DataFrame,
    team_factors: pd.DataFrame,
    *,
    team_col: str = "team_id",
    factor_col: str = "team_factor",
) -> pd.DataFrame:
    """Rescale each hitter's R/RBI to his assigned team's run environment.

    This is what makes a team change take effect. The per-PA pipeline already
    exposes `Pred_R_per_PA_neutral` / `Pred_RBI_per_PA_neutral` — the
    team-context-FREE skill estimates — so re-deriving the team-dependent
    values is exact rather than an approximate rescale of an already-scaled
    number:

        P_R   = Pred_R_per_PA_neutral   x team_factor
        P_RBI = Pred_RBI_per_PA_neutral x team_factor

    Adds `team_factor` and rewrites P_R / P_RBI / SD_R / SD_RBI. The SDs are
    scaled by the same factor, matching how `runs_rbi_model` derives them.

    Players with no team get factor 1.0 — neutral context, which is the honest
    answer for an unsigned player, and never silently last year's club.
    """
    out = hitters.copy()
    lookup = dict(zip(team_factors[team_col].astype(int),
                      team_factors[factor_col].astype(float)))

    out["team_factor"] = [
        lookup.get(int(t), 1.0) if pd.notna(t) else 1.0
        for t in out[team_col]
    ]

    for stat in ("R", "RBI"):
        neutral = f"Pred_{stat}_per_PA_neutral"
        if neutral not in out.columns:
            warnings.warn(
                f"{neutral} missing — cannot re-derive P_{stat} for a new team "
                "context; leaving it as projected."
            )
            continue
        base = pd.to_numeric(out[neutral], errors="coerce")
        out[f"P_{stat}"] = base * out["team_factor"]
        # SDs scale with the factor, as in runs_rbi_model.project_runs_and_rbi.
        sd = f"SD_{stat}"
        if sd in out.columns and "Pred_target_team_factor" in out.columns:
            old = pd.to_numeric(out["Pred_target_team_factor"],
                                errors="coerce").replace(0, np.nan)
            out[sd] = pd.to_numeric(out[sd], errors="coerce") / old * out["team_factor"]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def team_context_report(
    factors: pd.DataFrame, *, team_col: str = "team_id",
) -> str:
    """Human-readable summary of how much the roster disagrees with the prior."""
    if factors.empty:
        return "no teams to report"
    lines = [
        f"{'team':<6}{'roster':>9}{'prior':>9}{'blended':>9}{'gap':>8}{'n':>5}",
    ]
    f = factors.copy()
    f["gap"] = f.get("prior_factor", np.nan) - f["bottom_up_factor"]
    for _, r in f.iterrows():
        prior = r.get("prior_factor", np.nan)
        lines.append(
            f"{str(r.get('team_abbr') or r[team_col]):<6}"
            f"{r['bottom_up_factor']:>9.3f}"
            f"{(f'{prior:.3f}' if pd.notna(prior) else '-'):>9}"
            f"{r.get('team_factor', np.nan):>9.3f}"
            f"{(f'{r.gap:+.3f}' if pd.notna(r['gap']) else '-'):>8}"
            f"{int(r['n_hitters']):>5}"
        )
    return "\n".join(lines)


def describe_moves(
    assignments: pd.DataFrame, *, id_col: str = "PlayerId",
    names: Mapping[int, str] | None = None,
) -> str:
    """List the players whose team came from an override rather than history."""
    moved = assignments[assignments["assign_source"] == "override"]
    if moved.empty:
        return "no team overrides applied"
    lines = [f"{len(moved)} team override(s) applied:"]
    for _, r in moved.iterrows():
        pid = int(r[id_col])
        who = (names or {}).get(pid, str(pid))
        lines.append(f"  {who:<24} -> {r['team_abbr'] or '(no team)'}")
    return "\n".join(lines)
