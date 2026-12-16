"""
playing_time_model.py
=====================
The baseline playing-time model: a default role for every player, turned into
PA / IP by a constrained team allocation.

This implements the `PlayingTimeModel` protocol in playing_time.py and fills
the hole that module was written around — 715 hitters and 946 pitchers whose
`Proj_PA` / `Proj_IP` were deliberately NaN rather than a guess. Roughly 26 of
the 54 requested season categories are rate x volume, so nothing downstream
could produce a counting stat until this existed.

The shape of the problem
------------------------
Playing time is **not** a per-player regression. A team bats about
`162 x PA_PER_TEAM_GAME` (~6,156) times and throws `162 x 9` (1,458) innings,
and those totals do not care how many players we like. Project every player
independently and the sum lands wherever it lands; the league then scores more
runs than it allows and the wins model has nothing to stand on.

So it is an **allocation**:

    1. every player gets a ROLE                     (a job)
    2. role -> a raw volume                         anchor x timing x availability
    3. each team's raw volumes are SCALED to close  on its real budget
    4. the scale factor is reported, not hidden     it measures anchor error

Step 4 matters as much as the other three. A team whose assigned roles sum to
1,100 innings against a 1,458 budget gets everyone scaled up 33%, and that is
not a fact about the team — it is a fact about the anchors being too small.
Printing the factor turns a silent distortion into a number someone can fit
against (`fit_role_anchors`).

Everything here is a default
----------------------------
Every role, timing and availability value is overridable per player, from
`rosters/player_roles_{hitters,pitchers}_{year}.csv` or the generated .xlsx
workbook. The model's job is to make sure nobody starts from nothing, not to
have opinions that cannot be corrected. `load_role_overrides` reports how many
defaults each file replaced, so an override file that silently matched nothing
(the usual failure: wrong id column, wrong year) is visible.

What it does NOT do yet
-----------------------
* **Typed slots.** A team's nine lineup spots have positions; this allocates a
  single undifferentiated PA pool. Two first basemen can both be Full Time
  here, which no real team does. Position data now exists (the fielding fetch),
  so this is the next step and it is a modelling step, not a data gap.
* **Injury coupling.** "Injury Replacement" volume is conditional on OTHER
  players getting hurt. A point estimate cannot express that; it needs a
  simulation over the roster.
* **Fitted anchors.** See above.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_config import PT_FLOOR_IP, PT_FLOOR_PA
from playing_time import SOURCE_FLOOR, SOURCE_MODEL, TIER_FLOOR, TIER_PROJECTED
from role_taxonomy import (
    DEFAULT_AVAILABILITY,
    MIX_TOLERANCE,
    blend_anchors,
    format_role_mix,
    mix_volume_sd,
    modal_role,
    parse_role_mix,
    FAMILY_CORE_SLOTS,
    DEFAULT_TIMING,
    DEPTH_HITTER_ROLE,
    DEPTH_PITCHER_ROLE,
    is_depth_role,
    full_time_reference,
    primary_positions,
    role_depth_order,
    role_family,
    role_anchor,
    role_names,
    suggest_hitter_role,
    suggest_pitcher_role,
    timing_share,
)
from durability import (durability, expected_appearances,
                        expected_ipa, games_by_season, weighted_games,
                        innings_per_appearance, play_rate, predicted_games)
from team_context import FREE_AGENT_TEAM_ID, PA_PER_TEAM_GAME

# Team budgets over a 162-game season.
TEAM_PA_BUDGET = 162.0 * PA_PER_TEAM_GAME     # ~6,156
TEAM_IP_BUDGET = 162.0 * 9.0                  # 1,458
# Starts are the hardest budget of the three and the only one that was not
# being enforced: a club plays 162 games and each one has exactly one
# starting pitcher. Unclosed, the staff collectively started 178.5 games a
# club — 5,354 across the league against the 4,859 that exist.
TEAM_GS_BUDGET = 162.0

# Where the RotoWire usage feeds live. See `role_feeds`: depth charts, batting
# orders, bullpen pecking orders and the prospect list, which between them say
# what a player's job is far better than his own volume history can.
FEED_DIR = "feeds"

# How much playing time an UNSIGNED player gets, and who pays for it.
#
# All three modes give him his ROLE at the league's own scale — a full-time
# role is a full-time season whether or not anybody has signed him. They
# differ on which clubs come up short to make room.
#
#   "open"  — nobody does. Every club is projected at its full budget with the
#             players it actually has, the unsigned class is a pool beside the
#             thirty, and the league reads 30 x budget PLUS that pool.
#
#   "share" — all thirty give up an equal slice of exactly what the unsigned
#             class holds (or an unequal one, if the roster file says which
#             clubs expect to sign). The league reads 30 x budget.
#
#   "pool"  — the clubs give up what the roster file declared and the free
#             agents divide that, however little it is. A different question,
#             and sometimes a real one: "only 2% of league plate appearances
#             will go to players who are unsigned today."
#
# "open" is the default because a mid-offseason league HAS more claimants than
# it has playing time, and that is a fact about the offseason rather than an
# error to be hidden. "share" hides it by docking twenty-nine clubs for a
# signing they will not make — with eighteen bats unsigned, every club gave up
# 268 PA so that one of them could have Judge. "open" leaves each club correct
# for the roster it actually has, leaves Judge correct for the role he will
# actually play, and lets the sum say what is true: this offseason is not
# finished. When he signs, he moves into that club's budget and its incumbents
# compress at that moment, with nothing to adjust by hand.
#
# What made docking look necessary was the idea that an incumbent would soak
# up the plate appearances headed for the free agent. That is a worry about
# clubs being filled UP to their budget, and they are not: the median club
# carries 7,639 PA of role volume against a 6,156 budget, so the closure is
# already compressing every incumbent by a fifth. Docking adds a second,
# smaller squeeze on top, aimed at an arbitrarily chosen victim.
FREE_AGENT_PLAYING_TIME = "share"
# How much of the unsigned class's role volume the clubs actually hold room
# for ("share" mode only), per kind. 1.0 holds all of it. The unsigned class's
# own projections shrink with it, so the league still sums to its budget.
# Hitters stay at 1.0: the extra room only went to bench bats (regulars are
# closed on their own scale) and left free agents far under FanGraphs. Pitchers
# are 0.75: staffs were 16% under FanGraphs' club innings and the thin
# starter/swing tier gained most (FG100+ gap -19.0 -> -15.6 IP).
FREE_AGENT_HOLD = {"hitter": 1.0, "pitcher": 0.75}
# ^ "share": every club holds back an equal slice of its budget for the
# unsigned class, i.e. each free agent is projected as a member of an
# AVERAGE club (see export_projections / team_wins for his stat line).

# Project a pitcher's innings as APPEARANCES x INNINGS PER APPEARANCE rather
# than as one number, instead of as the role anchor scaled by his evidence
# factor. Both forms are live and `test_the_decomposition_earns_its_place_
# against_the_product` measures them against each other on every run.
#
# TURNED OFF on the measurement, and it is a genuine trade rather than a
# correction — what follows is the case against the setting as well as for
# it, because the margin is not wide.
#
# The two forms differ by which reading of a pitcher's own record scales his
# role: two terms (how often he is handed the ball, how long he stays once
# he has it) or one (his season total over the anchor). Note that
# `pt_durability` is NOT the difference, in either direction: it is exactly
# 1.000 for all 4,047 arms, because `durability.DURABILITY_KINDS` is
# {"hitter"} — no pitcher reaches the 100-game bar the hitter version was
# fitted on. A pitcher's missed time reaches the decomposed form through
# `pt_apps_exp`, his own appearance record, and the product form through
# `evidence_volume`, his own batters faced. Both are live; they are
# different channels for the same fact.
#
# Measured at the same depth settings, one term fits better where it counts:
#
#                        decomposed   product     real
#   rank rmse 1-12          0.0265     0.0225       0
#   rank rmse 1-20          0.0464     0.0336       0
#   per-player error        0.1664     0.1781       0
#   ranks 18-32 of real      0.874      0.851     1.00
#   pitchers past 180 IP        16         17     17.7
#
# The rank curve is what the anchors are fitted against and the product form
# is 28% closer to it over the top twenty, while landing the workhorse count
# the decomposition was originally brought in to fix (it was 29 before
# either; both are now in range).
#
# WHAT IT GIVES UP, stated plainly: 7% on the per-player error across the
# whole staff, a little of the thin band, and some sensitivity to injury.
# Innings against appearances, each relative to the role, correlate +0.591
# (starters) and +0.801 (relievers) under the decomposition against +0.535
# and +0.737 under the product — both respond, the decomposition more
# sharply, because batters faced conflates "he was hurt" with "he was taken
# out early", where an appearance count does not.
#
# Worth re-measuring if any of three things change: pitcher durability being
# switched on, the roster-depth floor or decay moving again (this margin
# reversed once already when they were refitted), or the anchors being
# refitted against the rank curve.
PITCHER_VOLUME_DECOMPOSED = False

# How far a pitcher's appearances times his innings per appearance may carry
# him from his ROLE's innings anchor. Its own constant, because it bounds a
# different quantity from the one EVIDENCE_FACTOR_MIN/MAX were fitted on — a
# product of two projected terms rather than a season total over an anchor —
# and the old pair are not transferable just because they were lying about.
#
# Chosen against both calibration targets at once. The real within-club rank
# curve cannot separate it from the old [0.55, 1.22] (0.0284 against 0.0283,
# which is noise), so the top-end count breaks the tie: the real league puts
# 21, 20 and 12 pitchers past 180 innings in 2024-26, and this band gives 21
# where the looser one gives 23. Tighter still costs the curve — [0.65, 1.22]
# is 0.0412 — so the floor stays where it was.
PITCHER_BAND = (0.55, 1.05)

# Per-player ceilings, as physical bounds rather than opinions. The most PA
# anyone has taken in a season is ~778 (Jimmy Rollins 2007); the most IP in the
# modern era is ~250. These exist so a shallow roster cannot scale one player
# to an impossible workload during closure — without them, a team with few
# projected players hands its whole budget to whoever is there.
#
# PT_MAX_IP is the one that had to come down. 230 is a bound from an era
# that ended: the real league leader threw 208.7, 207.0 and 214.0 innings in
# 2024, 2025 and 2026, and exactly three pitchers a season clear 200. A
# ceiling set 7% above anything that has happened recently is not a physical
# bound, it is slack, and the closure spent it — the projected leader sat at
# 228.2, above every real season in the sample. 215 still allows a workload
# nobody has reached since 2023 while stopping the closure inventing one.
#
# The same applies to starts. A five-man rotation turns over 32 or 33 times
# in 162 games, and the real maxima in 2024-26 were 33, 34 and 34, with
# nobody reaching 35 and about seven pitchers a season clearing 33. The
# clip was 40, which let the closure hand out 37.4 and 39.2 starts —
# impossible, and visible on the face of the spreadsheet. Appearances are
# left where they were: the real maxima are 79, 81 and 83 against a clip
# of 82, which is the right kind of close.
PT_MAX_PA = 760.0
PT_MAX_IP = 215.0
# ...and then it came down again, on purpose, to 32. 34 is the largest number
# of starts anybody has made, which is a bound on what is POSSIBLE, not on what
# a MEDIAN projection should say: it assumes an ace makes every turn of the
# rotation, and 24 pitchers sat on it at once, all at an identical 34. Starts
# drive wins, losses and quality starts, so the pile-up at the ceiling
# overstated the top of every one of those. 32 is a rotation that turns over
# 32 times, which is what even a healthy ace's expectation looks like once the
# odd skipped start is counted.
PT_MAX_GS = 32.0
PT_MAX_G = 82.0

# Closure is an iterative proportional fit: scale, clip anyone over the
# ceiling, redistribute the remainder, repeat. Converges in two or three passes
# because the ceiling binds for very few players; the cap stops a pathological
# roster from looping.
_CLOSURE_PASSES = 6


# ─────────────────────────────────────────────────────────────────────────────
# Overrides
# ─────────────────────────────────────────────────────────────────────────────

def role_override_path(kind: str, target_year: int,
                       base: str | Path = "rosters") -> Path:
    plural = "hitters" if kind == "hitter" else "pitchers"
    return Path(base) / f"player_roles_{plural}_{target_year}.csv"


def load_role_overrides(path: str | Path, kind: str) -> pd.DataFrame:
    """Per-player role / timing / availability overrides.

    A CSV keyed by `PlayerId` with any of:

        Role            a name from the taxonomy
        Role Start      a Timing label ("Opening Day", "Mid Season (~July)", ..)
        Availability    0..1, share of the season healthy and on a roster

    Only the columns present are applied, so a file that sets nothing but
    Availability for three players is valid and leaves every other default
    alone. Unknown role names are dropped WITH A WARNING naming them rather
    than silently benching the player — a typo in a hand-edited file is the
    most likely failure here, and the second most likely is a file that matches
    nobody, which `apply_role_overrides` reports as a count.

    Returns an empty frame when the file is absent: overrides are optional by
    design, and the baseline must work with none of them.
    """
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["PlayerId"])
    try:
        df = pd.read_csv(p)
    except Exception as e:
        print(f"  role overrides {p.name}: UNREADABLE ({type(e).__name__}); "
              "using defaults")
        return pd.DataFrame(columns=["PlayerId"])
    if "PlayerId" not in df.columns:
        print(f"  role overrides {p.name}: no PlayerId column; ignored")
        return pd.DataFrame(columns=["PlayerId"])

    df = df.dropna(subset=["PlayerId"]).copy()
    df["PlayerId"] = pd.to_numeric(df["PlayerId"], errors="coerce")
    df = df.dropna(subset=["PlayerId"])
    df["PlayerId"] = df["PlayerId"].astype(int)

    valid = set(role_names(kind))
    if "Role" in df.columns:
        bad = sorted(set(df.loc[df["Role"].notna(), "Role"]) - valid)
        if bad:
            print(f"  role overrides {p.name}: {len(bad)} unknown role name(s) "
                  f"ignored: {bad[:5]}")
            df.loc[df["Role"].isin(bad), "Role"] = np.nan
    if "Availability" in df.columns:
        df["Availability"] = pd.to_numeric(
            df["Availability"], errors="coerce").clip(0.0, 1.0)
    # Role MIXTURES. A player in a job battle is not 100% anything, and the
    # workbook has carried one probability column per role — plus a
    # `Role Prob Sum` check — since it was written. Accept either shape: a
    # ready-made "Role Mix" string, or the workbook's own per-role columns.
    mix = _read_role_mix(df, kind, p.name)
    if mix is not None:
        df["Role Mix"] = mix

    if "FG Volume" in df.columns:
        df["FG Volume"] = pd.to_numeric(df["FG Volume"], errors="coerce")
    if "Save Share" in df.columns:
        df["Save Share"] = pd.to_numeric(
            df["Save Share"], errors="coerce").clip(0.0, 1.0)
    keep = ["PlayerId"] + [c for c in ("Role", "Role Mix", "Role Start",
                                       "Availability", "FG Volume",
                                       "Save Share")
                           if c in df.columns]
    return df[keep].drop_duplicates("PlayerId", keep="last")


def _read_role_mix(df: pd.DataFrame, kind: str, name: str):
    """Normalize whichever mixture shape the file uses into one string column.

    Returns None when the file carries no mixture at all, which is the common
    case: a file that only renames three players' roles is still valid.
    """
    if "Role Mix" in df.columns:
        parsed = df["Role Mix"].map(lambda v: parse_role_mix(v, kind))
    else:
        cols = [c for c in role_names(kind) if c in df.columns]
        if not cols:
            return None
        block = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        # A hand-typed set of probabilities that does not sum to 1 is worth
        # saying out loud before it is normalized away: it usually means a
        # column was missed, not that the person meant these ratios.
        totals = block.sum(axis=1)
        off = totals[(totals > 0) & ((totals - 1.0).abs() > MIX_TOLERANCE)]
        if len(off):
            print(f"  role overrides {name}: {len(off)} row(s) whose role "
                  f"probabilities sum to {off.iloc[0]:.2f} rather than 1.00 "
                  f"— normalized, but check them")
        parsed = [
            parse_role_mix(
                "|".join(f"{c}:{v}" for c, v in zip(cols, row) if v > 0), kind)
            for row in block.to_numpy()
        ]
        parsed = pd.Series(parsed, index=df.index)
    out = parsed.map(lambda m: format_role_mix(m) if m else np.nan)
    return out if out.notna().any() else None


def apply_role_overrides(players: pd.DataFrame, overrides: pd.DataFrame, *,
                         kind: str = "hitter") -> tuple[pd.DataFrame, dict]:
    """Let explicit assignments win over the derived defaults."""
    out = players.copy()
    stats = {"matched": 0, "role": 0, "mix": 0, "timing": 0,
             "availability": 0, "unmatched": 0}
    if overrides is None or overrides.empty:
        return out, stats

    known = set(out["PlayerId"])
    stats["unmatched"] = int((~overrides["PlayerId"].isin(known)).sum())
    ov = overrides[overrides["PlayerId"].isin(known)].set_index("PlayerId")
    stats["matched"] = len(ov)

    # The mixture goes on first so an explicit single `Role` in the same file
    # still wins: naming one role is the more specific statement.
    if "Role Mix" in ov.columns:
        vals = ov["Role Mix"].dropna()
        if not vals.empty:
            idx = out["PlayerId"].map(vals)
            mask = idx.notna()
            out.loc[mask, "pt_role_mix"] = idx[mask].to_numpy()
            # Everything that cannot be averaged — roster family, depth
            # order, the name beside him on the sheet — uses the heaviest
            # role. A 60/40 split still has to occupy one roster spot.
            modal = idx[mask].map(
                lambda v: modal_role(parse_role_mix(v, kind) or {}))
            keep = modal.notna()
            out.loc[modal[keep].index, "pt_role"] = modal[keep].to_numpy()
            # An override changes WHAT job he has, not WHETHER he is an
            # arrival: a prospect the table brings up stays one, or the
            # floor and the depth ranking would stop seeing him as the
            # roster member he is.
            arrival = arriving(out)
            out.loc[mask & ~arrival, "pt_role_source"] = "override"
            stats["mix"] = int(mask.sum())

    # An explicit share of the club's saves (0..1), applied after the pool is
    # normalised: "Miller gets ~90% of San Diego's saves" is a statement the
    # role weights cannot make, since a closer's anchor weight is shared with
    # every setup and middle arm on the staff.
    if "Save Share" in ov.columns:
        vals = ov["Save Share"].dropna()
        if not vals.empty:
            out["pt_save_target"] = out["PlayerId"].map(vals)
    for col, dest, key in (("Role", "pt_role", "role"),
                           ("Role Start", "pt_role_start", "timing"),
                           ("Availability", "pt_availability", "availability")):
        if col not in ov.columns:
            continue
        vals = ov[col].dropna()
        if vals.empty:
            continue
        idx = out["PlayerId"].map(vals)
        mask = idx.notna()
        out.loc[mask, dest] = idx[mask].to_numpy()
        out.loc[mask & ~arriving(out), "pt_role_source"] = "override"
        stats[key] = int(mask.sum())
    return out, stats


# ─────────────────────────────────────────────────────────────────────────────
# Default role assignment
# ─────────────────────────────────────────────────────────────────────────────

def _staff_ranks(players: pd.DataFrame, *, team_col: str) -> pd.Series:
    """RA9 rank within each staff, 1 = best.

    A bullpen role is a within-team standing — the best arm on a staff is the
    likeliest closer, and "best reliever in baseball" is not a job. Ranking
    league-wide instead produced 30 closers on a handful of teams the first
    time this was tried.
    """
    if "RA9" not in players.columns or team_col not in players.columns:
        return pd.Series(np.nan, index=players.index)
    ra9 = pd.to_numeric(players["RA9"], errors="coerce")
    relievers = players["role"].astype(str).str.lower() != "starter" \
        if "role" in players.columns else pd.Series(True, index=players.index)
    rank = pd.Series(np.nan, index=players.index)
    # PROJECTED TIER ONLY. Floor-tier arms are MLE-translated minor leaguers,
    # and a translated line shrunk toward the league mean can out-rank every
    # real reliever on the staff. Including them put a Double-A arm at rank 1
    # on all 30 clubs — 30 floor-tier "closers" — and pushed the actual
    # bullpen past rank 6 into the depth role. Ranking is a standing among
    # players who will pitch.
    eligible = relievers & ra9.notna() & players[team_col].notna()
    if "pt_tier" in players.columns:
        eligible &= players["pt_tier"].astype(str) == TIER_PROJECTED

    # A leverage job also needs enough evidence for RA9 to MEAN anything.
    # Without this bar the closer's job went to whoever got lucky in a tiny
    # sample: Oakland's was Michel Otañez on 28 batters faced — about seven
    # innings — where RA9 is noise. Three clubs had a closer under 100 TBF.
    # Below the bar a pitcher still gets a bullpen role, just not the ninth
    # inning, which is the honest distinction: we do not know he is good, we
    # only failed to see him be bad.
    if "evidence_volume" in players.columns:
        ev = pd.to_numeric(players["evidence_volume"], errors="coerce")
        seasoned = eligible & (ev >= BULLPEN_ROLE_MIN_TBF)
        # Unless nobody on the staff clears it — then rank whoever is there,
        # because every club does have a closer and leaving one team without
        # any leverage arm is a worse answer than an uncertain one.
        by_team = seasoned.groupby(players[team_col]).transform("any")
        eligible = np.where(by_team.fillna(False), seasoned, eligible)
        eligible = pd.Series(eligible, index=players.index)
    rank[eligible] = (ra9[eligible]
                      .groupby(players.loc[eligible, team_col])
                      .rank(method="first", ascending=True))
    return rank


def assign_default_roles(players: pd.DataFrame, kind: str, *,
                         fielding: pd.DataFrame | None = None,
                         team_col: str = "Pred_target_team_id",
                         target_year: int = 2027,
                         ) -> pd.DataFrame:
    """Give every player a role, a start time and an availability.

    Defaults only — `apply_role_overrides` replaces any of them. Floor-tier
    players get the depth role, which is what routes them to the 1 PA / 1 IP
    floor instead of into the team's allocation.
    """
    out = players.copy()
    vol_col = "evidence_volume" if "evidence_volume" in out.columns else (
        "Last_PA" if "Last_PA" in out.columns else None)
    reference = full_time_reference(out[vol_col]) if vol_col else 1.0

    if kind == "hitter":
        pos = primary_positions(fielding) if fielding is not None else {}
        out["pt_position"] = out["PlayerId"].map(pos)
        # vL_share is the fraction of a player's PA that came against
        # left-handed pitching. It is what makes a platoon bat identifiable:
        # the role is about usage, and this measures the usage directly.
        vl = (pd.to_numeric(out["vL_share"], errors="coerce")
              if "vL_share" in out.columns
              else pd.Series(np.nan, index=out.index))
        roles = [
            suggest_hitter_role(r, reference, position=r.get("pt_position"),
                                vl_share=vl.iloc[i])
            for i, (_, r) in enumerate(out.iterrows())
        ]
    else:
        ranks = _staff_ranks(out, team_col=team_col)
        roles = [
            suggest_pitcher_role(
                r, reference,
                staff_rank=(int(ranks.iloc[i]) if pd.notna(ranks.iloc[i])
                            else None))
            for i, (_, r) in enumerate(out.iterrows())
        ]

    out["pt_role"] = roles
    out["pt_role_start"] = DEFAULT_TIMING
    out["pt_role_source"] = "default"

    # How often he is there, and what he does when he is. Kept apart on
    # purpose — see `durability`, and Byron Buxton, who takes 4.30 plate
    # appearances a game and was projected for nine of them all season
    # because one number was being asked to answer both questions.
    games = games_by_season(fielding, kind)
    out["pt_games_pred"] = predicted_games(out, games, target_year=target_year,
                                           kind=kind)
    out["pt_play_rate"] = play_rate(out, games)
    out["pt_games_wmean"] = weighted_games(out, games, target_year=target_year)
    out["pt_durability"] = durability(out, out["pt_games_pred"])
    out["pt_availability"] = DEFAULT_AVAILABILITY
    if kind == "pitcher":
        out["pt_ip_per_app"] = innings_per_appearance(out, fielding)
        out["pt_ip_per_app_exp"] = expected_ipa(out, out["pt_ip_per_app"])
        out["pt_apps_exp"] = expected_appearances(out, out["pt_games_wmean"])
    # Always present, empty for a settled player, so a consumer never has to
    # ask whether the column exists.
    out["pt_role_mix"] = ""
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Role -> raw volume
# ─────────────────────────────────────────────────────────────────────────────

# How far a player's own history may move him within his role. The role sets
# the TIER; evidence sets his position inside it. Without this every player in
# a role receives an identical number — the first run of this model gave Aaron
# Judge, Ben Rice, Ryan McMahon, Trent Grisham and Heliot Ramos exactly 418.1
# PA each, which is not a projection anyone can use.
#
# Bounded on both sides on purpose. Below the floor the evidence would be
# overriding the role rather than modulating it (a player assigned Full Time is
# a full-time player, whatever last year looked like); above the ceiling the
# player is probably mis-roled, and the override file is the right fix for that
# rather than letting one season's volume silently promote him.
# How far a player's own volume history may move him off his role's anchor.
# Narrowed from 0.45-1.30 against the real rank curve (see
# scripts/fit_role_anchors.py): the wider band was letting team talent push
# aces apart far more than real workloads do. Real #1 starters cluster
# tightly — p25 171, median 179, p75 188 — because a rotation slot is
# governed by health and a five-man turn, not by how good the pitcher is.
# The projections spanned 152 to 228. Tightening improves the weighted
# curve error on both sides (pitchers 12.8% -> 12.2%, hitters 10.9% ->
# 10.7%), so it is not a trade.
EVIDENCE_FACTOR_MIN = 0.55
# Games in a full everyday season, and the smallest anchor that counts as an
# everyday-sized role, for the rate-based floor in `_evidence_factor`.
FULL_SEASON_GAMES = 150.0
EVERYDAY_ANCHOR_MIN = 450.0
EVIDENCE_FACTOR_MAX = 1.22


# A PITCHER RETURNING FROM INJURY IS NOT A WORSE PITCHER. The evidence factor
# reads his best season inside the tier's two-year window, and the tier itself
# demands 25 batters faced inside it — so a starter who missed 2025 and most of
# 2026 reads as a part-timer at best (Justin Steele: 92 batters faced against a
# 172-inning anchor, clipped to the 0.55 minimum, then ranked 7th on his
# club's staff on that discounted number and decayed a further 30%: 55 innings,
# where FanGraphs has 170) and as a non-major-leaguer at worst (Joe Musgrove:
# no innings in the window, so the 1-inning floor, against FanGraphs' 156).
# That is the same mistake `_evidence_factor` already refuses to make for
# hitters — spending an absence as lost talent when it is a health fact — and
# pitchers had no equivalent because pitcher durability is switched off.
#
# Two things follow, and they are separate:
#
#   * RETURNING STARTERS LEAVE THE FLOOR. A pitcher with a real record (60+
#     innings in a season inside the record) whose role is a real job is a major
#     leaguer coming back, and with no recent batters faced his evidence is read
#     as UNKNOWN — the role at face value — exactly as a player with no evidence
#     already is. Musgrove goes from the 1-inning placeholder to 141.
#
#   * THE CREDIT: RETURN_CREDIT (0.85) of a pitcher's best season replaces the
#     clipped 0.55 when he threw little or nothing recently — Steele (92 batters
#     faced) and Burnes among them. It is ON, and it was switched on TOGETHER
#     WITH a refit of the pitcher anchors and depth decay (see role_taxonomy),
#     because on its own it compresses the aces: the innings come out of a fixed
#     club budget and the median ace fell from 179 to 166 against a real 181.
#     Unrefitted, measured on the 2027 refresh:
#
#       credit   median ace   180+ IP   MAE vs FG   Musgrove  Steele  Burnes
#       off        177.9         18        24.4        141       55      58
#       0.55       173.7         17        24.5         84       55      67
#       0.70       169.3         16        24.3        105       68      83
#       0.85       166.4         15        24.1        124       81      99
#
#     The ranking is always judged WITHOUT the credit, so a returner never
#     leapfrogs the men who held the rotation while he was out. With credit 0 a
#     returner with no recent innings at all is read as unknown (face value).
# Hitters: the career length below which a season total is a debut, not a record,
# and the least evidence factor such a hitter is given. 0.0 turns it off.
ROOKIE_CAREER_PA = 700.0
ROOKIE_EVIDENCE_FLOOR = 0.85

PEAK_YEARS = 5
RETURN_CREDIT = 0.85
RETURN_MIN_IP = 60.0      # a "best season" below this is not a record to lean on


def peak_innings(fielding: pd.DataFrame | None, target_year: int,
                 years: int = PEAK_YEARS) -> pd.Series:
    """{PlayerId -> most innings in any one of the last `years` seasons}."""
    if fielding is None or len(fielding) == 0 or \
            not {"Season", "PlayerId", "Pos", "Innings"} <= set(fielding.columns):
        return pd.Series(dtype=float)
    f = fielding[(fielding["Pos"] == "P")
                 & (fielding["Season"] < target_year)
                 & (fielding["Season"] >= target_year - years)]
    if f.empty:
        return pd.Series(dtype=float)
    per_season = (f.assign(Innings=pd.to_numeric(f["Innings"], errors="coerce"))
                  .groupby(["PlayerId", "Season"])["Innings"].sum())
    return per_season.groupby(level=0).max()


def proven_innings(fielding: pd.DataFrame | None, target_year: int,
                   seasons: int = 2) -> pd.Series:
    """{PlayerId -> innings in his LEAST busy of the last `seasons` seasons}.

    A pitcher who threw 165+ in each of the last two years has a workload that is
    not in doubt; one season in the 100s and one in the 170s is a different
    statement, and the minimum is what tells them apart.
    """
    if fielding is None or len(fielding) == 0 or \
            not {"Season", "PlayerId", "Pos", "Innings"} <= set(fielding.columns):
        return pd.Series(dtype=float)
    f = fielding[(fielding["Pos"] == "P")
                 & (fielding["Season"] < target_year)
                 & (fielding["Season"] >= target_year - seasons)]
    per = (f.assign(Innings=pd.to_numeric(f["Innings"], errors="coerce"))
           .groupby(["PlayerId", "Season"])["Innings"].sum().unstack())
    per = per.reindex(columns=range(target_year - seasons, target_year))
    return per.fillna(0.0).min(axis=1)


def _evidence_factor(players: pd.DataFrame, kind: str, *,
                     credit_record: bool = True) -> pd.Series:
    """Within-role differentiation from the player's own volume history.

    Hitter evidence is already PA, directly comparable to a PA anchor. Pitcher
    evidence is BATTERS FACED, which is not comparable to an IP anchor at all
    — converting through each player's own `TBF_per_IP` keeps a reliever who
    faces many batters per inning from being credited with a starter's innings.
    """
    ev = pd.to_numeric(players.get("evidence_volume"), errors="coerce") \
        if "evidence_volume" in players.columns else pd.Series(
            np.nan, index=players.index)
    if kind == "pitcher":
        tbf_per_ip = pd.to_numeric(players.get("TBF_per_IP"),
                                   errors="coerce") \
            if "TBF_per_IP" in players.columns else pd.Series(
                np.nan, index=players.index)
        # 4.3 is the league rate; used only where a player has no own value.
        tbf_per_ip = tbf_per_ip.where(tbf_per_ip > 1.0, 4.3)
        ev = ev / tbf_per_ip
        if "pt_peak_ip" in players.columns:
            peak = pd.to_numeric(players["pt_peak_ip"], errors="coerce")
            peak = peak.where(peak >= RETURN_MIN_IP)
            if credit_record and RETURN_CREDIT > 0:
                # Only where there IS a record: a pitcher with no evidence at
                # all stays "no evidence" (face value), not a zero.
                has = peak.notna()
                ev = ev.where(~has, np.maximum(
                    ev.fillna(0.0), (RETURN_CREDIT * peak).fillna(0.0)))
            # No recent innings but a real record is a man who has been hurt,
            # not one who is known to throw nothing: unknown, so face value.
            ev = ev.where(~((ev.fillna(0.0) <= 0) & peak.notna()))
    anchor = pd.to_numeric(players["pt_anchor"], errors="coerce")

    # NET OF THE GAMES HE MISSED, where we know how many. `evidence_volume`
    # is a season's total, so it falls when a player is hurt — and
    # `pt_durability` now docks him for exactly the same absence. Spending
    # it twice is the mistake the batting-order factor made in `role_feeds`,
    # and it is worse here, because the two compound: a player who misses a
    # fifth of a season would lose a fifth twice over. Dividing the evidence
    # by his own availability restores what he WOULD have accumulated at that
    # rate over a full season, which is the thing the anchor is comparable to.
    dur = (pd.to_numeric(players.get("pt_durability"), errors="coerce")
           if "pt_durability" in players.columns
           else pd.Series(np.nan, index=players.index))
    ev = ev / dur.where(dur > 0).fillna(1.0)

    factor = (ev / anchor.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    # A SEASON TOTAL READS A DEBUT AS A PART-TIME JOB. Konnor Griffin bats
    # leadoff at 4.24 PA a game and every feed agrees he is the everyday
    # shortstop, but he played ~70 games, so ev/anchor is ~0.48 and the clip
    # took him to 0.55 — 630 became 346 before any closure. Durability cannot
    # rescue him: a rookie's missing games are pre-debut, not missed, so it
    # reads 1.0. Fourteen of the sixty-one hitters 100+ PA below FG sat on the
    # 0.55 floor (Griffin, Lombard, Culpepper, Jenkins...).
    #
    # What a rookie's partial season CAN say is how often he plays when he is
    # there, and `pt_play_rate` is exactly that. For the everyday-sized roles
    # only — a platoon bat's PA per game is low because of the job, and the
    # anchor already says so — the factor may not fall below the rate-implied
    # one. It can only lift a penalty, never add a bonus.
    if kind == "hitter" and "pt_play_rate" in players.columns:
        rate = pd.to_numeric(players["pt_play_rate"], errors="coerce")
        implied = (rate * FULL_SEASON_GAMES
                   / anchor.replace(0, np.nan)).clip(upper=1.0)
        implied = implied.where(anchor >= EVERYDAY_ANCHOR_MIN)
        factor = np.maximum(factor.fillna(-np.inf), implied.fillna(-np.inf))
        factor = pd.Series(factor, index=players.index).replace(
            -np.inf, np.nan)
    # A DEBUT IS NOT A DIAGNOSIS, FOR ANY ROLE. The rate-based floor above only
    # protects everyday-sized roles; a young hitter whose job is a platoon or a
    # bench spot still reads a 40-PA callup as "a part-timer at best" and takes
    # the 0.55 minimum — 28 of the 37 young hitters still 100+ PA under
    # FanGraphs sat on it (Spence, Arroyo, Montes, Salas, Jorge...). For a
    # hitter with a thin MAJOR-LEAGUE career (under ROOKIE_CAREER_PA) the
    # factor is floored at ROOKIE_EVIDENCE_FLOOR: his role is taken close to
    # face value because there is not yet a record that says otherwise.
    if kind == "hitter" and ROOKIE_EVIDENCE_FLOOR > 0 \
            and "Career_PA" in players.columns:
        career = pd.to_numeric(players["Career_PA"], errors="coerce")
        rookie = (career < ROOKIE_CAREER_PA).fillna(False)
        factor = factor.where(~(rookie & (factor < ROOKIE_EVIDENCE_FLOOR)),
                              ROOKIE_EVIDENCE_FLOOR)
    # No evidence -> 1.0, i.e. take the role at face value.
    return factor.fillna(1.0).clip(EVIDENCE_FACTOR_MIN, EVIDENCE_FACTOR_MAX)


# A 26-man roster is 13 position players and 13 pitchers. The projected tier
# is far more generous than that — it admits anyone with 25+ PA inside the
# lookback, which came to 23.8 hitters and 31.5 pitchers per club. Those extra
# players are real major leaguers who will play, but NOT all of them for this
# team and not all season, and their nominal jobs over-subscribe the budget by
# a third.
#
# Left alone, closure spreads that shortfall evenly and compresses everybody:
# Aaron Judge to 460 PA, an ace to 117 innings, a team's top nine to 61% of its
# plate appearances against a real 77%. Concentrating the allocation instead
# (scaling by raw^gamma) fixes the top and wrecks the bottom — at the exponent
# that reproduces the top-nine share, the bench falls to 9 PA and the CLOSER to
# 22 innings, because bullpen anchors are deliberately flat and an exponent on
# volume punishes precisely the roles that should not scale with it.
#
# So the shortfall belongs where the over-subscription is: the players beyond
# roster depth. Each rank past the core keeps `ROSTER_DEPTH_DECAY` of the
# previous one's volume, which is what "he is up and down from Triple-A" means
# expressed as playing time. Overridable per player like every other default.
# Superseded by FAMILY_CORE_SLOTS in role_taxonomy: a flat 13 per club ranked
# starters against relievers and lineup regulars against bench bats, which is
# the wrong competition. Kept only so an external caller referencing it does
# not break; nothing here reads it.
ROSTER_DEPTH_CORE = {"hitter": 13, "pitcher": 13}   # deprecated
#
# Fitted per side against five seasons of real playing time in
# out/fielding_history_<year>.csv; see scripts/fit_role_anchors.py, which
# builds the real within-club rank curve and scores a candidate against it.
#
# One shared 0.78 was leaving the pitching staff far too flat. Weighted by
# the real innings at each rank — a 15% miss on an ace matters, the same
# miss on the 38th arm does not — against the real 2024-26 curve:
#
#     decay   wt err   ace median   league max   arms over 180 IP
#     real                   178.8        214.0                 17
#     0.78     12.9%         165.9        228.2                 10
#     0.70     12.7%         174.1        215.0                 16
#     0.66     12.8%         175.8        215.0                 16
#     0.60     14.7%         181.7        230.0                 25
#
# 0.66 reproduces the ace median and the number of workhorse starters, at
# the same global error as 0.78. The innings it takes back come from ranks
# 13-20, which were running 10-18% heavy — a club was spreading its budget
# over 32 arms where a real club uses 29, and the surplus came off the top
# of the rotation.
#
# The hitter side was already within a few percent of its real curve, and
# the sweep moved it by 0.5 points with the top of the roster getting
# WORSE, so it keeps the value it had. Do not re-merge these into one
# constant: the two sides are not the same shape.
# Refitted from 0.78 to 0.75 when the prospect arrivals went in, because
# the population being ranked changed. The decay says how fast a club's
# playing time runs out past its core, so it has to be fitted against
# WHOEVER IS COMPETING FOR IT, and arrivals put one more claimant a club into
# the ranking (23.8 projected hitters a club to 24.8, against a real median
# of 23). At 0.75 the rank curve comes to 0.0228, BETTER than the 0.0278 it
# managed with no arrivals at all — the arriving prospect displaces a club's
# last men rather than joining them, and the real curve prefers him there.
# 2026-11-18: 0.75 -> 0.83 in the bounded refit (with BENCH core slots 4 -> 5): the
# saved role file puts more real bench and platoon bats on a club than the feeds
# did, so the taper has to start later and run slower or it buries them.
ROSTER_DEPTH_DECAY_HITTER = 0.83
# Refitted from 0.66 to 0.70 alongside the floor, and the two had to move
# together: the floor decides where the taper ends and the decay how fast it
# gets there, so fitting either alone found a compromise that was wrong for
# both. Jointly, the staff's top-twenty fit improves from 0.0736 to 0.0464 —
# the single largest gain the pitcher side has had — because the innings the
# old decay buried past rank 18 were coming off ranks 12 to 16, which ran 3
# to 10% above the real curve to absorb them.
# 2026-11-18: 0.70 -> 0.66, refitted with RETURN_CREDIT on (see role_taxonomy).
ROSTER_DEPTH_DECAY_PITCHER = 0.66
ROSTER_DEPTH_DECAY = ROSTER_DEPTH_DECAY_HITTER   # back-compat alias
# The least a player past his club's core may keep, as a share of his own
# anchor. It was 0.04, and at that value the decay ran off a cliff rather
# than tapering: a club's 18th to 32nd men came out at 57% (arms) and 65%
# (bats) of what real clubs give those ranks, because 0.66 and 0.75 to the
# tenth power are both effectively zero and everyone past that sat on the
# same floor. The real curves do not end — a real club's 30th pitcher throws
# three innings and its 24th position player bats — so the floor has to be
# high enough to carry that tail.
#
# At 0.10 the band comes to 0.87 and 0.97 of real and the per-player error
# against the real rank curve falls from 0.248 to 0.166 for pitchers and
# 0.217 to 0.205 for hitters. Higher overshoots: by 0.14 the tail is above
# the real curve and the error climbs again.
ROSTER_DEPTH_FLOOR = 0.10

# Minimum evidence (batters faced) before a reliever is considered for a
# LEVERAGE role — closer or setup. ~100 TBF is about 25 innings; under that,
# a staff-best RA9 is a small-sample accident rather than a reason to hand
# someone the ninth. Below the bar a pitcher still gets a bullpen role.
BULLPEN_ROLE_MIN_TBF = 100.0


# The role source that means "not up yet, but arriving" — see
# `role_feeds.PROSPECT_ARRIVAL`. A player carrying it is the one exception to
# "the projected tier is who plays", because the tier asks whether he has
# real major-league evidence and for a man who has not debuted the answer is
# no and always will be until he does.
ARRIVAL_SOURCE = "feed:prospect"
# `mle_source` values for a player with no MLB history whose baseline is a
# translation: "MiLB" (a minor leaguer), "Foreign" (NPB / KBO / CPBL) and
# "FGMLE" (a FanGraphs MLB-equivalent line standing in for a missing record). Both
# sit at the floor until somebody gives them a real job; only MiLB is a
# PROSPECT (age/decay/ceiling rules), a foreign pro is not.
TRANSLATED_SOURCES = ("MiLB", "Foreign", "FGMLE")
FG_ARRIVAL_MIN = 60.0     # PA / IP of saved FanGraphs volume that makes a floor player an arrival


def arriving(players: pd.DataFrame) -> pd.Series:
    """Players the prospect feed says are on their way up.

    One definition, used by BOTH places that treat the tier as the roster:
    the floor in `allocate_playing_time` and the depth ranking in
    `apply_roster_depth`. Letting them through the first and not the second
    gave a prospect playing time from nowhere — he skipped the ranking
    entirely, kept his whole anchor, and the club's real last men decayed
    past him.
    """
    if "pt_role_source" not in players.columns:
        return pd.Series(False, index=players.index)
    # A prefix, not equality: a prospect another feed ALSO has an opinion on is
    # "feed:prospect+fg", and is still an arrival the table made.
    src = players["pt_role_source"].astype(str)
    arrival = src.str.startswith(ARRIVAL_SOURCE)
    # A translated minor leaguer a person (or a saved role file) has put in a
    # real job is an arrival too. The floor is the right default for a
    # translation nobody has an opinion about; once somebody has said "he is a
    # bench bat" or "he is the weak side of a platoon" the floor would make that
    # statement inert — 47 of the 66 translated hitters FanGraphs projects at
    # 50+ plate appearances had a saved role and sat at one.
    if {"pt_tier", "pt_role", "mle_source"} <= set(players.columns):
        floor = players["pt_tier"].astype(str) == TIER_FLOOR
        real = ~players["pt_role"].astype(str).map(is_depth_role)
        saved = ((src == "override") & floor & real
                 & players["mle_source"].astype(str).str.strip()
                 .isin(TRANSLATED_SOURCES))
        # ...and anyone at the floor with a saved real role and a FanGraphs
        # projection of real volume, MiLB translation or not: Cody Ponce (146
        # IP, back from Korea with no MLB record), River Ryan, Jake Bloss.
        if "pt_fg_volume" in players.columns:
            # float64, not whatever the column arrived as: off a nullable
            # Int64 PlayerId the saved-volume map comes back as Float64, where
            # `NA >= 60` is NA rather than False, and one NA in this mask made
            # `np.where(at_floor, ...)` raise "boolean value of NA is
            # ambiguous" and left every hitter without a Proj_PA.
            fgv = pd.to_numeric(players["pt_fg_volume"], errors="coerce") \
                .astype("float64")
            saved = saved | ((src == "override") & floor & real
                             & (fgv >= FG_ARRIVAL_MIN))
        arrival = arrival | saved
    # A plain bool mask whatever the inputs were: every caller negates it or
    # ANDs it into a tier mask that goes straight into np.where.
    return arrival.fillna(False).astype(bool)


PROSPECT_CAREER_PA = 700.0     # a major-league career shorter than this is a debut
PROSPECT_MAX_AGE = 25
# 0.6: measured against FanGraphs on the 2027 refresh (prospects bias | MAE, history
# rank error): 1.0 -58 | 65, .233   0.7 -54 | 60, .224   0.5 -50 | 55, .255
# 0.35 -46 | 52, .298. The history error is best near 0.7 and the prospect fit keeps
# improving below it, so 0.6 takes most of the gain before the curve gives it back.
PROSPECT_DECAY_EXPONENT = 0.6


def _prospect_mask(players: pd.DataFrame) -> pd.Series:
    """Hitters who are prospects: translated minor leaguers, and players 25 and
    under with a thin major-league career."""
    idx = players.index
    mle = (players["mle_source"].astype(str).str.strip().eq("MiLB")
           if "mle_source" in players.columns else pd.Series(False, index=idx))
    young = pd.Series(False, index=idx)
    if {"Age", "Career_PA"} <= set(players.columns):
        young = ((pd.to_numeric(players["Age"], errors="coerce")
                  <= PROSPECT_MAX_AGE)
                 & (pd.to_numeric(players["Career_PA"], errors="coerce")
                    < PROSPECT_CAREER_PA)).fillna(False)
    return mle | young


def apply_roster_depth(players: pd.DataFrame, kind: str, *,
                       team_col: str = "Pred_target_team_id") -> pd.DataFrame:
    """Discount players ranked beyond their club's core roster.

    Ranked among the PROJECTED TIER ONLY: the floor tier is organizational
    depth that never enters the allocation, and including it pushed real
    relievers past rank 30 on every staff.

    FREE AGENTS are excluded as well, and for a sharper reason: the discount
    means "he is the eighth arm on this staff", and an unsigned player is not
    on a staff. Grouping them by `team_col` made every free agent in baseball
    one pseudo-club with nine lineup slots and six rotation spots, so they
    were ranked against each other and decayed at 0.78 a rank down to the
    0.04 floor. Forty unsigned regulars came out at a MEDIAN of 39.7 plate
    appearances, with the 37th keeping 24.7 of a 630 anchor — not because
    anything was known about him, but because 36 other unsigned players
    sorted above him on a roster that does not exist.
    """
    out = players.copy()
    out["pt_depth_rank"] = np.nan
    out["pt_depth_factor"] = 1.0
    out["pt_family"] = out["pt_role"].astype(str).map(role_family)
    if team_col not in out.columns:
        return out
    tier = out.get("pt_tier", pd.Series(TIER_PROJECTED, index=out.index))
    teams = pd.to_numeric(out[team_col], errors="coerce")
    eligible = (((tier.astype(str) == TIER_PROJECTED) | arriving(out))
                & teams.notna() & (teams != FREE_AGENT_TEAM_ID))
    if not eligible.any():
        return out

    # Rank within (club, FAMILY), not across the whole staff. Ranking by raw
    # innings put 14 of 30 closers outside the core and left one projecting
    # 1.4 innings with 22 saves: a closer's 62-inning anchor loses to any
    # marginal starter's 130, however certain his job is. Starters compete
    # with starters for the rotation's slots and relievers with relievers for
    # the bullpen's, which is how a staff is actually built.
    # Within a family, rank on the ROLE's seniority first and raw volume only
    # as the tie-break. Ranking on volume alone put a closer 13th among his own
    # bullpen — his 62-inning anchor loses to any setup man with a better
    # evidence factor — and left him nine innings while still holding the
    # ninth. Sorting on (order, -raw) and numbering the result gives the same
    # thing a rank over a composite key would, without inventing a scale that
    # mixes the two.
    sub = out.loc[eligible].copy()
    sub["_order"] = sub["pt_role"].astype(str).map(role_depth_order)
    # RANK ON THE JOB, NOT ON HOW MUCH OF THE SEASON HE IS THERE FOR.
    #
    # The depth rank means "he is the Nth man at this job on this club",
    # which is a statement about the job and not about when he takes it up —
    # a shortstop back from a broken hand in June is still the shortstop.
    # Ranking on `pt_raw` charged a late arrival twice: the timing had
    # already halved his volume, and he was then sorted BELOW the incumbents
    # for having been halved, so the decay took most of what was left. It is
    # the same pathology as the lineup-spot multiplier and the pitcher's
    # season share — one signal spent in two places.
    #
    # Dividing it back out is worth a lot on the bench, where the queue is
    # long and the decay compounds over many ranks: the median prospect
    # arrival goes from 38.5 plate appearances to 88.5, against a real debut
    # median of 92. It is worth almost nothing on a pitching staff, where an
    # arriving arm is already near the top of his role tier, and it is kept
    # there anyway because it is a correction rather than a knob.
    timing = (sub["pt_role_start"].map(timing_share).astype(float)
              .fillna(1.0).clip(lower=0.05))
    standing = sub["pt_standing_raw"] if "pt_standing_raw" in sub.columns \
        else sub["pt_raw"]
    sub["_standing"] = standing / timing
    # ONE LINEUP SPOT IS A CATCHER'S. A club's nine always include one, but a
    # catcher's raw volume is lower than a position player's (an anchor of 313
    # to 500), so by volume alone its first catcher ranked behind eight others
    # and was decayed as a bench man: Austin Wells 130 PA, Amaya 86, Caratini
    # 180 — 6 of 33 primary and tandem catchers sat at rank 10 or lower. The
    # club's top Primary/Tandem catcher is ranked as holding a lineup spot.
    if kind == "hitter":
        is_c = sub["pt_role"].astype(str).isin(
            ["Catcher - Primary", "Catcher - Tandem"])
        if is_c.any():
            top = (sub.loc[is_c].groupby(sub.loc[is_c, team_col])["_standing"]
                   .idxmax())
            sub["_standing"] = sub["_standing"].astype(float)
            sub.loc[top.values, "_standing"] += 1e6
    sub = sub.sort_values(["_order", "_standing"], ascending=[True, False])
    rank = (sub.groupby([sub[team_col], sub["pt_family"]]).cumcount() + 1
            ).reindex(out.loc[eligible].index)
    out.loc[eligible, "pt_depth_rank"] = rank
    slots = sub["pt_family"].map(FAMILY_CORE_SLOTS).fillna(0).astype(float)
    over = rank - slots
    beyond = over[over > 0]
    if len(beyond):
        decay = (ROSTER_DEPTH_DECAY_PITCHER if kind == "pitcher"
                 else ROSTER_DEPTH_DECAY_HITTER)
        # A hitter who is a PROSPECT — a translated minor leaguer, or a young man
        # with a thin major-league career — runs down the queue more slowly than
        # a veteran does. He is not "up and down from Triple-A"; he is the club's
        # next regular being given a job, and the depth ranking puts him last in
        # the queue simply because he has no record yet. Measured: the role
        # anchor for the 170 prospects FanGraphs projects at 50+ PA averages 239
        # plate appearances against its 218, and the depth factor (mean 0.62)
        # took them to 160; the 67 on an injury-replacement role came out at 13
        # against FanGraphs' 75. PROSPECT_DECAY_EXPONENT scales the number of
        # ranks he is counted as being past the core (1 = as everyone).
        expo = pd.Series(1.0, index=beyond.index)
        if kind == "hitter" and PROSPECT_DECAY_EXPONENT != 1.0:
            expo = expo.where(~_prospect_mask(out).reindex(beyond.index)
                              .fillna(False), PROSPECT_DECAY_EXPONENT)
        factor = np.maximum(decay ** (beyond * expo), ROSTER_DEPTH_FLOOR)
        out.loc[beyond.index, "pt_depth_factor"] = factor.to_numpy()
    out["pt_raw"] = out["pt_raw"] * out["pt_depth_factor"]
    return out


def raw_volumes(players: pd.DataFrame, kind: str,
                team_col: str = "Pred_target_team_id") -> pd.DataFrame:
    """anchor x timing x availability x evidence, then roster-depth discount."""
    out = players.copy()
    key = "pa" if kind == "hitter" else "ip"
    anchors, gs, g, sv, hld, vl, sd = [], [], [], [], [], [], []
    unknown: set[str] = set()

    bats_col = "BatSide" if "BatSide" in out.columns else None
    has_mix = "pt_role_mix" in out.columns
    for _, r in out.iterrows():
        # A mixture blends the anchors it names; everything downstream then
        # works on one blended anchor exactly as it did on a single role's.
        mix = parse_role_mix(r.get("pt_role_mix"), kind) if has_mix else None
        a = blend_anchors(mix, kind) if mix else None
        sd.append(mix_volume_sd(mix, kind) if mix else 0.0)
        if a is None:
            a = role_anchor(str(r.get("pt_role")), kind)
        if a is None:
            unknown.add(str(r.get("pt_role")))
            a = role_anchor(DEPTH_HITTER_ROLE if kind == "hitter"
                            else DEPTH_PITCHER_ROLE, kind)
        anchors.append(float(a[key]))
        if kind == "pitcher":
            gs.append(float(a["gs"])); g.append(float(a["g"]))
            sv.append(float(a["sv"])); hld.append(float(a["hld"]))
        else:
            left = str(r.get(bats_col, "") or "").upper().startswith("L") \
                if bats_col else False
            vl.append(float(a["vl_lhb"] if left else a["vl_rhb"]))

    if unknown:
        print(f"  WARNING: {len(unknown)} unrecognized role name(s) fell back "
              f"to the depth anchor: {sorted(unknown)[:5]}")

    share = out["pt_role_start"].map(timing_share).astype(float)
    avail = pd.to_numeric(out["pt_availability"],
                          errors="coerce").fillna(1.0).clip(0.0, 1.0)
    out["pt_anchor"] = np.asarray(anchors, dtype=float)
    # The spread BETWEEN the roles a person named — the uncertainty they
    # expressed by declining to pick one. Zero for a settled player.
    out["pt_role_sd"] = np.asarray(sd, dtype=float)
    # The 0..1 share a person declares, times what his own record says about
    # turning up. Kept apart because they are different claims and only the
    # first is bounded by one: a player who has missed nothing beats the
    # league-average missed time his anchor was built from.
    dur = (pd.to_numeric(out["pt_durability"], errors="coerce").fillna(1.0)
           if "pt_durability" in out.columns
           else pd.Series(1.0, index=out.index))
    out["pt_durability"] = dur
    # For a decomposed pitcher the season share is timing and the declared
    # availability only: how much of the season he is actually there for is
    # already inside `pt_apps_exp`, which is his own appearance record. The
    # column has to agree with `pt_raw` or every consumer that re-derives a
    # projection from it — the roles workbook above all — silently charges
    # the absence a second time.
    decomposed = kind == "pitcher" and PITCHER_VOLUME_DECOMPOSED
    out["pt_season_share"] = share * avail * (1.0 if decomposed else dur)
    out["pt_evidence_factor"] = _evidence_factor(out, kind)
    if kind == "pitcher":
        out["pt_anchor_GS"] = gs
        out["pt_anchor_G"] = g
        out["pt_save_share"] = sv
        out["pt_hold_share"] = hld
    else:
        out["Proj_vL_share"] = vl

    if kind == "pitcher":
        # The two halves of a pitcher's innings, completed with the role's
        # own answer where his record has none. Written for EVERY pitcher,
        # not only when they are multiplied together below: the report and
        # the roles workbook both show them as "Exp Apps" and "IP/App", and
        # a blank there is a column that stops meaning anything the moment
        # the volume form changes under it.
        anchor_apps = pd.to_numeric(out["pt_anchor_G"], errors="coerce")
        out["pt_apps_exp"] = (
            pd.to_numeric(out.get("pt_apps_exp"), errors="coerce")
            if "pt_apps_exp" in out.columns
            else pd.Series(np.nan, index=out.index)).fillna(anchor_apps)
        out["pt_ip_per_app_exp"] = (
            pd.to_numeric(out.get("pt_ip_per_app_exp"), errors="coerce")
            if "pt_ip_per_app_exp" in out.columns
            else pd.Series(np.nan, index=out.index)).fillna(
                (out["pt_anchor"]
                 / anchor_apps.where(anchor_apps > 0)).fillna(0.0))

    if kind == "pitcher" and PITCHER_VOLUME_DECOMPOSED:
        # Innings are APPEARANCES times INNINGS PER APPEARANCE, and the two
        # answer different questions. How often a pitcher is handed the ball
        # is availability's business; how long he stays once he has it is his
        # job's. Carrying only their product is what stopped durability
        # working on this side — compared league-wide, appearances and
        # innings run at -0.217, because a starter takes 30 appearances for
        # 170 innings and a reliever 65 for 65.
        #
        # Multiplying the ROLE's appearance anchor by durability keeps the
        # comparison inside the job, where the sign is right (+0.769 for
        # starters, +0.865 for relievers), and the pitcher's own innings per
        # appearance then converts it back to innings.
        # The evidence factor does NOT appear in this product, and that is
        # the whole of the redesign rather than an oversight. It is a season
        # TOTAL divided by a season total, so multiplying it in here would
        # put the two halves back together again after taking them apart —
        # and the halves are already present: `pt_durability` carries how
        # often he is handed the ball and `pt_ip_per_app_rel` how long he
        # stays. It stays computed, because the report and the workbook read
        # it, and it is simply not spent twice.
        raw = (out["pt_apps_exp"].fillna(0.0)
               * out["pt_ip_per_app_exp"])
        # The ROLE as a bound, not as a multiplier. Appearances and innings
        # per appearance are each regressed 60/40 toward the men doing the
        # same job, and a pitcher above his cohort on both compounds the two
        # — 1.1 x 1.1 — which put the top three of a staff 5-9% over the real
        # curve with nothing to stop it. The evidence factor used to supply
        # that bound as a side effect of its own clip; now that it is out of
        # the product, the band is stated directly, and it is the same one:
        # a role says what is possible and the record says where inside it.
        lo = out["pt_anchor"] * PITCHER_BAND[0]
        hi = out["pt_anchor"] * PITCHER_BAND[1]
        # Timing and the declared availability, but NOT durability: the
        # appearances above are the pitcher's own, so they already carry
        # every start he missed. Multiplying by a durability derived from
        # those same appearances charges the absence twice — the fourth time
        # that shape of mistake has appeared in this model, and the first
        # time it was mine rather than inherited.
        out["pt_raw"] = np.clip(raw, lo, hi) * out["pt_season_share"]
    else:
        out["pt_raw"] = (out["pt_anchor"] * out["pt_season_share"]
                         * out["pt_evidence_factor"])
        # WHERE a pitcher RANKS on his staff is judged on what he has actually
        # done lately, not on the credit for his record: a starter coming back
        # from surgery gets the volume of his job (above) but does not leapfrog
        # the men who held the rotation while he was out, or the club's real
        # first five would be displaced by whoever was hurt longest — the
        # median ace fell from 179 innings to 166 against a real 181 when he
        # did. The decay below still applies to him from the rank he earns.
        out["pt_standing_raw"] = (
            out["pt_anchor"] * out["pt_season_share"]
            * _evidence_factor(out, kind, credit_record=False))
    # FanGraphs' projected volume as a PRIOR on the raw volume (before the club
    # closes and the depth decay applies, so the budget and the protections
    # still decide the final number). Only where the saved role file carries
    # one; 0 = off.
    w_fg = FG_VOLUME_WEIGHT.get(kind, 0.0)
    if w_fg > 0 and "pt_fg_volume" in out.columns:
        fgv = pd.to_numeric(out["pt_fg_volume"], errors="coerce")
        m = fgv.notna() & (fgv > 0) & out["pt_raw"].notna()
        w = pd.Series(w_fg, index=out.index)
        if kind == "pitcher" and FG_THIN_WEIGHT > w_fg \
                and "Career_PA" in out.columns:
            # A pitcher with almost no major-league record has nothing of his
            # own for the model to read: his volume is the role anchor times a
            # few dozen batters faced. FanGraphs' number is the better
            # evidence there, so it counts for more the thinner the record.
            career = pd.to_numeric(out["Career_PA"], errors="coerce")
            thin = ((FG_THIN_CAREER_HI - career)
                    / (FG_THIN_CAREER_HI - FG_THIN_CAREER_LO)).clip(0.0, 1.0)
            w = w + (FG_THIN_WEIGHT - w_fg) * thin.fillna(0.0)
        out.loc[m, "pt_raw"] = ((1.0 - w[m]) * out.loc[m, "pt_raw"]
                                + w[m] * fgv[m])
        # ...and the same extra pull on the number that RANKS him on his staff,
        # else a thin-record arm is ranked 7th on his own (empty) evidence and
        # the depth decay takes 30% of the volume just lifted. Only the part
        # above the base weight, so established pitchers rank as before.
        if FG_THIN_RANKS and "pt_standing_raw" in out.columns:
            extra = (w - w_fg).clip(lower=0.0)
            ms = m & (extra > 0) & out["pt_standing_raw"].notna()
            out.loc[ms, "pt_standing_raw"] = (
                (1.0 - extra[ms]) * out.loc[ms, "pt_standing_raw"]
                + extra[ms] * fgv[ms])
    out = apply_roster_depth(out, kind, team_col=team_col)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Team closure
# ─────────────────────────────────────────────────────────────────────────────

def _close_one_team(raw: np.ndarray, target: float, ceiling: float,
                    spread: str = "even") -> np.ndarray:
    """Scale `raw` so it sums to `target`, with nobody above `ceiling`.

    Iterative proportional fit: scale everyone, clip whoever exceeds the
    ceiling, then spread the remainder across the unclipped to absorb it.
    Without the redistribution a clipped player's surplus would simply
    vanish and the team would under-close.

    `spread` picks how that remainder is shared, and it matters only once a
    clip actually happens:

    * `"even"` (the default) gives every unclipped player the same ABSOLUTE
      amount. This is for innings and plate appearances, a workload with a
      huge span (2 to 215 IP on one staff) where a clip is a rare, large
      event. The old behaviour — proportional, below — gave each unclipped
      player the same SHARE of the slack that he already held of the
      unclipped total, which COMPOUNDS a clip onto whoever is next biggest
      rather than spreading it. The Mets' own pitching evidence
      undersubscribed their budget by 27.6%, the largest shortfall in the
      league; closing it the old way clipped Nolan McLean's raw at the
      215-inning physical ceiling and then handed his slack to Sean Manaea
      IN PROPORTION TO MANAEA'S OWN RAW — already the second-largest on the
      staff — lifting him 28.8%, MORE than the team's own uniform shortfall,
      on top of it. One clip was having a second, bigger effect on whoever
      happened to be next in line, which is backwards: measured across 150
      real team-seasons, how many different pitchers a team actually uses
      correlates NEGATIVELY with how much its single best arm throws (-0.41,
      -0.43 by share of team innings) — a real staff short on established
      depth spreads the work across MORE arms, it does not lean harder on
      the one it has proven. A flat, additive spread is the least
      opinionated way to do that: every unclipped player picks up the same
      absolute amount, so a clip no longer compounds onto whoever happens to
      be the next-largest arm on the roster.
    * `"proportional"` is the original behaviour, kept for games started,
      where it is still the right tool: a rotation's five anchors already
      crowd the 34-start ceiling on most staffs (several starters sit at it
      at once), a narrow, homogeneous range where an even split of the
      slack can push MULTIPLE still-unclipped starters over the ceiling in
      the same pass — measured: one club's rotation under-closed to 151 of
      162 starts, six games short of where proportional converges inside
      the pass budget. Games started was never part of the measurement
      above, which was about innings specifically, so it keeps the
      behaviour that already converges there.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.size == 0 or target <= 0:
        return np.zeros_like(raw)
    total = raw.sum()
    if total <= 0:
        # No role information at all: split the budget evenly rather than
        # returning zeros, which would delete the team's offense.
        return np.full_like(raw, min(target / raw.size, ceiling))

    out = raw * (target / total)
    for _ in range(_CLOSURE_PASSES):
        over = out > ceiling
        if not over.any():
            break
        out[over] = ceiling
        slack = target - out[over].sum()
        free = ~over
        if not free.any() or slack <= 0:
            break
        s = out[free].sum()
        if spread == "even":
            add = (slack - s) / free.sum()
            if add >= 0:
                out[free] = out[free] + add
                continue
            # The flat share would take room from someone, which it should
            # never need to — everyone in `free` is under the ceiling by
            # construction. Fall through to proportional rather than risk a
            # negative allocation; not reached at the ceilings this model
            # actually uses.
        if s <= 0:
            out[free] = min(slack / free.sum(), ceiling)
            break
        out[free] = out[free] * (slack / s)
    return out


def free_agent_pool(fa_raw: float, club_raw: float, league: float,
                    declared_pool: float = 0.0,
                    mode: str | None = None) -> float:
    """How much playing time the unsigned class holds, in total.

    A free agent is scaled at the rate a COMPLETE league runs at — the one
    the thirty clubs would close at if every unsigned player were already
    spread across them:

        s = league / (club_raw + fa_raw)

    which is the rate he will in fact be paid at, once he signs and his new
    club's roster closes around him. The pool is `s * fa_raw`, the unsigned
    class's share of the league's raw role volume.

    Deliberately NOT the rate the depleted clubs are closing at. In "open"
    mode the thirty clubs close on their full budgets with the players they
    still have, so unsigning people INFLATES what the survivors get — nine
    bats covering 6,156 plate appearances are each credited with some of the
    absent man's. Paying free agents at that inflated rate would make every
    unsigned player's projection rise with the size of the free agent class,
    which is the original disease wearing different clothes. In a toy league
    with twenty of forty-eight players unsigned it pinned all twenty at the
    760-PA ceiling.

    The same formula also resolves "share" mode's circularity, where the
    clubs give the pool up and so the rate depends on the pool that depends
    on the rate. What the clubs have left is the league net of the pool:

        s = (league - s*fa_raw) / club_raw   =>   s = league / (club_raw + fa_raw)

    the same expression, arrived at from the other end. It is self-limiting:
    the clubs keep `league * club_raw / (club_raw + fa_raw)`, positive
    whenever anyone is signed at all, so no arbitrary ceiling is needed to
    stop free agents eating the league.

    In "pool" mode the declared reserve IS the answer, and a free agent gets
    whatever share of it his role earns him.
    """
    fa_raw = max(float(fa_raw), 0.0)
    club_raw = max(float(club_raw), 0.0)
    # Resolved here rather than as a default argument, which would bind the
    # module constant once at import and ignore anything set afterwards.
    mode = str(mode or FREE_AGENT_PLAYING_TIME).lower()
    if mode == "pool":
        return max(float(declared_pool), 0.0)
    if fa_raw <= 0:
        return 0.0
    if club_raw <= 0:
        # Nobody is signed. There is no league scale to match, so the pool is
        # the league: whatever these players are, they are all of it.
        return float(league)
    return float(league) * fa_raw / (club_raw + fa_raw)


def club_held_fractions(fa_total: float, club_ids, reserves, budget: float,
                        share_key: str) -> dict[int, float]:
    """{team_id: fraction of that club's budget held open for the unsigned}.

    The same two functions the allocator used, so the stat side (decisions,
    saves, holds) and the gate cannot drift from the playing-time side.
    """
    from team_context import fa_weights as _fw
    reserves = reserves or {}
    declared = {int(t): float((reserves.get(int(t), {}) or {})
                              .get(share_key, 0.0) or 0.0) for t in club_ids}
    reserved = club_reserve_total(fa_total, sum(budget * s
                                                for s in declared.values()))
    by_club = _reserve_by_club(reserved, declared, budget,
                               _fw(reserves, share_key))
    return {t: (v / budget if budget else 0.0) for t, v in by_club.items()}


def club_reserve_total(pool: float, declared_pool: float,
                       mode: str | None = None) -> float:
    """How much the thirty clubs give up between them.

    The whole of the difference between the modes lives here, which is why it
    is one function and not a branch buried in the allocator.
    """
    mode = str(mode or FREE_AGENT_PLAYING_TIME).lower()
    if mode == "pool":
        return max(float(declared_pool), 0.0)
    if mode == "share":
        return max(float(pool), 0.0)
    return 0.0


def _reserve_by_club(reserved: float, declared: dict[int, float],
                     budget: float,
                     fa_weight: dict[int, float] | None = None
                     ) -> dict[int, float]:
    """Split what the clubs give up across the clubs that give it up.

    A declared `pa_share`/`ip_share` is read as WHICH clubs expect to sign and
    in what proportion, not how much any unsigned player gets to play — the
    size is already settled by `free_agent_pool`. With nothing declared, free
    agency is nobody's problem in particular and every club gives up an equal
    slice. In the default "open" mode nothing is given up at all and this
    returns zeros.
    """
    if not declared or reserved <= 0:
        return {t: 0.0 if reserved <= 0 else reserved / len(declared)
                for t in declared}
    fw = fa_weight or {}
    # `fa_weight` (1.0 = typical club) scales how much of the room a club
    # holds; a declared share, where one is given, sets the base it scales.
    base = {t: budget * max(float(s), 0.0) for t, s in declared.items()}
    if sum(base.values()) <= 0:
        base = {t: 1.0 for t in declared}
    weights = {t: base[t] * max(float(fw.get(t, 1.0)), 0.0) for t in declared}
    total = sum(weights.values())
    if total <= 0:
        return {t: reserved / len(declared) for t in declared}
    return {t: reserved * w / total for t, w in weights.items()}


# PROVEN EVERYDAY PLAYERS ARE NOT SCALED DOWN BY THEIR CLUB'S DEPTH.
#
# Each club closes on one budget, and the volumes it closes are role anchors
# times evidence and durability, which league-wide add up to 14% MORE than a
# club has (the mean closure scale is 0.89, and it runs from 0.73 at Seattle to
# 1.09 at the Angels). Scaling everybody by it flatters nobody and punishes the
# players whose volume is least in doubt: the 35 hitters with 140+ games in each
# of the last three seasons (trailing average 155, about 630 PA a year) project
# at 534 PA and 126 games — 69% of them under 140 games — and Matt Olson, 162
# games last year, comes out at 583 PA from a raw 724. The same proportional
# scaling inflates the thin clubs: Neto 760 PA and 162 games, Wood 730, Devers
# 733, Adames 689, Trout 688 at the Angels, Nationals and Giants.
#
# A hitter whose own record says he plays every day (games, play rate) and whose
# role is an everyday role is allocated his raw volume, bounded by
# PROTECT_CAP, BEFORE the club closes; everybody else absorbs the club's
# oversubscription (or its shortfall). The protected are capped as a group so a
# club made entirely of them still closes.
FULL_ROSTER_MIN = 13           # projected players below which a club MUST close on its budget
# How far a player's raw volume is pulled toward FanGraphs' projected PA / IP
# (the `FG Volume` column of the saved role files). 0 = off.
#
# Measured on the 2027 refresh against the 2026-12-04 FanGraphs export (roles at
# 0.95; distance to FanGraphs | distance to the real 2024-26 rank curve):
#
#   hitters    w=0    MAE 53.9 corr .950 | .223    w=.3  48.7 .956 | .205
#              w=.5   48.1 .955 | .210 (ranks 2-5 at .94-.96 of real)
#              w=.7   51.5 .948 | .225             w=.9  57.8 .930 | .265
#   pitchers   w=0    MAE 20.1 corr .916 | .269    w=.3  17.8 .933 | .296 (4th SP 1.07)
#              w=.5   16.6 .940 | .335 (4th SP 1.09: outside the 1.08 guard)
#              w=.7   15.7 .944 | .399             w=.9  15.7 .945 | .478
#
# Hitters peak near 0.5 and then get WORSE as the blend imports FanGraphs'
# own over-subscription; pitchers are held at the staff-shape guard.
FG_VOLUME_WEIGHT = {"hitter": 0.5, "pitcher": 0.3}
# Pitchers with a thin major-league record lean on FanGraphs harder: the weight
# rises from FG_VOLUME_WEIGHT["pitcher"] at FG_THIN_CAREER_HI career batters
# faced to FG_THIN_WEIGHT at FG_THIN_CAREER_LO and below. Equal to the base
# weight = off.
FG_THIN_WEIGHT = 0.8
FG_THIN_RANKS = True
FG_THIN_CAREER_LO = 500.0
FG_THIN_CAREER_HI = 1500.0
PROTECT_REGULARS = True        # False = the old proportional closure
PROTECT_MIN_GAMES = 145.0      # weighted mean games over his recent seasons
PROTECT_MIN_ANCHOR = 450.0     # an everyday-sized role
PROTECT_MIN_RATE = 3.9         # PA per game played: he is in the lineup, not a pinch bat
PROTECT_CAP = 660.0            # the most a median projection gives anyone
# How far a THIN club's unprotected bench may be scaled up to fill its budget.
# Uncapped, the Angels', Nationals' and Giants' bench players landed 100-160 PA
# over FanGraphs (Lowe +163, Guzman +158, Peraza +138, Chaparro +83): the surplus
# was being handed to whoever was on the roster. Capped at 1.25 the club is left
# short of its budget by the part nobody on the roster should play — replacement
# level — and the bench misses against FanGraphs fall (Nationals 58 -> 46, Giants
# 62 -> 46). The price is league plate appearances (-1.6% at 1.25; -3.0% at 1.15,
# -4.7% at 1.05) and 12 clubs short of 6,156. Only applied to a club that covers
# THIN_CLUB_COVERAGE of its budget with real volume: below that it is a roster
# missing players altogether, not missing replacement time, and must still close.
MAX_UPSCALE = 1.25
THIN_CLUB_COVERAGE = 0.85
GAMES_RATE_BASE, GAMES_RATE_OWN, GAMES_RATE_VOLUME = 3.52, 0.120, 0.309
SOFT_LINEUP_SPOTS = 9           # a club's lineup spots: their holders are regulars
# Least an everyday-ROLED hitter keeps of his raw volume. Almost every young
# full-timer sits here, not in the proven tier (which needs a 145-game weighted
# record). At 0.88 they lost 12% of raw whatever their club's room or their own
# health: hitters 25 and under with 450+ FanGraphs PA projected 44 PA under
# FanGraphs (26+: -12). Swept on the 2027 refresh (signed hitters, 450+ PA):
#   0.88 young -44 / 26+ -12 / MAE 40.3    0.92 -26 / +2 / 28.3
#   0.94 -16 / +9 / 24.8 (all-hitter MAE 32.6 -> 28.8)    1.00 +10 / +28 / 31.4
SOFT_SCALE = 0.94
PROJECTION_MAX_PA = 700.0      # no median projection above this (real leaders: ~700-730)
PROTECT_MAX_SHARE = 0.85       # of a club's budget, in total


def protected_mask(players: pd.DataFrame) -> pd.Series:
    """Hitters whose own record and role say they play every day."""
    idx = players.index
    need = {"pt_games_wmean", "pt_anchor"}
    if not need <= set(players.columns):
        return pd.Series(False, index=idx)
    g = pd.to_numeric(players["pt_games_wmean"], errors="coerce")
    a = pd.to_numeric(players["pt_anchor"], errors="coerce")
    m = (g >= PROTECT_MIN_GAMES) & (a >= PROTECT_MIN_ANCHOR)
    if "pt_play_rate" in players.columns:
        r = pd.to_numeric(players["pt_play_rate"], errors="coerce")
        m &= (r >= PROTECT_MIN_RATE) | r.isna()
    if "pt_availability" in players.columns:
        m &= pd.to_numeric(players["pt_availability"], errors="coerce") \
            .fillna(1.0) >= 0.95
    return m.fillna(False)


def _close_hitters(raw: np.ndarray, protected: np.ndarray, target: float,
                   ceiling: float, everyday: np.ndarray | None = None
                   ) -> np.ndarray:
    """Close a club's hitters on its budget.

    Three tiers. PROVEN regulars (a record of playing every day) keep their raw
    volume, bounded by PROTECT_CAP. Other players in an EVERYDAY ROLE keep at
    least SOFT_SCALE of theirs — a regular with an injury history is still the
    club's regular, and scaling him by Seattle's 0.73 took Austin Riley from 630
    to 472. Everyone else absorbs the club's oversubscription. When a club has
    LESS raw volume than its budget, that last group is scaled up by at most
    MAX_UPSCALE: the shortfall is playing time for players this model does not
    project (replacement level, the unrostered), not extra plate appearances for
    the men who are there. Before, the Angels' closure scale was 1.09 and handed
    Zach Neto 760 plate appearances and 162 games.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.size < FULL_ROSTER_MIN:
        # Too few players to be a roster: the budget is theirs, exactly as ever.
        return _close_one_team(raw, target, ceiling)
    ceiling = min(ceiling, PROJECTION_MAX_PA)
    hard = np.asarray(protected, dtype=bool) & (raw > 0)
    soft = (np.asarray(everyday, dtype=bool) & (raw > 0) & ~hard
            if everyday is not None else np.zeros_like(hard))
    out = np.zeros_like(raw)
    out[hard] = np.minimum(raw[hard], min(PROTECT_CAP, ceiling))
    out[soft] = np.minimum(raw[soft] * SOFT_SCALE, min(PROTECT_CAP, ceiling))
    held = hard | soft
    cap_total = PROTECT_MAX_SHARE * target
    if out[held].sum() > cap_total:
        # PROVEN regulars first: the soft tier gives way before they do, and
        # only if even they alone exceed the cap are they scaled.
        h = out[hard].sum()
        if h >= cap_total:
            out[hard] *= cap_total / h
            out[soft] = 0.0
        else:
            out[soft] *= (cap_total - h) / out[soft].sum()
    rest = ~held
    if not rest.any():
        return _close_one_team(raw, target, ceiling)
    room = target - out[held].sum()
    if float(raw.sum()) >= THIN_CLUB_COVERAGE * target:
        room = min(room, MAX_UPSCALE * float(raw[rest].sum()))
    out[rest] = _close_one_team(raw[rest], max(room, 0.0), ceiling)
    return out


# The same thing for pitchers. 22 starters threw 165+ innings in each of the last
# two seasons; they project at 174 against 179 and the worst are cut 20% by
# their club's depth (Gausman 185 -> 149, Ray 177 -> 146), while a thin club's
# closure scale runs to 1.26 (the Giants). A proven workhorse in a rotation role
# keeps his raw volume (bounded by PROTECT_CAP_IP), the rest of the rotation at
# least SOFT_SCALE_IP of its own, and a thin staff's shortfall is not handed to
# whoever is there (MAX_UPSCALE).
PROTECT_PITCHERS = True
PROTECT_MIN_PROVEN_IP = 160.0   # in the LEAST busy of the last two seasons
PROTECT_MIN_ANCHOR_IP = 150.0   # a rotation anchor (Ace / Mid-Rotation)
PROTECT_CAP_IP = 205.0
MAX_UPSCALE_IP = float("inf")  # likewise for innings
SOFT_SCALE_IP = 0.90
PROTECT_MAX_SHARE_IP = 0.70
PROTECT_HIGH_LEVERAGE = True
HIGH_LEVERAGE_ROLES = ("Closer",)


LEVERAGE_FLEX = 0.05   # how far a closer's innings follow his club's scale


def _close_pitchers(raw: np.ndarray, hard: np.ndarray, soft: np.ndarray,
                    target: float, ceiling: float,
                    leverage: np.ndarray | None = None) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if raw.size < FULL_ROSTER_MIN:
        return _close_one_team(raw, target, ceiling)
    if leverage is not None and np.any(leverage):
        # Two passes. First hold the closers/setup men at raw and let the
        # rest of the staff absorb the club's error; the scale that implies
        # for the rest says whether the club is thick or thin. The held arms
        # then follow it, but only within +/-LEVERAGE_FLEX: a closer's ~65
        # innings are the job's, not the club's, yet a very thin or very
        # thick staff still moves everybody a little.
        lev = np.asarray(leverage, dtype=bool) & (raw > 0)
        base = np.asarray(hard, dtype=bool) & ~lev
        first = _close_pitchers(raw, base | lev, soft, target, ceiling)
        rest = ~(base | lev | np.asarray(soft, dtype=bool)) & (raw > 0)
        s = (first[rest].sum() / raw[rest].sum()) if rest.any() \
            and raw[rest].sum() > 0 else 1.0
        factor = float(np.clip(s, 1.0 - LEVERAGE_FLEX, 1.0 + LEVERAGE_FLEX))
        held_lev = np.minimum(raw * factor, min(PROTECT_CAP_IP, ceiling))
        # Re-close everything else on what the flexed arms leave.
        out = first.copy()
        out[lev] = held_lev[lev]
        other = ~lev
        out[other] = _close_pitchers(
            np.where(other, raw, 0.0), base, soft,
            max(target - out[lev].sum(), 0.0), ceiling)[other]
        return out
    hard = np.asarray(hard, dtype=bool) & (raw > 0)
    soft = np.asarray(soft, dtype=bool) & (raw > 0) & ~hard
    out = np.zeros_like(raw)
    out[hard] = np.minimum(raw[hard], min(PROTECT_CAP_IP, ceiling))
    out[soft] = np.minimum(raw[soft] * SOFT_SCALE_IP,
                           min(PROTECT_CAP_IP, ceiling))
    held = hard | soft
    cap_total = PROTECT_MAX_SHARE_IP * target
    if out[held].sum() > cap_total:
        h = out[hard].sum()
        if h >= cap_total:
            out[hard] *= cap_total / h
            out[soft] = 0.0
        else:
            out[soft] *= (cap_total - h) / out[soft].sum()
    rest = ~held
    if not rest.any():
        return _close_one_team(raw, target, ceiling)
    room = min(target - out[held].sum(),
               MAX_UPSCALE_IP * float(raw[rest].sum()))
    out[rest] = _close_one_team(raw[rest], max(room, 0.0), ceiling)
    return out


def allocate_playing_time(players: pd.DataFrame, kind: str, *,
                          team_col: str = "Pred_target_team_id",
                          reserves: dict | None = None,
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Close each team's raw volumes on its real budget.

    Returns (players with Proj_PA/Proj_IP, per-team diagnostics).

    Floor-tier and depth-role players are held at exactly PT_FLOOR_PA /
    PT_FLOOR_IP and sit OUTSIDE the budget: the projected players close on
    the whole of it, and the floor rows are carried alongside. The team's
    rows therefore sum to `budget + n_floor`, by design.

    They used to be subtracted from the budget instead, which took their
    plate appearances off the major-league roster — the opposite of what the
    floor is for, and what `team_context.roster_volume_weights` says it is
    for in as many words: "the 1-PA floor exists so a player is present,
    ranked and joinable — not so he takes playing time away from the
    major-league roster."

    The cost of getting that backwards was not small, and it was worst where
    it was least visible. How many floor players a club carries is a fact
    about DATA COVERAGE — how many of its farmhands the MLE step managed to
    translate — not about baseball, and it ranged from 85 to 136 pitchers.
    So a club's real pitchers were handed 5.8% to 9.3% fewer innings than
    its budget, with a 3.5-point spread BETWEEN clubs that tracked nothing
    but the depth of the feed. Hitters lost 1.0% to 1.4% the same way.

    Free agents and players with no club do not close onto any club — folding
    them into a team they are not on would take that team's plate appearances
    away from the players who will actually bat. They close onto a league-wide
    pool instead, sized by `free_agent_pool` so that they are scaled at the
    same rate everyone else is, and the clubs reserve exactly that much. See
    `FREE_AGENT_PLAYING_TIME`.
    """
    out = players.copy()
    is_pa = kind == "hitter"
    vol_out = "Proj_PA" if is_pa else "Proj_IP"
    budget = TEAM_PA_BUDGET if is_pa else TEAM_IP_BUDGET
    floor_v = PT_FLOOR_PA if is_pa else PT_FLOOR_IP
    ceiling = PT_MAX_PA if is_pa else PT_MAX_IP
    share_key = "pa_share" if is_pa else "ip_share"
    reserves = reserves or {}

    tier = out.get("pt_tier", pd.Series(TIER_PROJECTED, index=out.index))
    at_floor = (tier.astype(str) == TIER_FLOOR) | \
        out["pt_role"].astype(str).map(is_depth_role)

    # ...except for a player the prospect feed says is arriving. The tier
    # asks "has he real MLB evidence", and for a man who has not debuted the
    # answer is no and always will be until he does — which is why every
    # Triple-A prospect sat at the 1-PA floor however good he was. That is
    # not a saving: real first-year position players take 8.9% of all league
    # plate appearances, 114 of them a season, and flooring them hands that
    # playing time to incumbents who will not be taking it.
    at_floor = (at_floor.fillna(False).astype(bool)) & ~arriving(out)

    out[vol_out] = np.nan
    out.loc[at_floor, vol_out] = floor_v
    out["pt_source"] = np.where(at_floor, SOURCE_FLOOR, SOURCE_MODEL)
    out["pt_tier"] = np.where(at_floor, TIER_FLOOR, TIER_PROJECTED)

    teams = out[team_col] if team_col in out.columns else pd.Series(
        np.nan, index=out.index)
    on_a_club = teams.notna() & (teams != FREE_AGENT_TEAM_ID)
    off = ~on_a_club & ~at_floor

    # ── What the unsigned class holds, settled BEFORE any club closes ────
    #
    # The order matters and it is the fix. Deciding the clubs' targets first
    # and handing the free agents what was left over is what made an everyday
    # regular's season depend on a number in the roster file rather than on
    # his role. The pool is derived from the free agents' own role volume
    # (`free_agent_pool`), so a full-time role is a full-time season whoever
    # is or is not paying for it — and by default nobody is: the clubs keep
    # their full budgets and the pool sits beside them.
    def _raw(mask) -> np.ndarray:
        if not mask.any():
            return np.zeros(0)
        return pd.to_numeric(out.loc[mask, "pt_raw"],
                             errors="coerce").fillna(floor_v).to_numpy(float)

    fa_raw = _raw(off)
    club_ids = [int(t) for t in sorted(teams[on_a_club].dropna().unique())]
    declared = {t: float((reserves.get(t, {}) or {}).get(share_key, 0.0) or 0.0)
                for t in club_ids}
    declared_pool = sum(budget * s for s in declared.values())
    fa_pool = free_agent_pool(fa_raw.sum(), _raw(on_a_club & ~at_floor).sum(),
                              budget * len(club_ids), declared_pool)
    if str(FREE_AGENT_PLAYING_TIME).lower() == "share":
        fa_pool *= float(FREE_AGENT_HOLD.get("hitter" if is_pa else "pitcher",
                                             1.0))
    from team_context import fa_weights as _fa_weights
    reserved_by_club = _reserve_by_club(
        club_reserve_total(fa_pool, declared_pool), declared, budget,
        _fa_weights(reserves, share_key))

    rows = []
    for team_id, idx in out[on_a_club].groupby(teams[on_a_club]).groups.items():
        block = out.loc[idx]
        floor_rows = at_floor.loc[idx]
        reserved = float(reserved_by_club.get(int(team_id), 0.0))
        reserve = reserved / budget if budget else 0.0
        # The floor rows are NOT deducted: they sit outside the budget.
        target = budget - reserved
        proj_idx = block.index[~floor_rows]
        if len(proj_idx) == 0 or target <= 0:
            rows.append({"team_id": int(team_id), "n": len(block),
                         "n_projected": 0, "raw": 0.0, "target": target,
                         "scale": np.nan, "reserved_share": reserve})
            continue
        raw = pd.to_numeric(out.loc[proj_idx, "pt_raw"],
                            errors="coerce").fillna(0.0).to_numpy()
        if (not is_pa) and PROTECT_PITCHERS and "pt_proven_ip" in block.columns:
            blk = out.loc[proj_idx]
            anchor = pd.to_numeric(blk["pt_anchor"], errors="coerce")
            rotation = (anchor >= PROTECT_MIN_ANCHOR_IP).fillna(False)
            proven = (pd.to_numeric(blk["pt_proven_ip"], errors="coerce")
                      >= PROTECT_MIN_PROVEN_IP).fillna(False)
            # The back of a bullpen is held too. Closers and setup men throw
            # a near-fixed ~60-70 innings, so the club's closure error
            # belongs to the arms whose innings are elastic (middle relief,
            # depth, the back of the rotation). Left proportional it moved
            # closers whose raw volume matched FanGraphs to within 1 inning
            # by -22% (Miller 68 -> 53) and +25% (Williams 62 -> 78) purely
            # on how thick their club's staff happened to be.
            leverage = (blk["pt_role"].astype(str).isin(HIGH_LEVERAGE_ROLES)
                        if PROTECT_HIGH_LEVERAGE and "pt_role" in blk.columns
                        else pd.Series(False, index=blk.index))
            closed = _close_pitchers(
                raw, (rotation & proven).to_numpy(), rotation.to_numpy(),
                target, ceiling, leverage=leverage.to_numpy())
        elif is_pa and PROTECT_REGULARS:
            blk = out.loc[proj_idx]
            everyday = (pd.to_numeric(blk["pt_anchor"], errors="coerce")
                        >= PROTECT_MIN_ANCHOR).fillna(False)
            # ...and a club has NINE lineup spots: whoever holds one is a
            # regular whatever his blended role anchor says. Chisholm,
            # Dubon, Ty France and Canzone are all their club's 7th or 8th
            # lineup bat with a blended anchor just under the bar, and were
            # scaled far harder than the club's scale implied (raw 532 -> 272).
            if {"pt_depth_rank", "pt_family"} <= set(blk.columns):
                nine = ((pd.to_numeric(blk["pt_depth_rank"], errors="coerce")
                         <= SOFT_LINEUP_SPOTS)
                        & (blk["pt_family"].astype(str) == "LINEUP"))
                everyday = everyday | nine.fillna(False)
            everyday = everyday.to_numpy()
            closed = _close_hitters(raw, protected_mask(blk).to_numpy(),
                                    target, ceiling, everyday)
        else:
            closed = _close_one_team(raw, target, ceiling)
        out.loc[proj_idx, vol_out] = closed
        rows.append({
            "team_id": int(team_id), "n": len(block),
            "n_projected": len(proj_idx), "raw": float(raw.sum()),
            "target": float(target),
            "scale": float(target / raw.sum()) if raw.sum() > 0 else np.nan,
            "reserved_share": reserve,
        })

    # ── Free agents ──────────────────────────────────────────────────────
    #
    # An unsigned player will play somewhere, so he gets a projection; what he
    # cannot do is play in addition to a league that is already full. The
    # league has exactly 30 x budget of playing time and the 30 clubs close on
    # all of it, so his plate appearances have to come out of what the clubs
    # hold back — and they held back `fa_pool`, which was sized from these
    # players' own roles a hundred lines above. The two halves meet here.
    #
    # Closing onto that pool is the same operation a club's players get, at
    # (near enough) the same scale, so the answer to "what does this free
    # agent do" is his role, same as for anybody else.
    fa_total = 0.0
    if off.any():
        closed = _close_one_team(fa_raw, fa_pool, ceiling) if fa_pool > 0 \
            else np.clip(fa_raw, None, ceiling)
        out.loc[off, vol_out] = closed
        fa_total = float(np.sum(closed))
        rows.append({
            "team_id": int(FREE_AGENT_TEAM_ID), "n": int(off.sum()),
            "n_projected": int(off.sum()), "raw": float(fa_raw.sum()),
            "target": fa_pool if fa_pool > 0 else np.nan,
            "scale": (closed.sum() / fa_raw.sum()) if fa_raw.sum() > 0
            else np.nan,
            "reserved_share": np.nan,
        })

    # Save and hold shares are per-ROLE WEIGHTS, not an allocation: a closer's
    # 0.65 says "a closer takes about 65% of a save pool", which is a fact
    # about the role and not about how many pitchers a club happens to carry.
    # Summed over a real staff they come to 1.16 (saves) and 1.85 (holds), so
    # a consumer who multiplies them straight into a team pool over-allocates
    # — league saves read 1,412 against a pool of 1,215, and holds 4,270
    # against 2,308. Normalising per team turns the weights into shares that
    # sum to 1, which is what a pool needs. The raw role weight is kept beside
    # them because it is still the role's own attribute.
    if not is_pa:
        # The weight is scaled by how much of his role's innings a pitcher
        # ACTUALLY gets. A save is an appearance, so a reliever who throws a
        # fifth of a closer's innings cannot convert a closer's save pool —
        # before this, one projected 1.4 innings and 22.3 saves, which is not
        # a thing that can happen. The innings he does not throw hand their
        # share to the rest of the staff through the normalisation below.
        anchor = pd.to_numeric(out["pt_anchor"], errors="coerce")
        realised = (pd.to_numeric(out[vol_out], errors="coerce")
                    / anchor.replace(0, np.nan))
        realised = realised.replace([np.inf, -np.inf], np.nan).fillna(0.0) \
            .clip(0.0, 1.0)
        for src, dest in (("pt_save_share", "Proj_SV_share"),
                          ("pt_hold_share", "Proj_HLD_share")):
            w = pd.to_numeric(out[src], errors="coerce").fillna(0.0) * realised
            # Only players who will pitch compete for the pool.
            w = w.where(~at_floor, 0.0)
            tot = w.groupby(teams).transform("sum")
            out[dest] = np.where(tot > 0, w / tot, 0.0)
        if "pt_save_target" in out.columns:
            tgt = pd.to_numeric(out["pt_save_target"], errors="coerce")
            sh = pd.to_numeric(out["Proj_SV_share"], errors="coerce").fillna(0.0)
            for tid, idx in out[on_a_club & tgt.notna()].groupby(
                    teams[on_a_club & tgt.notna()]).groups.items():
                club = out.index[(teams == tid)]
                fixed = tgt.loc[idx].clip(0.0, 1.0)
                if fixed.sum() > 1.0:
                    fixed = fixed / fixed.sum()
                rest = club.difference(idx)
                room = 1.0 - float(fixed.sum())
                cur = float(sh.loc[rest].sum())
                out.loc[idx, "Proj_SV_share"] = fixed
                if cur > 0:
                    out.loc[rest, "Proj_SV_share"] = sh.loc[rest] * room / cur

    # Games / starts follow the same scaling as volume, so a player scaled up
    # 30% is credited with proportionally more appearances rather than pitching
    # 250 innings across 32 starts.
    if not is_pa:
        ratio = (pd.to_numeric(out[vol_out], errors="coerce")
                 / pd.to_numeric(out["pt_anchor"], errors="coerce")
                 .replace(0, np.nan))
        ratio = ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)
        out["Proj_GS"] = (out["pt_anchor_GS"] * ratio).clip(0, PT_MAX_GS)
        # Close them on the 162 starts the club actually has, by the same
        # iterative fit the innings use. Without it the anchors simply added
        # up to more than a season: one ace, two mid-rotation and two
        # end-of-rotation anchors alone come to 168 before anybody is scaled.
        gs = out["Proj_GS"].to_numpy(float).copy()
        for team_id, idx in out[on_a_club].groupby(teams[on_a_club]).groups.items():
            pos = out.index.get_indexer(idx)
            block = gs[pos]
            if block.sum() <= 0:
                continue
            gs[pos] = _close_one_team(block, TEAM_GS_BUDGET, PT_MAX_GS,
                                      spread="proportional")
        # The ceiling binds on most staffs here — several starters sit at it
        # at once — so the fit can run out of passes a hair above it. A
        # rotation where somebody starts 34.1 games is wrong in a way a
        # reader notices; being a start short of 162 is not.
        out["Proj_GS"] = np.round(np.minimum(gs, PT_MAX_GS), 1)
        g_scaled = (out["pt_anchor_G"] * ratio).clip(0, PT_MAX_G)
        if STARTER_COHERENCE:
            _tie_starter_innings(out, vol_out, teams, on_a_club, at_floor)
            # GAMES ARE STARTS PLUS RELIEF APPEARANCES. The club's 162-start
            # closure scales starts up (x1.21 league-wide, x1.4 at COL) while
            # games kept following the role's own ratio, so 123 of 230
            # projected starters had fewer games than starts (Jared Jones: 19.7
            # G, 28.5 GS). Relief apps are the role's own (anchor G - anchor
            # GS), scaled like the rest of his volume.
            anchor_g = pd.to_numeric(out["pt_anchor_G"], errors="coerce")
            anchor_gs = pd.to_numeric(out["pt_anchor_GS"], errors="coerce")
            relief = ((anchor_g - anchor_gs).clip(lower=0.0).fillna(0.0)
                      * ratio)
            # ...but bounded by how much of a rotation he is: a man with 23
            # starts relieves a handful of times, a 14-start swing arm many
            # more. Uncapped, a 50/50 end-of-rotation / swing mix carried the
            # swing half's ~9 relief outings on top of 23 starts (Kade
            # Anderson 32.4 G against FanGraphs' 24.3), 57 starters over 4.
            relief_cap = np.maximum(
                RELIEF_APPS_FLOOR,
                RELIEF_APPS_PER_MISSING_START * (PT_MAX_GS - out["Proj_GS"]))
            relief = np.minimum(relief, relief_cap)
            g_scaled = np.maximum(g_scaled, out["Proj_GS"] + relief) \
                .clip(0, PT_MAX_G)
        out["Proj_G"] = g_scaled.round(1)
    else:
        pa = pd.to_numeric(out[vol_out], errors="coerce")
        # GAMES FROM PLATE APPEARANCES, WITH THE PLAYER'S OWN RATE. A flat
        # 4.22 PA a game (the club average) gave a 660-PA regular 156 games and
        # a part-timer too few: FanGraphs' PA per game rises with volume (4.03
        # under 350 PA, 4.13 to 500, 4.37 above) and follows the man's own rate
        # (Pete Crow-Armstrong bats 4.51 a game: ~150 games, not 156). Fitted to
        # that export: rate = 3.52 + 0.12 x his own PA per game + 0.31 x PA/600.
        # Star bias +4.8 -> +0.8 games, their miss 9.8 -> 8.3.
        own = (pd.to_numeric(out["pt_play_rate"], errors="coerce")
               if "pt_play_rate" in out.columns
               else pd.Series(np.nan, index=out.index))
        own = own.fillna(3.9).clip(2.5, 5.0)
        rate = (GAMES_RATE_BASE + GAMES_RATE_OWN * own
                + GAMES_RATE_VOLUME * (pa / 600.0))
        out["Proj_G"] = (pa / rate).clip(0, 162).round(1)

    return out, pd.DataFrame(rows)


# ── Starter innings follow starts ───────────────────────────────────────────
# The club's innings close BEFORE the start closure scales starts up, so a
# starter could be handed 28 starts at 3.5 innings each (Jared Jones: 98.5 IP,
# 28.5 GS; FanGraphs 140 IP in 25.9). Starters averaged 4.78 IP/start against
# FanGraphs' 5.78 and held 58% of projected innings against ~62% in real MLB.
# A starter with real starts is brought up to STARTER_IP_FRACTION of
# starts x his expected innings per start (bounded), and the club's innings
# come out of the NON-closer relievers so the staff total is unchanged.
STARTER_COHERENCE = True
STARTER_MIN_GS = 10.0
RELIEF_APPS_FLOOR = 2.0
RELIEF_APPS_PER_MISSING_START = 0.5   # cap = max(2, 0.5 x (32 - GS))
STARTER_IP_FRACTION = 0.96
STARTER_IPS_BOUNDS = (4.6, 6.3)
# Roles whose innings do NOT pay for the starters' extra innings. Separate from
# HIGH_LEVERAGE_ROLES (which governs the club closure's flex) so adding setup
# arms here cannot move a closer: closers 61.7 IP, setup 55.0 -> 63.4 (FG 63.7)
# with both held, the cost landing on middle relief.
STARTER_TIE_HELD_ROLES = ("Closer", "Late Inning RP (Setup)")
STARTER_THIN_IPS_FLOOR = 5.3     # innings per start floor, thin-record starters


def _tie_starter_innings(out: pd.DataFrame, vol_out: str, teams, on_a_club,
                         at_floor) -> None:
    ip = pd.to_numeric(out[vol_out], errors="coerce")
    gs = pd.to_numeric(out["Proj_GS"], errors="coerce").fillna(0.0)
    ips = pd.to_numeric(out.get("pt_ip_per_app_exp"), errors="coerce") \
        .clip(*STARTER_IPS_BOUNDS)
    if "Career_PA" in out.columns and STARTER_THIN_IPS_FLOOR > 0:
        # A thin record has no innings-per-start of its own to read, so the
        # expectation is the role's, which a swing/end-of-rotation mix drags to
        # ~4.8 against ~5.3 for established starters.
        thin = pd.to_numeric(out["Career_PA"], errors="coerce") \
            < FG_THIN_CAREER_HI
        ips = ips.where(~thin, np.maximum(ips, STARTER_THIN_IPS_FLOOR))
    starter = (gs >= STARTER_MIN_GS) & ips.notna() & on_a_club & ~at_floor
    if not starter.any():
        return
    want = (STARTER_IP_FRACTION * gs * ips).clip(upper=PT_MAX_IP)
    new_sp = np.maximum(ip, want).where(starter, ip)
    closer = (out["pt_role"].astype(str).isin(STARTER_TIE_HELD_ROLES)
              if "pt_role" in out.columns
              else pd.Series(False, index=out.index))
    for tid, idx in out[on_a_club & ~at_floor].groupby(
            teams[on_a_club & ~at_floor]).groups.items():
        idx = pd.Index(idx)
        sp = idx[starter.loc[idx].to_numpy()]
        flex = idx[(~starter.loc[idx] & ~closer.loc[idx]).to_numpy()]
        if len(sp) == 0 or len(flex) == 0:
            continue
        total = float(ip.loc[idx].sum())
        held = float(new_sp.loc[sp].sum()
                     + ip.loc[idx.difference(sp.union(flex))].sum())
        room = max(total - held, 0.0)
        cur = float(ip.loc[flex].sum())
        if cur <= 0:
            continue
        out.loc[flex, vol_out] = ip.loc[flex] * room / cur
        out.loc[sp, vol_out] = new_sp.loc[sp]


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def project_playing_time(players: pd.DataFrame, kind: str, *,
                         target_year: int,
                         fielding: pd.DataFrame | None = None,
                         roster_path: str | Path = "rosters",
                         reserves: dict | None = None,
                         team_col: str = "Pred_target_team_id",
                         feed_dir: str | Path | None = FEED_DIR,
                         ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Defaults -> usage feeds -> overrides -> raw volume -> team closure.

    Satisfies `playing_time.PlayingTimeModel`: returns Proj_PA/Proj_IP, Proj_G,
    pt_tier and pt_source per player, closing on the team and hence the league
    budget.

    The feeds sit in the middle on purpose. A depth chart and a batting order
    know more about a player's job than a guess from last season's volume
    does, and less than a person who has typed a row in the override file —
    so they beat the first and lose to the second. Pass `feed_dir=None` to
    skip them; a player no feed covers keeps his heuristic default either way.
    """
    stats: dict = {}
    out = assign_default_roles(players, kind, fielding=fielding,
                               team_col=team_col, target_year=target_year)
    if feed_dir is not None:
        from role_feeds import apply_feed_roles
        out, stats["feeds"] = apply_feed_roles(
            out, kind, feed_dir=feed_dir, team_col=team_col,
            alias_path=Path(roster_path) / f"player_id_aliases_"
                                           f"{target_year}.csv")
    ov = load_role_overrides(role_override_path(kind, target_year, roster_path),
                             kind)
    # A role that a person (or a saved file) has settled is settled BEFORE the
    # things measured against a role cohort are computed, exactly like a feed's.
    # Applying overrides last left durability and the expected innings per
    # appearance judged against the feed's role: the same file produced
    # different volumes depending on whether the role had come from a feed or
    # from the override, by up to 190 plate appearances. Availability is the
    # one override that is NOT about the job, and it still goes on after the
    # default is reset below.
    # FanGraphs' own projected PA / IP, saved beside the role it implied. It is
    # not a role override: it is a prior for the VOLUME, blended in by
    # raw_volumes at FG_VOLUME_WEIGHT.
    out["pt_fg_volume"] = np.nan
    if "FG Volume" in ov.columns:
        fgv = ov.dropna(subset=["FG Volume"]).drop_duplicates("PlayerId") \
            .set_index("PlayerId")["FG Volume"]
        out["pt_fg_volume"] = pd.to_numeric(out["PlayerId"], errors="coerce") \
            .map(fgv).astype("float64")
    role_cols = [c for c in ("PlayerId", "Role", "Role Mix", "Role Start")
                 if c in ov.columns]
    out, ov_stats = apply_role_overrides(
        out, ov[role_cols] if len(role_cols) > 1 else ov.iloc[0:0], kind=kind)
    if "Save Share" in ov.columns and kind == "pitcher":
        sv_target = ov.dropna(subset=["Save Share"]).set_index("PlayerId")[
            "Save Share"]
        out["pt_save_target"] = pd.to_numeric(out["PlayerId"], errors="coerce") \
            .map(sv_target).astype("float64")
    if kind == "pitcher":
        peak = peak_innings(fielding, target_year)
        out["pt_peak_ip"] = pd.to_numeric(out["PlayerId"], errors="coerce") \
            .map(peak)
        out["pt_proven_ip"] = pd.to_numeric(out["PlayerId"], errors="coerce") \
            .map(proven_innings(fielding, target_year))
    if kind == "pitcher" and "pt_tier" in out.columns \
            and "pt_role" in out.columns:
        # A pitcher with a real record whose job is a real job is a major
        # leaguer coming back, whatever the last two seasons say. Only the
        # floor tier, only a non-translated player, only a non-depth role.
        mle = (out["mle_source"].astype(str).str.strip().isin(TRANSLATED_SOURCES)
               if "mle_source" in out.columns
               else pd.Series(False, index=out.index))
        real_job = ~out["pt_role"].astype(str).map(is_depth_role)
        back = (out["pt_tier"].astype(str) == TIER_FLOOR) & ~mle & real_job \
            & (out["pt_peak_ip"] >= RETURN_MIN_IP)
        if back.any():
            out.loc[back, "pt_tier"] = TIER_PROJECTED
            stats["returning"] = int(back.sum())
    # Durability is measured against others holding the SAME job, so it has
    # to be recomputed once the feeds have settled what the job is. Buxton
    # judged as a 26th man looks more durable than average; judged as the
    # everyday centre fielder he is, he is correctly docked.
    if "pt_games_pred" in out.columns:
        out["pt_durability"] = durability(out, out["pt_games_pred"])
    # Both references are the player's ROLE cohort, so both have to be
    # recomputed once the feeds have settled what the role is.
    if kind == "pitcher" and "pt_ip_per_app" in out.columns:
        out["pt_ip_per_app_exp"] = expected_ipa(out, out["pt_ip_per_app"])
        out["pt_apps_exp"] = expected_appearances(out, out["pt_games_wmean"])
    out["pt_availability"] = DEFAULT_AVAILABILITY
    if kind == "pitcher":
        out["pt_ip_per_app"] = innings_per_appearance(out, fielding)
        out["pt_ip_per_app_exp"] = expected_ipa(out, out["pt_ip_per_app"])
    avail_cols = [c for c in ("PlayerId", "Availability") if c in ov.columns]
    out, av_stats = apply_role_overrides(
        out, ov[avail_cols] if len(avail_cols) > 1 else ov.iloc[0:0], kind=kind)
    stats["overrides"] = {k: ov_stats.get(k, 0) + av_stats.get(k, 0)
                          for k in set(ov_stats) | set(av_stats)}
    stats["overrides"]["matched"] = max(ov_stats.get("matched", 0),
                                        av_stats.get("matched", 0))
    stats["overrides"]["unmatched"] = max(ov_stats.get("unmatched", 0),
                                          av_stats.get("unmatched", 0))
    out = raw_volumes(out, kind, team_col=team_col)
    out, team_diag = allocate_playing_time(out, kind, team_col=team_col,
                                           reserves=reserves)
    stats["roles"] = out["pt_role"].value_counts().to_dict()
    return out, team_diag, stats


def allocate_opportunity(shares, pool: float, capacity) -> np.ndarray:
    """Turn shares of a team pool into counts nobody could not have recorded.

    A save and a hold are both APPEARANCES, so a pitcher cannot record more of
    them than games he pitched in. The pool is a team quantity and the shares
    are normalised across the staff, so a thin closer on a thin staff gets
    normalised back up to a full share of a full pool — Félix Bautista drew
    29.6 saves and 1.2 holds from 28.3 appearances.

    Capping alone would quietly lose those saves. The pool is the club's
    opportunity and somebody records it, so the surplus is redistributed to
    team-mates who still have room, by the same iterative proportional fit
    that closes playing time. If the whole staff is saturated the remainder is
    dropped and the caller can see it in the totals — that is a real statement
    about a roster too thin to finish its own games, not an error to hide.
    """
    shares = np.asarray(shares, dtype=float)
    capacity = np.asarray(capacity, dtype=float)
    counts = shares * float(pool)
    for _ in range(_CLOSURE_PASSES):
        over = counts > capacity
        if not over.any():
            break
        surplus = float((counts[over] - capacity[over]).sum())
        counts[over] = capacity[over]
        room = capacity - counts
        free = room > 1e-9
        if not free.any() or surplus <= 1e-9:
            break
        w = counts[free]
        # Spread by current allocation where there is any, else by headroom:
        # a pitcher already taking saves is the likelier one to take more.
        basis = w if w.sum() > 0 else room[free]
        counts[free] = counts[free] + surplus * basis / basis.sum()
    return np.minimum(counts, capacity)


def playing_time_report(out: pd.DataFrame, team_diag: pd.DataFrame,
                        stats: dict, kind: str) -> str:
    """What the allocation did, and how much the anchors had to be stretched."""
    is_pa = kind == "hitter"
    vol = "Proj_PA" if is_pa else "Proj_IP"
    budget = TEAM_PA_BUDGET if is_pa else TEAM_IP_BUDGET
    lines = [f"  {kind}s: {len(out)} players"]

    if stats.get("feeds"):
        from role_feeds import feed_report
        lines.append(feed_report(stats["feeds"]).replace("\n  ", "\n    "))

    ov = stats.get("overrides", {})
    if ov.get("matched") or ov.get("unmatched"):
        lines.append(f"    overrides: {ov.get('matched', 0)} matched "
                     f"({ov.get('role', 0)} role, {ov.get('timing', 0)} timing, "
                     f"{ov.get('availability', 0)} availability), "
                     f"{ov.get('unmatched', 0)} unmatched")
    else:
        lines.append("    overrides: none (all roles are defaults)")

    v = pd.to_numeric(out[vol], errors="coerce")
    lines.append(f"    {vol}: sum {v.sum():,.0f}  "
                 f"max {v.max():,.1f}  median {v.median():,.1f}")

    if not team_diag.empty:
        # The free agents are a row in here too, and they are not a team:
        # averaging their scale into the clubs' would make the one number
        # that is supposed to expose a mis-sized anchor depend on how many
        # players happen to be unsigned.
        clubs = team_diag[team_diag["team_id"] != FREE_AGENT_TEAM_ID]
        sc = pd.to_numeric(clubs["scale"], errors="coerce").dropna()
        if len(sc):
            lines.append(f"    team closure: {len(clubs)} teams, "
                         f"budget {budget:,.0f} each")
            lines.append(f"    anchor scale: mean {sc.mean():.3f}  "
                         f"min {sc.min():.3f}  max {sc.max():.3f}")
            if abs(sc.mean() - 1.0) > 0.15:
                lines.append(
                    f"    ^ mean scale is {sc.mean():.2f}, not ~1.0: the role "
                    f"ANCHORS are mis-sized for a real roster, not the teams. "
                    f"This is what fit_role_anchors should correct.")
        # Free agents, which are a row in the same diagnostics keyed by
        # FREE_AGENT_TEAM_ID. The thing worth reading here is their scale
        # beside the clubs': the same number means an unsigned regular is
        # getting a regular's season, which is the entire point of sizing the
        # pool from their roles instead of from the roster file.
        fa = team_diag[team_diag["team_id"] == FREE_AGENT_TEAM_ID]
        res = pd.to_numeric(clubs["reserved_share"], errors="coerce").fillna(0.0)
        unit = vol.replace("Proj_", "")
        if len(fa):
            r = fa.iloc[0]
            got = pd.to_numeric(out.loc[
                pd.to_numeric(out.get(vol), errors="coerce").notna()
                & (pd.to_numeric(out.get("Pred_target_team_id"),
                                 errors="coerce") == FREE_AGENT_TEAM_ID), vol],
                errors="coerce")
            line = (f"    free agents: {int(r['n'])} players, "
                    f"{got.sum():,.0f} {unit} (median {got.median():,.1f})")
            if len(sc) and pd.notna(r["scale"]):
                line += (f", scale {r['scale']:.3f} against the clubs' "
                         f"{sc.mean():.3f}")
            lines.append(line)
            if (res > 0).any():
                lines.append(
                    f"    ^ the clubs give up {(res * budget).sum():,.0f} "
                    f"{unit} between them ({res.mean():.2%} of a budget "
                    f"each), so the league closes at {budget * len(clubs):,.0f}"
                    f" ({FREE_AGENT_PLAYING_TIME!r} mode).")
            else:
                lines.append(
                    f"    ^ beside the clubs, not inside them: every club is "
                    f"projected at its full {budget:,.0f}, so the league reads "
                    f"{budget * len(clubs) + got.sum():,.0f} — a season plus "
                    f"an offseason that has not happened yet.")
        elif (res > 0).any():
            lines.append(f"    reserved for signings: {(res > 0).sum()} "
                         f"team(s), no free agents in the set to take it")
        empty = team_diag[team_diag["n_projected"] == 0]
        if len(empty):
            # Such a club cannot reach its budget — there is nobody to give it
            # to — so the league total will fall short. That is a roster or
            # tier problem, not an allocation one, and it must not be silent.
            lines.append(
                f"    WARNING: {len(empty)} team(s) have no projected players "
                f"and cannot close: {sorted(empty['team_id'].tolist())[:5]}")

    top = stats.get("roles", {})
    if top:
        shown = sorted(top.items(), key=lambda kv: -kv[1])[:6]
        lines.append("    roles: " + ", ".join(f"{k} {v}" for k, v in shown))
    return "\n".join(lines)
