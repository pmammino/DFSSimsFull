#!/usr/bin/env python3
"""
run_pipeline.py
===============
End-to-end PA-projection pipeline orchestrator.

USAGE:
    python run_pipeline.py                          # use config defaults
    python run_pipeline.py --target-year 2027
    python run_pipeline.py --bip-dir /path/to/bip   # already-converted CSVs
    python run_pipeline.py --skip-2026-scrape       # don't re-fetch live data

Steps:
    1. Acquire data (statsapi rates, sprint speeds, target-year-1 Statcast).
    2. Build & validate K%/BB% models (Ridge+HGB ensemble, quantile SDs).
    3. Project HBP% & SF% via beta-binomial shrinkage.
    4. Run multi-season BIP imputation (port of impute_observations.R).
    5. Train BIP-outcome XGBoost on real BIP data (port of mlb_projections_statcast.R).
    6. Score all (real + imputed) BIPs, aggregate per player, per season,
       apply OUT pull and season weighting.
    7. Combine K%/BB%/HBP%/SF% with BIP outcomes into 9-event PA-level
       distributions for every active hitter and pitcher.

Outputs:
    OUTPUT_DIR/hitter_pa_projections_<year>.csv
    OUTPUT_DIR/pitcher_pa_projections_<year>.csv

Both contain one row per player with point probabilities (P_*) and standard
deviations (SD_*) for K, BB, HBP, SF, HR, 3B, 2B, 1B, BIPOut. Probabilities
sum to 1.0 per player.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_config import (
    TARGET_YEAR, RATE_HIST_START, CACHE_DIR, OUTPUT_DIR,
    INPUT_BIP_FILES, INPUT_HISTORICAL,
    SHRINK_K, SHRINK_K_PITCHER,
    RATE_MIN_PA_TRAIN, RATE_MIN_PA_ACTIVE, RATE_ACTIVE_LOOKBACK,
    BIP_OUTCOMES, IMP_TARGET_N_BATTER, IMP_TARGET_N_PITCHER,
)
from data_acquisition import (
    fetch_rate_data, fetch_sprint_speeds, fetch_statcast_season,
    fetch_chadwick_lookup, fetch_team_rpg, fetch_park_factors,
)
from rate_models import (
    build_rate_panel, build_inference_panel, fit_and_predict_rate,
    predict_rates, project_simple_rate,
)
from bip_imputation import impute_bip
from bip_outcomes import BIPOutcomeModel, map_event_to_outcome
from pa_aggregation import aggregate_bip_to_player, build_pa_projections

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Loaders for BIP data — accepts pre-converted CSVs or live Statcast scrape
# ─────────────────────────────────────────────────────────────────────────────

def _load_bip_csvs(bip_dir: Path) -> dict[int, pd.DataFrame]:
    """Load any bip_<year>.csv from bip_dir."""
    out = {}
    if not bip_dir.exists():
        return out
    for p in sorted(bip_dir.glob("bip_*.csv")):
        try:
            yr_str = p.stem.split("_")[1]
            yr = int(yr_str)
            df = pd.read_csv(p)
            if "Season" not in df.columns:
                df["Season"] = yr
            out[yr] = df
            print(f"  Loaded {p.name}: {len(df):,} rows")
        except Exception as e:
            print(f"  Skipping {p.name}: {e}")
    return out


def _load_historical_csv(p: Path) -> pd.DataFrame:
    """Load the historical 2015-2019 BIP CSV (already split by Season)."""
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    print(f"  Loaded historical: {len(df):,} rows, seasons={sorted(df['Season'].unique())}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step orchestration
# ─────────────────────────────────────────────────────────────────────────────

def step1_acquire_rates(target_year: int, force: bool):
    print("\n" + "═" * 70)
    print(f"STEP 1: Acquire rate data (statsapi) for {RATE_HIST_START}–{target_year - 1}")
    print("═" * 70)
    return fetch_rate_data(target_year, RATE_HIST_START, force=force)


def step1b_inject_mle(hit_df: pd.DataFrame, pit_df: pd.DataFrame,
                      target_year: int, force: bool):
    """Translate minor-league lines into synthetic MLB-equivalent history rows
    for players with NO MLB history, and append them to the rate frames.

    Returns (hit_combined, pit_combined, hit_bip, pit_bip, mle_hitter_ids,
    mle_pitcher_ids). When MLE is disabled or no minors data is available, the
    original frames are returned unchanged with empty BIP frames / id sets.
    """
    from pipeline_config import (
        MLE_ENABLE, MLE_LEVELS, MLE_SEASON_OFFSET, MLE_LOCAL_FEED,
    )
    empty = (pd.DataFrame(), pd.DataFrame())
    if not MLE_ENABLE:
        return hit_df, pit_df, empty[0], empty[1], set(), set(), set(), set(), set(), set()

    print("\n" + "═" * 70)
    print("STEP 1b: Minor-league translations (MLE) for no-MLB-history players")
    print("═" * 70)
    from data_acquisition import (
        fetch_chadwick_lookup, fetch_minors, fetch_minors_statsapi,
    )
    from mle_translations import build_name_to_mlbam, build_synthetic_rows

    def _count(f):
        return sum(len((f.get(lv, {}) or {}).get(role, []) or [])
                   for lv in f for role in ("hitters", "pitchers"))

    feed_season = target_year - MLE_SEASON_OFFSET

    # statsapi FIRST. It is the same endpoint the rate fetch already uses, and
    # it returns MLBAM player ids natively — which skips the Chadwick name
    # lookup that is the single biggest source of MLE coverage loss, since a
    # prospect's name is exactly the kind most likely to be unmatched or
    # ambiguous. The RotoWire scrape is the fallback.
    feed = fetch_minors_statsapi(feed_season, levels=MLE_LEVELS, force=force)
    n_records = _count(feed)
    if n_records:
        print(f"  Source: statsapi minor leagues ({n_records} records, "
              f"native MLBAM ids)")
    else:
        print("  statsapi minors returned nothing — falling back to the "
              "RotoWire scrape")
        feed = fetch_minors(feed_season, levels=MLE_LEVELS,
                            local_feed=MLE_LOCAL_FEED, force=force)
        n_records = _count(feed)
        if n_records:
            print(f"  Source: RotoWire minors scrape ({n_records} records)")

    # Players from NPB / KBO / CPBL: not in statsapi at all, so they come from a
    # supplied file (minors_inputs/foreign_<season>.csv). Merged in as levels of
    # their own and tried FIRST — a player with a foreign line and a few minor-
    # league games is a foreign pro first.
    from data_acquisition import load_foreign_feed
    from pipeline_config import FOREIGN_LEVELS
    foreign = load_foreign_feed(feed_season)
    foreign_levels = tuple(lv for lv in FOREIGN_LEVELS if lv in foreign)
    for lv in foreign_levels:
        feed[lv] = foreign[lv]
    if foreign_levels:
        n_records = _count(feed)
    levels_used = foreign_levels + tuple(MLE_LEVELS)

    if n_records == 0:
        # Loud, because the consequence is invisible in the output: every
        # debut rookie and every prospect simply will not appear, and the
        # projection set looks complete.
        print("  " + "!" * 66)
        print("  NO MINOR-LEAGUE DATA from either source.")
        print("  Every player with no MLB history will be DROPPED — debut")
        print("  rookies and prospects get no baseline at all. The projection")
        print("  set will look complete while silently missing them.")
        print("  " + "!" * 66)
        return hit_df, pit_df, empty[0], empty[1], set(), set(), set(), set()

    chadwick = fetch_chadwick_lookup(force=force)
    name_idx = build_name_to_mlbam(chadwick)
    # Only needed for feeds without native ids. A statsapi feed carries its own,
    # so an empty Chadwick table is no longer fatal.
    native_ids = any(
        r.get("mlbam_id") is not None
        for lv in feed for role in ("hitters", "pitchers")
        for r in ((feed.get(lv, {}) or {}).get(role, []) or [])
    )
    if not name_idx and not native_ids:
        print("  Chadwick lookup empty and the feed has no native ids — "
              "cannot resolve players to MLBAM; skipping MLE")
        return hit_df, pit_df, empty[0], empty[1], set(), set(), set(), set()

    hit_ids = set(pd.to_numeric(hit_df["PlayerId"], errors="coerce").dropna().astype(int))
    pit_ids = set(pd.to_numeric(pit_df["PlayerId"], errors="coerce").dropna().astype(int))

    # Birth years the usage feeds state outright, which beat a Chadwick
    # lookup that misses most players who have never reached the majors —
    # exactly the population being translated here. Without it they all come
    # out at MLE_DEFAULT_AGE and get aged as if 24.
    from role_feeds import prospect_birth_years
    births = prospect_birth_years()

    hrows, hbip, hstats = build_synthetic_rows(
        feed, "hitter", target_year, name_idx, chadwick,
        existing_ids=hit_ids, season_offset=MLE_SEASON_OFFSET,
        levels=levels_used, births=births)
    prows, pbip, pstats = build_synthetic_rows(
        feed, "pitcher", target_year, name_idx, chadwick,
        existing_ids=pit_ids, season_offset=MLE_SEASON_OFFSET,
        levels=levels_used, births=births)
    if births:
        print(f"  birth years from the prospects feed: {len(births)}")

    print(f"  Hitters : matched={hstats['matched']} "
          f"unresolved={hstats['skipped_unresolved']} "
          f"already-MLB={hstats['skipped_existing']} → injected {hstats['used']}")
    print(f"  Pitchers: matched={pstats['matched']} "
          f"unresolved={pstats['skipped_unresolved']} "
          f"already-MLB={pstats['skipped_existing']} → injected {pstats['used']}")

    hit_comb = pd.concat([hit_df, hrows], ignore_index=True) if len(hrows) else hit_df
    pit_comb = pd.concat([pit_df, prows], ignore_index=True) if len(prows) else pit_df

    hit_mle_ids = set(hrows["PlayerId"].astype(int)) if len(hrows) else set()
    pit_mle_ids = set(prows["PlayerId"].astype(int)) if len(prows) else set()
    def _foreign(rows):
        """{PlayerId: mle_source} for the pros ("Foreign", "FGMLE")."""
        if not len(rows) or "mle_source" not in rows.columns:
            return {}
        m = rows[rows["mle_source"].isin(["Foreign", "FGMLE"])]
        return dict(zip(m["PlayerId"].astype(int), m["mle_source"]))

    hit_for, pit_for = _foreign(hrows), _foreign(prows)
    if hit_for or pit_for:
        print(f"  Foreign-league arrivals: {len(hit_for)} hitters, "
              f"{len(pit_for)} pitchers")
    return hit_comb, pit_comb, hbip, pbip, hit_mle_ids, pit_mle_ids, \
        hit_for, pit_for


def step2_build_rate_models(hit_df: pd.DataFrame, pit_df: pd.DataFrame,
                            target_year: int,
                            hit_fit_df: pd.DataFrame | None = None,
                            pit_fit_df: pd.DataFrame | None = None
                            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the K%/BB%/HBP%/SF% projections.

    hit_df / pit_df may carry synthetic minor-league-translation rows appended
    to the real statsapi history. When they do, pass the real-only frames as
    hit_fit_df / pit_fit_df so model calibration and the league means stay
    uncontaminated; the synthetic rows still seed each rookie's own projection.
    """
    print("\n" + "═" * 70)
    print(f"STEP 2: Rate models (K%, BB%, HBP%, SF%) → {target_year}")
    print("═" * 70)
    from pipeline_config import (
        RATE_DECAY, RATE_SHRINK_K_HITTER, RATE_SHRINK_K_PITCHER,
        RATE_MAX_HISTORY_YEARS,
    )
    from rate_models import fit_and_predict_decay_rate

    def _do(role_df, shrink_dict, pa_col, role_name, rate_shrink_k, fit_df):
        print(f"\n  Building {role_name} panel...")
        panel = build_rate_panel(role_df, pa_col, shrink_dict)
        print(f"  Panel: {len(panel):,} player-season rows")

        infer = build_inference_panel(role_df, target_year, pa_col, shrink_dict)
        print(f"  Inference (active players): {len(infer):,}")

        # K% and BB% — PA-weighted recency-decay shrinkage with bounded window.
        # Bounded window addresses the "skill evolution" problem (e.g., Judge's
        # walk rate climbed dramatically from 2022 onwards, and his 2018-21
        # data drags him down if we include all history).
        for rate in ["K%", "BB%"]:
            print(f"\n  -- {role_name} {rate} (decay={RATE_DECAY}, k={rate_shrink_k}, "
                  f"max_history={RATE_MAX_HISTORY_YEARS}) --")
            infer, metrics, scale = fit_and_predict_decay_rate(
                role_df, target_year, pa_col, rate,
                prior_k=rate_shrink_k, decay=RATE_DECAY, infer=infer,
                max_history_years=RATE_MAX_HISTORY_YEARS,
                fit_df=fit_df,
            )
            if len(metrics):
                print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
            print(f"  SD calibration scale: {scale:.3f}")
            print(f"  Mean Pred_{rate}: {infer[f'Pred_{rate}'].mean():.4f}  "
                  f"Mean SD: {infer[f'SD_{rate}'].mean():.4f}")

        # HBP% and SF% via beta-binomial shrinkage (unchanged)
        for rate in ["HBP%", "SF%"]:
            print(f"\n  -- {role_name} {rate} (beta-binomial shrinkage) --")
            infer = project_simple_rate(
                role_df, target_year, pa_col, rate,
                prior_k=shrink_dict[rate], infer=infer, fit_df=fit_df,
            )
            print(f"  Mean Pred_{rate}: {infer[f'Pred_{rate}'].mean():.4f}  "
                  f"Mean SD: {infer[f'SD_{rate}'].mean():.4f}")
        return infer

    hit_rates = _do(hit_df, SHRINK_K, "PA", "Hitter", RATE_SHRINK_K_HITTER,
                    hit_fit_df)
    pit_rates = _do(pit_df, SHRINK_K_PITCHER, "TBF", "Pitcher",
                    RATE_SHRINK_K_PITCHER, pit_fit_df)
    return hit_rates, pit_rates


def step3_load_bip_data(target_year: int, bip_dir: Path | None,
                       skip_2026_scrape: bool, force: bool,
                       refresh_bip: bool = False,
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "═" * 70)
    print(f"STEP 3: Load BIP data")
    print("═" * 70)

    historical = pd.DataFrame()
    recent = {}

    # User-provided BIP CSVs
    if bip_dir:
        bip_dir = Path(bip_dir)
        recent.update(_load_bip_csvs(bip_dir))

    # Historical RDS/CSV — if user pre-converted to CSV we use it, else
    # attempt to convert via Rscript on-the-fly (requires R installed).
    if INPUT_HISTORICAL.exists():
        if INPUT_HISTORICAL.suffix == ".csv":
            historical = _load_historical_csv(INPUT_HISTORICAL)
        else:
            csv_path = CACHE_DIR / "bip_historical.csv"
            if csv_path.exists():
                historical = pd.read_csv(csv_path)
                print(f"  Loaded cached historical: {len(historical):,} rows")
            else:
                # Try Rscript conversion as fallback
                import subprocess, shutil
                if shutil.which("Rscript"):
                    print("  Converting historical RDS → CSV via Rscript...")
                    # Falls back to user running their own conversion
                    print("  (would call Rscript here — install r-base-core)")

    # Live target_year - 1 scrape from Statcast.
    #
    # Two distinct reasons to scrape, and conflating them was a real trap:
    #
    #   not in `recent`  — we simply have no batted balls for that season.
    #   refresh_bip      — we HAVE a file but it is stale, and we want it
    #                      replaced with everything played since.
    #
    # The second case used to be unreachable. The condition was
    # `most_recent not in recent and not skip_2026_scrape`, so once
    # bip_inputs/bip_<year-1>.csv existed the scrape was skipped no matter what
    # flags were passed — and a committed mid-season file (2026 was 42% of a
    # season of batted balls) would be used forever while LOOKING like a fresh
    # build. Power and BABIP come off these batted balls, so that quietly caps
    # the quality of every projection.
    most_recent = target_year - 1
    have_local = most_recent in recent
    if refresh_bip or (not have_local and not skip_2026_scrape):
        why = "refreshing stale local data" if have_local else "not available locally"
        print(f"\n  Scraping {most_recent} BIP data from Statcast ({why})...")
        scraped = fetch_statcast_season(most_recent, force=force or refresh_bip)
        if scraped is not None and len(scraped):
            if have_local:
                print(f"  Replacing {len(recent[most_recent]):,} local "
                      f"{most_recent} BIP rows with {len(scraped):,} scraped")
            recent[most_recent] = scraped
            # Persist it back over the input CSV so the NEXT run (which will
            # not scrape) starts from complete data instead of the partial
            # season we just replaced.
            if bip_dir is not None and refresh_bip:
                dest = Path(bip_dir) / f"bip_{most_recent}.csv"
                scraped.to_csv(dest, index=False)
                print(f"  Wrote refreshed BIP data to {dest}")
        else:
            print(f"  Scrape returned nothing — keeping existing "
                  f"{most_recent} data" if have_local else
                  f"  Scrape returned nothing and no local data for {most_recent}")

    # Concatenate recent + historical
    parts = []
    if not historical.empty:
        parts.append(historical)
    for yr in sorted(recent.keys()):
        parts.append(recent[yr])
    bip_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    # Drop the historical (2015-2019) from the imputation pool — only the
    # last 3 seasons feed the season-weighted aggregation. But XGBoost
    # benefits from all of it.
    bip_imp_pool = bip_all[bip_all["Season"].isin(
        list(range(target_year - 3, target_year))
    )].copy()

    print(f"\n  Training pool (all years): {len(bip_all):,}")
    print(f"  Imputation pool (last 3 seasons): {len(bip_imp_pool):,}")
    print(f"  Imputation seasons: {sorted(bip_imp_pool['Season'].unique())}")
    return bip_all, bip_imp_pool


def step4_impute(bip_imp_pool: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "═" * 70)
    print("STEP 4: Multi-season BIP imputation")
    print("═" * 70)
    imputed = impute_bip(bip_imp_pool)
    return imputed


def step5_train_xgb(bip_all: pd.DataFrame, sprint: pd.DataFrame) -> BIPOutcomeModel:
    print("\n" + "═" * 70)
    print("STEP 5: BIP outcome XGBoost training")
    print("═" * 70)
    # Map raw events → 5-class outcome
    df = bip_all.dropna(subset=["events"]).copy()
    df["Result"] = df["events"].apply(map_event_to_outcome)
    df = df.dropna(subset=["Result"])
    # Merge sprint speed by (Season, batter)
    df = _attach_sprint(df, sprint)
    # Fill missing sprint speed with 27 ft/s (R script default)
    df["sprint_speed"] = df["sprint_speed"].fillna(27)
    print(f"  Training rows after event mapping: {len(df):,}")
    model = BIPOutcomeModel()
    model.fit(df)
    return model


def step6_score_and_aggregate(imputed: pd.DataFrame, model: BIPOutcomeModel,
                              sprint: pd.DataFrame,
                              target_year: int,
                              league_out_pop: float,
                              debug_dir: Path | None = None
                              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "═" * 70)
    print("STEP 6: Score imputed BIPs and aggregate per player")
    print("═" * 70)
    # Attach sprint speed (batter-side only; for pitchers' BIPs we still
    # use the batter's sprint speed — this is correct because sprint speed
    # is about how the runner converts contact to outcomes).
    scored = _attach_sprint(imputed, sprint)
    scored["sprint_speed"] = scored["sprint_speed"].fillna(27)

    print(f"  Scoring {len(scored):,} BIPs (real + imputed)...")
    proba = model.predict_proba(scored)
    scored = pd.concat([scored.reset_index(drop=True),
                       proba.reset_index(drop=True)], axis=1)

    # Per the R script (line 296: `x <- mean(results$prob_out)`), the OUT
    # reference for the 10/90 regression is the mean of the MODEL's
    # predicted out probability across ALL scored BIPs — real + imputed.
    # This is subtly different from the empirical OUT% on real BIPs;
    # using the model's own mean keeps the regression internally consistent.
    league_out_pop_model = float(scored["prob_out"].mean())
    print(f"  Model-mean OUT% across all scored BIPs: {league_out_pop_model:.4f}")

    # Per-player aggregation (separate for batter / pitcher views)
    print("\n  Aggregating BIPs per batter...")
    bip_batter = scored[scored["batter"].notna()].copy()
    bip_batter["batter"] = bip_batter["batter"].astype(int)
    hitters_bip = aggregate_bip_to_player(
        bip_batter, target_year, "batter",
        is_pitcher=False, league_out_pop=league_out_pop_model
    )

    print("  Aggregating BIPs per pitcher...")
    bip_pitcher = scored[scored["pitcher"].notna()].copy()
    bip_pitcher["pitcher"] = bip_pitcher["pitcher"].astype(int)
    pitchers_bip = aggregate_bip_to_player(
        bip_pitcher, target_year, "pitcher",
        is_pitcher=True, league_out_pop=league_out_pop_model
    )

    print(f"  Hitter BIP aggregations: {len(hitters_bip)}")
    print(f"  Pitcher BIP aggregations: {len(pitchers_bip)}")

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        hitters_bip.to_parquet(debug_dir / "hitters_bip_agg.parquet")
        pitchers_bip.to_parquet(debug_dir / "pitchers_bip_agg.parquet")
    return hitters_bip, pitchers_bip


def step7_combine(hit_rates: pd.DataFrame, pit_rates: pd.DataFrame,
                  hitters_bip: pd.DataFrame, pitchers_bip: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "═" * 70)
    print("STEP 7: Combine rate + BIP projections into PA-level distributions")
    print("═" * 70)
    print("\n  Hitters:")
    h_final = build_pa_projections(hitters_bip, hit_rates, "batter", "PlayerId",
                                  no_bip_n_eff=IMP_TARGET_N_BATTER)
    print(f"    {len(h_final)} hitter projections")

    print("\n  Pitchers:")
    p_final = build_pa_projections(pitchers_bip, pit_rates, "pitcher", "PlayerId",
                                  no_bip_n_eff=IMP_TARGET_N_PITCHER)
    print(f"    {len(p_final)} pitcher projections")
    return h_final, p_final


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _attach_sprint(df: pd.DataFrame, sprint: pd.DataFrame) -> pd.DataFrame:
    """Attach sprint_speed to BIP rows by (Season, batter)."""
    df = df.copy()
    df["batter"]    = pd.to_numeric(df["batter"],   errors="coerce").astype("Int64")
    df["Season"]    = pd.to_numeric(df["Season"],   errors="coerce").astype(int)
    s = sprint.rename(columns={"year": "Season", "player_id": "batter"})
    s["batter"] = s["batter"].astype("Int64")
    s["Season"] = s["Season"].astype(int)
    s = s[["Season", "batter", "sprint_speed"]].drop_duplicates(
        subset=["Season", "batter"])
    return df.merge(s, on=["Season", "batter"], how="left")


def _compute_league_out(bip_with_events: pd.DataFrame) -> float:
    """Empirical league-average OUT% over recent seasons."""
    df = bip_with_events.dropna(subset=["events"]).copy()
    df["Result"] = df["events"].apply(map_event_to_outcome)
    df = df.dropna(subset=["Result"])
    return (df["Result"] == "out").mean()


# ─────────────────────────────────────────────────────────────────────────────
# Output formatting
# ─────────────────────────────────────────────────────────────────────────────

# Probabilities for the 9-event PA distribution
PROB_COLS = ["P_K", "P_BB", "P_HBP", "P_SF", "P_HR", "P_3B", "P_2B", "P_1B", "P_BIPOut"]
SD_COLS   = ["SD_K", "SD_BB", "SD_HBP", "SD_SF", "SD_HR", "SD_3B", "SD_2B", "SD_1B", "SD_BIPOut"]

# SB column group (hitters only). P_SB is per-PA successful steals;
# P_SB_ATTEMPT is per-PA attempts (SB+CS); P_CS is per-PA caught-stealing.
# The decomposition fields expose the underlying components for auditability.
SB_COLS    = ["P_SB_ATTEMPT", "P_SB", "P_CS",
              "SD_SB_ATTEMPT", "SD_SB",
              "Pred_attempts_per_opp", "Pred_success_rate",
              "Pred_steal_opp_per_PA",
              "n_eff_opp", "n_eff_attempts",
              "sprint_speed_used"]

# R/RBI column group (hitters only). P_R and P_RBI are per-PA rates at the
# player's projected team's run environment. The "neutral" versions are the
# projection at league-average run environment, and Pred_target_team_factor
# is what we multiplied by. Pred_lineup_slot is the estimated 1-9 slot.
RUNS_RBI_COLS = ["P_R", "P_RBI", "SD_R", "SD_RBI",
                 "Pred_R_per_PA_neutral", "Pred_RBI_per_PA_neutral",
                 "Pred_target_team_factor", "Pred_target_team_id",
                 "Pred_lineup_slot",
                 "n_eff_R_per_PA", "n_eff_RBI_per_PA"]

# Team identity, emitted for BOTH hitters and pitchers so the season layer can
# join either side on one key. `Pred_target_team_id` is the MLBAM id and is the
# durable join key — it survives relocations and rebrands that break
# abbreviation strings. `Pred_target_team_abbr` is the canonical display code
# (see team_context.TEAM_ABBR_BY_ID), and `team_assign_source` records whether
# the team came from the roster-override file ("override"), the player's own
# playing time ("history"), or nowhere ("unknown").
#
# The legacy `Team` column is the team the player last actually appeared for,
# straight from statsapi, and is display-only. Prefer these columns for any
# team-level aggregation.
TEAM_ID_COLS = ["Pred_target_team_id", "Pred_target_team_abbr",
                "team_assign_source"]

# Playing time. `pt_tier` is "projected" (expected to accumulate real MLB
# playing time) or "floor" (carried for organizational completeness — depth,
# injured, or MLE-translated minor leaguers). Floor-tier players carry
# Proj_PA/Proj_IP = 1.0; projected-tier players carry NaN until a playing-time
# model exists, marked by `pt_source` = "unmodeled". See playing_time.py.
#
# Consumers that must not treat a depth player as a real MLB option — the DFS
# slate path above all — should filter on `pt_tier == "projected"`.
# Everything `playing_time_model.project_playing_time` produces. This is a
# WHITELIST — `_format_output` writes only the columns named here, so a
# column the model adds and this list omits never reaches the CSV, and
# nothing downstream can tell the difference between "the model did not
# assign a role" and "the role was dropped on the way out".
#
# It omitted every role column, so `pt_role` and `pt_position` had never
# once reached a pipeline-built export. The whole role taxonomy was
# invisible: Role and Pos blank for all 6,941 players, and because the
# export derives starts, appearances, saves and holds from the role, GS, G,
# SV and HLD all summed to ZERO. The spreadsheets that did show roles were
# ones I had rebuilt locally by calling the model directly, which bypasses
# this function — so the defect was masked by the artifacts I was checking.
#
# tests/test_pipeline_output_contract.py fails if the model grows a column
# that is not listed here.
PLAYING_TIME_COLS = ["pt_tier", "pt_source", "pt_position", "pt_role",
                     "pt_role_start", "pt_availability", "pt_role_source",
                     "pt_family", "pt_anchor", "pt_season_share",
                     "pt_evidence_factor", "pt_raw", "pt_standing_raw",
                     "pt_peak_ip", "pt_proven_ip", "pt_fg_volume", "pt_depth_rank",
                     "pt_depth_factor",
                     "pt_role_mix", "pt_role_sd",
                     "pt_games_pred", "pt_play_rate", "pt_durability",
                     "pt_ip_per_app", "pt_ip_per_app_exp",
                     "pt_apps_exp", "pt_games_wmean",
                     "pt_anchor_G", "pt_anchor_GS",
                     "pt_save_share", "pt_hold_share",
                     "Proj_PA", "Proj_IP", "Proj_G", "Proj_GS",
                     "Proj_SV_share", "Proj_HLD_share", "Proj_vL_share",
                     "evidence_volume", "evidence_season"]

# Park-adjusted column groups (both hitters and pitchers). All neutral
# probabilities have a `_park` counterpart. Effective park factors (after
# the 50/50 home/away blend) are exposed via `eff_HR`, `eff_1B`, etc., and
# raw home-park factors via `pf_HR`, `pf_1B`, etc.
PARK_PROB_COLS = ["P_K_park", "P_BB_park", "P_HBP_park", "P_HR_park",
                  "P_1B_park", "P_2B_park", "P_3B_park",
                  "P_SF_park", "P_BIPOut_park"]
PARK_SUMMARY_COLS = ["AVG_park", "OBP_park", "BABIP_park",
                     "AVG_against_park", "BABIP_against_park"]
PARK_SB_COLS  = ["P_SB_ATTEMPT_park", "P_SB_park", "P_CS_park",
                 "Pred_steal_opp_per_PA_park"]
PARK_FACTOR_COLS = ["home_park_team_id",
                    "pf_HR", "pf_1B", "pf_2B", "pf_3B", "pf_BB", "pf_SO",
                    "eff_HR", "eff_1B", "eff_2B", "eff_3B", "eff_BB", "eff_SO"]


# Pitcher summary columns. RA9 and TBF_per_IP are derived from per-PA event
# probabilities via linear weights. ERA is RA9 × role-specific ER/RA ratio
# (starter 0.934, reliever 0.889 — see pitcher_outputs.py for justification).
# Both neutral and park-adjusted versions are produced when park factors are
# applied. HBP_pct is P_HBP × 100 for readability. WP/PA is separately
# projected via shrinkage on pitcher history.
PITCHER_SUMMARY_COLS = ["role", "weighted_IP_per_G", "er_ra_ratio",
                        "RA9", "RA9_park",
                        "ERA", "ERA_park",
                        "R_per_PA", "R_per_PA_park",
                        "TBF_per_IP", "TBF_per_IP_park",
                        "HBP_pct", "HBP_pct_park",
                        "Pred_WP_per_PA", "n_eff_WP"]

# Platoon-split column group. Each per-PA event probability has a `_vL` and
# `_vR` counterpart. For hitters: vL = facing LHP, vR = facing RHP. For
# pitchers: vL = facing LHB, vR = facing RHB. `vL_share` / `vR_share` are
# the player's expected PA distribution; downstream daily-projection
# consumers can use these to weight matchup outcomes. `BatSide` (hitters)
# or `PitchHand` (pitchers) flags the player's own handedness.
SPLITS_COLS = ["vL_share", "vR_share", "BatSide", "PitchHand",
               "P_K_vL", "P_K_vR",
               "P_BB_vL", "P_BB_vR",
               "P_HBP_vL", "P_HBP_vR",
               "P_HR_vL", "P_HR_vR",
               "P_1B_vL", "P_1B_vR",
               "P_2B_vL", "P_2B_vR",
               "P_3B_vL", "P_3B_vR",
               "P_SF_vL", "P_SF_vR",
               "P_BIPOut_vL", "P_BIPOut_vR"]


def _attach_names(df: pd.DataFrame, chadwick: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Use Chadwick lookup to ensure name is filled even when rate-only path."""
    df = df.copy()
    if chadwick.empty:
        return df  # statsapi names already there
    cw = chadwick.rename(columns={"key_mlbam": id_col,
                                  "name_first": "_first",
                                  "name_last":  "_last"})
    cw[id_col] = cw[id_col].astype("Int64")
    df[id_col] = df[id_col].astype("Int64")
    df = df.merge(cw, on=id_col, how="left")
    df["Name"] = df["Name"].where(df["Name"].notna(),
                                  df["_first"].fillna("") + " " + df["_last"].fillna(""))
    df.drop(columns=["_first", "_last"], inplace=True)
    return df


def _format_output(df: pd.DataFrame) -> pd.DataFrame:
    """Round probabilities and SDs to 5 dp; reorder columns. SB, R/RBI, and
    park-adjusted columns are included only when present (hitters get them;
    pitchers don't except for park-adjusted on both)."""
    df = df.copy()
    round_cols = (PROB_COLS + SD_COLS
                  + ["P_SB_ATTEMPT", "P_SB", "P_CS",
                     "SD_SB_ATTEMPT", "SD_SB",
                     "Pred_attempts_per_opp", "Pred_success_rate",
                     "Pred_steal_opp_per_PA",
                     "P_R", "P_RBI", "SD_R", "SD_RBI",
                     "Pred_R_per_PA_neutral", "Pred_RBI_per_PA_neutral",
                     "Pred_target_team_factor"]
                  + PARK_PROB_COLS + PARK_SUMMARY_COLS + PARK_SB_COLS
                  + ["pf_HR", "pf_1B", "pf_2B", "pf_3B", "pf_BB", "pf_SO",
                     "eff_HR", "eff_1B", "eff_2B", "eff_3B", "eff_BB", "eff_SO"]
                  + ["RA9", "RA9_park", "ERA", "ERA_park",
                     "R_per_PA", "R_per_PA_park",
                     "TBF_per_IP", "TBF_per_IP_park",
                     "HBP_pct", "HBP_pct_park",
                     "Pred_WP_per_PA"]
                  + [c for c in SPLITS_COLS if c.startswith("P_")
                     or c in ("vL_share", "vR_share")])
    for c in round_cols:
        if c in df.columns:
            df[c] = df[c].round(5)
    keep_meta = ["PlayerId", "Name", "Team", "Age", "Last_PA", "Career_PA",
                 "N_BIP", "mle_source"]
    # Team identity goes right after the metadata block, before the rate
    # columns — RUNS_RBI_COLS already carries Pred_target_team_id for hitters,
    # so de-dupe against it to keep the hitter column order unchanged.
    extra_team = [c for c in TEAM_ID_COLS
                  if c in df.columns and c not in RUNS_RBI_COLS]
    extra_pt = [c for c in PLAYING_TIME_COLS if c in df.columns]
    extra_sb = [c for c in SB_COLS if c in df.columns]
    extra_rr = [c for c in RUNS_RBI_COLS if c in df.columns]
    extra_park_prob = [c for c in PARK_PROB_COLS if c in df.columns]
    extra_park_sum  = [c for c in PARK_SUMMARY_COLS if c in df.columns]
    extra_park_sb   = [c for c in PARK_SB_COLS if c in df.columns]
    extra_park_fac  = [c for c in PARK_FACTOR_COLS if c in df.columns]
    extra_pit_summ  = [c for c in PITCHER_SUMMARY_COLS if c in df.columns]
    extra_splits    = [c for c in SPLITS_COLS if c in df.columns]
    cols = ([c for c in keep_meta if c in df.columns]
            + extra_team + extra_pt
            + PROB_COLS + SD_COLS
            + extra_sb + extra_rr
            + extra_park_prob + extra_park_sum + extra_park_sb + extra_park_fac
            + extra_pit_summ
            + extra_splits)
    return df[cols]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def step8_project_sb(h_final: pd.DataFrame, hit_df: pd.DataFrame,
                     sprint: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Project SB/PA and SB-attempts/PA for each hitter using a chained
    decomposition:
        P_SB_ATTEMPT = (P_1B + P_BB + P_HBP) × Pred_attempts_per_opp
        P_SB         = P_SB_ATTEMPT × Pred_success_rate
        P_CS         = P_SB_ATTEMPT × (1 - Pred_success_rate)

    Attempts/opp is the most stable signal in the SB chain (YoY r=0.81),
    so we project it directly. Success rate has very low YoY stability
    (r ~ 0.12-0.20), so it's heavily shrunk to league average.

    Only hitters get SB projections (pitchers don't bat in the AL/NL post-2022).
    """
    print("\n" + "═" * 70)
    print("STEP 8: Project SB attempts & SB/PA (hitters)")
    print("═" * 70)
    from sb_model import (
        project_attempts_per_opp, project_success_rate,
        combine_sb_components, derive_sb_per_pa,
    )
    from pipeline_config import (
        SB_K_ATTEMPTS, SB_K_SUCCESS, SB_SPRINT_COEF, SB_SPRINT_BASELINE,
        SB_MAX_HISTORY_YEARS, SB_DECAY,
    )

    # Stage 2a: attempts per opportunity
    att_proj = project_attempts_per_opp(
        hit_df, target_year, sprint,
        k_attempts=SB_K_ATTEMPTS, sprint_coef=SB_SPRINT_COEF,
        sprint_baseline=SB_SPRINT_BASELINE,
        max_history_years=SB_MAX_HISTORY_YEARS, decay=SB_DECAY,
    )
    print(f"  Attempts/opp projections: {len(att_proj)} players")
    print(f"  Mean Pred_attempts_per_opp: {att_proj['Pred_attempts_per_opp'].mean():.4f}")
    print(f"  Top 5 attempt-prone:")
    top_att = (att_proj.merge(hit_df[["PlayerId", "Name"]].drop_duplicates("PlayerId"),
                               on="PlayerId", how="left")
               .nlargest(5, "Pred_attempts_per_opp"))
    print(top_att[["Name", "Pred_attempts_per_opp",
                   "sprint_speed_used", "n_eff_opp"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Stage 2b: success rate
    succ_proj = project_success_rate(
        hit_df, target_year,
        k_success=SB_K_SUCCESS,
        max_history_years=SB_MAX_HISTORY_YEARS, decay=SB_DECAY,
    )
    print(f"\n  Success rate projections: {len(succ_proj)} players")
    print(f"  Mean Pred_success_rate: {succ_proj['Pred_success_rate'].mean():.4f}")

    # Combine into rate frame
    h_final = combine_sb_components(h_final, att_proj, succ_proj)
    h_final = derive_sb_per_pa(h_final, k_attempts=SB_K_ATTEMPTS,
                                k_success=SB_K_SUCCESS)

    print(f"\n  Mean P_SB across all hitters:         {h_final['P_SB'].mean():.5f}")
    print(f"  Mean P_SB_ATTEMPT across all hitters: {h_final['P_SB_ATTEMPT'].mean():.5f}")
    print(f"  → SB/600 PA:       {h_final['P_SB'].mean() * 600:.2f}")
    print(f"  → Attempts/600 PA: {h_final['P_SB_ATTEMPT'].mean() * 600:.2f}")
    return h_final


def step9_project_runs_rbi(h_final: pd.DataFrame, hit_df: pd.DataFrame,
                            team_rpg: pd.DataFrame, target_year: int
                            ) -> pd.DataFrame:
    """Project R/PA and RBI/PA for each hitter.

    Detrends each season's historical rate by team_RPG/league_RPG, projects
    via PA-weighted recency-decay shrinkage, then re-applies the target
    team's run-environment factor. Estimates lineup slot 1-9 from the
    neutralized rates against the published slot-base-rate table.
    """
    print("\n" + "═" * 70)
    print("STEP 9: Project R/PA and RBI/PA (hitters)")
    print("═" * 70)
    from runs_rbi_model import project_runs_and_rbi
    from pipeline_config import (
        RUNS_RBI_K_PA, RUNS_RBI_DECAY, RUNS_RBI_MAX_HISTORY_YEARS,
    )

    if team_rpg is None or team_rpg.empty:
        print("  No team_rpg data available — skipping R/RBI projection")
        return h_final

    # One shared team-assignment rule for hitters and pitchers, honoring the
    # roster-override file so offseason signings and trades are reflected here
    # and not only in the season layer.
    from team_context import (
        TEAM_OVERRIDE_PATH, assign_target_teams, describe_moves,
        load_team_overrides,
    )

    overrides = _team_overrides(hit_df, target_year, "PA", "hitters",
                                load_team_overrides(TEAM_OVERRIDE_PATH(target_year)))
    hit_assign = assign_target_teams(
        hit_df, target_year, id_col="PlayerId", volume_col="PA",
        min_volume=25.0, overrides=overrides,
    )
    if overrides:
        names = dict(zip(hit_df["PlayerId"], hit_df["Name"]))
        print("  " + describe_moves(hit_assign, names=names).replace("\n", "\n  "))

    proj = project_runs_and_rbi(
        hit_df, team_rpg, target_year,
        k_pa=RUNS_RBI_K_PA, decay=RUNS_RBI_DECAY,
        max_history_years=RUNS_RBI_MAX_HISTORY_YEARS,
        team_assignments=hit_assign,
    )
    proj = proj.merge(
        hit_assign[["PlayerId", "team_abbr", "assign_source"]].rename(
            columns={"team_abbr": "Pred_target_team_abbr",
                     "assign_source": "team_assign_source"}),
        on="PlayerId", how="left",
    )
    print(f"  Projections for {len(proj)} players")
    print(f"  League avg projected R/PA:   {proj['Pred_R_per_PA'].mean():.4f}")
    print(f"  League avg projected RBI/PA: {proj['Pred_RBI_per_PA'].mean():.4f}")
    print(f"  → R/600 PA:   {proj['Pred_R_per_PA'].mean() * 600:.1f}")
    print(f"  → RBI/600 PA: {proj['Pred_RBI_per_PA'].mean() * 600:.1f}")

    # Lineup slot distribution
    print(f"\n  Lineup slot distribution among projections:")
    for slot, n in proj["Pred_lineup_slot"].value_counts().sort_index().items():
        print(f"    slot {slot}: {n:>3} players")

    print(f"\n  Top 5 R/PA (post team-adjustment):")
    top = (proj.merge(hit_df[["PlayerId", "Name"]].drop_duplicates("PlayerId"),
                      on="PlayerId", how="left")
                .nlargest(5, "Pred_R_per_PA"))
    print(top[["Name", "Pred_R_per_PA_neutral", "Pred_target_team_factor",
               "Pred_R_per_PA", "Pred_lineup_slot"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Merge into final frame
    # An explicit allowlist, so a column added to `proj` upstream must be added
    # here too or it is silently dropped — which is what happened to
    # Pred_target_team_abbr and team_assign_source: pitchers carried them and
    # hitters did not, for no reason anyone would guess from the output.
    # Team IDENTITY comes from hit_assign, not from `proj`. `proj` only holds
    # players in the R/RBI prior pool (PA >= 25 within the lookback), so
    # carrying the team columns on it gated WHO HAS A TEAM on whether we could
    # project their runs — two unrelated questions. The last refresh shipped
    # 1,950 of 2,894 hitters (67%) with no Pred_target_team_id for exactly
    # that reason, and so with no park factor and no team context, even though
    # every one of them had a resolved organization sitting in `Team`.
    # hit_assign covers every player in the history frame, so merge it
    # separately and leave `proj` to supply rates only.
    ident = hit_assign[["PlayerId", "team_id", "team_abbr", "assign_source"]]
    h_final = h_final.merge(
        ident.rename(columns={"team_id": "Pred_target_team_id",
                              "team_abbr": "Pred_target_team_abbr",
                              "assign_source": "team_assign_source"}),
        on="PlayerId", how="left",
    )
    merge_cols = ["PlayerId", "Pred_R_per_PA_neutral", "Pred_RBI_per_PA_neutral",
                  "Pred_R_per_PA", "Pred_RBI_per_PA",
                  "Pred_target_team_factor",
                  "Pred_lineup_slot",
                  "n_eff_R_per_PA", "n_eff_RBI_per_PA",
                  "SD_R_per_PA", "SD_RBI_per_PA"]
    merge_cols = [c for c in merge_cols if c in proj.columns]
    h_final = h_final.merge(
        proj[merge_cols].rename(columns={
            "Pred_R_per_PA":   "P_R",
            "Pred_RBI_per_PA": "P_RBI",
            "SD_R_per_PA":     "SD_R",
            "SD_RBI_per_PA":   "SD_RBI",
        }),
        on="PlayerId", how="left",
    )
    assigned = h_final["Pred_target_team_id"].notna().sum()
    print(f"  Team identity: {assigned}/{len(h_final)} hitters assigned "
          f"({h_final['team_assign_source'].value_counts().to_dict()})")
    return h_final


def _team_overrides(history, target_year, volume_col, label, manual):
    """Roster moves for a target year: the depth chart's clubs, then the
    hand-written `team_assignments_<year>.json` on top (it always wins).

    Without this the team is whatever the player's last season of playing time
    implies, which is wrong for every offseason move. Needs feeds/depth.xml;
    absent that, only the manual file applies.
    """
    from pathlib import Path
    from role_feeds import depth_team_overrides
    overrides, moves = depth_team_overrides(
        history, target_year, volume_col=volume_col, manual=manual,
        alias_path=Path("rosters") / f"player_id_aliases_{target_year}.csv")
    print(f"  Team context ({label}): {len(moves)} club changes from the depth "
          f"chart, {len(manual)} manual overrides")
    if len(moves):
        print("    " + moves.head(12).to_string(index=False)
              .replace("\n", "\n    "))
        if len(moves) > 12:
            print(f"    ... {len(moves) - 12} more")
        try:
            Path("out").mkdir(exist_ok=True)
            moves.to_csv(Path("out") / f"depth_team_moves_{label}_{target_year}.csv",
                         index=False)
        except OSError:
            pass
    return overrides


def step10_apply_park_factors(h_final: pd.DataFrame, p_final: pd.DataFrame,
                               hit_df: pd.DataFrame, pit_df: pd.DataFrame,
                               target_year: int, force: bool = False
                               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply Statcast park factors to per-PA event probabilities.

    Produces a parallel set of `_park` columns alongside the existing neutral
    projections. Park factors apply BEFORE the SB calculation (since they
    change the opportunity rate); they are NOT applied to R/RBI (since the
    team_RPG factor already encodes park effects).

    For hitters: home park comes from `Pred_target_team_id` (already set by
    the R/RBI step). For pitchers: we derive it from each pitcher's most
    recent team in the history data.
    """
    print("\n" + "═" * 70)
    print("STEP 10: Apply park factors (neutral + park-adjusted output)")
    print("═" * 70)
    from park_factors import (
        apply_park_factors_to_projections,
        derive_park_adjusted_sb,
        derive_park_adjusted_summary_stats,
    )
    from pipeline_config import (
        PARK_HOME_SHARE, PARK_ROLLING_YEARS,
    )

    park_df = fetch_park_factors(target_year - 1, rolling=PARK_ROLLING_YEARS,
                                  force=force)
    if park_df is None or park_df.empty:
        print("  Park factors unavailable — skipping park adjustment")
        return h_final, p_final
    print(f"  Loaded {len(park_df)} venues; year_range={park_df['year_range'].iloc[0] if 'year_range' in park_df else '?'}")
    print(f"  Home/away share: {PARK_HOME_SHARE}/{1-PARK_HOME_SHARE} (81-81 schedule)")

    # ── Hitters ────────────────────────────────────────────────────────────
    if "Pred_target_team_id" in h_final.columns:
        h_final = apply_park_factors_to_projections(
            h_final, park_df,
            team_id_col="Pred_target_team_id",
            home_share=PARK_HOME_SHARE,
        )
        # Recompute SB on park-adjusted opportunity rate
        if "Pred_attempts_per_opp" in h_final.columns:
            h_final = derive_park_adjusted_sb(h_final)
        h_final = derive_park_adjusted_summary_stats(h_final)
        # Adjust P_R, P_RBI to use park-adjusted base if applicable —
        # we intentionally don't, per design decision (see pipeline_config).
        print(f"  Hitters: {(h_final['home_park_team_id'].notna()).sum()} with park assigned, "
              f"{(h_final['home_park_team_id'].isna()).sum()} fall back to neutral")
    else:
        print("  Hitter R/RBI step didn't run — no team_id column; skipping hitters")

    # ── Pitchers — derive target team from history ─────────────────────────
    if p_final is not None and len(p_final) > 0:
        # Uses team_context.assign_target_teams — the SAME rule the hitter side
        # uses, with volume_col="TBF" instead of "PA". The previous code here
        # was `groupby("PlayerId").agg(TeamId=("TeamId", "last"))` over a frame
        # sorted only by (PlayerId, Season), which is an unstable tie-break: a
        # pitcher traded mid-season has two rows in his final season, and which
        # one won depended on input row order rather than on where he actually
        # threw. It also wasn't TBF-weighted, so one relief appearance for a new
        # club could outrank a full season with the old one.
        from team_context import assign_target_teams

        from team_context import TEAM_OVERRIDE_PATH, load_team_overrides
        pit_assign = assign_target_teams(
            pit_df, target_year, id_col="PlayerId", volume_col="TBF",
            min_volume=25.0,
            overrides=_team_overrides(
                pit_df, target_year, "TBF", "pitchers",
                load_team_overrides(TEAM_OVERRIDE_PATH(target_year))),
        )
        p_final = p_final.merge(
            pit_assign.rename(columns={"team_id": "Pred_target_team_id",
                                       "team_abbr": "Pred_target_team_abbr",
                                       "assign_source": "team_assign_source"}),
            on="PlayerId", how="left",
        )
        # Home park follows the target team.
        p_final["Pred_home_team_id"] = p_final["Pred_target_team_id"]
        p_final = apply_park_factors_to_projections(
            p_final, park_df,
            team_id_col="Pred_home_team_id",
            home_share=PARK_HOME_SHARE,
        )
        p_final = derive_park_adjusted_summary_stats(p_final)
        print(f"  Pitchers: {(p_final['home_park_team_id'].notna()).sum()} with park assigned, "
              f"{(p_final['home_park_team_id'].isna()).sum()} fall back to neutral")

    # Summary
    print()
    if "P_HR_park" in h_final.columns:
        print(f"  Hitter mean P_HR neutral={h_final['P_HR'].mean():.4f}, "
              f"park-adj mean={h_final['P_HR_park'].mean():.4f}")
        # Coors example
        coors = h_final[h_final["home_park_team_id"] == 115]
        if len(coors):
            print(f"  Coors hitters ({len(coors)}): mean P_HR_park / P_HR ratio = "
                  f"{(coors['P_HR_park'] / coors['P_HR'].replace(0,1)).mean():.3f}, "
                  f"mean P_1B_park / P_1B = "
                  f"{(coors['P_1B_park'] / coors['P_1B'].replace(0,1)).mean():.3f}")
    return h_final, p_final


def step11_pitcher_summary_outputs(p_final: pd.DataFrame, pit_df: pd.DataFrame,
                                    target_year: int) -> pd.DataFrame:
    """Derive RA9, ERA, TBF_per_IP, and WP/PA for pitchers.

    RA9 and TBF/IP come from the projected per-PA event probabilities via
    linear weights (see pitcher_outputs.py for calibration). Both neutral
    and park-adjusted versions are produced when park columns are present.

    ERA is derived from RA9 via a role-specific ER/RA ratio:
        Starters (IP/G >= 3.5):  0.934
        Relievers (IP/G < 3.5):  0.889
    Role is determined from each pitcher's recent IP/G history. Per-pitcher
    YoY stability of individual ER/RA is r=0.15-0.28 (mostly noise), so role
    constants are the right fidelity rather than per-pitcher modeling.

    WP/PA is projected via PA-weighted shrinkage on each pitcher's history.
    """
    print("\n" + "═" * 70)
    print("STEP 11: Pitcher RA9, ERA, TBF/IP, WP/PA outputs")
    print("═" * 70)
    from pitcher_outputs import (
        compute_ra9, project_wp_per_pa, RUNS_INTERCEPT_DEFAULT,
        determine_pitcher_role, role_to_er_ra_ratio,
        ER_RA_RATIO_STARTER, ER_RA_RATIO_RELIEVER,
    )
    from pipeline_config import (
        PITCHER_WP_K_PA, PITCHER_WP_DECAY, PITCHER_WP_MAX_HISTORY_YEARS,
    )

    if p_final is None or p_final.empty:
        print("  No pitchers to process — skipping")
        return p_final

    # Classify each pitcher's role (starter vs reliever) from recent IP/G
    role_df = determine_pitcher_role(pit_df, target_year)
    p_final = p_final.merge(role_df, on="PlayerId", how="left")
    p_final["role"] = p_final["role"].fillna("reliever")
    p_final["er_ra_ratio"] = role_to_er_ra_ratio(p_final["role"])
    n_starters = (p_final["role"] == "starter").sum()
    n_relievers = (p_final["role"] == "reliever").sum()
    print(f"  Role split: {n_starters} starters (ER/RA={ER_RA_RATIO_STARTER}) "
          f"/ {n_relievers} relievers (ER/RA={ER_RA_RATIO_RELIEVER})")

    # Neutral RA9 + ERA (with role-specific ER/RA)
    ra9, era, r_per_pa, tbf_per_ip = compute_ra9(
        p_final, suffix="",
        intercept=RUNS_INTERCEPT_DEFAULT,
        er_ra_ratio=p_final["er_ra_ratio"],
    )
    p_final["R_per_PA"]    = r_per_pa
    p_final["TBF_per_IP"]  = tbf_per_ip
    p_final["RA9"]         = ra9
    p_final["ERA"]         = era
    p_final["HBP_pct"]     = p_final["P_HBP"] * 100.0

    # Park-adjusted RA9 + ERA
    if "P_K_park" in p_final.columns:
        ra9_p, era_p, r_pa_p, tbf_ip_p = compute_ra9(
            p_final, suffix="_park",
            intercept=RUNS_INTERCEPT_DEFAULT,
            er_ra_ratio=p_final["er_ra_ratio"],
        )
        p_final["R_per_PA_park"]   = r_pa_p
        p_final["TBF_per_IP_park"] = tbf_ip_p
        p_final["RA9_park"]        = ra9_p
        p_final["ERA_park"]        = era_p
        p_final["HBP_pct_park"]    = p_final["P_HBP_park"] * 100.0

    # WP/PA projection
    wp_proj = project_wp_per_pa(
        pit_df, target_year,
        k_pa=PITCHER_WP_K_PA,
        decay=PITCHER_WP_DECAY,
        max_history_years=PITCHER_WP_MAX_HISTORY_YEARS,
    )
    p_final = p_final.merge(wp_proj, on="PlayerId", how="left")
    league_wp_per_pa = wp_proj["Pred_WP_per_PA"].median() if len(wp_proj) else 0.0075
    p_final["Pred_WP_per_PA"] = p_final["Pred_WP_per_PA"].fillna(league_wp_per_pa)

    print(f"  Mean RA9: {p_final['RA9'].mean():.2f}, Mean ERA: {p_final['ERA'].mean():.2f}")
    star = p_final[p_final["role"] == "starter"]
    rel  = p_final[p_final["role"] == "reliever"]
    if len(star) and len(rel):
        print(f"  Starters: mean RA9={star['RA9'].mean():.2f}, mean ERA={star['ERA'].mean():.2f}")
        print(f"  Relievers: mean RA9={rel['RA9'].mean():.2f}, mean ERA={rel['ERA'].mean():.2f}")
    print(f"  Mean TBF/IP: {p_final['TBF_per_IP'].mean():.3f}")
    print(f"  Mean WP/PA: {p_final['Pred_WP_per_PA'].mean():.5f}")

    print(f"\n  Top 5 best by projected ERA (park-adjusted):")
    era_col = "ERA_park" if "ERA_park" in p_final.columns else "ERA"
    top_cols = ["Name", "Team", "role", "TBF_per_IP", "RA9", "ERA"]
    if "ERA_park" in p_final.columns:
        top_cols.append("ERA_park")
    top_cols.extend(["Pred_WP_per_PA", "HBP_pct"])
    top = p_final.nsmallest(5, era_col)[top_cols]
    print(top.to_string(index=False,
        float_format=lambda x: f"{x:.3f}" if isinstance(x,(int,float)) else str(x)))
    return p_final


def step12_project_splits(h_final: pd.DataFrame, p_final: pd.DataFrame,
                           target_year: int, force: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Project per-platoon-side rates (vL/vR) for hitters and pitchers.

    For hitters: vL = facing LHP, vR = facing RHP.
    For pitchers: vL = facing LHB, vR = facing RHB.

    Uses the same PA-weighted recency-decay shrinkage as the main rate models,
    applied to side-specific historical data. The resulting (vL, vR) pair is
    rescaled to anchor to the main pipeline's overall projection — ensuring
    internal consistency between the per-side projections and the season-
    level projection.

    Adds the per-side P_*_vL and P_*_vR columns plus vL_share/vR_share.
    """
    print("\n" + "═" * 70)
    print("STEP 12: Platoon-split (vL/vR) projections")
    print("═" * 70)
    from data_acquisition import fetch_split_rates, fetch_player_handedness
    from splits_model import project_splits
    from pipeline_config import SPLITS_DECAY, SPLITS_MAX_HISTORY_YEARS

    hit_splits, pit_splits = fetch_split_rates(target_year, force=force)
    if hit_splits.empty and pit_splits.empty:
        print("  No split data available — skipping")
        return h_final, p_final

    # Hitters
    if not hit_splits.empty and h_final is not None:
        h_split_proj = project_splits(
            hit_splits, target_year, h_final, group="hitting",
            decay=SPLITS_DECAY, max_history_years=SPLITS_MAX_HISTORY_YEARS,
        )
        # Drop existing columns we're about to overwrite, then merge
        cols_to_add = [c for c in h_split_proj.columns
                       if c not in h_final.columns or c == "PlayerId"]
        h_final = h_final.merge(h_split_proj[cols_to_add], on="PlayerId", how="left")
        print(f"  Hitters: {len(h_split_proj)} player projections")
        print(f"  Mean vL_share among hitters: "
              f"{h_split_proj['vL_share'].mean():.3f}")
        # Sanity: implied avg should match overall
        # Show the players this projection is ABOUT. `.head(5)` took whoever
        # sat at the top of the frame, which after the active-player bar
        # dropped to 1 PA meant five retired players (Cabrera, Cruz, Peralta,
        # Piña) and Adam Wainwright — a pitcher — fronting the hitter
        # diagnostic. All five are correctly floor-tier and get 1 PA, so
        # nothing was actually wrong, but a sanity check that displays the
        # least relevant rows in the file costs real time to rule out.
        pool = h_final.dropna(subset=["P_K_vL", "P_K_vR", "P_K"])
        if "pt_tier" in pool.columns:
            projected = pool[pool["pt_tier"].astype(str) == "projected"]
            if len(projected):
                pool = projected
        sort_col = next((c for c in ("Career_PA", "Last_PA")
                         if c in pool.columns), None)
        sample = (pool.nlargest(5, sort_col) if sort_col else pool.head(5))
        if len(sample):
            print(f"  Sanity check (implied K% vs P_K, 5 highest-volume "
                  f"projected hitters):")
            for _, r in sample.iterrows():
                imp = r["vL_share"] * r["P_K_vL"] + r["vR_share"] * r["P_K_vR"]
                print(f"    {r['Name']:25s} P_K={r['P_K']:.4f}, implied={imp:.4f}, "
                      f"vL={r['P_K_vL']:.4f}, vR={r['P_K_vR']:.4f}")

    # Pitchers
    if not pit_splits.empty and p_final is not None:
        p_split_proj = project_splits(
            pit_splits, target_year, p_final, group="pitching",
            decay=SPLITS_DECAY, max_history_years=SPLITS_MAX_HISTORY_YEARS,
        )
        cols_to_add = [c for c in p_split_proj.columns
                       if c not in p_final.columns or c == "PlayerId"]
        p_final = p_final.merge(p_split_proj[cols_to_add], on="PlayerId", how="left")
        print(f"  Pitchers: {len(p_split_proj)} player projections")
        print(f"  Mean vL_share among pitchers: "
              f"{p_split_proj['vL_share'].mean():.3f}")

    # Attach handedness for context
    all_pids = []
    if h_final is not None:
        all_pids.extend(h_final["PlayerId"].dropna().astype(int).tolist())
    if p_final is not None:
        all_pids.extend(p_final["PlayerId"].dropna().astype(int).tolist())
    if all_pids:
        hand_df = fetch_player_handedness(all_pids, force=force)
        if h_final is not None and not hand_df.empty:
            h_final = h_final.merge(
                hand_df[["PlayerId", "BatSide"]], on="PlayerId", how="left",
            )
        if p_final is not None and not hand_df.empty:
            p_final = p_final.merge(
                hand_df[["PlayerId", "PitchHand"]], on="PlayerId", how="left",
            )

    return h_final, p_final


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-year", type=int, default=TARGET_YEAR)
    parser.add_argument("--bip-dir",     type=str, default=None,
                        help="Directory containing bip_<year>.csv files "
                             "(if pre-converted from RDS).")
    parser.add_argument("--skip-2026-scrape", action="store_true",
                        help="Skip live Statcast scrape (use only what's in --bip-dir).")
    parser.add_argument("--refresh-bip", action="store_true",
                        help="Re-scrape the target_year-1 Statcast season EVEN IF "
                             "--bip-dir already has it, and write the result back "
                             "over that CSV. Use when the committed batted-ball "
                             "file is a partial season — without this, an existing "
                             "file is reused no matter what other flags are set.")
    parser.add_argument("--force",       action="store_true",
                        help="Force re-fetch of all cached data sources.")
    parser.add_argument("--output-dir",  type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target = args.target_year

    # Step 1
    hit_df, pit_df = step1_acquire_rates(target, args.force)

    # Step 1b — translate minor-league lines into synthetic MLB-equivalent
    # "prior season" rows for players with no MLB history (rookies). The
    # combined frames feed the projection; the original real-only frames feed
    # model calibration / league means so the synthetic rows can't contaminate.
    (hit_comb, pit_comb, hit_mle_bip, pit_mle_bip,
     hit_mle_ids, pit_mle_ids, hit_foreign_ids, pit_foreign_ids
     ) = step1b_inject_mle(hit_df, pit_df, target, args.force)

    # Step 2
    hit_rates, pit_rates = step2_build_rate_models(
        hit_comb, pit_comb, target, hit_fit_df=hit_df, pit_fit_df=pit_df)

    # Step 3 — load BIP
    bip_all, bip_imp_pool = step3_load_bip_data(
        target, Path(args.bip_dir) if args.bip_dir else None,
        args.skip_2026_scrape, args.force,
        refresh_bip=args.refresh_bip,
    )
    if bip_imp_pool.empty:
        print("\n[!] No BIP data available — only rate projections will be saved.")
        # Bail with rate-only output
        chadwick = fetch_chadwick_lookup(force=args.force)
        for df, name in [(hit_rates, "hitter"), (pit_rates, "pitcher")]:
            df2 = _attach_names(df, chadwick, "PlayerId")
            path = out_dir / f"{name}_rates_only_{target}.csv"
            df2.to_csv(path, index=False)
            print(f"Wrote {path}")
        return

    # Step 4 — impute
    imputed = step4_impute(bip_imp_pool)

    # Sprint speeds covering all imputation seasons (+1 for safety)
    sprint_years = sorted(set(bip_all["Season"].astype(int)))
    sprint = fetch_sprint_speeds(sprint_years, force=args.force)

    # Step 5 — train XGB on ALL real BIP data (not synthetic)
    real_bip = bip_all[~bip_all.get("_synthetic", False).astype(bool)
                       if "_synthetic" in bip_all.columns else bip_all.index ==
                       bip_all.index]
    model = step5_train_xgb(real_bip, sprint)

    # League OUT% on real recent BIPs
    league_out = _compute_league_out(
        bip_all[bip_all["Season"].isin(range(target - 3, target))])
    print(f"\n  League OUT% over recent seasons: {league_out:.4f}")

    # Step 6 — score & aggregate
    hitters_bip, pitchers_bip = step6_score_and_aggregate(
        imputed, model, sprint, target, league_out,
        debug_dir=Path(args.output_dir) / "debug"
    )

    # Step 7 — combine
    h_final, p_final = step7_combine(hit_rates, pit_rates, hitters_bip, pitchers_bip)

    # Step 7b — MLE players have no MLB batted-ball data, so step 7 fell them
    # back to the league-average BIP distribution. Override that with their
    # minor-league-translated per-BIP profile so a slugging prospect keeps his
    # power signal. The rate side (K/BB/HBP/SF) is untouched; only the
    # batted-ball mass is re-apportioned, so the 9 events still sum to 1.0.
    from mle_translations import apply_mle_bip_override
    h_final = apply_mle_bip_override(h_final, hit_mle_bip)
    p_final = apply_mle_bip_override(p_final, pit_mle_bip)

    # Step 8 — SB projection (hitters only). Uses the combined frame so a
    # rookie's translated SB/CS history seeds his steal projection.
    h_final = step8_project_sb(h_final, hit_comb, sprint, target)

    # Step 9 — R/RBI projection (hitters only). Fetches team RPG for
    # historical seasons; uses most-recent team RPG as the target-year forecast.
    # Run on real-only history (a rookie's synthetic R=RBI=0 would bias the
    # detrended rate low); rookies are filled with the league average below.
    team_rpg = fetch_team_rpg(
        sorted(set(hit_df["Season"].astype(int))),
        force=args.force,
    )
    # hit_comb, not hit_df. The real-only frames exist so synthetic rows can't
    # contaminate model CALIBRATION and league means — but team assignment is
    # roster membership, not calibration, and attaching a prospect to his
    # parent org is the entire point of the MLE rows. Passing the real-only
    # frame here silently excluded all 1,875 translated hitters from
    # assignment, which is why resolving their organizations changed nothing.
    # (step11 already uses pit_comb; steps 9 and 10 disagreed with it.)
    # Safe for the R/RBI model too: MLE rows carry R/RBI as NaN, so they are
    # excluded from league_rate and simply receive it as their baseline.
    h_final = step9_project_runs_rbi(h_final, hit_comb, team_rpg, target)
    # Fill R/RBI for MLE rookies (absent from the real R/RBI history) with the
    # league-average projected rate so downstream consumers never see NaN.
    for _col in ("P_R", "P_RBI", "Pred_R_per_PA_neutral", "Pred_RBI_per_PA_neutral"):
        if _col in h_final.columns and h_final[_col].notna().any():
            h_final[_col] = h_final[_col].fillna(h_final[_col].mean())

    # Step 10 — Park factor adjustment (both hitters and pitchers).
    # Produces _park columns alongside neutral projections.
    # Combined frames here too: this step assigns the pitcher target team (and
    # hence the home park) from history, so excluding the MLE rows left 2,560
    # translated pitchers with no team and no park.
    h_final, p_final = step10_apply_park_factors(
        h_final, p_final, hit_comb, pit_comb, target, force=args.force,
    )

    # Step 11 — Pitcher summary outputs (RA9, TBF/IP, WP/PA, HBP%).
    # Uses linear weights × per-PA probabilities; produces both neutral and
    # park-adjusted RA9. WP/PA projected via shrinkage on pitcher history.
    p_final = step11_pitcher_summary_outputs(p_final, pit_comb, target)

    # Step 12 — Per-side platoon splits (vL/vR) for daily projections.
    # Each rate metric is projected per side and anchored back to the main
    # projection. Also fetches each player's handedness for downstream use.
    h_final, p_final = step12_project_splits(h_final, p_final, target, args.force)

    # Flag minor-league-translated players so downstream consumers can treat
    # them as low-confidence, MLE-derived baselines.
    # "Foreign" = an NPB / KBO / CPBL translation (a pro, not a prospect).
    for fin, mle_ids, pros in ((h_final, hit_mle_ids, hit_foreign_ids),
                               (p_final, pit_mle_ids, pit_foreign_ids)):
        fin["mle_source"] = np.where(
            fin["PlayerId"].isin(pros), fin["PlayerId"].map(pros),
            np.where(fin["PlayerId"].isin(mle_ids), "MiLB", ""))
    if hit_mle_ids or pit_mle_ids:
        print(f"\n  MLE baselines in output: {len(hit_mle_ids)} hitters, "
              f"{len(pit_mle_ids)} pitchers")

    # Step 13 — Playing-time tier + the 1 PA / 1 IP floor.
    #
    # The projection set now spans a whole organization, so being in the output
    # is no longer a claim of playing time. Every player gets a `pt_tier`, and
    # anyone who does not project for real playing time gets Proj_PA = 1 /
    # Proj_IP = 1 rather than 0 or NaN. There is no playing-time MODEL yet, so
    # `projected`-tier players carry NaN volume marked "unmodeled" — a
    # plausible-looking guess there would make every downstream total quietly
    # wrong, where a NaN fails loudly at the point of use.
    # Step 12b — Fielding history.
    #
    # Fetched here so a pipeline run exercises it, and written out so the
    # response shape is INSPECTABLE: the fetch was written against the
    # documented statsapi shape but could not be tested from the dev sandbox,
    # where statsapi is unreachable. Dumping the frame to out/ means the first
    # real run validates it.
    #
    # Deliberately non-fatal. Fielding is additive to the projection, so a
    # blocked or changed endpoint should cost the fielding categories and
    # nothing else — unlike the rate fetch, which raises.
    print("\n" + "═" * 70)
    print("STEP 12b: Fielding history (positions + defensive counting stats)")
    print("═" * 70)
    # Initialised here, not inside the try: step 13b reads it for primary
    # position, and a failed fetch would otherwise leave the name undefined.
    fld = None
    try:
        from data_acquisition import fetch_fielding_data

        fld = fetch_fielding_data(target, force=args.force)
        if fld.empty:
            print("  no fielding data — the fielding categories will fall back "
                  "to position baselines only")
        else:
            print(f"  {len(fld):,} (player, season, position) rows, "
                  f"seasons {sorted(fld['Season'].unique())}")
            pos_counts = fld["Pos"].value_counts()
            print(f"  positions seen: {pos_counts.to_dict()}")
            nonzero = (pd.to_numeric(fld['Innings'], errors='coerce')
                       .fillna(0) > 0).sum()
            print(f"  rows with innings > 0: {nonzero:,} / {len(fld):,}")
            for c in ("PO", "A", "E", "DP", "Chances", "CS"):
                if c in fld.columns:
                    print(f"    {c:<8} total {pd.to_numeric(fld[c], errors='coerce').fillna(0).sum():>10,.0f}")
            fpath = out_dir / f"fielding_history_{target}.csv"
            fld.to_csv(fpath, index=False)
            print(f"  wrote {fpath} (for response-shape validation)")
    except Exception as e:
        print(f"  fielding fetch FAILED ({type(e).__name__}: {e}) — "
              f"continuing without it")

    print("\n" + "═" * 70)
    print("STEP 13: Playing-time tiers (1 PA / 1 IP floor for depth players)")
    print("═" * 70)
    from playing_time import apply_playing_time, classify_tier, tier_report

    h_tiers = classify_tier(hit_df, target, volume_col="PA",
                            mle_ids=set(hit_mle_ids))
    p_tiers = classify_tier(pit_df, target, volume_col="TBF",
                            mle_ids=set(pit_mle_ids))
    h_final = apply_playing_time(h_final, h_tiers, role="hitter")
    p_final = apply_playing_time(p_final, p_tiers, role="pitcher")
    print(" hitters:"); print(tier_report(h_final, role="hitter"))
    print(" pitchers:"); print(tier_report(p_final, role="pitcher"))

    # ── Step 13b — the baseline playing-time model ──────────────────────────
    # Replaces the `unmodeled` placeholder with a real allocation. Everything
    # it decides is a DEFAULT: roles, start dates and availability are all
    # overridable per player from rosters/player_roles_{hitters,pitchers}_*.csv.
    print("\n" + "═" * 70)
    print("STEP 13b: Baseline playing-time model (roles → PA / IP)")
    print("═" * 70)
    from playing_time_model import playing_time_report, project_playing_time
    from team_context import TEAM_OVERRIDE_PATH, load_roster_reserves

    reserves = load_roster_reserves(TEAM_OVERRIDE_PATH(target))
    # Position comes from the fielding history, which is what finally lets a
    # catcher be given a catcher's workload instead of a 630-PA regular's.
    for _kind in ("hitter", "pitcher"):
        _df = h_final if _kind == "hitter" else p_final
        try:
            _out, _diag, _stats = project_playing_time(
                _df, _kind, target_year=target, fielding=fld,
                reserves=reserves,
            )
            print(playing_time_report(_out, _diag, _stats, _kind))
            if _kind == "hitter":
                h_final = _out
            else:
                p_final = _out
        except Exception as e:
            # A failure here must not cost the whole rebuild: the tier columns
            # are already set, so the output stays valid with Proj_* unmodeled.
            print(f"  playing-time model FAILED for {_kind}s "
                  f"({type(e).__name__}: {e}) — leaving tiers unmodeled")
            # The one-line message above cost a whole workflow run to
            # diagnose ("boolean value of NA is ambiguous", no location). Say
            # WHERE, and what the frame looked like.
            import traceback
            traceback.print_exc()
            _odd = {c: str(t) for c, t in _df.dtypes.items()
                    if str(t) not in ("float64", "int64", "object", "bool")}
            print(f"  frame: {len(_df)} rows; non-default dtypes: {_odd}")

    # Step 13c — reconcile the two sides onto one league.
    #
    # Must come after the playing-time model: the league aggregate is a
    # volume-weighted quantity, and until Proj_PA and Proj_IP exist there is
    # nothing to weight it by. Every per-PA family is rescaled together, so
    # the park-adjusted and platoon-split vectors stay consistent with the
    # neutral one.
    print("\n" + "═" * 70)
    print("STEP 13c: League reconciliation (offense and defense are one league)")
    print("═" * 70)
    try:
        from league_reconcile import reconcile_league, reconcile_report
        h_final, p_final, _rec = reconcile_league(h_final, p_final)
        print(reconcile_report(_rec))
        if _rec.get("applied"):
            # The pitcher summary outputs are functions of the event vector,
            # so they are stale the moment it moves. Recompute rather than
            # ship an RA9 that disagrees with the probabilities beside it.
            from pitcher_outputs import compute_ra9, RUNS_INTERCEPT_DEFAULT
            _ratio = p_final.get("er_ra_ratio")
            for _sfx in ("", "_park"):
                if f"P_K{_sfx}" not in p_final.columns:
                    continue
                _ra9, _era, _rpa, _tbf = compute_ra9(
                    p_final, suffix=_sfx,
                    intercept=RUNS_INTERCEPT_DEFAULT,
                    er_ra_ratio=_ratio if _ratio is not None else 1.0,
                )
                p_final[f"R_per_PA{_sfx}"]   = _rpa
                p_final[f"TBF_per_IP{_sfx}"] = _tbf
                p_final[f"RA9{_sfx}"]        = _ra9
                p_final[f"ERA{_sfx}"]        = _era
                if f"P_HBP{_sfx}" in p_final.columns:
                    p_final[f"HBP_pct{_sfx}"] = p_final[f"P_HBP{_sfx}"] * 100.0
            print(f"\n  recomputed pitcher RA9 / ERA / R_per_PA / TBF_per_IP "
                  f"from the reconciled events — league RA9 "
                  f"{p_final['RA9'].mean():.2f}")
    except Exception as e:
        # Same posture as the playing-time step: a failure here leaves the
        # output valid but unreconciled, and says so loudly.
        print(f"  league reconciliation FAILED "
              f"({type(e).__name__}: {e}) — the two sides remain unreconciled")

    # Names
    chadwick = fetch_chadwick_lookup(force=args.force)
    h_final = _attach_names(h_final, chadwick, "PlayerId")
    p_final = _attach_names(p_final, chadwick, "PlayerId")

    # Format & save
    h_out = _format_output(h_final).sort_values("P_HR", ascending=False)
    p_out = _format_output(p_final).sort_values("P_K", ascending=False)

    hpath = out_dir / f"hitter_pa_projections_{target}.csv"
    ppath = out_dir / f"pitcher_pa_projections_{target}.csv"
    h_out.to_csv(hpath, index=False)
    p_out.to_csv(ppath, index=False)
    print(f"\nWrote {hpath} ({len(h_out)} hitters)")
    print(f"Wrote {ppath} ({len(p_out)} pitchers)")

    # Quick summary
    print("\n── Summary: top 10 hitters by P_HR ──")
    print(h_out.head(10)[["Name", "Team", "Last_PA",
                          "P_K", "P_BB", "P_HR", "P_BIPOut"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n── Summary: top 10 pitchers by P_K ──")
    print(p_out.head(10)[["Name", "Team", "Last_PA",
                          "P_K", "P_BB", "P_HR", "P_BIPOut"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
