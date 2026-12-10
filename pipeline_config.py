"""
pipeline_config.py
==================
Central configuration for the PA projection pipeline.

Edit TARGET_YEAR here (or pass via CLI) to project a different season.
Everything else is tuned but reasonable to override if you want to experiment.
"""

from pathlib import Path

# ── Target year and historical scope ─────────────────────────────────────────
TARGET_YEAR = 2027
# Years of FanGraphs-style discipline data to pull from statsapi for K%/BB%.
# Going back further increases training signal but adds older noise.
RATE_HIST_START = 2022

# ── Filesystem layout ────────────────────────────────────────────────────────
# All intermediate artifacts go in CACHE_DIR. Re-runs reuse cached fetches
# unless you delete them. Final outputs land in OUTPUT_DIR.
CACHE_DIR  = Path("./cache")
OUTPUT_DIR = Path("./out")

# Pre-existing user inputs. Both 2024 and 2025 are full-season RDS files;
# CSV equivalents (post-BIP-filter) live here if you ran the conversion step.
# If the .csv exists it is preferred over the .rds; the run_pipeline script
# handles the conversion when only .rds is present.
INPUT_BIP_FILES = {
    2024: Path("./inputs/all_2024.rds"),
    2025: Path("./inputs/all_2025.rds"),
}
# Historical pre-2020 data for training the BIP-outcome XGBoost on a large
# stable sample. Multi-season RDS already containing a Season column.
INPUT_HISTORICAL = Path("./bip_historical.csv")

# ── Rate-model thresholds ────────────────────────────────────────────────────
RATE_MIN_PA_TRAIN  = 50   # PA threshold to enter K%/BB% training panel

# Who gets a projection AT ALL. These used to be 25 PA / 2 years, which quietly
# dropped three populations the season engine needs — and that MLE did not
# rescue, because MLE only ADDS players with no MLB history at all:
#
#   * September callups — 12 MLB PA last season is below a 25-PA gate
#   * 4A players — last MLB action 3+ years ago, in AAA since
#   * long-term injured — two lost seasons pushes them outside the lookback
#
# All three have SOME MLB history, so `existing_ids` made MLE skip them while
# the gate dropped them: they fell through both. Widening to 1 PA / 4 years
# means "everyone we have any evidence for gets a row", and the thin-evidence
# players are then correctly regressed almost all the way to the league mean by
# the existing shrinkage machinery — a 12-PA sample carries almost no weight
# against RATE_SHRINK_K_HITTER = 100.
#
# Being in the output is NOT a claim of playing time. That is what the
# playing-time tier below is for: these players are marked `floor` and carry
# Proj_PA = 1, so they never move a team aggregate or a league total.
RATE_MIN_PA_ACTIVE = 1    # PA threshold to be projected for the target year
RATE_ACTIVE_LOOKBACK = 4  # Active = appeared within this many years before TARGET

# ── Playing time ─────────────────────────────────────────────────────────────
# There is no playing-time MODEL yet (see README_projection_engine.md). What
# exists is the plumbing plus one rule: a player who does not project for real
# playing time still gets a row, with a floor of 1 PA (hitters) / 1 IP
# (pitchers) rather than 0 or NaN.
#
# Why a floor of 1 and not 0:
#   * 0 makes every rate-times-volume product 0, so the player silently
#     vanishes from any total while still occupying a row — the worst of both
#     worlds.
#   * NaN propagates through sums and breaks aggregates.
#   * 1 keeps the player present, ranked, and joinable, contributes a
#     rounding error to team and league totals, and reads unambiguously as
#     "replacement-level placeholder" to anyone scanning the column.
#
# The tier is currently decided by evidence (did the player clear the OLD
# 25-PA / 2-year gate?), because without a playing-time model there is nothing
# better to decide it with. When that model lands it owns the tier, and this
# threshold reverts to being a pure data-quality note. See
# `playing_time.classify_tier`.
PT_FLOOR_PA          = 1.0   # hitters with no projected playing time
PT_FLOOR_IP          = 1.0   # pitchers with no projected playing time
PT_PROJECTED_MIN_PA  = 25    # evidence bar for the "projected" tier
PT_PROJECTED_LOOKBACK = 2    # ...within this many years of TARGET

# ── Minor-league translations (MLE) for no-MLB-history players ────────────────
# The rate/BIP models only project players with prior MLB data — a debut rookie
# has none, so they are dropped entirely (build_inference_panel's `len(prior)==0`
# gate). To give those players a credible baseline we translate their most-recent
# minor-league line into a Major-League-Equivalent (MLE) "prior season" row and
# feed it through the SAME shrinkage/decay machinery as everyone else.
#
# MLE_ENABLE toggles the whole feature. When on, run_pipeline loads a minors
# feed (RotoWire minors tables), translates each hitter/pitcher line per the
# per-level, per-stat factors below, links the RotoWire id to an MLBAM id via
# the Chadwick lookup, and injects a synthetic prior row for any player NOT
# already present in the statsapi history. Every injected player is flagged
# with mle_source in the output so downstream consumers can treat them as
# low-confidence.
MLE_ENABLE          = True
# Levels to translate, highest signal first. Full-organization depth needs the
# lower levels too — a season engine that projects "the whole org" cannot stop
# at AA. The lower levels carry progressively less credibility (see
# MLE_PA_CREDIBILITY), so including them adds coverage without letting a
# Single-A line masquerade as a real MLB forecast.
MLE_LEVELS          = ("AAA", "AA", "A+", "A")
MLE_SEASON_OFFSET   = 1               # inject as (target_year - offset) season row

# Per-level, per-component multipliers applied to a player's observed minor-
# league RATE (per PA for hitters, per TBF for pitchers) to estimate the MLB
# equivalent. These are published-consensus starting points (Davenport / Szymborski
# style component MLEs, adjusted for the modern AAA offensive environment) and are
# meant to be TUNED once you can validate against players who graduated. Values
# > 1.0 mean the event gets MORE frequent in MLB, < 1.0 LESS frequent.
#
# Hitters (from the batter's perspective):
#   K%   rises going up a level (better pitching) → factor > 1
#   BB%  falls slightly (fewer free passes) → factor < 1
#   HR / 2B / 3B / BABIP all regress down (better defense + pitching) → < 1
#   SB attempt rate roughly holds
#
# AAA and AA are published-consensus values. A+ and A extend the ladder by
# continuing its own spacing — they are EXTRAPOLATIONS, not published figures,
# and are the least trustworthy numbers in this file. They exist so a low-level
# prospect gets a differentiated baseline rather than a league-average one; the
# credibility discount below is what keeps them from being taken too seriously.
# Validate all four levels against players who graduated before tuning.
MLE_HITTER_FACTORS = {
    "AAA": {"K%": 1.20, "BB%": 0.92, "HR": 0.80, "2B": 0.90, "3B": 0.85,
            "BABIP": 0.95, "SB": 0.90},
    "AA":  {"K%": 1.28, "BB%": 0.88, "HR": 0.70, "2B": 0.85, "3B": 0.80,
            "BABIP": 0.93, "SB": 0.85},
    "A+":  {"K%": 1.36, "BB%": 0.84, "HR": 0.60, "2B": 0.80, "3B": 0.75,
            "BABIP": 0.91, "SB": 0.80},
    "A":   {"K%": 1.45, "BB%": 0.80, "HR": 0.52, "2B": 0.75, "3B": 0.70,
            "BABIP": 0.89, "SB": 0.75},
}
# Pitchers (events the pitcher ALLOWS, per TBF):
#   K%   allowed falls in MLB (hitters harder to miss) → factor < 1
#   BB%  allowed rises (better plate discipline against them) → > 1
#   HR   allowed rises → > 1
MLE_PITCHER_FACTORS = {
    "AAA": {"K%": 0.85, "BB%": 1.08, "HR": 1.15, "BABIP": 1.02},
    "AA":  {"K%": 0.78, "BB%": 1.12, "HR": 1.25, "BABIP": 1.03},
    "A+":  {"K%": 0.72, "BB%": 1.17, "HR": 1.38, "BABIP": 1.04},
    "A":   {"K%": 0.66, "BB%": 1.22, "HR": 1.50, "BABIP": 1.05},
}

# Credibility discount: a full minor-league season is NOT worth a full MLB
# season of evidence. We deflate the plate-appearance (hitter) / batters-faced
# (pitcher) count carried by the synthetic row so the shrinkage machinery pulls
# these players harder toward the league mean. AAA carries more weight than AA.
# A+ and A fall off steeply on purpose: a Single-A line says very little about
# MLB performance, so the synthetic row carries only ~12% of its PA and the
# shrinkage machinery pulls the player almost all the way to the league mean.
# That is the intended outcome — these players exist in the output for
# organizational completeness, not because we claim to know their MLB rates.
MLE_PA_CREDIBILITY = {"AAA": 0.55, "AA": 0.35, "A+": 0.20, "A": 0.12}

# ── Foreign professional leagues (NPB / KBO / CPBL) ────────────────────────────
# Players who come over from Japan, Korea or Taiwan have no MLB history AND no
# minor-league line in statsapi, so MLE could not see them at all (Teruaki Sato,
# Hiromi Itoh: no baseline, no row in the output). They are translated through
# the SAME machinery as a minor leaguer, from a supplied stat file
# (minors_inputs/foreign_<season>.csv, see data_acquisition.load_foreign_feed),
# with a level of their own. The levels sit ABOVE Triple-A in credibility: these
# are established professionals, not prospects.
#
# THE NUMBERS BELOW ARE ASSUMPTIONS, in the same sense as the A+/A rows above:
# starting points from the usual translation lore (NPB plays a touch below MLB
# with a similar run environment; KBO scores a lot more and its pitching is
# weaker; CPBL is the weakest of the three). They are not fitted to the players
# who actually crossed over — do that once enough have.
#
# "FGMLE" is not a league. It is a line that is ALREADY an MLB-equivalent
# projection (a FanGraphs export row) used as the baseline for a player who has
# no stat file yet: identity factors, middling credibility.
FOREIGN_LEVELS = ("NPB", "KBO", "CPBL", "FGMLE")
MLE_HITTER_FACTORS.update({
    "NPB":   {"K%": 1.10, "BB%": 0.95, "HR": 0.85, "2B": 0.92, "3B": 0.85,
              "BABIP": 0.94, "SB": 0.90},
    "KBO":   {"K%": 1.12, "BB%": 0.92, "HR": 0.72, "2B": 0.88, "3B": 0.80,
              "BABIP": 0.91, "SB": 0.85},
    "CPBL":  {"K%": 1.25, "BB%": 0.88, "HR": 0.65, "2B": 0.82, "3B": 0.75,
              "BABIP": 0.89, "SB": 0.80},
    "FGMLE": {"K%": 1.0, "BB%": 1.0, "HR": 1.0, "2B": 1.0, "3B": 1.0,
              "BABIP": 1.0, "SB": 1.0},
})
MLE_PITCHER_FACTORS.update({
    "NPB":   {"K%": 0.90, "BB%": 1.05, "HR": 1.12, "BABIP": 1.02},
    "KBO":   {"K%": 0.82, "BB%": 1.10, "HR": 1.28, "BABIP": 1.04},
    "CPBL":  {"K%": 0.74, "BB%": 1.15, "HR": 1.40, "BABIP": 1.05},
    "FGMLE": {"K%": 1.0, "BB%": 1.0, "HR": 1.0, "BABIP": 1.0},
})
MLE_PA_CREDIBILITY.update({"NPB": 0.60, "KBO": 0.45, "CPBL": 0.30,
                           "FGMLE": 0.50})
FOREIGN_LOCAL_FEED = Path("./minors_inputs/foreign_<season>.csv")

# Shrinkage applied to the TRANSLATED rates themselves, in effective-PA space.
#
# The credibility discount above deflates the PA the synthetic row carries, and
# the comment there says the point is to let "the shrinkage machinery pull these
# players harder toward the league mean". That was true of the count columns and
# FALSE of everything else: the per-BIP profile was handed downstream as a
# finished distribution, and the explicit K%/BB% columns as finished rates, so
# neither ever met the machinery.
#
# The first run with a populated minor-league feed showed what that costs. A
# prospect with a handful of PA produced rates straight off that sample:
#
#   Carter Garate (Round Rock, 2.3 effective PA)   P_HR = 0.283
#   Ben Hansen    (Midland,    tiny TBF)           RA9  = -0.815, ERA = -0.761
#
# 0.283 is 170 home runs per 600 PA, and a negative ERA is not a physical
# quantity at all. The pitcher side goes negative because the linear-weights
# runs mapping carries a -0.047 intercept and a -0.03 weight on P_K, so an
# extreme K% with near-zero hits lands below zero — pitcher_outputs.py says in
# so many words that the mapping "assumes the per-PA probabilities fed in are
# unbiased" and "is not a correction layer for upstream bias".
#
# So shrink at the translation site, where the credibility is known, toward the
# league prior with weight
#
#     w = pa_eff / (pa_eff + MLE_SHRINK_PA),    pa_eff = observed PA x cred
#
# which makes the row rates, the per-BIP profile and the count columns all tell
# the same story. Magnitudes:
#
#   500 AAA PA  -> pa_eff 275 -> w 0.58   most of the player's own signal kept
#     4 AAA PA  -> pa_eff 2.2 -> w 0.01   essentially the league prior
#   500 A   PA  -> pa_eff  60 -> w 0.23   a Single-A line stays a whisper
#
# ~200 PA is roughly where per-PA HR rate stabilizes for a real MLB sample, and
# a translated sample deserves no more confidence than that. Tune against
# players who graduated, alongside MLE_HITTER_FACTORS.
MLE_SHRINK_PA  = 200.0
MLE_SHRINK_TBF = 250.0

# League per-BIP outcome distribution — the prior the profiles above shrink
# toward. These are the REAL shares measured off bip_inputs/ (the same ground
# truth scripts/verify_refresh.py checks the projections against), not
# remembered league rates. Re-derive from that file if the source data moves;
# it is normalized on use, so it does not have to sum to exactly 1.
LEAGUE_BIP_PROFILE = {
    "out":       0.6818,
    "single":    0.2077,
    "double":    0.0620,
    "triple":    0.0052,
    "home_run":  0.0432,
}

# Default age for a translated player when the Chadwick lookup has no birth year
# (prospects skew young; this only affects display + the unused ML rate path).
MLE_DEFAULT_AGE     = 24

# Local fallback feed used when the live RotoWire fetch is blocked (as it is in
# the hosted web sandbox). Point MLE at a JSON export with the same shape as the
# live endpoint: {level: {"hitters": [...], "pitchers": [...]}}.
MLE_LOCAL_FEED      = Path("./minors_inputs/minors_<season>.json")

# Bayesian shrinkage prior weights (PA-equivalent) for each rate.
# Note: K% and BB% no longer use these — they use the simpler PA-weighted
# recency-decay projection (RATE_DECAY_*, RATE_SHRINK_K_*) below. SHRINK_K
# is retained because the per-(player, season) panel features still use
# shrunk historical rates for the BIP imputation step.
SHRINK_K = {
    "K%":   60,
    "BB%":  60,
    "HBP%": 80,  # rarer events get a stronger prior
    "SF%":  80,
}

# Pitcher equivalents (TBF-equivalent units)
SHRINK_K_PITCHER = {
    "K%":   60,
    "BB%":  60,
    "HBP%": 80,
    "SF%":  120,
}

# ── K% / BB% rate model parameters ───────────────────────────────────────────
# The pipeline projects K% and BB% via PA-weighted recency-decay shrinkage:
#
#     weighted = Σ (decay^years_back × PA_t × rate_t) / Σ (decay^years_back × PA_t)
#     pred     = (n_eff × weighted + prior_k × league_mean) / (n_eff + prior_k)
#
# Two refinements from the original spec address a residual problem where
# elite walkers (Judge in particular) were still projected too low:
#
#   1. RATE_MAX_HISTORY_YEARS limits the per-player window to N seasons.
#      The original config used all available history (~9 years for older
#      players). A player like Aaron Judge developed into an elite walker
#      around 2022-23 (BB% jumped from ~13% to 18%+), and his 2018-21
#      developmental years were dragging the projection down. Capping at
#      5 years keeps his recent skill-level visible.
#
#   2. RATE_SHRINK_K is lowered substantially (200 → 100 for hitters,
#      200 → 150 for pitchers). With a smaller window, players have less
#      effective sample size, but we also have more confidence that the
#      remaining data reflects current skill — so we shrink less to mean.
#
# Walk-forward validation 2024-2026 (combined):
#   Old (window=∞, k=200): hitter avg wMAE ≈ 0.0207, Q5 BB% bias = -0.028
#   New (window=5,  k=100): hitter avg wMAE ≈ 0.0208, Q5 BB% bias = -0.027
#
# MAE is essentially unchanged; the change is meaningful for individual
# elite-walker projections:
#   Judge BB%:      0.161 → 0.175  (real 0.184)  improvement: +1.4 pp
#   Schwarber BB%: 0.143 → 0.149  (real 0.151)  improvement: +0.6 pp
#   Soto BB%:      0.176 → 0.176  (real 0.175)  unchanged
RATE_DECAY               = 0.85   # Per-year decay on player history (0.85 → 15%/year)
RATE_MAX_HISTORY_YEARS   = 5      # Per-player history window (None = all)
RATE_SHRINK_K_HITTER     = 100    # PA-equivalent shrinkage prior strength (hitters)
RATE_SHRINK_K_PITCHER    = 150    # TBF-equivalent shrinkage prior strength

# ── BIP imputation parameters ───────────────────────────────────────────────
# TARGET_N — the per-player-season row count after imputation. Real BIPs are
# kept as-is and synthetic rows are added to reach this target. Higher values
# stabilize small-sample players but compress real player-to-player skill
# differences (the "regression to mean" effect).
#
# Empirical tuning on 2025 BIP data (see experiment_target_n.py) compared
# TARGET_N ∈ {50, 100, 150, 200, 250, 300, 400, 500} for hitters via 50/50
# split-half ground-truth tests. Results:
#
#   TARGET_N | HR spread retained | HR MAE  | HR bias
#   ---------|--------------------|---------|---------
#       100  |       94.0%        | 0.00696 | +0.0004
#   *   150  |       93.3%        | 0.00708 | +0.0005
#       200  |       84.3%        | 0.00707 | +0.0002
#       300  |       69.4%        | 0.00783 | -0.0004
#       400  |       64.8%        | 0.00829 | -0.0006   ← was over-regressing
#       500  |       59.4%        | 0.00811 | -0.0009
#
# TARGET_N=150 retains 93%+ of real cross-hitter spread on every event with
# near-zero bias and competitive MAE. Going below 150 yields marginally
# better spread retention but adds variance noise for the smallest-sample
# players. 150 is the sweet spot.
#
# Pitchers stay at 400 per user preference — their imputation behavior is
# different (more pitchers face fewer batters, so they need more padding;
# they also have less true year-to-year stability in batted-ball results).
IMP_TARGET_N_BATTER     = 150    # Empirically tuned — preserves elite skill
IMP_TARGET_N_PITCHER    = 400    # Match R script default
IMP_MIN_OBS_BATTER      = 25
IMP_MIN_OBS_PITCHER     = 200
IMP_HIST_DECAY          = 0.6    # Population prior decay/season
IMP_HIST_MAX_LOOKBACK   = 2
IMP_PLAYER_HIST_DECAY   = 0.1    # Player history decay/season — fast fade
IMP_PLAYER_MAX_LOOKBACK = 2

# Backwards-compatibility alias (legacy single-value entry point — should
# not be referenced in new code; use the role-specific values above).
IMP_TARGET_N            = IMP_TARGET_N_BATTER

# Continuous variables modeled as multivariate normal per player-season.
BIP_CONT_VARS = ["launch_speed", "launch_angle", "adjusted_angle"]

# Sane physical bounds for the multivariate normal samples.
BIP_BOUNDS = {
    "launch_speed":   (40,  120),
    "launch_angle":   (-90, 90),
    "adjusted_angle": (-90, 90),
}

# How synthetic batted balls are drawn for players short of TARGET_N.
#
#   "bootstrap"  resample real (launch_speed, launch_angle, adjusted_angle)
#                observations from a three-pool mixture — the player's
#                current season, his decay-weighted history, and the season
#                population — with the mixture probabilities set to the same
#                blend weights the Gaussian path used as moment weights.
#   "gaussian"   the legacy path: one multivariate normal per player-season,
#                matched to the blended mean and covariance.
#
# The Gaussian is moment-correct and shape-wrong, and outcome is a sharply
# non-linear function of (launch_speed, launch_angle), so being shape-wrong
# biases the scored outcome. Measured against the real 2024-26 batted balls
# in bip_inputs/, a Gaussian matched to the league's own mean and covariance
# holds 51% of the real mass in the gap band (EV >= 95, LA 8-20) and 64% in
# the barrel band (EV >= 98, LA 24-33): total variation distance 0.255.
#
# Scored through the classifier, the synthetic rows it produced came out at
# 1.083x real on doubles, 0.855x on triples, 1.064x on home runs and 0.963x
# on singles — and 75% of the scored pool is synthetic. See
# tests/test_bip_imputation_shape.py.
IMP_SAMPLER = "bootstrap"

# ── XGBoost (BIP-outcome) parameters ─────────────────────────────────────────
# These mirror the R script (xgb_grid with caret) but use direct xgboost
# to skip caret's CV overhead. The grid is small and fixed for reproducibility.
# Cap on the training rows handed to the BIP classifier. The sample is
# stratified, so a cap costs every class the same FRACTION of its rows — and
# the classes that cannot afford it are the rare ones. Triples are 0.53% of
# batted balls, so a 100k cap on a 304k pool was training the triple class on
# ~530 examples rather than ~1,630, and it showed up as exactly the bias we
# were chasing. Measured on a held-out fifth of the real 2024-26 batted balls
# (mean predicted probability / actual rate, so 1.000 is unbiased):
#
#     cap        logloss     double    triple
#     100,000    0.43684     0.990     0.971
#     200,000    0.43248     0.997     0.991
#     none       0.43160     1.001     1.004
#
# Both log-loss and the rare-class calibration improve monotonically, and the
# cost is 6s of training. None means "use the whole pool"; the cap mechanism
# is kept for anyone who needs to bound training time on a much larger pool.
XGB_SAMPLE_SIZE = None
XGB_PARAMS = dict(
    objective="multi:softprob",
    learning_rate=0.1,
    max_depth=6,
    n_estimators=200,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    gamma=0,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)

# Outcome classes the XGBoost predicts (single / double / triple / home_run / out)
BIP_OUTCOMES = ["out", "single", "double", "triple", "home_run"]

# The nine per-PA events. They partition a plate appearance, so they sum to
# exactly 1 for every player.
PROB_EVENTS = ["P_K", "P_BB", "P_HBP", "P_SF", "P_HR", "P_3B", "P_2B", "P_1B",
               "P_BIPOut"]

# ── League reconciliation ────────────────────────────────────────────────────
# Share of the reconciled league event vector taken from the HITTER side, per
# event; the rest comes from the pitchers. See league_reconcile.py.
#
# These are not one number because the two sides are not equally good at the
# same things, and for five of the nine events we can MEASURE which is
# better. The batted-ball events have ground truth in bip_inputs/, and both
# sides are describing the same batted balls:
#
#     per BIP     real     hitters         pitchers
#     1B       0.20916   1.003x           0.989x
#     2B       0.06168   1.000x           0.991x
#     3B       0.00538   1.002x           0.918x
#     HR       0.04466   0.996x           0.985x
#     TB/BIP   0.52729   1.000x           0.986x
#     mean |error|       0.25%            2.89%
#
# The hitter side is an order of magnitude closer, and that is not an
# accident of this run — it is what the rest of the pipeline already assumes.
# Pitcher batted-ball profiles are less stable year to year, so they are
# deliberately regressed harder (OUT_ADAPTIVE_K_PITCHER 400 against 200 for
# hitters) and imputed more heavily (IMP_TARGET_N_PITCHER 400 against 150).
# Blending those two 50/50 would throw away the better estimate.
#
# It is not 1.0 because pitchers do have real batted-ball skill — that is why
# the pipeline models it at all — so a tenth of the weight stays with them.
#
# K / BB / HBP / SF get 0.5, honestly: there is no ground truth in the repo
# for them, the two sides disagree in OPPOSITE directions, and against the
# soft league reference each is wrong on the one the other gets right.
#
#     event   hitters   pitchers   midpoint   real (approx)
#     K/PA     0.2202     0.2288     0.2245      0.223
#     BB/PA    0.0861     0.0829     0.0845      0.084
#
# Do not tune these to move league R/G. The intercept in pitcher_outputs is
# not that dial either. If the reconciled league lands at the wrong LEVEL,
# both sides are wrong and the cause is upstream, in the rate models and the
# batted-ball pool. These weights only decide how a DISAGREEMENT is split.
LEAGUE_HITTER_WEIGHT = {
    # measured: the hitter side carries the batted-ball evidence
    "P_1B":     0.90,
    "P_2B":     0.90,
    "P_3B":     0.90,
    "P_HR":     0.90,
    "P_BIPOut": 0.90,
    # no ground truth available; split the difference
    "P_K":      0.50,
    "P_BB":     0.50,
    "P_HBP":    0.50,
    "P_SF":     0.50,
}

# Rescaling the events then renormalizing each player back to 1.0 pulls the
# league aggregate slightly off target, so it iterates. Four passes puts the
# residual below 1e-6, far under anything that matters.
LEAGUE_RECONCILE_PASSES = 4

# ── Season-weighting for the per-player aggregation step ─────────────────────
# These are the LEGACY fixed weights — kept for backwards compatibility but
# overridden by adaptive weights when launch-profile meta is available.
# Adjust if you trust 2026 more or less. Weights are normalized per player to
# handle missing seasons.
SEASON_WEIGHTS_FROM_TARGET = {
    -1: 0.65,   # Most recent (target - 1)
    -2: 0.30,   # 2 years before target
    -3: 0.05,   # 3 years before target
}

# ── Adaptive season-weighting parameters ─────────────────────────────────────
# These drive the smart per-player weight assignment that replaces the fixed
# SEASON_WEIGHTS_FROM_TARGET when launch-profile data is available.
#
# K_RELIABILITY: Bayesian shrinkage constant — when n_bip = K, the season
#   gets half its theoretical max weight. Empirically tuned to ~280 via
#   experiment_adaptive_weights.py (predicts 2025-second-half from
#   2025-first-half + 2024 data).
# RECENCY_DECAY: per-years-back multiplier on top of reliability. Encodes
#   the prior preference for recent data; combines multiplicatively with the
#   reliability-based weight.
# DIVERGENCE_THRESHOLD: Hotelling T² above which we start boosting the most
#   recent season's weight. T²≈5 corresponds to a "moderately different"
#   launch profile (loose 95% CI threshold for ~100-BIP samples).
# DIVERGENCE_MAX_BOOST: cap on the proportional boost — even with extreme
#   divergence, we don't let any season dominate.
ADAPTIVE_K_RELIABILITY     = 280.0
ADAPTIVE_RECENCY_DECAY     = {1: 1.00, 2: 0.70, 3: 0.30}
ADAPTIVE_DIV_THRESHOLD     = 5.0
ADAPTIVE_DIV_MAX_BOOST     = 0.20

# Regression to the mean on per-BIP OUT rate (BABIP).
#
# We use a SAMPLE-SIZE-ADAPTIVE pull, applied once per player after combining
# their multi-season BIP-out estimate. The pull strength is:
#
#     pull(N) = K / (N + K)
#
# where N is the player's total real BIP count across the seasons used (up to
# 3 prior years) and K is the role-specific Bayesian shrinkage prior strength.
#
# Star hitters with rich samples (Judge 800+, Soto 900+) get pull ≈ 0.20,
# letting them keep most of their observed BABIP profile. Players with thin
# samples get pull → 1.0, regressing them hard toward league average.
#
# K is empirically calibrated to PRESERVE THE TRUE-SKILL SPREAD of observed
# BABIP (i.e., make projection σ ≈ sqrt(r) × observed σ, where r is the
# year-to-year correlation):
#
#   Hitter:  K = 200   → avg pull ≈ 0.29  for typical 500-BIP cohort
#   Pitcher: K = 400   → avg pull ≈ 0.50  for typical 400-BIP cohort
#
# Pitchers get higher K (more regression) because their year-to-year BABIP
# stability is much lower (r=0.18 vs hitter r=0.39) — they genuinely control
# BABIP less, so their observed samples carry less signal regardless of N.
#
# These values are validated against real-data BABIP distributions and
# preserve player differentiation more faithfully than a fixed pull.
OUT_ADAPTIVE_K_HITTER  = 200   # Bayesian prior strength for hitter BIP-out
OUT_ADAPTIVE_K_PITCHER = 400   # Bayesian prior strength for pitcher BIP-out

# Legacy fixed-pull values — no longer used in the main pipeline path but
# retained for backwards compatibility. Set via _apply_out_pull_fixed.
OUT_POP_PULL_HITTER  = 0.38
OUT_POP_PULL_PITCHER = 0.58

# The (mean_weight, median_weight) blend applied to each event's per-BIP
# probability when aggregating a player's batted balls into a per-BIP outcome
# distribution (see pa_aggregation._per_season_event_dist):
#
#     estimate = mean_weight * mean(prob) + median_weight * median(prob)
#
# ALL events use the pure mean (1.0, 0.0). Do not reintroduce a median weight
# on the extra-base events.
#
# History — the ported R recipe used (0.75, 0.25) for double/triple/home_run as
# an outlier-robustness measure. A median blend only preserves the mean on a
# roughly SYMMETRIC distribution. The per-BIP extra-base probability
# distribution is extremely right-skewed, because most batted balls simply
# cannot become an extra-base hit:
#
#     per-BIP HR probability:   mean 0.0457,  MEDIAN 0.0000
#     per-BIP XBH probability:  mean 0.1139,  median 0.0375
#
# Against a zero median, a 0.25 median weight is not robustness — it is a
# mechanical -25% haircut on home runs. Because "single" and "out" kept the
# pure mean, the deflated extra-base mass was then reallocated to singles when
# the BIP events were renormalized, which is exactly the bias measured against
# real 2025 batted balls (HR 0.81x, 2B 0.83x, 3B 0.84x of their true share of
# the batted-ball pool, with 1B at 1.07x absorbing it).
#
# Regression to the mean on batted-ball quality is the job of the adaptive
# Bayesian pull above (OUT_ADAPTIVE_K_*), which is sample-size aware and
# spread-calibrated. The blend should not also be doing it, and should not be
# doing it asymmetrically across events.
#
# Verify with: python deliverables/projection_engine/audit_baselines.py
# (checks 4 and 5), and tests/test_bip_blend_weights.py.
EVENT_BLEND_WEIGHTS_HITTER = {
    "out":      (1.0, 0.0),
    "single":   (1.0, 0.0),
    "double":   (1.0, 0.0),
    "triple":   (1.0, 0.0),
    "home_run": (1.0, 0.0),
}
EVENT_BLEND_WEIGHTS_PITCHER = EVENT_BLEND_WEIGHTS_HITTER

# Statcast's game_type codes. The savant search endpoint returns every game
# type in a date range, and the BIP scrapes run March -> November, so without
# a filter the batted-ball pool carries spring training ("S"), exhibition
# ("E") and the whole postseason ("F"/"D"/"L"/"W") alongside the regular
# season. Those games are played by different players under different rules —
# spring rosters are full of non-MLB arms, the postseason is the opposite —
# and they are counted against regular-season PA denominators everywhere
# downstream, which silently inflates the implied balls-in-play share.
STATCAST_REGULAR_SEASON = "R"

# ── Data acquisition rate limiting ───────────────────────────────────────────
STATSAPI_TIMEOUT = 60
SAVANT_TIMEOUT   = 120
SAVANT_DAYS_PER_CHUNK = 5  # mirrors the R script's chunk size

# League means used as fallbacks when a metric has no prior-season pool.
DEFAULT_LEAGUE_RATES = {
    "K%":   0.225,
    "BB%":  0.085,
    "HBP%": 0.012,
    "SF%":  0.010,
}

# ── Stolen base projection parameters ────────────────────────────────────────
# SB and SB-attempts per PA are projected as a chained decomposition:
#
#     P_SB_ATTEMPT = (P_1B + P_BB + P_HBP) × Pred_attempts_per_opp
#     P_SB         = P_SB_ATTEMPT × Pred_success_rate
#     P_CS         = P_SB_ATTEMPT × (1 - Pred_success_rate)
#
# Stage 1 — steal opportunity per PA — flows from the pipeline's existing rate
# and BIP models. Nothing new is needed for stage 1.
#
# Stage 2a — attempts/opp — projected via PA-weighted recency-decay shrinkage,
# plus an additive sprint-speed adjustment. We project attempts (not SB)
# because attempts is the most-stable signal — it represents the player's
# decision to try to steal, which is what's player-controlled.
#
# Stage 2b — success rate — shrunk heavily to league average. Per-player
# success rate has low YoY stability (r ≈ 0.12-0.20); most variation is
# situational, not player skill.
#
# Empirical findings driving the parameter choices:
#   - Attempts/opp YoY r = 0.81  ← most stable, strongest projection signal
#   - SB/opp YoY r       = 0.76
#   - Success rate YoY r = 0.12-0.20  ← mostly noise
#   - Sprint speed YoY r = 0.92, correlates +0.56 with SB/PA across players
#   - OBP / 1B / BB% correlate only ≈ +0.05 with SB/PA — attempt rate, not
#     opportunity rate, drives the difference between high/low SB players.
#     Stage 1 handles opportunity; we don't need OBP as a stage-2 feature.
#   - Adding age as a feature: no marginal value once sprint is included.
#
# Tuning (sweep on 2024 and 2025 walk-forward — see experiment_sb_model.py):
#   SB_K_ATTEMPTS=50, SB_SPRINT_COEF=0.005 minimize weighted MAE on both
#   SB/PA and attempts/PA, with appropriate elite-runner calibration.
#   SB_K_SUCCESS=200 keeps almost everyone within a few points of league.
SB_K_ATTEMPTS      = 50.0    # Bayesian prior on attempts/opp (opportunity units)
SB_SPRINT_COEF     = 0.005   # +0.005 per (ft/s - SB_SPRINT_BASELINE) on attempts/opp
SB_SPRINT_BASELINE = 27.0    # Average sprint speed in ft/s (population median)
SB_K_SUCCESS       = 200.0   # Bayesian prior on success rate (attempts units)
SB_MAX_HISTORY_YEARS = 5     # Window of prior seasons for SB history
SB_DECAY           = 0.85    # Per-year decay multiplier (matches rate models)

# Legacy: older code may import SB_K_PRIOR; keep as alias.
SB_K_PRIOR = SB_K_ATTEMPTS

# ── Runs and RBI projection parameters ───────────────────────────────────────
# R/PA and RBI/PA are projected via PA-weighted recency-decay shrinkage on the
# team-neutralized rate (i.e., each season's rate is divided by the team's
# RPG factor before aggregation). After projection, the player's projected
# target-team factor is re-applied to get the final raw rate.
#
# This explicit team detrending lifts walk-forward R² on 2025 from 0.20 to
# 0.30 for R/PA, and 0.20 to 0.27 for RBI/PA. Without it, the projection
# conflates team context (which is fluid year-to-year as players change teams)
# with player skill.
#
# k_pa is higher than the rate models' shrinkage because R/PA YoY r is only
# ~0.45 — much less stable than HR/PA (0.65) or BB/PA (0.74) — so we lean
# more heavily on the league prior.
#
# Lineup slot is estimated from the player's neutralized projection vs
# published slot-base-rate table (Tango's "The Book", Baseball Prospectus
# research). It's output as context only — does NOT feed back into the
# projection itself. Independent prior research showed lineup slot explains
# 51% of R/PA and 44% of RBI/PA variance, but a player's own R/PA history
# already implicitly encodes their typical slot.
RUNS_RBI_K_PA              = 200.0   # Shrinkage prior strength (PA units)
RUNS_RBI_DECAY             = 0.85    # Per-year decay (matches rate models)
RUNS_RBI_MAX_HISTORY_YEARS = 5       # History window (matches rate models)

# ── Park factor parameters ───────────────────────────────────────────────────
# Statcast park factors are applied to per-PA event probabilities to produce
# a parallel "park-adjusted" set of projections alongside the neutral set.
# Each player's home park factors are blended 50/50 with road-park-neutral to
# account for the 81-81 schedule:
#
#     effective_factor = home_share × park_factor + (1 − home_share) × 1.0
#
# Default home_share = 0.5 (matches the MLB schedule). The Statcast factors
# are indexed so 1.0 = league average — a 1.27 HR factor means 27% more HR
# per PA at that park than at other parks.
#
# Park factors use 3-year rolling averages by default for stability. For
# parks too new to have 3 years (e.g., Sutter Health Park for the A's in
# 2025), the fetcher falls back to 1-year rolling.
#
# Renormalization: park-adjusted projections always sum to 1.0 across the
# 9 event categories. P_BIPOut is the residual that absorbs any leftover
# probability after the factored events are multiplied. A min_bipout floor
# prevents extreme parks from producing degenerate projections.
PARK_HOME_SHARE        = 0.5      # 81-81 home/away split
PARK_ROLLING_YEARS     = 3        # 3-year rolling park factors (stable)
PARK_MIN_BIPOUT        = 0.05     # Safety floor on P_BIPOut after adjustment

# Should park factors apply BEFORE the SB and R/RBI models?
#   - SB: YES. Park affects opportunity rate (P_1B + P_BB + P_HBP), which is
#     the foundation of SB calculation. The player's attempt rate per
#     opportunity and success rate stay constant — they're behavioral, not
#     park-driven. We produce both neutral SB and park-adjusted SB columns.
#   - R/RBI: NO. The team_RPG factor used by the R/RBI model already encodes
#     park effects implicitly (a hitter-friendly park naturally lifts team
#     RPG). Applying park factors on top would double-count, since the same
#     batters and pitchers contributing to the RPG factor also feed the
#     Statcast park factor. R/RBI use only the team-RPG approach.
PARK_APPLY_BEFORE_SB     = True
PARK_APPLY_BEFORE_RUNS   = False  # documentation only — R/RBI uses team_RPG

# ── Pitcher-level summary outputs ────────────────────────────────────────────
# Three additional pitcher columns derived from per-PA projections:
#
#   RA9          — runs allowed per 9 IP, via linear weights × per-PA probs
#   TBF_per_IP   — batters faced per inning, derived from out rates
#   Pred_WP_per_PA — wild pitches per PA, projected via shrinkage
#
# The RA9 calculation uses standard linear-weights for runs (BB +0.30, HBP
# +0.34, 1B +0.45, 2B +0.77, 3B +1.06, HR +1.38, K -0.03) plus an empirical
# intercept (-0.047) calibrated against 2022-2025 actual data so the mean
# predicted RA9 matches actual league RA9 (4.32 in our sample). Walk-forward
# validation shows r=0.877 between predicted and actual RA9, MAE 0.47.
#
# The TBF_per_IP formula 3/(P_K + P_BIPOut + P_SF) over-predicts by ~3%
# (GIDP, CS not in PA), so a 0.971 calibration factor is applied.
#
# WP_per_PA YoY r ≈ 0.40 — moderate stability — so we shrink heavily to the
# league rate (~0.0075). k_pa=600 means most pitchers stay near league
# unless they have a long, distinctive history.
PITCHER_WP_K_PA       = 600.0   # Heavy shrinkage on WP/PA (sparse signal)
PITCHER_WP_DECAY      = 0.85
PITCHER_WP_MAX_HISTORY_YEARS = 5

# ── Platoon splits projection ────────────────────────────────────────────────
# Per-side projections (vL/vR) allow daily/matchup-specific use of the model.
# For hitters: vL = facing LHP, vR = facing RHP.
# For pitchers: vL = facing LHB, vR = facing RHB.
#
# We project each rate metric independently for each side using the same
# PA-weighted recency-decay shrinkage machinery as the main rate models, then
# rescale the (vL, vR) pair so their PA-share-weighted average matches the
# main pipeline's overall projection. This anchoring keeps the per-side
# projections internally consistent with the season-level projection.
#
# Sample sizes per side are sparser than full-season (typical hitter has ~145
# PA vL / ~410 PA vR), so we use heavier shrinkage priors on per-side metrics
# than on overall metrics. The k_pa values are encoded in splits_model's
# SPLIT_RATE_METRICS dict (K=100, BB=150, HBP=300, HR=200, ...).
#
# YoY stability of per-side rates (validated 2024→2025):
#   K%_vL: r=0.63    K%_vR: r=0.78
#   Stable enough to be useful, though noisier than full-season.
#
# The pipeline emits both vL and vR columns; downstream daily-projection
# consumers pick by handedness of the matchup.
SPLITS_DECAY            = 0.85
SPLITS_MAX_HISTORY_YEARS = 5
