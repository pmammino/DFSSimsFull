# Skill swings across a season (any cause)

Years [2024, 2025, 2026]. Players cut into equal-PA blocks in date order; minimum PA pitchers 250, hitters 350.

## Pitchers

### A. Direction: does H2 - H1 predict next season?

**K%-BB%** — slope on (H2 - H1) swing, fitted on everyone: -0.009

| swing group | n | shrunk full season MAE | + swing MAE | mean next-yr resid |
|---|---|---|---|---|
| all | 337 | 0.0332 | 0.0332 | -0.0090 |
| |z| < 1 | 205 | 0.0326 | 0.0326 | -0.0083 |
| 1 <= |z| < 2 | 99 | 0.0364 | 0.0364 | -0.0129 |
| |z| >= 2, H2 better | 20 | 0.0299 | 0.0298 | -0.0009 |
| |z| >= 2, H2 worse | 13 | 0.0243 | 0.0244 | -0.0022 |

**xwOBA on contact** — slope on (H2 - H1) swing, fitted on everyone: -0.084

| swing group | n | shrunk full season MAE | + swing MAE | mean next-yr resid |
|---|---|---|---|---|
| all | 337 | 0.0196 | 0.0196 | +0.0015 |
| |z| < 1 | 205 | 0.0185 | 0.0185 | +0.0005 |
| 1 <= |z| < 2 | 99 | 0.0217 | 0.0218 | +0.0050 |
| |z| >= 2, H2 better | 20 | 0.0248 | 0.0257 | +0.0027 |
| |z| >= 2, H2 worse | 13 | 0.0142 | 0.0128 | -0.0094 |

### B. Spread: do big swings mean more variance?

Under pure chance Q averages 2.0; observed mean **2.35** (n=846); share with Q > 5.99 (p<.05): **7.3%** (5% expected).

Q persistence, year to year (Spearman): **-0.012** (n=337) — positive means a 'volatile' type exists.

Next-season miss of the shrunk full-season projection, by this season's swing size (SD of the miss in standard errors; a wider miss for high Q means width the projection does not carry):

| Q tercile | n | mean Q | mean abs miss | SD of miss / SE | mean miss |
|---|---|---|---|---|---|
| low Q | 113 | 0.40 | 0.0355 | 1.76 | -0.0147 |
| mid Q | 112 | 1.66 | 0.0360 | 1.86 | -0.0046 |
| high Q | 112 | 4.89 | 0.0299 | 1.63 | -0.0067 |

## Hitters

### A. Direction: does H2 - H1 predict next season?

**K%-BB%** — slope on (H2 - H1) swing, fitted on everyone: +0.025

| swing group | n | shrunk full season MAE | + swing MAE | mean next-yr resid |
|---|---|---|---|---|
| all | 340 | 0.0298 | 0.0301 | -0.0060 |
| |z| < 1 | 217 | 0.0297 | 0.0298 | -0.0055 |
| 1 <= |z| < 2 | 103 | 0.0315 | 0.0321 | -0.0058 |
| |z| >= 2, H2 better | 13 | 0.0202 | 0.0216 | -0.0123 |
| |z| >= 2, H2 worse | 7 | 0.0244 | 0.0233 | -0.0149 |

**xwOBA on contact** — slope on (H2 - H1) swing, fitted on everyone: +0.004

| swing group | n | shrunk full season MAE | + swing MAE | mean next-yr resid |
|---|---|---|---|---|
| all | 340 | 0.0196 | 0.0202 | -0.0033 |
| |z| < 1 | 217 | 0.0201 | 0.0205 | -0.0046 |
| 1 <= |z| < 2 | 103 | 0.0187 | 0.0195 | -0.0000 |
| |z| >= 2, H2 better | 13 | 0.0209 | 0.0226 | -0.0081 |
| |z| >= 2, H2 worse | 7 | 0.0176 | 0.0172 | -0.0061 |

### B. Spread: do big swings mean more variance?

Under pure chance Q averages 2.0; observed mean **2.51** (n=724); share with Q > 5.99 (p<.05): **9.4%** (5% expected).

Q persistence, year to year (Spearman): **+0.065** (n=340) — positive means a 'volatile' type exists.

Next-season miss of the shrunk full-season projection, by this season's swing size (SD of the miss in standard errors; a wider miss for high Q means width the projection does not carry):

| Q tercile | n | mean Q | mean abs miss | SD of miss / SE | mean miss |
|---|---|---|---|---|---|
| low Q | 114 | 0.51 | 0.0296 | 1.63 | -0.0067 |
| mid Q | 113 | 1.74 | 0.0345 | 1.82 | -0.0057 |
| high Q | 113 | 4.95 | 0.0265 | 1.47 | -0.0049 |

