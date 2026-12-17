# Within-season stint diagnostic

Years [2024, 2025, 2026]; gap >= 21 days splits a stint; substantial stint >= 60 PA.

## Pitchers

- player-seasons with 2+ substantial stints: **240**
- with a statistically real break: **51**

| season | with 2+ stints | flagged |
|---|---|---|
| 2024 | 88 | 23 |
| 2025 | 82 | 11 |
| 2026 | 70 | 17 |

Backtest, next-season K%-BB% (PA-weighted MAE, lower is better):

| group | n | full season MAE | last stint MAE | 50/50 MAE |
|---|---|---|---|---|
| flagged break | 22 | 0.0415 | 0.0470 | 0.0428 |
| long gap, no break (control) | 89 | 0.0291 | 0.0295 | 0.0286 |

## Hitters

- player-seasons with 2+ substantial stints: **133**
- with a statistically real break: **8**

| season | with 2+ stints | flagged |
|---|---|---|
| 2024 | 44 | 5 |
| 2025 | 41 | 1 |
| 2026 | 48 | 2 |

Backtest, next-season K%-BB% (PA-weighted MAE, lower is better):

| group | n | full season MAE | last stint MAE | 50/50 MAE |
|---|---|---|---|---|
| flagged break | 4 | 0.0176 | 0.0383 | 0.0279 |
| long gap, no break (control) | 65 | 0.0337 | 0.0363 | 0.0338 |

## Named players

```
 Season  PlayerId  stint      start        end  games  PA   K  BB  HR  fb_n  fb_velo  fb_sd  ev_n  ev  ev_sd    K%   BB%
   2024    690986      0 2024-03-29 2024-06-10     14 332  68  22   9   774   92.736  1.145     0 NaN    NaN 0.205 0.066
   2024    690986      1 2024-07-06 2024-09-03     10 204  50  20   9   423   92.215  1.262     0 NaN    NaN 0.245 0.098
   2025    690986      0 2025-05-06 2025-06-10      8 100  25   8   4   253   95.089  0.963     0 NaN    NaN 0.250 0.080
   2025    690986      1 2025-09-10 2025-09-26      3  56  13   5   0   104   93.374  1.184     0 NaN    NaN 0.232 0.089
   2026    690986      0 2026-03-30 2026-07-08     17 341 101  20  10   869   95.016  1.051     0 NaN    NaN 0.296 0.059
   2026    690986      1 2026-08-05 2026-09-26     11 165  40  16  10   370   94.198  1.348     0 NaN    NaN 0.242 0.097
```

