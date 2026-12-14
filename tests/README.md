# Signal-existence tests

Model-free diagnostics that answer one question: **does a tradable cross-sectional
signal exist at the weekly / 5-day horizon in these features — without the GNN?**

They separate "is there signal?" from "does the architecture capture it?". If the
model-free ceiling is well above the GNN's IC, the leverage is in training/architecture,
not features. If even these find nothing, no amount of GNN tuning helps.

## Run

```
python tests/run_all.py            # all four + combined verdict
python tests/run_all.py --rebuild  # force-rebuild the cached weekly panel
python tests/test_univariate_ic.py # or any single test
```

The weekly panel (last trading day per ISO week, liquidity-filtered, SPY market-adjusted)
is built once from `training_data/ohlcv_master.parquet` and cached to the OS temp dir.

## The four tests

| File | Test | What it establishes |
|---|---|---|
| `test_univariate_ic.py` | Per-feature cross-sectional Spearman IC, ICIR, t (simple + Newey-West) | Does any single feature rank stocks? Do known factors (momentum/reversal) light up (pipeline sanity)? |
| `test_decile_spread.py` | Top-decile − bottom-decile realized return, gross/net/annualized, monotonicity | Does the ranking monetize after costs? |
| `test_fama_macbeth.py` | Weekly cross-sectional regressions, mean coef + NW t, cross-sectional R² | Multivariate linear factor premia |
| `test_gbm_baseline.py` | HistGradientBoosting, expanding walk-forward OOS IC (purged) | The nonlinear ceiling the GNN must beat |

## Reading the numbers

- Weekly snapshots are ~non-overlapping (5d label, weekly cadence), so IC-series t-stats
  are honest; Newey-West t-stats guard any residual autocorrelation.
- Bar for "signal exists": IC > 0.03, ICIR > 0.5, t > 2, monotone decile spread that
  survives costs.
- Calendar features (`dow_*`, `month_*`, `is_month_end`) are constant across the
  cross-section on a given date, so they carry **no** cross-sectional IC by construction
  and show as NaN in Test 1 — expected, not a bug. `bb_*` columns are currently 100% NaN
  in `ohlcv_master` (a data-pipeline gap surfaced by these tests).
