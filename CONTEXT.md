# CONTEXT.md — HartQuant Fusion GNN

A weekly alpha signal generator for ~1000 US equities. The model predicts cross-sectional return rankings (not absolute returns) at a 5-day horizon.

---

## What the system produces

The output is a **predicted score** — a cross-sectional z-score ranking each stock against the rest of the universe. A score of +1.5 means the stock is predicted to outperform ~93% of peers over the next 5 trading days. It is a *ranking signal*, not an absolute return forecast.

---

## Core pipeline

```
1. Data pull          pull_tiingo_bulk.py + pull_fundamentals_tiingo.py
2. Feature build      add_tech_data.py → add_tiingo_fundamentals.py → pull_macro.py
3. Graph build        build_graphs.py  → graph_snapshots/*.pkl
4. Train              model_run/train.py
5. Predict            stock_suggest/generate_suggestions.py
```

`collect_data.py` orchestrates steps 1–2 but must be kept in sync as new data scripts are added.

---

## Glossary

### Data concepts

**snapshot** — A weekly heterogeneous graph of the stock universe at a specific Friday date. Stored as `graph_snapshots/graph_YYYY-MM-DD.pkl`. The unit of a training batch.

**ohlcv_master** — The central feature parquet (`training_data/ohlcv_master.parquet`). One row per ticker per trading day. Every feature (TS, fundamental, macro) is merged here before training.

**ticker_manifest** — `training_data/ticker_manifest.parquet`. The authoritative list of active tickers with metadata (sector, mktcap_class, exchange). Defines the model universe.

**forward label** — `fwd_ret_{horizon}d` column in ohlcv_master. The return `horizon` trading days after a given date. Default horizon is 5 (one week).

**market-adjusted return** — forward label minus SPY's forward return for the same period. Removes broad-market beta so the model learns pure alpha, not market exposure.

**CS z-score** (cross-sectional z-score) — return normalized across all stocks in a snapshot: `(r - mean) / std`. This is the training target for the `ret` head and the inference output. Say "CS z-score", not "normalized return" or "standardized return".

**sector CS z-score** — same normalization but within a single GICS sector. Used as the `sector_ret` target for the sector IC loss. Say "sector CS z-score", not "sector-adjusted return".

**fund_avail** — binary flag (1.0 / 0.0) indicating whether fundamental data exists for a ticker at a given snapshot. Fundamental data only exists from ~March 2025; pre-2025 snapshots see `fund_avail=0`. This gates the fundamental block in the model.

**permaTicker** — Tiingo's stable identifier for a company that survives ticker symbol changes (e.g. GOOGL → GOOG rename). Used as fallback when a ticker lookup fails.

**purge gap** — a time gap (default 21 days) between the last training snapshot and the first validation snapshot. Prevents temporal leakage from overlapping forward labels.

### Model concepts

**extra_cont** — the [B, 18] continuous static input tensor built per batch. Layout (in order, owned by `ExtraContBuilder.LAYOUT`):
  `[vol_reg, pe_ratio, pb_ratio, ps_ratio, eps_growth_yoy, rev_growth_yoy, debt_to_equity, roa, fcf_yield, vix_z, yield_curve, rate_regime, risk_on, cot_sp500_z, cot_sp500_chg, fund_avail, mom_rank_10d, mom_rank_21d]`
  `log_adv` is **not** a feature — it is computed in `ExtraContBuilder.row()` and returned separately for ADV loss weighting only (including it as a feature double-counted liquidity). The layout is stamped into every checkpoint as `feature_schema` and asserted on load, so a code/checkpoint mismatch fails loud instead of silently misaligning columns.

**TS features** — the 30 time-series features fed to the TFT temporal decoder (returns, trend, momentum, volatility, volume, breakout, indicators, calendar). Defined in `dataset.py::TS_FEATURES`.

**FUND_FEATURES** — the 8 fundamental features within extra_cont (positions 2–9). Defined in `dataset.py::FUND_FEATURES`.

**MACRO_FEATURES** — 4 market-regime features (vix_z, yield_curve, rate_regime, risk_on) within extra_cont (positions 10–13). Same value for every stock in a snapshot.

**mom_sector_ranks** — percentile rank of a stock's 10d and 21d momentum within its GICS sector at each snapshot (0→1). Removes sector-rotation effects; appended at extra_cont[-2] and [-1].

**IC** (Information Coefficient) — Pearson correlation between predicted scores and actual market-adjusted returns. Primary validation metric. Target: IC > 0.05.

**ICIR** — IC / std(IC) across folds. Risk-adjusted IC. Target: ICIR > 0.5.

**GNN encoder** — two-layer heterogeneous GAT over the stock graph. Produces a [B, 32] embedding per stock that captures cross-stock relational structure.

**TFT** (Temporal Fusion Transformer) — the sequence encoder. Takes the 60-day TS window and static context vectors, outputs a single [B, d_model] context vector for prediction.

**SectorFiLM** — Feature-wise Linear Modulation conditioned on sector embedding. Applies a learned per-sector (gamma, beta) scale-and-shift to the TFT context. Initialized as identity so training starts from the same point as a model without it.

**walk-forward splits** — expanding-window time-series cross-validation. Each fold trains on all data up to a cutoff and validates on the next ~1 year of snapshots. Avoids lookahead bias.

### Edge types (graph)

| Name | Direction | Edge attr | Meaning |
|------|-----------|-----------|---------|
| `correlation` | undirected | corr_coeff [1] | statistically significant price correlation |
| `leads` | directed | corr_coeff + lag_days [2] | stock A's price leads stock B by N days |
| `same_sector` | undirected | none | same GICS sector |
| `same_industry` | undirected | none | same GICS industry group |

### Signals (overlay, not model features)

These are applied as score multipliers in `generate_suggestions.py` *after* model inference. They are not in the training data because of insufficient history.

- **sentiment_ma4** — 4-week moving average of news sentiment score
- **si_z** — short interest z-score; high values flag squeeze potential
- **insider_buy_z** — insider buying z-score
- **spec_z** — CFTC COT speculator position z-score for S&P 500 futures
- **squeeze_flag** — `si_z > 1.5`

---

## What to avoid saying

| Avoid | Use instead |
|-------|-------------|
| "normalized return" | "CS z-score" |
| "prediction" (for the score) | "predicted score" or "alpha signal" |
| "absolute return forecast" | — the model does not produce this |
| "standardized" (for targets) | "CS z-score" or "sector CS z-score" |
| "fundamental flag" | "fund_avail" |
| "static features" (ambiguous) | "extra_cont" or "TS features" depending on which |
