# Stock-modeling-research — HartQuant Fusion GNN

A weekly **alpha signal generator** for ~1000 US equities. A GNN + Temporal Fusion
Transformer predicts a cross-sectional return *ranking* (a CS z-score) at a 5-day
horizon — not an absolute return forecast. A score of +1.5 means the stock is predicted
to outperform ~93% of its peers over the next week.

> **Research project, not investment advice.** Nothing here is a recommendation to buy or
> sell any security. Backtests are hypothetical and do not include all real trading costs.

## Highlights

- **Hybrid architecture:** a heterogeneous graph network (GATv2 over sector, industry,
  return-correlation and lead-lag edges) feeds a Temporal Fusion Transformer with variable
  selection and interpretable attention. ~2.7M parameters, multi-task heads (1d/5d return,
  direction, volatility).
- **End-to-end pipeline:** data ingestion from Tiingo, SEC EDGAR, FRED, CFTC COT, options
  and news, then feature engineering, weekly graph snapshots, training, walk-forward
  validation, backtesting and a weekly pick generator with an optional LLM screen.
- **Honest evaluation:** walk-forward folds judged on out-of-sample IC/ICIR, plus
  model-free baselines in [`tests/`](tests/README.md) (univariate IC, decile spreads,
  Fama-MacBeth, gradient-boosting ceiling) that test whether a signal exists before
  crediting the network for it.

**Stack:** Python, PyTorch, PyTorch Geometric, pandas/pyarrow, scikit-learn, statsmodels.

## Results

**Out-of-sample only.** The model is trained walk-forward: one network, retrained each
July and checkpointed. Each checkpoint is scored only on the weeks *after* its own
training cutoff, so the stitched record below is what the model would have scored live:
**414 weeks, Jul 2018 – Jun 2026, ~1000 US stocks.**

| | OOS mean IC | Periods with IC > 0 | Top-10 hit rate |
|---|---|---|---|
| **Fusion GNN** (`best_model_5d_v7_wf`) | **+0.020** | **6 / 7** | 0.489 |
| Gradient-boosting baseline (`tests/`, same features) | +0.012 | 4 / 6 | — |
| Target | > 0.05 | — | > 0.5 |

Across the 7 yearly out-of-sample periods the GNN's IC has an ICIR of 1.15
(t ≈ 3.0, n = 7). The GBM baseline's pooled IC is not significant (Newey-West t = 1.6).

<details>
<summary>Per-period breakdown</summary>

| Checkpoint | Out-of-sample window | Weeks | Mean IC |
|---|---|---|---|
| `wf_fold1` | 2018-07 → 2019-07 | 52 | +0.019 |
| `wf_fold2` | 2019-07 → 2020-07 | 52 | +0.008 |
| `wf_fold3` | 2020-07 → 2021-07 | 52 | +0.011 |
| `wf_fold4` | 2021-07 → 2022-07 | 52 | +0.038 |
| `wf_fold5` | 2022-07 → 2023-07 | 52 | −0.007 |
| `wf_fold6` | 2023-07 → 2024-07 | 52 | +0.039 |
| `final` | 2024-07 → 2026-06 | 102 | +0.025 |

</details>

**Takeaway:** the signal is small but real and consistent. The GNN beats a gradient-boosting
model on the same features by ~60% in IC and is positive in 6 of 7 years, but it sits below the
0.05 target, picks beat the market less than half the time, and IC has faded since mid-2025
(the last four 13-week windows average −0.013). Next steps are retraining on recent data and
checking whether that decay is regime-driven.

Reproduce (needs local data + checkpoints; writes `oos_results.log` and prints the
stitched summary):

```bash
python scripts/run_oos_eval.py --run best_model_5d_v7_wf
```

For the domain model, glossary, and terminology conventions, see [`CONTEXT.md`](CONTEXT.md).

## Pipeline

```
1. Data pull      extract_data/collect_data.py   -> training_data/ohlcv_master.parquet
2. Feature build  (run by collect_data.py)        technical + fundamental + macro + COT
3. Graph build    models/build_graphs.py          -> training_data/graph_snapshots/*.pkl
4. Train          model_run/train.py              -> model_run/checkpoints/
5. Predict        stock_suggest/generate_suggestions.py
6. Backtest       model_run/backtest.py
```

## Setup

```bash
python -m venv venv
venv/Scripts/activate          # Windows;  source venv/bin/activate on *nix
pip install -r requirements.txt
```

Set `FRED_API_KEY` (macro), `GROQ_API_KEY` (optional LLM screen), Tiingo credentials, and
`EDGAR_USER_AGENT` (SEC asks for `"<app name> <your email>"`) in `.env` before pulling data
or running the LLM screen. Market data and trained checkpoints are not included in the repo.

## Usage

**Refresh data** (OHLCV + features; add `--signals` for COT/news/short-interest/macro/insiders):

```bash
python extract_data/collect_data.py --start 2010-01-01 --stocks 1000 --signals
```

**Build graph snapshots:**

```bash
python models/build_graphs.py
```

**Train:**

```bash
python model_run/train.py --epochs 100 --device cuda
```

**Generate suggestions** (top-k ranked picks with signal overlays + trade setups):

```bash
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d_v7_wf/final.pt --top-k 10
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d_v7_wf/final.pt --llm
```

**Look up an individual stock** through the prediction stage — its score, rank within the
universe, active signals, features, GEX walls, and trade setup, even if it isn't a top pick:

```bash
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d_v7_wf/final.pt --ticker AAPL
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d_v7_wf/final.pt --ticker AAPL,MSFT,NVDA
```

**Backtest a checkpoint:**

```bash
# Raw model IC / hit-rate / Sharpe (add --start to isolate an out-of-sample window)
python model_run/backtest.py --checkpoint best_model_5d_v7_wf/final.pt --start 2024-07-17

# Full pipeline (model + signal overlays, stop/target replay vs forward High/Low/Close)
python model_run/backtest.py --checkpoint best_model_5d_v7_wf/final.pt --full-pipeline

# Rolling-window ICIR / t-stat
python model_run/backtest.py --checkpoint best_model_5d_v7_wf/final.pt --walk-forward
```

Checkpoints live under `model_run/checkpoints/` (`best_model_5d_v7_wf/` is the current
walk-forward model: `final.pt` plus per-fold `wf_fold*.pt`). The `--checkpoint` path is
resolved relative to that directory.

## Evaluation targets

- **IC** (Information Coefficient, Pearson corr of predicted score vs market-adjusted return): > 0.05
- **ICIR** (IC / std across folds): > 0.5

Judge a model on its **out-of-sample** window (snapshots after the checkpoint's `train_end`),
not the blended full-history numbers — the full run is mostly in-sample and inflates IC.
