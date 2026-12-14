"""
Generate final stock suggestions by combining GNN model scores with
supplementary signals: news sentiment, short interest, COT, macro.

This is the downstream layer that turns raw model predictions into
actionable ranked suggestions with confidence context.

Usage
-----
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d/final.pt
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d/final.pt --top-k 15
python stock_suggest/generate_suggestions.py --checkpoint best_model_5d/final.pt --out suggestions.csv
"""

import sys
import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "models"))
sys.path.insert(0, str(_ROOT / "model_run"))
sys.path.insert(0, str(_ROOT / "extract_data"))

from fusion_gnn_model import Fusion_GNNModel
from dataset import (
    load_features,
    prepare_data,
    build_scaler,
    build_batch,
    load_model,
    MODEL_CFG,
    prepare_macro_lookup,
    prepare_cot_lookup,
    FUND_FEATURES,
)
from build_graphs import _SECTOR_MAP, _MKTCAP_MAP
# llm_check, outcomes.log_picks, pull_options_chain.fetch_gex are imported lazily
# inside main() -- they pull in groq/openai/yfinance, which the generate(no_signals=
# True) path used by training does not need and a training-only box won't have.

_OHLCV_PATH = _ROOT / "training_data" / "ohlcv_master.parquet"
_MANIFEST_PATH = _ROOT / "training_data" / "ticker_manifest.parquet"
_SNAPSHOT_DIR = _ROOT / "training_data" / "graph_snapshots"
_CKPT_DIR = _ROOT / "model_run" / "checkpoints"

_SIGNALS = {
    "sentiment": _ROOT / "training_data" / "news_sentiment.parquet",
    "short_int": _ROOT / "training_data" / "short_interest.parquet",
    "macro": _ROOT / "training_data" / "macro_features.parquet",
    "cot": _ROOT / "training_data" / "cot_equity.parquet",
    "insiders": _ROOT / "training_data" / "insider_transactions.parquet",
    "options": _ROOT / "training_data" / "options_features.parquet",
}

_MACRO_PATH = _ROOT / "training_data" / "macro_features.parquet"
_COT_PATH   = _ROOT / "training_data" / "cot_equity.parquet"

_EXCHANGE_MAP = {"NYSE": 0, "NASDAQ": 1}
_DIR_LABELS = {0: "DOWN", 1: "FLAT", 2: "UP"}

# Maps each GICS sector to its most relevant secondary COT market (beyond SP500).
# Used to give per-pick COT context in the LLM screen.
_SECTOR_TO_COT = {
    "Information Technology": "NASDAQ100",
    "Communication Services": "NASDAQ100",
    "Consumer Discretionary": "NASDAQ100",
    "Energy": "CRUDE_OIL",
    "Materials": "GOLD",
}

_MAX_SECTOR_PICKS = 3  # max picks from any single sector after ranking
_MIN_PRICE = 5.0  # hard filter: drop penny stocks below this price
_MIN_ADV = 1_000_000  # hard filter: min avg daily dollar volume ($1M)


def _build_live_batch(
    as_of,
    by_ticker,
    ticker_meta,
    tickers,
    ts_mean,
    ts_std,
    adv_mean,
    adv_std,
    device,
    macro_lookup=None,
    cot_lookup=None,
):
    """Inference batch: identical construction to training (build_batch) but with
    no forward labels. Returns (ts, graph, node_idx, cat_in, extra, names, last_rows)."""
    return build_batch(
        as_of,
        by_ticker,
        ticker_meta,
        _SNAPSHOT_DIR,
        tickers,
        ts_mean,
        ts_std,
        adv_mean,
        adv_std,
        device=device,
        macro_lookup=macro_lookup,
        cot_lookup=cot_lookup,
        targets=False,
    )


def _load_signal(path: Path, date_col: str = "date") -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df[date_col] = pd.to_datetime(df[date_col]).dt.date
    if date_col != "date":
        df = df.rename(columns={date_col: "date"})
    return df


def _nearest_signal(
    df: pd.DataFrame, as_of: date, max_lag_days: int = 21
) -> pd.DataFrame:
    """Get the most recent signal rows at or before as_of."""
    cutoff = as_of
    floor = as_of - timedelta(days=max_lag_days)
    recent = df[(df["date"] >= floor) & (df["date"] <= cutoff)]
    if recent.empty:
        return pd.DataFrame()
    latest = recent["date"].max()
    return recent[recent["date"] == latest]


# -- Signal overlay adapters ----------------------------------------------------
# Each Signal.apply(df, as_of, ctx) -> df.  Side-effects go in ctx dict.
# ctx keys: top_k (int), cot_note (str), signals_loaded (list[str]).


class _SentimentSignal:
    name = "news_sentiment"

    def apply(self, df, as_of, ctx):
        raw = _load_signal(_SIGNALS["sentiment"], date_col="week")
        if raw is None:
            return df
        latest = _nearest_signal(raw, as_of)
        if latest.empty:
            return df
        s_map = latest.set_index("ticker")["sentiment_ma4"].to_dict()
        df = df.copy()
        df["sentiment_ma4"] = df["ticker"].map(s_map).fillna(0.0)
        df["pred_score"] *= 1 + 0.15 * df["sentiment_ma4"]
        ctx["signals_loaded"].append(self.name)
        return df


class _ShortInterestSignal:
    name = "short_interest"

    def apply(self, df, as_of, ctx):
        raw = _load_signal(_SIGNALS["short_int"])
        if raw is None:
            return df
        latest = _nearest_signal(raw, as_of)
        if latest.empty:
            return df
        si_map = latest.set_index("ticker")["si_z"].to_dict()
        df = df.copy()
        df["si_z"] = df["ticker"].map(si_map).fillna(0.0)
        df["squeeze_flag"] = df["si_z"] > 1.5
        # Elevated short interest on a bullish pick = squeeze fuel; clip at 3 to cap influence
        df["pred_score"] *= 1 + 0.12 * df["si_z"].clip(0, 3)
        ctx["signals_loaded"].append(self.name)
        return df


class _InsiderSignal:
    name = "insiders"

    def apply(self, df, as_of, ctx):
        raw = _load_signal(_SIGNALS["insiders"])
        if raw is None:
            return df
        latest = _nearest_signal(raw, as_of, max_lag_days=30)
        if latest.empty:
            return df
        ins_map = latest.set_index("ticker")["buy_z"].to_dict()
        df = df.copy()
        df["insider_buy_z"] = df["ticker"].map(ins_map).fillna(0.0)
        df["pred_score"] *= 1 + 0.15 * df["insider_buy_z"].clip(-2, 2)
        ctx["signals_loaded"].append(self.name)
        return df


class _COTSignal:
    name = "COT"

    def apply(self, df, as_of, ctx):
        raw = _load_signal(_SIGNALS["cot"])
        if raw is None:
            return df

        # Build z-score, week-over-week change, and commercial hedger lookups
        cot_z: dict[str, float] = {}
        cot_chg: dict[str, float] = {}
        cot_comm_z: dict[str, float] = {}
        for mkt in raw["market"].unique():
            latest = _nearest_signal(raw[raw["market"] == mkt], as_of, max_lag_days=14)
            if not latest.empty:
                cot_z[mkt] = float(latest["spec_z"].iloc[0])
                chg_val = (
                    latest["spec_change_1w"].iloc[0]
                    if "spec_change_1w" in latest.columns
                    else float("nan")
                )
                if pd.notna(chg_val):
                    cot_chg[mkt] = float(chg_val)
                comm_val = (
                    latest["comm_z"].iloc[0]
                    if "comm_z" in latest.columns
                    else float("nan")
                )
                if pd.notna(comm_val):
                    cot_comm_z[mkt] = float(comm_val)

        if not cot_z:
            return df

        # -- Portfolio-level: SP500 adjusts top_k --------------------------
        sp_z = cot_z.get("SP500")
        if sp_z is not None:
            if sp_z > 1.5:
                ctx["top_k"] = max(5, ctx["top_k"] - 5)
                ctx["cot_note"] = (
                    f"  COT: S&P speculators crowded long (z={sp_z:.1f})"
                    f" -> reducing to top-{ctx['top_k']}"
                )
            elif sp_z < -1.5:
                ctx["cot_note"] = (
                    f"  COT: S&P speculators crowded short (z={sp_z:.1f})"
                    f" -> contrarian bullish"
                )

        # -- Per-pick: attach COT context for LLM --------------------------
        df = df.copy()
        df["cot_sp500_z"] = cot_z.get("SP500", float("nan"))
        df["cot_ndx_z"] = cot_z.get("NASDAQ100", float("nan"))
        df["cot_rut_z"] = cot_z.get("RUSSELL2000", float("nan"))
        df["cot_crude_z"] = cot_z.get("CRUDE_OIL", float("nan"))
        df["cot_gold_z"] = cot_z.get("GOLD", float("nan"))

        # Secondary market relevant to this pick's sector
        df["cot_sector_market"] = df["sector"].map(
            lambda s: _SECTOR_TO_COT.get(str(s), "")
        )
        df["cot_sector_z"] = df["sector"].map(
            lambda s: cot_z.get(_SECTOR_TO_COT.get(str(s), ""), float("nan"))
        )

        # Week-over-week positioning velocity (building vs. unwinding)
        df["cot_sp500_chg"] = cot_chg.get("SP500", float("nan"))
        df["cot_ndx_chg"] = cot_chg.get("NASDAQ100", float("nan"))
        df["cot_sector_chg"] = df["sector"].map(
            lambda s: cot_chg.get(_SECTOR_TO_COT.get(str(s), ""), float("nan"))
        )

        # Commercial hedger z-scores (Disaggregated only: crude oil and gold)
        df["cot_crude_comm_z"] = cot_comm_z.get("CRUDE_OIL", float("nan"))
        df["cot_gold_comm_z"] = cot_comm_z.get("GOLD", float("nan"))

        # Direction-aware COT: crowded long = headwind for longs, tailwind for shorts (unwind fuel)
        # direction_sign: +1 long, -1 short, 0 flat (no effect)
        # Longs:  spec_z>0 -> multiplier <1 (headwind); spec_z<0 -> multiplier >1 (tailwind)
        # Shorts: spec_z>0 -> multiplier >1 (makes neg score more neg = stronger signal); spec_z<0 -> <1
        sec_z = df["cot_sector_z"].fillna(df["cot_sp500_z"].fillna(0.0))
        direction_sign = np.where(
            df["direction"] == "UP", 1,
            np.where(df["direction"] == "DOWN", -1, 0)
        )
        df["pred_score"] *= 1 - direction_sign * 0.12 * sec_z.clip(-2.5, 2.5)
        ctx["signals_loaded"].append(self.name)
        return df


_SECTOR_RISK_BETA = {
    # High beta to risk appetite: benefit most from risk-on, hurt most in risk-off
    "Technology":            0.8,
    "Internet/Software":     0.8,
    "Consumer_Discretionary": 0.6,
    "Financials":            0.5,
    "Energy":                0.4,
    "Materials":             0.3,
    "Industrials":           0.3,
    "Biotech":               0.2,
    # Neutral
    "Healthcare":            0.0,
    "Real_Estate":          -0.1,
    # Defensive: benefit from risk-off
    "Consumer_Staples":     -0.4,
    "Utilities":            -0.5,
}


class _MacroSignal:
    name = "macro"

    def apply(self, df, as_of, ctx):
        raw = _load_signal(_SIGNALS["macro"])
        if raw is None:
            return df
        latest = _nearest_signal(raw, as_of, max_lag_days=7)
        if latest.empty or "risk_on" not in latest.columns:
            return df
        df = df.copy()
        risk_on = float(latest["risk_on"].iloc[0])
        df["macro_risk_on"] = risk_on
        # Sector-differentiated: risk-on rewards cyclicals/growth, penalises defensives
        beta = df["sector"].map(lambda s: _SECTOR_RISK_BETA.get(str(s), 0.0))
        df["pred_score"] *= 1 + 0.08 * risk_on * beta
        ctx["signals_loaded"].append(self.name)
        return df


class _OptionsSignal:
    name = "options"

    def apply(self, df, as_of, ctx):
        raw = _load_signal(_SIGNALS["options"])
        if raw is None:
            return df
        latest = _nearest_signal(raw, as_of, max_lag_days=5)
        if latest.empty:
            return df
        opts_map = latest.set_index("ticker")
        df = df.copy()
        df["iv_atm"] = (
            df["ticker"]
            .map(opts_map.get("iv_atm", pd.Series(dtype=float)))
            .fillna(float("nan"))
        )
        df["pc_vol_ratio"] = (
            df["ticker"]
            .map(opts_map.get("pc_vol_ratio", pd.Series(dtype=float)))
            .fillna(float("nan"))
        )
        df["unusual_options"] = (
            df["ticker"]
            .map(
                opts_map["unusual_vol"].gt(0)
                if "unusual_vol" in opts_map.columns
                else pd.Series(dtype=bool)
            )
            .fillna(False)
        )
        pc = df["pc_vol_ratio"].fillna(1.0)
        df["pred_score"] *= np.where(pc > 2.0, 0.92, np.where(pc < 0.5, 1.08, 1.0))
        ctx["signals_loaded"].append(self.name)
        return df


def _build_corr_summary(
    pick_tickers: list[str],
    graph,
    node_idx: torch.Tensor,
    names: list[str],
) -> str:
    """
    Build pairwise correlation summary for the pick list from graph edges.

    Reads the pre-computed 60-day return correlation edges already stored in the
    graph snapshot (same edges the GNN used for message passing) rather than
    recomputing from raw returns.  Graph stores edges with |corr| >= 0.55,
    top-6 neighbors per node -- sufficient to capture all pairs >= 0.70.

    Returns a compact string for the BEST-designation LLM call:
      - Pairs >= 0.70 flagged (concentrated single-factor risk)
      - Per-ticker average cross-pick correlation
    Empty string if the graph has no correlation edges or fewer than 2 picks.
    """
    try:
        corr_edge = graph["stock", "correlation", "stock"]
        edge_index = corr_edge.edge_index.cpu()  # [2, E]
        edge_attr = corr_edge.edge_attr.cpu()  # [E, 1]
    except (KeyError, AttributeError):
        return ""

    if edge_index.shape[1] == 0:
        return ""

    # Map ticker name -> graph node index (node_idx may still be on device)
    name_to_nidx = {name: int(node_idx[i].cpu()) for i, name in enumerate(names)}
    pick_set = {t for t in pick_tickers if t in name_to_nidx}
    if len(pick_set) < 2:
        return ""

    pick_nidx_set = {name_to_nidx[t] for t in pick_set}
    nidx_to_ticker = {name_to_nidx[t]: t for t in pick_set}

    src_arr = edge_index[0].numpy()
    dst_arr = edge_index[1].numpy()
    attr_arr = edge_attr[:, 0].numpy()

    # Graph stores both directions; accumulate unique pairs once
    pair_corr: dict[tuple[str, str], float] = {}
    ticker_corrs: dict[str, list[float]] = {t: [] for t in pick_set}

    for e in range(len(src_arr)):
        s, d = int(src_arr[e]), int(dst_arr[e])
        if s not in pick_nidx_set or d not in pick_nidx_set:
            continue
        ts, td = nidx_to_ticker[s], nidx_to_ticker[d]
        key = (ts, td) if ts < td else (td, ts)
        if key not in pair_corr:
            pair_corr[key] = float(attr_arr[e])
            ticker_corrs[ts].append(float(attr_arr[e]))
            ticker_corrs[td].append(float(attr_arr[e]))

    high_pairs = [
        f"{k[0]}/{k[1]}: {v:.2f}"
        for k, v in sorted(pair_corr.items(), key=lambda x: -x[1])
        if v >= 0.70
    ]
    avg_corr = {t: sum(vs) / len(vs) for t, vs in ticker_corrs.items() if vs}

    parts = []
    if high_pairs:
        parts.append(f"High-corr pairs (>=0.70): {', '.join(high_pairs)}")
    avg_str = ", ".join(
        f"{t}:{v:.2f}" for t, v in sorted(avg_corr.items(), key=lambda x: -x[1])
    )
    if avg_str:
        parts.append(f"Avg cross-pick corr: {avg_str}")

    return " | ".join(parts)


_SIGNAL_PIPELINE = [
    _SentimentSignal(),
    _ShortInterestSignal(),
    _InsiderSignal(),
    _COTSignal(),
    _MacroSignal(),
    _OptionsSignal(),
]


@torch.no_grad()
def generate(
    model: Fusion_GNNModel,
    as_of: date,
    by_ticker,
    ticker_meta,
    manifest: pd.DataFrame,
    tickers: list[str],
    ts_mean,
    ts_std,
    adv_mean,
    adv_std,
    top_k: int,
    device: torch.device,
    horizon: int = 5,
    macro_lookup=None,
    cot_lookup=None,
    no_signals: bool = False,
):
    model.eval()
    result = _build_live_batch(
        as_of,
        by_ticker,
        ticker_meta,
        tickers,
        ts_mean,
        ts_std,
        adv_mean,
        adv_std,
        device,
        macro_lookup=macro_lookup,
        cot_lookup=cot_lookup,
    )
    if result is None:
        print(f"No graph data for {as_of}")
        return None

    ts, graph, node_idx, cat_in, extra, names, last_rows = result

    # Trim extra to what this checkpoint's cont_proj expects (older checkpoints
    # may have been trained with fewer extra features than ExtraContBuilder.DIM).
    _expected_extra = model.static_encoder.cont_proj.in_features - model.gnn_out_dim
    if extra.shape[-1] != _expected_extra:
        extra = extra[:, :_expected_extra]

    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        preds = model(ts, graph, node_idx, cat_in, extra)
    pred_ret = preds["ret"].float().cpu().numpy()
    pred_vol = preds["volatility"].float().cpu().numpy()
    dir_probs = torch.softmax(preds["direction"].float(), dim=1).cpu().numpy()
    pred_dir = dir_probs.argmax(axis=1)
    dir_conf = dir_probs.max(axis=1)

    m = manifest.set_index("ticker")

    def _fts(last, col, default=0.0):
        """Read a TS feature; return default on missing/NaN."""
        v = last.get(col)
        try:
            f = float(v)
            return f if pd.notna(f) else default
        except (TypeError, ValueError):
            return default

    def _ffund(last, col):
        """Read a fund feature; return None when absent or zero (means no data)."""
        v = last.get(col)
        try:
            f = float(v)
            return f if (pd.notna(f) and f != 0.0) else None
        except (TypeError, ValueError):
            return None

    rows = []
    for i, t in enumerate(names):
        row = m.loc[t] if t in m.index else {}
        last = last_rows.get(t, pd.Series(dtype=float))
        rows.append(
            {
                "ticker": t,
                "name": row.get("name", ""),
                "sector": row.get("sector", ""),
                "pred_score": float(pred_ret[i]),
                "pred_vol": float(pred_vol[i]),
                "direction": _DIR_LABELS[int(pred_dir[i])],
                "dir_conf": float(dir_conf[i]),
                # Technical features (from ohlcv_master via add_tech_data.py)
                "ret_5d": _fts(last, "ret_5d"),
                "ret_21d": _fts(last, "ret_21d"),
                "above_sma20": _fts(last, "above_sma20"),
                "above_sma50": _fts(last, "above_sma50"),
                "sma20_vs_50": _fts(last, "sma20_vs_50"),
                "rel_volume": _fts(last, "rel_volume", 1.0),
                "near_20d_high": _fts(last, "near_20d_high"),
                "range_position": _fts(last, "range_position", 0.5),
                "vol_20d": _fts(last, "vol_20d"),
                "rsi_14": _fts(last, "rsi_14", 50.0),
                "macd_hist": _fts(last, "macd_hist"),
                "macd_cross_up": _fts(last, "macd_cross_up"),
                "bb_position": _fts(last, "bb_position", 0.5),
                # Fundamental features (from ohlcv_master via add_fundamental_features.py)
                **{_f: _ffund(last, _f) for _f in FUND_FEATURES},
                # Liquidity data (used for hard filters before LLM screen)
                "close": _fts(last, "close", 0.0),
                "avg_dollar_volume": _fts(last, "avg_dollar_volume", 0.0),
                # SMA dollar values (for concrete gap % in LLM signal descriptions)
                "sma_20": _fts(last, "sma_20", 0.0),
                "sma_50": _fts(last, "sma_50", 0.0),
                "high_20d": _fts(last, "high_20d", 0.0),
            }
        )

    df = pd.DataFrame(rows)

    # Hard liquidity and price filters (applied before ranking and LLM screen)
    df = df[(df["close"] >= _MIN_PRICE) & (df["avg_dollar_volume"] >= _MIN_ADV)].copy()

    # -- Overlay signal pipeline ------------------------------------------------
    ctx = {"top_k": top_k, "cot_note": "", "signals_loaded": []}
    if not no_signals:
        for sig in _SIGNAL_PIPELINE:
            df = sig.apply(df, as_of, ctx)
    top_k = ctx["top_k"]
    cot_note = ctx["cot_note"]
    signals_loaded = ctx["signals_loaded"]

    # Final ranking with sector cap (at most _MAX_SECTOR_PICKS per sector)
    # rank_score weights pred_score by direction certainty: (2*conf-1) maps [0.5,1] -> [0,1]
    # so a 55% confidence signal counts for 10% of its pred_score vs 80% for 90% confidence.
    df["rank_score"] = df["pred_score"] * (2 * df["dir_conf"] - 1)
    # Sort by magnitude so strong DOWN signals surface alongside strong UP signals
    df = df.sort_values("rank_score", key=lambda x: x.abs(), ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    sector_counts: dict[str, int] = {}
    capped: list[int] = []
    for idx in df.index:
        sec = str(df.at[idx, "sector"] or "Unknown")
        if sector_counts.get(sec, 0) < _MAX_SECTOR_PICKS:
            capped.append(idx)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if len(capped) >= top_k:
            break
    picks = df.loc[capped].copy()
    picks = picks[picks["direction"] != "FLAT"].copy()

    # Trade setup: direction-aware. Long enters slightly above close, short slightly below.
    # Overridden with GEX walls in main() when options data is available.
    _is_long = picks["direction"] == "UP"
    _entry = pd.Series(
        np.where(_is_long, picks["close"] * 1.001, picks["close"] * 0.999),
        index=picks.index,
    )
    _risk = _entry * (1.5 * picks["pred_vol"].clip(0.005, 0.15))
    picks["trade_entry"] = _entry.round(2)
    picks["trade_stop"] = pd.Series(
        np.where(_is_long, _entry - _risk, _entry + _risk), index=picks.index
    ).round(2)
    picks["trade_target"] = pd.Series(
        np.where(_is_long, _entry + 2 * _risk, _entry - 2 * _risk), index=picks.index
    ).round(2)

    corr_summary = _build_corr_summary(picks["ticker"].tolist(), graph, node_idx, names)
    return df, picks, signals_loaded, cot_note, corr_summary


# Technical columns surfaced into the ranked frame by generate() (subset of TS_FEATURES).
_DETAIL_TECHNICALS = [
    "ret_5d", "ret_21d", "above_sma20", "above_sma50", "sma20_vs_50",
    "rel_volume", "near_20d_high", "range_position", "vol_20d",
    "rsi_14", "macd_hist", "macd_cross_up", "bb_position",
]

# Signal-overlay columns to surface (present only when that signal loaded).
_DETAIL_SIGNALS = [
    "sentiment_ma4", "si_z", "squeeze_flag", "insider_buy_z",
    "cot_sp500_z", "cot_sector_z", "macro_risk_on",
    "iv_atm", "pc_vol_ratio", "unusual_options",
]


def _gv(v) -> str:
    """Format a GEX wall value; 'N/A' when missing."""
    return f"{float(v):.2f}" if pd.notna(v) else "N/A"


def _vol_trade_setup(close: float, direction: str, pred_vol: float):
    """Vol-based entry/stop/target, mirroring generate()'s base (pre-GEX) setup."""
    is_long = direction == "UP"
    entry = close * (1.001 if is_long else 0.999)
    risk = entry * (1.5 * min(max(pred_vol, 0.005), 0.15))
    if is_long:
        return entry, entry - risk, entry + 2 * risk
    return entry, entry + risk, entry - 2 * risk


def _print_ticker_detail(df, requested, universe, as_of, horizon, signals_loaded):
    """Print the full pipeline read-out for specific tickers, ranked within the universe.

    df is the full ranked frame from generate(): every liquidity-passing stock with
    rank, post-signal pred_score, direction, features, and any loaded signal overlays.
    """
    # Lazy import: GEX needs yfinance, which a training-only box may not have.
    try:
        from pull_options_chain import fetch_gex as _fetch_gex
    except Exception:
        _fetch_gex = None

    total = len(df)
    indexed = df.set_index("ticker")
    W = 72
    print(f"\n{'='*W}")
    print(f"  Ticker lookup -- {as_of}  ({horizon}d horizon, {total} stocks scored)")
    if signals_loaded:
        print(f"  Signals applied: {', '.join(signals_loaded)}")

    for t in requested:
        print(f"{'='*W}")
        if t not in indexed.index:
            if t in universe:
                print(
                    f"  {t}: in universe but not ranked -- filtered before ranking "
                    f"(close < ${_MIN_PRICE:.0f} or ADV < ${_MIN_ADV:,.0f}), "
                    f"or no snapshot data for {as_of}."
                )
            else:
                print(f"  {t}: not in the model universe (ticker_manifest).")
            continue

        row = indexed.loc[t]
        print(f"  {t}  {row.get('name', '')}  ::  {row.get('sector', '')}")
        print(f"  rank {int(row['rank'])}/{total}")
        print(f"  {'-'*(W-4)}")
        print(f"  Model")
        print(f"    score (CS z) : {row['pred_score']:+.3f}")
        print(f"    direction    : {row['direction']}  (conf {row['dir_conf']:.1%})")
        print(f"    pred vol     : {row['pred_vol']:.4f}")
        print(f"    rank_score   : {row['rank_score']:+.3f}")

        sig_lines = []
        for col in _DETAIL_SIGNALS:
            if col not in df.columns:
                continue
            v = row.get(col)
            if not pd.notna(v):
                continue
            if isinstance(v, (bool, np.bool_)):
                sig_lines.append(f"    {col:<14}: {bool(v)}")
            else:
                sig_lines.append(f"    {col:<14}: {float(v):+.3f}")
        if sig_lines:
            print(f"  Signals")
            print("\n".join(sig_lines))

        tech_lines = [
            f"    {col:<14}: {float(row[col]):+.4f}"
            for col in _DETAIL_TECHNICALS
            if col in df.columns and pd.notna(row.get(col))
        ]
        if tech_lines:
            print(f"  Technicals")
            print("\n".join(tech_lines))

        fund_lines = [
            f"    {col:<16}: {float(row[col]):+.4f}"
            for col in FUND_FEATURES
            if row.get(col) is not None and pd.notna(row.get(col))
        ]
        if fund_lines:
            print(f"  Fundamentals")
            print("\n".join(fund_lines))

        close = float(row.get("close", 0.0) or 0.0)
        if row["direction"] != "FLAT" and close > 0:
            entry, stop, target = _vol_trade_setup(close, row["direction"], float(row["pred_vol"]))
            is_long = row["direction"] == "UP"
            side = "LONG" if is_long else "SHORT"

            # -- Options GEX walls (same override main() applies to picks) -------
            gex = _fetch_gex(t, close) if _fetch_gex else None
            setup_label = "vol-based"
            if gex is not None:
                call_wall, put_wall = gex["call_wall"], gex["put_wall"]
                call_dist = (call_wall / close - 1) * 100 if pd.notna(call_wall) else float("nan")
                put_dist = (put_wall / close - 1) * 100 if pd.notna(put_wall) else float("nan")
                print(f"  Options GEX")
                print(
                    f"    call_wall    : {_gv(call_wall)} ({call_dist:+.1f}%)"
                    f"  [{gex['call_wall_exp'] or 'N/A'}]"
                )
                print(
                    f"    put_wall     : {_gv(put_wall)} ({put_dist:+.1f}%)"
                    f"  [{gex['put_wall_exp'] or 'N/A'}]"
                )
                _net = gex["gex_net"]
                _net_sign = "long gamma (stabilizing)" if pd.notna(_net) and _net >= 0 else "short gamma (amplifying)"
                print(f"    gex_net      : {_gv(_net)}  {_net_sign if pd.notna(_net) else ''}")
                print(f"    gex_flip     : {_gv(gex['gex_flip'])}")

                # Walls override the stop/target only when both bracket entry and the
                # call wall is >= 2% away (matches the picks logic in main()).
                if (
                    pd.notna(put_wall) and pd.notna(call_wall)
                    and put_wall < entry and call_wall > entry
                    and call_dist >= 2.0
                ):
                    if is_long:
                        stop, target = put_wall * 0.995, call_wall * 0.995
                    else:
                        stop, target = call_wall * 1.005, put_wall * 1.005
                    setup_label = "GEX walls"

            print(f"  Trade ({setup_label})")
            print(
                f"    [{side}] entry=${entry:.2f}  "
                f"stop=${stop:.2f} ({(stop-entry)/entry*100:+.1f}%)  "
                f"tgt=${target:.2f} ({(target-entry)/entry*100:+.1f}%)"
            )
    print(f"{'='*W}\n")


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(_ROOT / ".env")
    except ImportError:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", type=str, default=str(_CKPT_DIR / "best_model.pt")
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Snapshot date YYYY-MM-DD. Default: most recent.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Comma-separated tickers to look up in detail within the universe, then exit.",
    )
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument(
        "--out", type=str, default=None, help="Save full ranked list to CSV."
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Run LLM qualitative screen on top picks (requires GROQ_API_KEY).",
    )
    parser.add_argument(
        "--llm-max-tokens",
        type=int,
        default=300,
        help="Max tokens for each LLM call (default 500).",
    )
    parser.add_argument(
        "--no-signals",
        action="store_true",
        help="Skip signal overlay; return raw model scores.",
    )
    args = parser.parse_args()

    _ckpt = Path(args.checkpoint)
    if not _ckpt.is_absolute() and not _ckpt.exists():
        _ckpt = _CKPT_DIR / _ckpt

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    model, ckpt = load_model(_ckpt, device, "generate_suggestions")
    model_cfg = ckpt.get("model_cfg", MODEL_CFG)
    horizon = ckpt.get("horizon", args.horizon)
    print(
        f"Checkpoint : {_ckpt.name}  (horizon={horizon}d  cont_dim={model_cfg.get('cont_input_dim')})"
    )

    feat_df = load_features(_OHLCV_PATH)
    manifest = pd.read_parquet(_MANIFEST_PATH)
    tickers = manifest["ticker"].tolist()
    by_ticker, ticker_meta = prepare_data(feat_df, manifest)

    macro_lookup = (
        prepare_macro_lookup(pd.read_parquet(_MACRO_PATH))
        if _MACRO_PATH.exists()
        else None
    )
    cot_lookup = (
        prepare_cot_lookup(pd.read_parquet(_COT_PATH))
        if _COT_PATH.exists()
        else None
    )

    # Pick snapshot date
    all_dates = sorted(
        date.fromisoformat(p.stem.replace("graph_", ""))
        for p in _SNAPSHOT_DIR.glob("graph_*.pkl")
    )
    as_of = date.fromisoformat(args.date) if args.date else all_dates[-1]
    print(f"As of      : {as_of}")

    ts_mean, ts_std, adv_mean, adv_std = build_scaler(feat_df, as_of)

    result = generate(
        model,
        as_of,
        by_ticker,
        ticker_meta,
        manifest,
        tickers,
        ts_mean,
        ts_std,
        adv_mean,
        adv_std,
        args.top_k,
        device,
        horizon=horizon,
        macro_lookup=macro_lookup,
        cot_lookup=cot_lookup,
        no_signals=args.no_signals,
    )
    if result is None:
        print("No results.")
        return

    df, picks, signals_loaded, cot_note, corr_summary = result

    # -- Ticker lookup: surface a specific stock's full read-out, then exit ------
    # Reuses the already-ranked universe; skips GEX/LLM/logging for a fast query.
    if args.ticker:
        requested = [t.strip().upper() for t in args.ticker.split(",") if t.strip()]
        universe = set(manifest["ticker"].astype(str))
        _print_ticker_detail(df, requested, universe, as_of, horizon, signals_loaded)
        return

    # -- Options GEX walls (fetched for final picks only) -----------------------
    from pull_options_chain import fetch_gex as _fetch_gex

    _gex_rows = [
        _fetch_gex(row["ticker"], float(row["close"])) for _, row in picks.iterrows()
    ]
    for _col in ("call_wall", "put_wall"):
        picks[f"gex_{_col}"] = [g[_col] for g in _gex_rows]
    for _col in ("gex_net", "gex_flip"):
        picks[_col] = [g[_col] for g in _gex_rows]
    picks["gex_call_wall_exp"] = [g.get("call_wall_exp") for g in _gex_rows]
    picks["gex_put_wall_exp"] = [g.get("put_wall_exp") for g in _gex_rows]
    picks["gex_call_dist_pct"] = (picks["gex_call_wall"] / picks["close"] - 1) * 100
    picks["gex_put_dist_pct"] = (picks["gex_put_wall"] / picks["close"] - 1) * 100

    # GEX score penalties (applied before LLM so ranking already reflects GEX risk)
    _call_dist = picks["gex_call_dist_pct"].fillna(999.0)
    _has_call_wall = picks["gex_call_wall"].notna()
    _is_long = picks["direction"] == "UP"
    # Long only: close call wall caps upside -- strong penalty
    picks["pred_score"] = np.where(
        _is_long & _has_call_wall & (_call_dist < 2.0),
        picks["pred_score"] * 0.82,
        picks["pred_score"],
    )
    # Long only: short gamma amplifies downside moves -- moderate penalty
    picks["pred_score"] = np.where(
        _is_long & (picks["gex_net"].fillna(0) < 0),
        picks["pred_score"] * 0.93,
        picks["pred_score"],
    )

    # Override vol-based stop/target with GEX walls where both walls bracket entry.
    # Long:  stop=put_wall*0.995 (just below support), target=call_wall*0.995 (just below resistance)
    # Short: stop=call_wall*1.005 (if resistance breaks cover), target=put_wall*1.005 (cover before support)
    _entry = picks["trade_entry"]
    _vol_stop = picks["trade_stop"]
    _vol_tgt = picks["trade_target"]
    _has_walls = (
        picks["gex_put_wall"].notna()
        & picks["gex_call_wall"].notna()
        & (picks["gex_put_wall"] < _entry)
        & (picks["gex_call_wall"] > _entry)
        & (_call_dist >= 2.0)
    )
    _stop_long  = (picks["gex_put_wall"] * 0.995).where(_has_walls, _vol_stop)
    _tgt_long   = (picks["gex_call_wall"] * 0.995).where(_has_walls, _vol_tgt)
    _stop_short = (picks["gex_call_wall"] * 1.005).where(_has_walls, _vol_stop)
    _tgt_short  = (picks["gex_put_wall"] * 1.005).where(_has_walls, _vol_tgt)
    picks["trade_stop"] = pd.Series(
        np.where(_is_long, _stop_long, _stop_short), index=picks.index
    ).round(2)
    picks["trade_target"] = pd.Series(
        np.where(_is_long, _tgt_long, _tgt_short), index=picks.index
    ).round(2)

    sector_note = ""
    if args.llm:
        from llm_check import llm_check

        print("  Running LLM qualitative screen ...")
        picks, sector_note = llm_check(
            picks,
            as_of,
            max_tokens=args.llm_max_tokens,
            corr_summary=corr_summary,
        )
        n_before = len(picks)
        picks = picks[picks["llm_verdict"] != "SKIP"].reset_index(drop=True)
        n_skipped = n_before - len(picks)
        if n_skipped:
            print(f"  LLM dropped {n_skipped} SKIP verdict(s) from recommendations.")

    from outcomes import log_picks

    log_picks(as_of, picks)

    W = 72
    print(f"\n{'='*W}")
    print(f"  Stock Suggestions -- {as_of}  (top-{args.top_k}, {horizon}d horizon)")
    if signals_loaded:
        print(f"  Signals applied: {', '.join(signals_loaded)}")
    if args.llm:
        print(f"  LLM screen: Groq/llama-3.3-70b (Finnhub news + EDGAR 8-K)")
        if sector_note:
            print(f"  Sector outlook: {sector_note}")
    if cot_note:
        print(cot_note)
    print(f"{'='*W}")
    print(
        f"  {'Rank':>4}  {'Ticker':<7}  {'Sector':<20}  {'Score':>8}  {'Dir':<5}  {'Conf':>6}  {'Vol':>7}"
    )
    print(f"  {'-'*(W-4)}")

    _VERDICT_ICON = {"BEST": "[**]", "GO": "[GO]", "FLAG": "[!]", "SKIP": "[X]"}

    for _, row in picks.iterrows():
        extras = ""
        if "squeeze_flag" in row and row["squeeze_flag"]:
            extras += " [SQUEEZE]"
        if "insider_buy_z" in row and row.get("insider_buy_z", 0) > 1.5:
            extras += " [INSIDER BUY]"
        if "unusual_options" in row and row["unusual_options"]:
            extras += " [OPT FLOW]"
        print(
            f"  {int(row['rank']):>4}  {row['ticker']:<7}  {str(row['sector'])[:20]:<20}"
            f"  {row['pred_score']:>+8.3f}  {row['direction']:<5}  {row['dir_conf']:>5.1%}"
            f"  {row['pred_vol']:>6.4f}{extras}"
        )
        if args.llm and "llm_verdict" in row:
            verdict = row["llm_verdict"]
            icon = _VERDICT_ICON.get(verdict, "?")
            reason = row["llm_reason"] or "no concerns"
            binary = "  [BINARY EVENT]" if row.get("binary_event_risk") else ""
            pos_size = row.get("llm_position_size", "")
            pos_str = f"  [{pos_size.upper()}]" if pos_size else ""
            print(f"         [{icon} {verdict}]{binary}{pos_str} {reason}")
            if verdict == "BEST":
                if row.get("llm_thesis"):
                    print(f"         Thesis  : {row['llm_thesis']}")
                if row.get("llm_catalyst"):
                    print(f"         Catalyst: {row['llm_catalyst']}")
            if row.get("llm_position_rationale"):
                print(f"         Sizing  : {row['llm_position_rationale']}")
        if "trade_entry" in row and row["trade_entry"] > 0:
            entry = row["trade_entry"]
            stop = row["trade_stop"]
            target = row["trade_target"]
            stop_pct = (stop - entry) / entry * 100
            target_pct = (target - entry) / entry * 100
            side = "LONG" if row["direction"] == "UP" else "SHORT"
            print(
                f"         Trade   : [{side}] entry=${entry:.2f}  "
                f"stop=${stop:.2f} ({stop_pct:+.1f}%)  "
                f"tgt=${target:.2f} ({target_pct:+.1f}%)"
            )

    print(f"{'='*W}")
    print(f"  (Score = CS z-score: ranking signal, not absolute return)")
    print(f"  Total stocks scored: {len(df)}")

    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\n  Saved full rankings -> {args.out}")

    print()


if __name__ == "__main__":
    main()
