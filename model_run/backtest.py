"""
Backtest a saved Fusion GNN checkpoint.

Reports IC, hit rate, Sharpe, drawdown, and cumulative return
for seen (train) and unseen (val/test) periods separately.
Also shows a per-year breakdown for the unseen period.

Usage
-----
python model_run/backtest.py
python model_run/backtest.py --checkpoint model_run/checkpoints/wf_fold5.pt
python model_run/backtest.py --split-date 2025-05-20 --top-k 15

# Full pipeline (model + signal overlays):
python model_run/backtest.py --full-pipeline

# Full pipeline with LLM screen (GROQ_API_KEY required; NOTE: uses live news, not historical):
python model_run/backtest.py --full-pipeline --llm
"""

import sys
import gc
import argparse
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "models"))
sys.path.insert(0, str(_ROOT / "stock_suggest"))

from fusion_gnn_model import Fusion_GNNModel
from dataset import (
    load_features,
    prepare_data,
    build_scaler,
    build_batch,
    prepare_si_lookup,
    prepare_macro_lookup,
    prepare_cot_lookup,
    load_model,
)
from metrics import ic, hit_rate, long_only_sharpe, max_drawdown

_OHLCV_PATH = _ROOT / "training_data" / "ohlcv_master.parquet"
_MANIFEST_PATH = _ROOT / "training_data" / "ticker_manifest.parquet"
_SNAPSHOT_DIR = _ROOT / "training_data" / "graph_snapshots"
_CKPT_DIR = Path(__file__).parent / "checkpoints"
_SI_PATH = _ROOT / "training_data" / "short_interest.parquet"
_MACRO_PATH = _ROOT / "training_data" / "macro_features.parquet"
_COT_PATH   = _ROOT / "training_data" / "cot_equity.parquet"


def _get_snapshot_dates(snapshot_dir: Path) -> list[date]:
    paths = sorted(snapshot_dir.glob("graph_*.pkl"))
    return [date.fromisoformat(p.stem.replace("graph_", "")) for p in paths]


@torch.no_grad()
def run_backtest(
    model: Fusion_GNNModel,
    dates: list[date],
    by_ticker,
    ticker_meta,
    tickers: list[str],
    ts_mean: np.ndarray,
    ts_std: np.ndarray,
    adv_mean: float,
    adv_std: float,
    top_k: int,
    device: torch.device,
    horizon: int = 5,
    si_lookup=None,
    macro_lookup=None,
    cot_lookup=None,
) -> pd.DataFrame:
    """
    Run inference on each date. Returns a per-snapshot DataFrame with columns:
        date, ic, hit_rate, n_stocks, port_ret
    """
    model.eval()
    records = []

    for i, d in enumerate(dates):
        batch = build_batch(
            d,
            by_ticker,
            ticker_meta,
            _SNAPSHOT_DIR,
            tickers,
            ts_mean,
            ts_std,
            adv_mean,
            adv_std,
            device=device,
            horizon=horizon,
            macro_lookup=macro_lookup,
            cot_lookup=cot_lookup,
        )
        if batch is None:
            continue
        ts, graph, node_idx, cat_in, extra, targets = batch

        # Trim extra_cont to what the checkpoint was trained with (handles feature additions)
        expected_extra = model.static_encoder.cont_proj.in_features - model.gnn_out_dim
        if extra.shape[-1] != expected_extra:
            extra = extra[:, :expected_extra]

        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            preds = model(ts, graph, node_idx, cat_in, extra)
        pred_ret = preds["ret"].float().cpu().numpy()
        actual_ret = targets["ret"].cpu().numpy()  # CS-normalized (for IC)
        raw_ret = targets["raw_ret"].cpu().numpy()  # market-adjusted (for portfolio)
        pred_dir = preds["direction"].float().argmax(dim=1).cpu().numpy()
        actual_dir = targets["direction"].cpu().numpy()

        del batch, ts, graph, node_idx, cat_in, extra, targets, preds
        if device.type == "cuda":
            torch.cuda.empty_cache()

        port_ret = np.nan
        if len(pred_ret) >= top_k:
            top_idx = np.argsort(pred_ret)[-top_k:]
            port_ret = float(raw_ret[top_idx].mean())

        records.append(
            {
                "date": d,
                "ic": ic(pred_ret, actual_ret),
                "hit_rate": hit_rate(pred_dir, actual_dir),
                "n_stocks": len(pred_ret),
                "port_ret": port_ret,
            }
        )

    return pd.DataFrame(records)


def _forward_path(
    t: str,
    as_of: date,
    by_ticker: dict,
    ticker_meta: dict,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """High/Low/Close for the next `horizon` trading days after as_of (None if unavailable)."""
    df = by_ticker.get(t)
    meta = ticker_meta.get(t)
    if df is None or meta is None or meta.get("date_ints") is None:
        return None
    as_of_int = pd.Timestamp(as_of, tz="UTC").value
    cut = int(np.searchsorted(meta["date_ints"], as_of_int, side="right"))
    fwd = df.iloc[cut : cut + horizon]
    if fwd.empty:
        return None
    return (
        fwd["high"].to_numpy(dtype=float),
        fwd["low"].to_numpy(dtype=float),
        fwd["close"].to_numpy(dtype=float),
    )


def _simulate_trade(
    entry: float,
    stop: float,
    target: float,
    is_long: bool,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
) -> tuple[float, str, int]:
    """
    Walk the daily bars in order and exit at the first of stop / target / horizon-end.
    Fill is assumed at `entry` on the first forward day. An intrabar bar that touches
    BOTH levels resolves to the stop -- conservative worst case (set by design choice).
    Returns (raw_return, exit_reason, hold_days).
    """
    for k in range(len(close)):
        if is_long:
            if low[k] <= stop:
                return (stop - entry) / entry, "stop", k + 1
            if high[k] >= target:
                return (target - entry) / entry, "target", k + 1
        else:  # short: stop is above entry, target below
            if high[k] >= stop:
                return (entry - stop) / entry, "stop", k + 1
            if low[k] <= target:
                return (entry - target) / entry, "target", k + 1
    last = float(close[-1])
    raw = (last - entry) / entry if is_long else (entry - last) / entry
    return raw, "time", len(close)


@torch.no_grad()
def run_pipeline_backtest(
    model,
    dates: list[date],
    by_ticker,
    ticker_meta,
    manifest: pd.DataFrame,
    tickers: list[str],
    ts_mean: np.ndarray,
    ts_std: np.ndarray,
    adv_mean: float,
    adv_std: float,
    top_k: int,
    device: torch.device,
    horizon: int = 5,
    macro_lookup=None,
    cot_lookup=None,
    no_signals: bool = False,
    use_llm: bool = False,
) -> pd.DataFrame:
    """
    Full-pipeline trade simulation: model + signal overlays -> a handful of picks per
    week, each carrying a direction-aware entry / stop / target, replayed against the
    actual forward High/Low/Close path.

    Each pick is filled at its trade_entry on the first forward day and exits at the
    first of stop / target / horizon-end (intrabar ties -> stop). Records per week the
    mean raw trade P&L (`port_ret`) and the SPY-market-adjusted P&L over the matched
    holding period (`port_ret_madj`), plus exit-reason counts.

    LLM note: news data is fetched live (not historical), so the LLM screen
    reflects current headlines, not what was known at each snapshot date.
    EDGAR 8-K filings are looked up by date and are correctly historical.
    """
    from generate_suggestions import generate
    if use_llm:
        from llm_check import llm_check

    spy_df = by_ticker.get("SPY")
    spy_meta = ticker_meta.get("SPY")

    records = []
    for d in dates:
        result = generate(
            model, d, by_ticker, ticker_meta, manifest, tickers,
            ts_mean, ts_std, adv_mean, adv_std, top_k, device,
            horizon=horizon, macro_lookup=macro_lookup, cot_lookup=cot_lookup, no_signals=no_signals,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if result is None:
            continue
        _, picks, signals_loaded, *_ = result

        if use_llm:
            picks = llm_check(picks, d)
            picks = picks[picks["llm_verdict"] != "SKIP"].reset_index(drop=True)

        if picks.empty:
            continue

        # SPY forward closes for market adjustment (once per week; matched to each
        # trade's actual holding length below).
        spy_base, spy_fwd_close = None, None
        if spy_df is not None and spy_meta is not None and spy_meta.get("date_ints") is not None:
            as_of_int = pd.Timestamp(d, tz="UTC").value
            scut = int(np.searchsorted(spy_meta["date_ints"], as_of_int, side="right"))
            if scut > 0:
                spy_base = float(spy_df.iloc[scut - 1]["close"])
                spy_fwd_close = spy_df["close"].to_numpy(dtype=float)[scut : scut + horizon]

        raws, madjs, reasons, longs = [], [], [], []
        for _, p in picks.iterrows():
            path = _forward_path(p["ticker"], d, by_ticker, ticker_meta, horizon)
            if path is None:
                continue
            high, low, close = path
            is_long = p["direction"] == "UP"
            raw, reason, hold = _simulate_trade(
                float(p["trade_entry"]), float(p["trade_stop"]), float(p["trade_target"]),
                is_long, high, low, close,
            )
            spy_ret = 0.0
            if spy_base and spy_fwd_close is not None and len(spy_fwd_close):
                idx = min(hold, len(spy_fwd_close)) - 1
                spy_ret = spy_fwd_close[idx] / spy_base - 1.0
            raws.append(raw)
            # A short carries -1 market beta, so its market-driven return is -spy_ret;
            # alpha = raw - (-spy_ret) = raw + spy_ret. Longs subtract spy_ret as usual.
            madjs.append(raw - (spy_ret if is_long else -spy_ret))
            reasons.append(reason)
            longs.append(is_long)

        if not raws:
            continue

        long_hits = [r > 0 for r, lng in zip(raws, longs) if lng]
        short_hits = [r > 0 for r, lng in zip(raws, longs) if not lng]
        records.append({
            "date": d,
            "n_stocks": len(raws),
            "ic": np.nan,
            "hit_rate": float(np.mean([r > 0 for r in raws])),
            "port_ret": float(np.mean(raws)),
            "port_ret_madj": float(np.mean(madjs)),
            "n_stop": reasons.count("stop"),
            "n_target": reasons.count("target"),
            "n_time": reasons.count("time"),
            "n_long": len(long_hits),
            "n_short": len(short_hits),
            "n_long_hit": int(sum(long_hits)),
            "n_short_hit": int(sum(short_hits)),
        })

    return pd.DataFrame(records)


def _summary(df: pd.DataFrame, ret_col: str = "port_ret") -> dict:
    rets = df[ret_col].dropna().values if ret_col in df.columns else np.array([])
    ic_val = float(df["ic"].mean()) if df["ic"].notna().any() else float("nan")
    return {
        "snapshots": len(df),
        "mean_ic": ic_val,
        "hit_rate": float(df["hit_rate"].mean()),
        "sharpe": long_only_sharpe(rets),
        "max_dd": max_drawdown(rets),
        "cum_return": float((1 + rets).prod() - 1) if len(rets) else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(_CKPT_DIR / "best_model.pt"),
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="First snapshot date to include, e.g. 2021-01-01.",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Last snapshot date to include, e.g. 2026-05-27.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Prediction horizon in trading days -- must match what the model was trained with.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Slide a rolling evaluation window and report ICIR / t-stat.",
    )
    parser.add_argument(
        "--wf-window",
        type=int,
        default=13,
        help="Walk-forward eval: snapshots per window (default 13).",
    )
    parser.add_argument(
        "--wf-step",
        type=int,
        default=13,
        help="Walk-forward eval: snapshots to advance each step (default 13).",
    )
    parser.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Run full pipeline (model + signal overlays) instead of raw model only.",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Apply LLM screen per pick (requires GROQ_API_KEY; implies --full-pipeline). "
             "WARNING: news data is live, not historical -- EDGAR 8-K filings are correctly historical.",
    )
    parser.add_argument(
        "--no-signals",
        action="store_true",
        help="With --full-pipeline: skip signal overlays, use raw model scores only.",
    )
    parser.add_argument(
        "--scaler-end",
        type=str,
        default=None,
        help="Fit the feature scaler only up to this date (YYYY-MM-DD). "
             "Defaults to the checkpoint's train_end if saved, otherwise the last eval snapshot. "
             "Set this to match training cutoff for honest pre-training OOS evaluation.",
    )
    args = parser.parse_args()
    if args.llm:
        args.full_pipeline = True

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    # Load checkpoint
    ckpt_location = Path(_CKPT_DIR / args.checkpoint)
    model, ckpt = load_model(ckpt_location, device, "backtest")
    model.eval()
    ckpt_train_end = ckpt.get("train_end")  # saved by walk-forward fold checkpoints
    print(f"Loaded : {args.checkpoint}" + (f"  (train_end={ckpt_train_end})" if ckpt_train_end else ""))

    # Data
    feat_df = load_features(_OHLCV_PATH)
    manifest = pd.read_parquet(_MANIFEST_PATH)
    tickers = manifest["ticker"].tolist()
    by_ticker, ticker_meta = prepare_data(feat_df, manifest)

    si_lookup    = prepare_si_lookup(pd.read_parquet(_SI_PATH))       if _SI_PATH.exists()    else None
    macro_lookup = prepare_macro_lookup(pd.read_parquet(_MACRO_PATH)) if _MACRO_PATH.exists() else None
    cot_lookup   = prepare_cot_lookup(pd.read_parquet(_COT_PATH))     if _COT_PATH.exists()   else None

    snapshot_dates = _get_snapshot_dates(_SNAPSHOT_DIR)
    print(f"Snapshots : {len(snapshot_dates)}  ({snapshot_dates[0]} -> {snapshot_dates[-1]})")

    # Date range filter
    if args.start:
        snapshot_dates = [d for d in snapshot_dates if d >= date.fromisoformat(args.start)]
    if args.end:
        snapshot_dates = [d for d in snapshot_dates if d <= date.fromisoformat(args.end)]
    print(f"Evaluating: {len(snapshot_dates)}  ({snapshot_dates[0]} -> {snapshot_dates[-1]})")

    # Scaler: prefer checkpoint train_end > --scaler-end arg > last eval snapshot.
    # Using the training cutoff avoids normalizing pre-training OOS data with future statistics.
    _scaler_end = (
        date.fromisoformat(args.scaler_end) if args.scaler_end
        else date.fromisoformat(ckpt_train_end) if ckpt_train_end
        else snapshot_dates[-1]
    )
    print(f"Scaler end: {_scaler_end}")
    ts_mean, ts_std, adv_mean, adv_std = build_scaler(feat_df, _scaler_end)

    # Run
    if args.full_pipeline:
        mode_label = "full-pipeline"
        if args.llm:
            mode_label += " + LLM screen"
        if args.no_signals:
            mode_label += " (no signals)"
        print(f"\nRunning backtest [{mode_label}] ...")
        if args.llm:
            print("  NOTE: LLM news is fetched live -- not historically accurate for past dates.")
        df = run_pipeline_backtest(
            model,
            snapshot_dates,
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
            horizon=args.horizon,
            macro_lookup=macro_lookup,
            cot_lookup=cot_lookup,
            no_signals=args.no_signals,
            use_llm=args.llm,
        )
    else:
        print("\nRunning backtest ...")
        df = run_backtest(
            model,
            snapshot_dates,
            by_ticker,
            ticker_meta,
            tickers,
            ts_mean,
            ts_std,
            adv_mean,
            adv_std,
            args.top_k,
            device,
            horizon=args.horizon,
            si_lookup=si_lookup,
            macro_lookup=macro_lookup,
            cot_lookup=cot_lookup,
        )

    s = _summary(df)
    W = 50
    if args.full_pipeline and not df.empty:
        s_madj = _summary(df, "port_ret_madj")
        n_stop = int(df.get("n_stop", pd.Series(dtype=int)).sum())
        n_target = int(df.get("n_target", pd.Series(dtype=int)).sum())
        n_time = int(df.get("n_time", pd.Series(dtype=int)).sum())
        n_tot = max(n_stop + n_target + n_time, 1)
        print(f"\n{'='*W}")
        print(f"  Trade-sim  (top-{args.top_k} picks, stop/target, horizon={args.horizon}d)")
        print(f"  fill @ trade_entry next day | intrabar ties -> stop")
        print(f"{'='*W}")
        print(f"  Weeks            : {s['snapshots']}")
        print(f"  Avg picks/week   : {df['n_stocks'].mean():>.1f}")
        print(f"  Hit Rate (raw)   : {s['hit_rate']:>.3f}")
        print(f"  -- Raw trade P&L --")
        print(f"  Annualized Sharpe: {s['sharpe']:>.3f}")
        print(f"  Max Drawdown     : {s['max_dd']:>.4f}")
        print(f"  Compd. Return    : {s['cum_return']:>+.1%}")
        print(f"  -- Market-adjusted (vs SPY) --")
        print(f"  Annualized Sharpe: {s_madj['sharpe']:>.3f}")
        print(f"  Max Drawdown     : {s_madj['max_dd']:>.4f}")
        print(f"  Compd. Alpha     : {s_madj['cum_return']:>+.1%}")
        print(f"  -- Exits --")
        print(f"  stop {n_stop} ({n_stop/n_tot:.0%})  "
              f"target {n_target} ({n_target/n_tot:.0%})  "
              f"time {n_time} ({n_time/n_tot:.0%})")
        n_long = int(df.get("n_long", pd.Series(dtype=int)).sum())
        n_short = int(df.get("n_short", pd.Series(dtype=int)).sum())
        n_long_hit = int(df.get("n_long_hit", pd.Series(dtype=int)).sum())
        n_short_hit = int(df.get("n_short_hit", pd.Series(dtype=int)).sum())
        long_hr = f"{n_long_hit/n_long:.3f}" if n_long else "  n/a"
        short_hr = f"{n_short_hit/n_short:.3f}" if n_short else "  n/a"
        print(f"  -- Long / Short --")
        print(f"  long  {n_long:>4}  (hit {long_hr})")
        print(f"  short {n_short:>4}  (hit {short_hr})")
        print(f"{'='*W}")
    else:
        print(f"\n{'='*W}")
        print(f"  Backtest  (top-{args.top_k} long-only,  horizon={args.horizon}d)")
        print(f"{'='*W}")
        print(f"  Snapshots        : {s['snapshots']}")
        if not np.isnan(s['mean_ic']):
            print(f"  Mean IC          : {s['mean_ic']:>+.4f}")
        print(f"  Hit Rate         : {s['hit_rate']:>.3f}")
        print(f"  Annualized Sharpe: {s['sharpe']:>.3f}")
        print(f"  Max Drawdown     : {s['max_dd']:>.4f}")
        print(f"  Compd. Alpha     : {s['cum_return']:>+.1%}  (compounded mkt-adj weekly returns)")
        print(f"{'='*W}")

    # Per-year breakdown
    if not df.empty:
        show_ic = df["ic"].notna().any()
        hdr = f"  {'Year':<6}  {'Snaps':>6}  {'Mean IC':>9}  {'Sharpe':>8}  {'Alpha':>9}" if show_ic else \
              f"  {'Year':<6}  {'Snaps':>6}  {'Hit Rate':>9}  {'Sharpe':>8}  {'Alpha':>9}"
        print(f"\n  Per-year  (top-{args.top_k} portfolio):")
        print(hdr)
        # Pipeline mode keeps raw and market-adjusted P&L in separate columns; the
        # "Alpha"/Sharpe here track the market-adjusted series (matches the headline
        # block). Non-pipeline df has only port_ret, which is already market-adjusted.
        alpha_col = "port_ret_madj" if "port_ret_madj" in df.columns else "port_ret"
        df["year"] = pd.to_datetime(df["date"].astype(str)).dt.year
        for yr, grp in df.groupby("year"):
            rets = grp[alpha_col].dropna().values
            yr_cum = float((1 + rets).prod() - 1) if len(rets) else 0.0
            if show_ic:
                col_val = f"{grp['ic'].mean():>+9.4f}"
            else:
                col_val = f"{grp['hit_rate'].mean():>9.3f}"
            print(
                f"  {yr:<6}  {len(grp):>6}  {col_val}"
                f"  {long_only_sharpe(rets):>8.3f}  {yr_cum:>+8.1%}"
            )

    # Walk-forward rolling-window evaluation (raw model only)
    if args.walk_forward and args.full_pipeline:
        print("\n  NOTE: --walk-forward is not supported with --full-pipeline; skipping.")
    elif args.walk_forward and len(snapshot_dates) >= args.wf_window:
        window, step = args.wf_window, args.wf_step
        windows, i = [], 0
        while i + window <= len(snapshot_dates):
            windows.append(snapshot_dates[i : i + window])
            i += step

        print(f"\n  Walk-forward  ({len(windows)} windows, size={window}, step={step})")
        print(f"  {'Win':>4}  {'Dates':<24}  {'Snaps':>5}  {'Mean IC':>9}  {'Hit Rate':>9}  {'Sharpe':>8}")

        win_ics = []
        for wi, wdates in enumerate(windows):
            df_w = run_backtest(
                model, wdates, by_ticker, ticker_meta, tickers,
                ts_mean, ts_std, adv_mean, adv_std,
                args.top_k, device, horizon=args.horizon,
                si_lookup=si_lookup, macro_lookup=macro_lookup,
            )
            if df_w.empty:
                continue
            rets_w = df_w["port_ret"].dropna().values
            mic = float(df_w["ic"].mean())
            win_ics.append(mic)
            print(
                f"  {wi+1:>4}  {wdates[0]} -> {wdates[-1]}  {len(df_w):>5}"
                f"  {mic:>+9.4f}  {float(df_w['hit_rate'].mean()):>9.3f}  {long_only_sharpe(rets_w):>8.3f}"
            )

        if len(win_ics) >= 2:
            icir = float(np.mean(win_ics) / np.std(win_ics, ddof=1))
            tstat = icir * np.sqrt(len(win_ics))
            print(
                f"\n  Windows={len(win_ics)}  Mean IC={np.mean(win_ics):+.4f}"
                f"  ICIR={icir:+.3f}  t-stat={tstat:+.2f}"
            )

    print()


if __name__ == "__main__":
    main()
