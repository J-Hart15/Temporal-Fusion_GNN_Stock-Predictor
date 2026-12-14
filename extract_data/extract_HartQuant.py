# extractor/extract_hartquant.py
"""
Extracts structured training data from a local HartQuant repo.

Expected project layout
-----------------------
stock_model/
+-- extractor/
|   +-- extract_hartquant.py   <- this file
|   +-- pull_tiingo_bulk.py
+-- platform_apis/
|   +-- __init__.py
|   +-- tiingo_api.py
|   +-- secrets.py
+-- secrets/
|   +-- tiingo_api_token.json
+-- training_data/             <- output written here

HartQuant repo layout (set HARTQUANT_ROOT below)
-------------------------------------------------
Hart_Quantitative_Research/
+-- files/
    +-- high_confidence_picks/
    +-- ai_ideas/
    +-- daily_suggestions/
    +-- politician_trades/
"""


import json
import logging
import sys
from pathlib import Path

import pandas as pd

# -- Logging ------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("extract_hartquant")

# -- Paths -- edit HARTQUANT_ROOT to point at your local clone -----------------
HARTQUANT_ROOT = Path("./HartQuant/Hart_Quantitative_Research")
FILES_DIR      = HARTQUANT_ROOT / "files"
OUTPUT_DIR     = Path("./training_data")


# =======
# Helpers
# =======

def _mid(lo: object, hi: object) -> float | None:
    try:
        return (float(lo) + float(hi)) / 2  # type: ignore[arg-type]
    except Exception:
        return None


def _safe_read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("Could not read %s: %s", path, exc)
        return None


def _check_files_dir() -> bool:
    if not FILES_DIR.exists():
        log.error(
            "HartQuant files directory not found: %s\n"
            "Edit HARTQUANT_ROOT in extract_hartquant.py to point at your local clone.",
            FILES_DIR.resolve(),
        )
        return False
    return True


# ===============================================================================
# 1. Pick outcomes  ->  your primary labels
# ===============================================================================

def _sharpe_label(record: dict) -> float | None:
    ret  = record.get("return_pct")
    days = record.get("holding_days") or 5
    if ret is None:
        return None
    annual_factor = (252 / max(days, 1)) ** 0.5
    return round(float(ret) * annual_factor, 4)


def extract_pick_outcomes() -> pd.DataFrame:
    """
    Pulls every closed pick (target_hit / stop_hit / expired) from the
    high_confidence_picks JSON files.

    Returns columns:
        ticker, model_type, horizon, pick_date, entry_price, target_price,
        stop_price, close_price, return_pct, holding_days, status,
        label (0/1/2), sharpe_label
    """
    picks_dir = FILES_DIR / "high_confidence_picks"
    if not picks_dir.exists():
        log.warning("high_confidence_picks directory not found: %s", picks_dir)
        return pd.DataFrame()

    rows: list[dict] = []
    label_map = {"stop_hit": 0, "expired": 1, "target_hit": 2}

    for path in sorted(picks_dir.glob("high_confidence_picks_*.json")):
        payload = _safe_read_json(path)
        if not isinstance(payload, (dict, list)):
            continue
        # payload may be a dict with a "records" key or a bare list
        records = (
            payload.get("records", [])
            if isinstance(payload, dict)
            else payload
        )
        for record in records:
            if not isinstance(record, dict):
                continue
            status = record.get("status")
            if status not in label_map:
                continue
            rows.append({
                "ticker":        record.get("ticker"),
                "model_type":    record.get("model_type"),
                "horizon":       record.get("horizon"),
                "pick_date":     record.get("pick_date"),
                "entry_price":   record.get("entry_price"),
                "target_price":  record.get("target_price"),
                "stop_price":    record.get("stop_price"),
                "close_price":   record.get("close_price"),
                "return_pct":    record.get("return_pct"),
                "holding_days":  record.get("holding_days"),
                "status":        status,
                "label":         label_map[status],
                "sharpe_label":  _sharpe_label(record),
            })

    if not rows:
        log.warning("No closed pick records found -- check high_confidence_picks files.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["pick_date"] = pd.to_datetime(df["pick_date"], errors="coerce")
    log.info("Extracted %d closed pick records", len(df))
    return df


# ===============================================================================
# 2. AI ideas scores  ->  pre-computed composite signals
# ===============================================================================

def extract_ai_ideas_scores() -> pd.DataFrame:
    """
    Pulls per-ticker, per-horizon scores from every ai_ideas_YYYY-MM-DD.json.

    Returns columns:
        date, ticker, horizon, composite_score, price_score, fund_score,
        news_score, rating, confidence, setup_quality, primary_driver,
        pre_rank_score, news_sentiment, sector,
        week_return_pct, month_return_pct, rel_volume, breakout_20d,
        volatility_pct,
        entry_price, target_price, stop_loss_price,  <- trade setup
        upside_pct, downside_pct, risk_reward_ratio
    """
    ai_dir = FILES_DIR / "ai_ideas"
    if not ai_dir.exists():
        log.warning("ai_ideas directory not found: %s", ai_dir)
        return pd.DataFrame()

    rows: list[dict] = []

    for path in sorted(ai_dir.glob("ai_ideas_*.json")):
        # Skip latest.json -- it's a copy of the most recent dated file
        if path.stem == "latest":
            continue
        date_str = path.stem.replace("ai_ideas_", "")
        payload  = _safe_read_json(path)
        if not isinstance(payload, dict):
            continue

        for horizon, data in (payload.get("horizons") or {}).items():
            if not isinstance(data, dict):
                continue
            for idea in (data.get("ideas") or []):
                if not isinstance(idea, dict):
                    continue
                price_m  = idea.get("price_metrics") or {}
                trade_s  = idea.get("trade_setup")   or {}
                rows.append({
                    # Identity
                    "date":               date_str,
                    "ticker":             idea.get("ticker"),
                    "horizon":            horizon,
                    # Scores
                    "composite_score":    idea.get("composite_score"),
                    "price_score":        idea.get("price_score"),
                    "fund_score":         idea.get("fund_score"),
                    "news_score":         idea.get("news_score"),
                    "pre_rank_score":     idea.get("pre_rank_score"),
                    # AI judgment
                    "rating":             idea.get("rating"),
                    "confidence":         idea.get("confidence"),
                    "setup_quality":      idea.get("setup_quality"),
                    "primary_driver":     idea.get("primary_driver"),
                    "news_sentiment":     idea.get("news_sentiment"),
                    "sector":             idea.get("sector"),
                    # Price metrics
                    "week_return_pct":    price_m.get("week_return_pct"),
                    "month_return_pct":   price_m.get("month_return_pct"),
                    "rel_volume":         price_m.get("relative_volume_20d"),
                    "breakout_20d":       price_m.get("breakout_20d"),
                    "volatility_pct":     price_m.get("volatility_pct"),
                    # Trade setup (from Tiingo-priced levels)
                    "reference_price":    idea.get("reference_price"),
                    "entry_price":        trade_s.get("entry_price"),
                    "target_price":       trade_s.get("target_price"),
                    "stop_loss_price":    trade_s.get("stop_loss_price"),
                    "upside_pct":         trade_s.get("upside_pct"),
                    "downside_pct":       trade_s.get("downside_pct"),
                    "risk_reward_ratio":  trade_s.get("risk_reward_ratio"),
                })

    if not rows:
        log.warning("No AI ideas found -- check ai_ideas directory.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    log.info(
        "Extracted %d AI idea rows across %d dates",
        len(df),
        df["date"].nunique(),
    )
    return df


# ===============================================================================
# 3. Quant suggestion features  ->  rule-based signal vectors
# ===============================================================================

def extract_quant_features() -> pd.DataFrame:
    """
    Pulls every horizon CSV from daily_suggestions plus the main
    feats_full_ex.csv feature dump.

    Returns a combined DataFrame -- columns vary by source file but always
    include: ticker, date, horizon, score (where present).
    """
    sugg_dir = FILES_DIR / "daily_suggestions"
    if not sugg_dir.exists():
        log.warning("daily_suggestions directory not found: %s", sugg_dir)
        return pd.DataFrame()

    dfs: list[pd.DataFrame] = []

    # Primary labeled feature file
    feats_path = sugg_dir / "feats_full_ex.csv"
    if feats_path.exists():
        df = pd.read_csv(feats_path)
        df["source"] = "feats_full_ex"
        dfs.append(df)
        log.info("Loaded feats_full_ex.csv: %d rows, %d cols", len(df), len(df.columns))

    # Per-horizon dated CSVs
    for horizon in ("short_term", "swing_term", "long_term"):
        paths = sorted(sugg_dir.glob(f"{horizon}_suggestions_*.csv"))
        for path in paths:
            try:
                date_str = path.stem.split("_suggestions_")[1]
                df = pd.read_csv(path)
                df["horizon"] = horizon
                df["date"]    = pd.to_datetime(date_str, format="%Y%m%d", errors="coerce")
                df["source"]  = f"{horizon}_suggestions"
                dfs.append(df)
            except Exception as exc:
                log.warning("Skipping %s: %s", path.name, exc)

    if not dfs:
        log.warning("No quant suggestion files found.")
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    log.info("Extracted %d total quant suggestion rows", len(combined))
    return combined


# ===============================================================================
# 4. Politician trade flow  ->  congressional signal
# ===============================================================================

def extract_politician_flow() -> pd.DataFrame:
    """
    Reads politician_trades_90d.json and returns a daily net-flow
    aggregate per ticker.

    Columns: ticker, transaction_date, net_flow, trade_count,
             buy_count, sell_count
    """
    trade_dir = FILES_DIR / "politician_trades"
    # Prefer 90-day file; fall back to 30-day
    candidates = [
        trade_dir / "politician_trades_90d.json",
        trade_dir / "politician_trades_30d.json",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        log.warning("No politician_trades JSON found in %s", trade_dir)
        return pd.DataFrame()

    payload = _safe_read_json(path)
    if payload is None:
        return pd.DataFrame()

    trades = payload if isinstance(payload, list) else payload.get("trades", [])
    if not trades:
        log.warning("politician_trades file is empty or has no 'trades' key.")
        return pd.DataFrame()

    rows: list[dict] = []
    for trade in trades:
        if not isinstance(trade, dict):
            continue
        rows.append({
            "ticker":           trade.get("ticker"),
            "transaction_date": trade.get("transaction_date"),
            "transaction_type": trade.get("transaction_type"),
            "amount_min":       trade.get("amount_min"),
            "amount_max":       trade.get("amount_max"),
            "amount_mid":       _mid(trade.get("amount_min"), trade.get("amount_max")),
            "chamber":          trade.get("chamber"),
            "party":            trade.get("party"),
        })

    df = pd.DataFrame(rows)
    df = df[df["ticker"].notna() & (df["ticker"] != "")]
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    df = df.dropna(subset=["transaction_date"])

    # Signed amount: purchases = positive, sales = negative
    df["signed_amount"] = df.apply(
        lambda r: r["amount_mid"]
        if str(r.get("transaction_type") or "").lower() in {"purchase", "buy"}
        else -(r["amount_mid"] or 0),
        axis=1,
    )

    agg = (
        df.groupby(["ticker", "transaction_date"])
        .agg(
            net_flow    =("signed_amount", "sum"),
            trade_count =("signed_amount", "count"),
            buy_count   =("transaction_type", lambda x: x.str.lower().isin({"purchase", "buy"}).sum()),
            sell_count  =("transaction_type", lambda x: (~x.str.lower().isin({"purchase", "buy"})).sum()),
        )
        .reset_index()
    )
    log.info("Extracted %d daily politician flow rows for %d tickers", len(agg), agg["ticker"].nunique())
    return agg


# ===============================================================================
# 5. Market indices cache  ->  broad market context features
# ===============================================================================

def extract_market_indices() -> pd.DataFrame:
    """
    Reads files/market_cache/indices.json and returns a tidy DataFrame.
    Useful as market-regime context features for training.
    """
    path = FILES_DIR / "market_cache" / "indices.json"
    if not path.exists():
        log.warning("Market indices cache not found: %s", path)
        return pd.DataFrame()

    payload = _safe_read_json(path)
    if not isinstance(payload, dict):
        return pd.DataFrame()

    rows: list[dict] = []
    indices = payload.get("indices") or payload.get("data") or []
    if isinstance(indices, list):
        for item in indices:
            if isinstance(item, dict):
                rows.append(item)
    elif isinstance(payload, dict):
        # Sometimes structured as {ticker: {price, change, ...}}
        for ticker, data in payload.items():
            if isinstance(data, dict):
                rows.append({"ticker": ticker, **data})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    log.info("Extracted %d market index rows", len(df))
    return df


# ===============================================================================
# 6. Run all extractions
# ===============================================================================

def run(*, skip_missing: bool = True) -> dict[str, pd.DataFrame]:
    """
    Runs all extractors and writes parquet files to OUTPUT_DIR.

    Parameters
    ----------
    skip_missing : bool
        If True (default), continue if a source directory is missing.
        If False, raise on the first missing path.

    Returns
    -------
    dict mapping dataset name -> DataFrame (useful when importing as a module)
    """
    if not _check_files_dir():
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pd.DataFrame] = {}

    tasks = [
        ("pick_outcomes",    extract_pick_outcomes),
        ("ai_ideas_scores",  extract_ai_ideas_scores),
        ("quant_features",   extract_quant_features),
        ("politician_flow",  extract_politician_flow),
        ("market_indices",   extract_market_indices),
    ]

    for name, fn in tasks:
        print(f"\n{'-'*55}")
        print(f"  Extracting: {name}")
        print(f"{'-'*55}")
        try:
            df = fn()
        except Exception as exc:
            log.error("Extractor '%s' failed: %s", name, exc)
            if not skip_missing:
                raise
            df = pd.DataFrame()

        if df.empty:
            log.warning("  -> No data extracted for '%s' -- skipping parquet write.", name)
            results[name] = df
            continue

        out_path = OUTPUT_DIR / f"{name}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"  -> {len(df):,} rows written to {out_path}")
        results[name] = df

    print(f"\n{'='*55}")
    print(f"  All done. Output directory: {OUTPUT_DIR.resolve()}")
    print(f"{'='*55}\n")
    return results


if __name__ == "__main__":
    run()
