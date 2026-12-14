# extract_data/pull_fundamentals.py
"""
Pulls quarterly fundamental data for all non-ETF tickers.

Primary  : SEC EDGAR XBRL API (data.sec.gov) -- free, no key, full history back to ~2009
Fallback : yfinance -- used when EDGAR has < 4 quarterly rows for a ticker

Output
------
training_data/fundamentals_quarterly.parquet
  columns: ticker, date, revenue, net_income, eps_diluted, gross_profit,
           total_assets, equity, total_liabilities, fcf, shares_outstanding

Run add_fundamental_features.py after this to merge into ohlcv_master.

Usage
-----
python extract_data/pull_fundamentals.py
python extract_data/pull_fundamentals.py --tickers AAPL,MSFT,AMZN
"""

import argparse
import logging
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("pull_fundamentals")

OUTPUT_DIR    = PROJECT_ROOT / "training_data"
MANIFEST_PATH = OUTPUT_DIR / "ticker_manifest.parquet"
QUARTERLY_OUT = OUTPUT_DIR / "fundamentals_quarterly.parquet"

EDGAR_AGENT   = os.environ.get("EDGAR_USER_AGENT", "HartQuant")
MIN_EDGAR_ROWS = 4   # fall back to yfinance if fewer quarterly rows returned

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": EDGAR_AGENT, "Accept-Encoding": "gzip, deflate"})

# XBRL concept lists -- all matching concepts are merged (pre/post ASC-606 unified)
_REVENUE  = ["RevenueFromContractWithCustomerExcludingAssessedTax",
             "RevenueFromContractWithCustomerIncludingAssessedTax",
             "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet",
             "RevenuesNetOfInterestExpense"]
_NET_INC  = ["NetIncomeLoss"]
_EPS      = ["EarningsPerShareDiluted"]
_ASSETS   = ["Assets"]
_EQUITY   = ["StockholdersEquity",
             "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
_LIAB     = ["Liabilities"]
_OPCF     = ["NetCashProvidedByUsedInOperatingActivities"]
_CAPEX    = ["PaymentsToAcquirePropertyPlantAndEquipment"]
_GROSS_P  = ["GrossProfit"]
_SHARES   = ["CommonStockSharesOutstanding"]

# yfinance column -> our column name
_YF_INCOME  = {"Total Revenue": "revenue", "Net Income": "net_income",
                "Diluted EPS": "eps_diluted", "Gross Profit": "gross_profit"}
_YF_BALANCE = {"Total Assets": "total_assets",
               "Stockholders Equity": "equity",
               "Total Liabilities Net Minority Interest": "total_liabilities"}
_YF_CF      = {"Free Cash Flow": "fcf"}


# -- EDGAR helpers -------------------------------------------------------------

@lru_cache(maxsize=1)
def _cik_map() -> dict[str, int]:
    resp = _SESSION.get("https://www.sec.gov/files/company_tickers.json", timeout=20)
    resp.raise_for_status()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in resp.json().values()}


def _fetch_facts(cik: int) -> dict | None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    try:
        resp = _SESSION.get(url, timeout=30)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        log.debug("EDGAR facts fetch failed CIK %d: %s", cik, e)
        return None


def _duration_series(usgaap: dict, concepts: list[str]) -> pd.DataFrame:
    """Quarterly (~=3-month) duration facts -- aggregates all matching concepts.

    Collects across every concept in the list so pre/post ASC-606 taxonomy
    changes (e.g. Revenues -> RevenueFromContractWithCustomerExcludingAssessedTax)
    are unified into one continuous series. Deduplicates by date keeping the
    most-recently-filed value.
    """
    all_rows = []
    for concept in concepts:
        units = usgaap.get(concept, {}).get("units", {})
        data = units.get("USD") or units.get("USD/shares") or []
        for item in data:
            if item.get("form") not in ("10-Q", "10-K"):
                continue
            end, start, val = item.get("end"), item.get("start"), item.get("val")
            if val is None or not end or not start:
                continue
            if not (80 <= (pd.Timestamp(end) - pd.Timestamp(start)).days <= 99):
                continue
            all_rows.append({"date": pd.Timestamp(end), "val": float(val),
                             "filed": pd.Timestamp(item.get("filed", "1900-01-01"))})
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    return df.sort_values("filed").groupby("date")["val"].last().reset_index()


def _instant_series(usgaap: dict, concepts: list[str]) -> pd.DataFrame:
    """Instant (point-in-time) USD facts -- balance sheet items.

    Aggregates across all matching concepts; deduplicates by date keeping
    the most-recently-filed value.
    """
    all_rows = []
    for concept in concepts:
        data = usgaap.get(concept, {}).get("units", {}).get("USD", [])
        for item in data:
            if item.get("form") not in ("10-Q", "10-K"):
                continue
            end, val = item.get("end"), item.get("val")
            if val is None or not end:
                continue
            all_rows.append({"date": pd.Timestamp(end), "val": float(val),
                             "filed": pd.Timestamp(item.get("filed", "1900-01-01"))})
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    return df.sort_values("filed").groupby("date")["val"].last().reset_index()


def _shares_series(usgaap: dict, concepts: list[str]) -> pd.DataFrame:
    """Instant shares-outstanding facts (units='shares', not USD)."""
    all_rows = []
    for concept in concepts:
        data = usgaap.get(concept, {}).get("units", {}).get("shares", [])
        for item in data:
            if item.get("form") not in ("10-Q", "10-K"):
                continue
            end, val = item.get("end"), item.get("val")
            if val is None or not end:
                continue
            all_rows.append({"date": pd.Timestamp(end), "val": float(val),
                             "filed": pd.Timestamp(item.get("filed", "1900-01-01"))})
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    return df.sort_values("filed").groupby("date")["val"].last().reset_index()


def _edgar_ticker(ticker: str, cik: int) -> pd.DataFrame | None:
    facts = _fetch_facts(cik)
    if not facts:
        return None
    usgaap = facts.get("facts", {}).get("us-gaap", {})
    if not usgaap:
        return None

    rev    = _duration_series(usgaap, _REVENUE).rename(columns={"val": "revenue"})
    if rev.empty:
        return None  # revenue is the mandatory spine

    ni     = _duration_series(usgaap, _NET_INC).rename(columns={"val": "net_income"})
    eps    = _duration_series(usgaap, _EPS).rename(columns={"val": "eps_diluted"})
    opcf   = _duration_series(usgaap, _OPCF).rename(columns={"val": "opcf"})
    capex  = _duration_series(usgaap, _CAPEX).rename(columns={"val": "capex"})
    gp     = _duration_series(usgaap, _GROSS_P).rename(columns={"val": "gross_profit"})
    assets = _instant_series(usgaap, _ASSETS).rename(columns={"val": "total_assets"})
    equity = _instant_series(usgaap, _EQUITY).rename(columns={"val": "equity"})
    liab   = _instant_series(usgaap, _LIAB).rename(columns={"val": "total_liabilities"})
    shares = _shares_series(usgaap, _SHARES).rename(columns={"val": "shares_outstanding"})

    result = rev.copy()
    for df in [ni, eps, gp, assets, equity, liab, opcf, capex, shares]:
        if not df.empty:
            result = result.merge(df, on="date", how="left")

    # FCF = operating cash flow - capex (capex reported as positive outflow)
    if "opcf" in result.columns:
        cap = result["capex"].fillna(0) if "capex" in result.columns else 0
        result["fcf"] = result["opcf"] - cap
    result = result.drop(columns=["opcf", "capex"], errors="ignore")

    result.insert(0, "ticker", ticker)
    result = result.sort_values("date")
    return result if len(result) >= MIN_EDGAR_ROWS else None


# -- yfinance fallback ---------------------------------------------------------

def _yf_ticker(ticker: str) -> pd.DataFrame | None:
    try:
        t = yf.Ticker(ticker)
        parts = []
        for df_raw, col_map in [
            (t.quarterly_financials,    _YF_INCOME),
            (t.quarterly_balance_sheet, _YF_BALANCE),
            (t.quarterly_cashflow,      _YF_CF),
        ]:
            if df_raw is None or df_raw.empty:
                continue
            df_t = df_raw.T.reset_index().rename(columns={"index": "date"})
            rename = {k: v for k, v in col_map.items() if k in df_t.columns}
            df_t = df_t.rename(columns=rename)
            keep = ["date"] + list(rename.values())
            parts.append(df_t[[c for c in keep if c in df_t.columns]])

        if not parts:
            return None

        merged = parts[0]
        for part in parts[1:]:
            merged = merged.merge(part, on="date", how="outer")

        merged["date"] = pd.to_datetime(merged["date"]).dt.tz_localize(None)
        merged.insert(0, "ticker", ticker)
        return merged.sort_values("date")
    except Exception as e:
        log.debug("yfinance failed %s: %s", ticker, e)
        return None


# -- main ----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--out",      default=str(QUARTERLY_OUT))
    parser.add_argument("--tickers",  default=None, help="Comma-separated subset for testing.")
    parser.add_argument("--delay",    type=float, default=0.15,
                        help="Seconds between tickers (SEC asks <=10 req/s).")
    parser.add_argument("--force", action="store_true", help="Re-pull all tickers even if already in parquet.")
    args = parser.parse_args()

    manifest = pd.read_parquet(args.manifest)
    cat_col  = manifest.get("category", pd.Series(dtype=str))
    is_etf   = cat_col.str.contains("etf", case=False, na=False)
    tickers  = manifest[~is_etf]["ticker"].tolist()

    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]

    log.info("Pulling fundamentals for %d tickers (EDGAR primary, yfinance fallback)", len(tickers))

    log.info("Loading EDGAR CIK map ...")
    try:
        cik_map = _cik_map()
        log.info("  %d tickers in CIK map", len(cik_map))
    except Exception as e:
        log.warning("CIK map unavailable (%s) -- yfinance only", e)
        cik_map = {}

    out_path = Path(args.out)
    existing     = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    already_done = set(existing["ticker"].unique()) if (not existing.empty and not args.force) else set()

    parts = [existing] if not existing.empty else []
    edgar_ok, yf_ok, fail, skip = 0, 0, 0, 0

    for i, ticker in enumerate(tickers):
        if ticker in already_done:
            skip += 1
            continue

        df, source = None, "edgar"
        cik = cik_map.get(ticker.upper())
        if cik:
            try:
                df = _edgar_ticker(ticker, cik)
            except Exception as e:
                log.debug("EDGAR error %s: %s", ticker, e)

        if df is None:
            source = "yfinance"
            try:
                df = _yf_ticker(ticker)
            except Exception as e:
                log.debug("yfinance error %s: %s", ticker, e)

        if df is not None and not df.empty:
            parts.append(df)
            if source == "edgar":
                edgar_ok += 1
            else:
                yf_ok += 1
            done = edgar_ok + yf_ok
            if done % 50 == 0:
                log.info("  %d/%d  edgar=%d yf=%d skip=%d fail=%d",
                         i + 1, len(tickers), edgar_ok, yf_ok, skip, fail)
        else:
            fail += 1

        time.sleep(args.delay)

    if not parts:
        log.error("No data pulled.")
        return

    result = pd.concat(parts, ignore_index=True)
    result = result.drop_duplicates(subset=["ticker", "date"], keep="last")
    result = result.sort_values(["ticker", "date"])
    result.to_parquet(out_path, index=False)

    cols = [c for c in result.columns if c not in ("ticker", "date")]
    log.info("Saved %s: %d rows, %d tickers, cols=%s",
             out_path, len(result), result["ticker"].nunique(), cols)
    log.info("Sources: edgar=%d yfinance=%d skip=%d fail=%d", edgar_ok, yf_ok, skip, fail)
    log.info("Next: python extract_data/add_fundamental_features.py")


if __name__ == "__main__":
    main()
