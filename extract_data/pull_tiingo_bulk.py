# extractor/pull_tiingo_bulk.py
"""
Pulls 3 years of daily OHLCV from Tiingo for:
  - SPY + broad market ETFs
  - Mag 7 (AAPL, MSFT, AMZN, NVDA, GOOGL, META, TSLA)
  - Commodity proxies (GLD, SLV, USO, CPER, UNG, DBA)
  - Macro / fixed-income ETFs (TLT, HYG, UUP, VXX, etc.)
  - Sector ETFs (XLF, XLK, XLE, XLV, ...)
  - 100 diversified individual stocks across all sectors

Output
------
training_data/
    ohlcv/
        {TICKER}.parquet          <- one file per ticker (resumable)
    ohlcv_master.parquet          <- all tickers combined
    ticker_manifest.parquet       <- metadata: category, sector, name

Expected project layout
-----------------------
stock_model/
+-- extractor/
|   +-- pull_tiingo_bulk.py  <- this file
+-- platform_apis/
|   +-- __init__.py
|   +-- tiingo_api.py
|   +-- secrets.py
+-- secrets/
    +-- tiingo_api_token.json   <- put your Tiingo token here
"""

import logging
import random
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

# -- Add project root to path so platform_apis is importable ------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from platform_apis.tiingo_api import (
    get_daily_prices,
    REQUEST_MIN_INTERVAL,
)  # noqa: E402

# -- Logging -------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("pull_tiingo_bulk")

# -- Config --------------------------------------------------------------------
OUTPUT_DIR = Path("./training_data")
OHLCV_DIR = OUTPUT_DIR / "ohlcv"
YEARS_BACK = 8
END_DATE = date.today()
START_DATE = END_DATE - timedelta(days=int(YEARS_BACK * 365.25))
SLEEP_BUFFER = 0.05  # extra seconds on top of the API's own throttle
RANDOM_SEED = 42  # reproducible random sample


# ===============================================================================
# Ticker universe definitions
# ===============================================================================

# -- Macro / Market -------------------------------------------------------------
MARKET_ETFS: dict[str, str] = {
    "SPY": "S&P 500 ETF",
    "QQQ": "NASDAQ-100 ETF",
    "IWM": "Russell 2000 ETF",
    "DIA": "Dow Jones ETF",
    "MDY": "S&P 400 Mid-Cap ETF",
    "VTI": "Total US Market ETF",
}

# -- Mag 7 ---------------------------------------------------------------------
MAG7: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "AMZN": "Amazon",
    "NVDA": "NVIDIA",
    "GOOGL": "Alphabet",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
}

# -- Commodity ETF proxies ------------------------------------------------------
# Tiingo supports ETFs well. Futures symbols vary; ETF proxies are safer.
COMMODITIES: dict[str, str] = {
    "GLD": "Gold (SPDR Gold Shares)",
    "IAU": "Gold (iShares, lower cost alt to GLD)",
    "SLV": "Silver (iShares Silver Trust)",
    "SIVR": "Silver (Aberdeen Physical Silver -- alt)",
    "USO": "Crude Oil (US Oil Fund)",
    "BNO": "Brent Oil (US Brent Oil Fund)",
    "CPER": "Copper (US Copper Index Fund)",
    "UNG": "Natural Gas (US Natural Gas Fund)",
    "DBA": "Agriculture (Invesco DB Agriculture)",
    "PDBC": "Broad Commodities (Invesco Optimum Yield)",
    "GSG": "Broad Commodities (iShares S&P GSCI)",
    "WEAT": "Wheat (Teucrium Wheat)",
    "CORN": "Corn (Teucrium Corn)",
}

# -- Macro / Fixed Income / Volatility -----------------------------------------
MACRO_ETFS: dict[str, str] = {
    # Bonds
    "TLT": "20+ Year Treasury Bond ETF",
    "IEF": "7-10 Year Treasury Bond ETF",
    "SHY": "1-3 Year Treasury Bond ETF",
    "HYG": "High Yield Corporate Bond ETF",
    "LQD": "Investment Grade Corporate Bond ETF",
    "EMB": "Emerging Market Bond ETF",
    "TIP": "TIPS (Inflation-Protected) ETF",
    # Dollar / FX
    "UUP": "US Dollar Bullish ETF (DXY proxy)",
    "FXE": "Euro ETF",
    # Volatility
    "VIXY": "VIX Short-Term Futures ETF",
    # International
    "EEM": "Emerging Markets ETF",
    "EFA": "Developed Markets ex-US ETF",
    "EWJ": "Japan ETF",
    "FXI": "China Large-Cap ETF",
    # Real Assets
    "VNQ": "US REITs ETF",
    "MLPA": "MLP ETF (pipeline/midstream energy)",
}

# -- Sector ETFs ----------------------------------------------------------------
SECTOR_ETFS: dict[str, str] = {
    "XLF": "Financials",
    "XLK": "Technology",
    "XLE": "Energy",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLC": "Communication Services",
    "XLU": "Utilities",
    "XBI": "Biotech (SPDR)",
    "SMH": "Semiconductors (VanEck)",
    "ARKK": "ARK Innovation (growth/speculative proxy)",
}

# -- 100 Diversified Individual Stocks -----------------------------------------
# Manually curated for sector diversity, liquidity, and training signal quality.
# Grouped by sector -- we random-sample 100 from this pool so the model
# sees balanced representation across the market.
_STOCK_POOL: dict[str, list[str]] = {
    "Technology": [
        "AAPL",
        "MSFT",
        "NVDA",
        "AVGO",
        "AMD",
        "INTC",
        "QCOM",
        "TXN",
        "MU",
        "AMAT",
        "KLAC",
        "LRCX",
        "MRVL",
        "ARM",
        "ADI",
        "MCHP",
        "SWKS",
        "MPWR",
        "ONTO",
    ],
    "Internet/Software": [
        "AMZN",
        "GOOGL",
        "META",
        "NFLX",
        "CRM",
        "ADBE",
        "NOW",
        "SNOW",
        "PLTR",
        "DDOG",
        "ZS",
        "NET",
        "CRWD",
        "MDB",
        "OKTA",
        "GTLB",
        "HUBS",
        "WDAY",
        "VEEV",
    ],
    "Financials": [
        "JPM",
        "BAC",
        "GS",
        "MS",
        "WFC",
        "C",
        "BLK",
        "V",
        "MA",
        "AXP",
        "SPGI",
        "MCO",
        "ICE",
        "CME",
        "SCHW",
        "COF",
        "USB",
        "PNC",
        "TFC",
    ],
    "Healthcare": [
        "UNH",
        "JNJ",
        "LLY",
        "PFE",
        "ABBV",
        "MRK",
        "TMO",
        "ABT",
        "DHR",
        "ISRG",
        "REGN",
        "VRTX",
        "AMGN",
        "GILD",
        "BMY",
        "BSX",
        "SYK",
        "ZBH",
        "EW",
    ],
    "Consumer_Discretionary": [
        "TSLA",
        "AMZN",
        "HD",
        "LOW",
        "MCD",
        "SBUX",
        "NKE",
        "TGT",
        "BKNG",
        "ABNB",
        "MAR",
        "YUM",
        "CMG",
        "ROST",
        "TJX",
        "DG",
        "DLTR",
    ],
    "Consumer_Staples": [
        "WMT",
        "COST",
        "PG",
        "KO",
        "PEP",
        "PM",
        "MO",
        "CL",
        "KMB",
        "GIS",
        "K",
        "CPB",
        "HRL",
    ],
    "Energy": [
        "XOM",
        "CVX",
        "COP",
        "SLB",
        "HAL",
        "EOG",
        "PSX",
        "VLO",
        "MPC",
        "PXD",
        "DVN",
        "OXY",
        "HES",
        "APA",
        "MRO",
    ],
    "Industrials": [
        "GE",
        "HON",
        "CAT",
        "DE",
        "LMT",
        "RTX",
        "NOC",
        "BA",
        "UPS",
        "FDX",
        "MMM",
        "EMR",
        "ETN",
        "ROK",
        "PH",
        "GD",
        "TDG",
    ],
    "Materials": [
        "LIN",
        "APD",
        "NEM",
        "FCX",
        "NUE",
        "VMC",
        "MLM",
        "ALB",
        "MP",
        "STLD",
        "CF",
    ],
    "Real_Estate": [
        "AMT",
        "PLD",
        "EQIX",
        "SPG",
        "PSA",
        "O",
        "DLR",
        "WY",
        "AVB",
    ],
    "Utilities": [
        "NEE",
        "DUK",
        "SO",
        "AEP",
        "EXC",
        "XEL",
        "PCG",
        "ED",
    ],
    "Communication": [
        "GOOGL",
        "META",
        "NFLX",
        "DIS",
        "CMCSA",
        "T",
        "VZ",
        "TMUS",
        "CHTR",
    ],
    "Biotech": [
        "MRNA",
        "BIIB",
        "ILMN",
        "INCY",
        "EXAS",
        "SGEN",
        "ALNY",
        "SRPT",
        "NBIX",
    ],
}


def _load_mass_tickers(csv_path: Path) -> list[str]:
    """Parse a CSV of comma-separated tickers, skipping lines starting with #."""
    tickers: list[str] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip().startswith("#"):
                continue
            tickers.extend(t.strip() for t in line.split(",") if t.strip())
    return tickers


def _build_stock_sample(
    n: int,
    seed: int = RANDOM_SEED,
    flat_list: list[str] | None = None,
) -> dict[str, str]:
    """
    Random-sample `n` stocks from the pool.

    If `flat_list` is provided (e.g. from mass_tickers_list.csv) it is used
    directly as the pool with a simple random sample -- no sector stratification.
    Otherwise falls back to the stratified sample from _STOCK_POOL.
    """
    rng = random.Random(seed)

    if flat_list is not None:
        seen: set[str] = set()
        deduped = [t for t in flat_list if not (t in seen or seen.add(t))]  # type: ignore[func-returns-value]
        chosen = rng.sample(deduped, min(n, len(deduped)))
        log.info(
            "Stock sample: %d tickers from mass ticker list (seed=%d)",
            len(chosen),
            seed,
        )
        return {t: "individual" for t in chosen}

    rng = random.Random(seed)
    sectors = list(_STOCK_POOL.keys())
    per_sector = max(1, n // len(sectors))
    remainder = n - per_sector * len(sectors)

    selected: dict[str, str] = {}
    for sector in sectors:
        pool = list(dict.fromkeys(_STOCK_POOL[sector]))  # dedupe, preserve order
        k = min(per_sector, len(pool))
        chosen = rng.sample(pool, k)
        for ticker in chosen:
            selected[ticker] = sector

    # Fill remainder from a flat pool of anything not yet selected
    flat_remaining = [
        (ticker, sector)
        for sector, tickers in _STOCK_POOL.items()
        for ticker in tickers
        if ticker not in selected
    ]
    rng.shuffle(flat_remaining)
    for ticker, sector in flat_remaining[:remainder]:
        selected[ticker] = sector

    log.info(
        "Stock sample: %d tickers across %d sectors (seed=%d)",
        len(selected),
        len({v for v in selected.values()}),
        seed,
    )
    return selected


# ===============================================================================
# yfinance metadata enrichment (sector, exchange, mktcap) for mass-list tickers
# ===============================================================================

# yfinance sector strings -> project _SECTOR_MAP keys (build_graphs.py)
_YF_SECTOR_MAP: dict[str, str] = {
    "Technology": "Technology",
    "Communication Services": "Communication",
    "Consumer Cyclical": "Consumer_Discretionary",
    "Consumer Defensive": "Consumer_Staples",
    "Financial Services": "Financials",
    "Healthcare": "Healthcare",
    "Industrials": "Industrials",
    "Basic Materials": "Materials",
    "Real Estate": "Real_Estate",
    "Energy": "Energy",
    "Utilities": "Utilities",
}

# yfinance exchange codes -> manifest "exchange" values expected by _EXCHANGE_MAP
_YF_EXCHANGE_MAP: dict[str, str] = {
    "NMS": "NASDAQ",
    "NGM": "NASDAQ",
    "NCM": "NASDAQ",
    "NYQ": "NYSE",
    "ASE": "NYSE",
    "PCX": "NYSE",
}


def _mktcap_class(mktcap: float | int | None) -> str:
    if not mktcap:
        return "large"
    if mktcap >= 200e9:
        return "mega"
    if mktcap >= 10e9:
        return "large"
    if mktcap >= 2e9:
        return "mid"
    if mktcap >= 300e6:
        return "small"
    return "micro"


def _fetch_yfinance_metadata(tickers: list[str]) -> dict[str, dict]:
    """
    Fetch sector, name, exchange, mktcap_class, industry from yfinance.
    Returns {ticker: {name, sector, industry, exchange, mktcap_class}}.
    Failures leave that ticker with an empty dict (graceful -- manifest uses defaults).
    """
    try:
        import yfinance as yf
    except ImportError:
        log.warning(
            "yfinance not installed -- skipping metadata enrichment. pip install yfinance"
        )
        return {}

    # yfinance logs 404/500 HTTP errors at ERROR level internally; suppress them
    # since we catch and handle every exception below.
    import logging as _logging

    _logging.getLogger("yfinance").setLevel(_logging.CRITICAL)

    result: dict[str, dict] = {}
    for i, t in enumerate(tickers):
        try:
            info = yf.Ticker(t).info
            yf_sect = info.get("sector") or ""
            industry = info.get("industry") or ""

            # Biotechs sit inside Healthcare in yfinance; give them their own bucket
            if "Biotechnology" in industry:
                sector = "Biotech"
            # Software/Internet companies inside Technology
            elif yf_sect == "Technology" and any(
                kw in industry for kw in ("Software", "Internet", "Information")
            ):
                sector = "Internet/Software"
            else:
                sector = _YF_SECTOR_MAP.get(yf_sect, yf_sect or "")

            exch_raw = info.get("exchange") or ""
            exchange = _YF_EXCHANGE_MAP.get(exch_raw, "")

            result[t] = {
                "name": info.get("shortName") or info.get("longName") or t,
                "sector": sector,
                "industry": industry,
                "exchange": exchange,
                "mktcap_class": _mktcap_class(info.get("marketCap")),
            }
        except Exception as exc:
            log.debug("yfinance metadata failed for %s: %s", t, exc)
            result[t] = {}

        time.sleep(0.15)
        if (i + 1) % 50 == 0:
            log.info("  yfinance metadata: %d/%d done", i + 1, len(tickers))

    filled = sum(1 for v in result.values() if v)
    log.info("yfinance metadata: %d/%d tickers enriched", filled, len(tickers))
    return result


# ===============================================================================
# Pull helpers
# ===============================================================================


def _normalize_rows(payload: object) -> list[dict]:
    """Accept list or {data: list} from Tiingo."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("data", "results"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
    return []


def _pull_one(
    ticker: str,
    *,
    start: str,
    end: str,
    out_dir: Path,
    force: bool = False,
) -> pd.DataFrame | None:
    """
    Pull daily OHLCV for one ticker and cache to parquet.
    Returns the DataFrame, or None if the pull failed or was skipped.
    """
    out_path = out_dir / f"{ticker}.parquet"
    if out_path.exists() and not force:
        log.debug("  SKIP %s (already cached)", ticker)
        return pd.read_parquet(out_path)

    try:
        payload = get_daily_prices(ticker, start_date=start, end_date=end)
        rows = _normalize_rows(payload)
        if not rows:
            log.warning("  EMPTY  %s -- no rows returned", ticker)
            return None

        df = pd.DataFrame(rows)
        df["ticker"] = ticker.upper()
        df["date"] = pd.to_datetime(df.get("date", df.get("adjDate")), errors="coerce")

        # Standardise column names (Tiingo uses camelCase)
        rename = {
            "adjOpen": "adj_open",
            "adjHigh": "adj_high",
            "adjLow": "adj_low",
            "adjClose": "adj_close",
            "adjVolume": "adj_volume",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

        # Keep only the columns we need
        keep = [
            c
            for c in [
                "ticker",
                "date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "adj_open",
                "adj_high",
                "adj_low",
                "adj_close",
                "adj_volume",
            ]
            if c in df.columns
        ]
        df = df[keep].dropna(subset=["date"]).sort_values("date")

        df.to_parquet(out_path, index=False)
        log.info(
            "  OK     %-8s  %d rows  %s -> %s",
            ticker,
            len(df),
            df["date"].min().date(),
            df["date"].max().date(),
        )
        return df

    except Exception as exc:
        log.warning("  FAIL   %s -- %s", ticker, exc)
        return None


def _build_manifest(
    stock_sample: dict[str, str],
    pulled: dict[str, bool],
    metadata: dict[str, dict] | None = None,
) -> pd.DataFrame:
    """Build a metadata table describing every ticker and its category.

    `metadata` is an optional dict from _fetch_yfinance_metadata.  When present,
    it populates sector, name, exchange, mktcap_class, industry for individual
    stocks.  ETF entries are never overwritten by yfinance data.
    """
    rows: list[dict] = []
    _meta = metadata or {}

    def _add(
        ticker: str,
        category: str,
        sector: str,
        name: str,
        *,
        allow_enrich: bool = False,
    ) -> None:
        m = _meta.get(ticker, {}) if allow_enrich else {}
        rows.append(
            {
                "ticker": ticker,
                "category": category,
                "sector": m.get("sector") or sector,
                "industry": m.get("industry", ""),
                "name": m.get("name") or name,
                "exchange": m.get("exchange", ""),
                "mktcap_class": m.get("mktcap_class", ""),
                "pulled": pulled.get(ticker, False),
            }
        )

    for t, n in MARKET_ETFS.items():
        _add(t, "market_etf", "Market", n)
    for t, n in MAG7.items():
        _add(t, "mag7", "Technology", n)
    for t, n in COMMODITIES.items():
        _add(t, "commodity_etf", "Commodities", n)
    for t, n in MACRO_ETFS.items():
        _add(t, "macro_etf", "Macro", n)
    for t, n in SECTOR_ETFS.items():
        _add(t, "sector_etf", n, f"{n} Sector ETF")
    for t, sector in stock_sample.items():
        _add(t, "individual", sector, t, allow_enrich=True)

    return pd.DataFrame(rows).drop_duplicates(subset=["ticker"])


# ===============================================================================
# Main runner
# ===============================================================================


def run(
    *,
    n_stocks: int = 100,
    seed: int = RANDOM_SEED,
    force: bool = False,
    combine: bool = True,
    ticker_file: Path | None = None,
) -> None:
    """
    Pull all tickers and write to OUTPUT_DIR.

    Parameters
    ----------
    n_stocks : int
        How many individual stocks to sample (default 100).
    seed : int
        Random seed for reproducible stock selection.
    force : bool
        Re-pull even if a parquet file already exists.
    combine : bool
        After pulling, combine all per-ticker parquets into ohlcv_master.parquet.
    ticker_file : Path | None
        Path to a CSV of comma-separated tickers (e.g. mass_tickers_list.csv).
        When provided, overrides the built-in _STOCK_POOL with a flat random sample.
    """
    OHLCV_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    start_str = START_DATE.isoformat()
    end_str = END_DATE.isoformat()

    log.info("Date range : %s -> %s  (%d years)", start_str, end_str, YEARS_BACK)
    log.info("Rate limit : %.3f s between requests", REQUEST_MIN_INTERVAL)

    # Build full ticker list, ordered by importance
    flat_list = _load_mass_tickers(ticker_file) if ticker_file is not None else None
    if flat_list is not None:
        log.info("Ticker file: %s  (%d tickers found)", ticker_file, len(flat_list))
    stock_sample = _build_stock_sample(n=n_stocks, seed=seed, flat_list=flat_list)

    # Fetch yfinance metadata (sector, exchange, mktcap_class) for mass-list stocks.
    # Runs before the OHLCV pull so the manifest is enriched even on a fully-cached run.
    yf_metadata: dict[str, dict] = {}
    if flat_list is not None:
        print(f"\nFetching yfinance metadata for {len(stock_sample)} stocks ...")
        yf_metadata = _fetch_yfinance_metadata(list(stock_sample.keys()))

    # Order: market ETFs first -> Mag 7 -> commodities -> macro -> sectors -> stocks
    ordered: list[tuple[str, str, str]] = []  # (ticker, category, label)
    for t, n in MARKET_ETFS.items():
        ordered.append((t, "market_etf", n))
    for t, n in MAG7.items():
        ordered.append((t, "mag7", n))
    for t, n in COMMODITIES.items():
        ordered.append((t, "commodity_etf", n))
    for t, n in MACRO_ETFS.items():
        ordered.append((t, "macro_etf", n))
    for t, n in SECTOR_ETFS.items():
        ordered.append((t, "sector_etf", n))
    for t, sec in stock_sample.items():
        ordered.append((t, "individual", sec))

    # Deduplicate while preserving order (Mag 7 already in pool)
    seen: set[str] = set()
    deduped: list[tuple[str, str, str]] = []
    for t, cat, label in ordered:
        if t not in seen:
            seen.add(t)
            deduped.append((t, cat, label))

    total = len(deduped)
    pulled = 0
    failed = 0
    skipped = 0
    pull_status: dict[str, bool] = {}

    print(f"\n{'='*60}")
    print(f"  Pulling {total} tickers  ({start_str} -> {end_str})")
    print(f"  Output : {OHLCV_DIR.resolve()}")
    print(f"{'='*60}\n")

    for i, (ticker, category, label) in enumerate(deduped, start=1):
        print(f"[{i:>3}/{total}]  {ticker:<8}  {category:<14}  {label}")

        out_path = OHLCV_DIR / f"{ticker}.parquet"
        if out_path.exists() and not force:
            skipped += 1
            pull_status[ticker] = True
            print(" ->  already cached, skipping")
            continue

        df = _pull_one(
            ticker, start=start_str, end=end_str, out_dir=OHLCV_DIR, force=force
        )
        if df is not None:
            pulled += 1
            pull_status[ticker] = True
        else:
            failed += 1
            pull_status[ticker] = False

        # Small buffer on top of the tiingo_api.py throttle
        time.sleep(SLEEP_BUFFER)

    print(f"\n{'-'*60}")
    print(f"  Pulled  : {pulled}")
    print(f"  Skipped : {skipped}  (already cached)")
    print(f"  Failed  : {failed}")
    print(f"{'-'*60}\n")

    # Write manifest
    manifest = _build_manifest(stock_sample, pull_status, metadata=yf_metadata)
    manifest_path = OUTPUT_DIR / "ticker_manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)
    print(f"  Manifest written : {manifest_path}")
    print(f"  Tickers pulled   : {manifest['pulled'].sum()} / {len(manifest)}")

    # Combine into master file
    if combine:
        _combine_ohlcv(pull_status)


def _combine_ohlcv(pull_status: dict[str, bool]) -> None:
    """Merge all per-ticker parquets into a single sorted master file."""
    parquet_files = [
        OHLCV_DIR / f"{ticker}.parquet"
        for ticker, ok in pull_status.items()
        if ok and (OHLCV_DIR / f"{ticker}.parquet").exists()
    ]

    if not parquet_files:
        log.warning("No parquet files to combine.")
        return

    print(
        f"\nCombining {len(parquet_files)} ticker files into ohlcv_master.parquet ..."
    )
    dfs = []
    for p in parquet_files:
        try:
            dfs.append(pd.read_parquet(p))
        except Exception as exc:
            log.warning("Could not read %s: %s", p.name, exc)

    if not dfs:
        log.error("No valid parquet files found to combine.")
        return

    master = pd.concat(dfs, ignore_index=True)
    master = master.sort_values(["ticker", "date"]).reset_index(drop=True)
    out = OUTPUT_DIR / "ohlcv_master.parquet"
    master.to_parquet(out, index=False)

    print(f"  -> {len(master):,} rows")
    print(f"  -> {master['ticker'].nunique()} tickers")
    print(f"  -> {master['date'].min().date()} to {master['date'].max().date()}")
    print(f"  -> Written to {out.resolve()}")


# ===============================================================================
# CLI entry point
# ===============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Pull Tiingo OHLCV data for model training."
    )
    parser.add_argument(
        "--stocks",
        type=int,
        default=1000,
        help="Number of random stocks to sample (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for stock selection (default: 42)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-pull even if parquet already exists"
    )
    parser.add_argument(
        "--no-combine",
        action="store_true",
        help="Skip combining into ohlcv_master.parquet",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=YEARS_BACK,
        help="Years of history to pull (default: 8)",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default=None,
        help="Path to a CSV of comma-separated tickers (e.g. extract_data/mass_tickers_list.csv). "
        "Overrides the built-in stock pool.",
    )
    args = parser.parse_args()

    # Allow CLI override of years
    if args.years != YEARS_BACK:
        START_DATE = END_DATE - timedelta(days=int(args.years * 365.25))

    ticker_file = Path(args.ticker_file) if args.ticker_file else None

    run(
        n_stocks=args.stocks,
        seed=args.seed,
        force=args.force,
        combine=not args.no_combine,
        ticker_file=ticker_file,
    )
