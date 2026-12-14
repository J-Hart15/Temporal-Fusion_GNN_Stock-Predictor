"""
Pull SEC Form 4 insider transaction data from EDGAR for all tickers in manifest.

Form 4 must be filed within 2 business days of an insider transaction. Open-market
purchases (code P) are a strong long-term alpha signal -- insiders rarely buy unless
they have high conviction.

No API key required. EDGAR is free but requires a real User-Agent contact email.

Output
------
training_data/insider_transactions.parquet   -- weekly net buy/sell aggregated
training_data/insider_transactions_raw.parquet -- individual transactions

Columns (weekly)
----------------
date          : week start date
ticker        : stock ticker
net_buy_value : weekly net insider buy value (positive = net buying)
buy_z         : 52-week z-score of net_buy_value per ticker

Usage
-----
python extract_data/pull_insiders.py
python extract_data/pull_insiders.py --lookback-days 1095   # 3 years
python extract_data/pull_insiders.py --lookback-days 5840   # 16 years
"""

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = _ROOT / "training_data" / "ticker_manifest.parquet"
_OUT = _ROOT / "training_data" / "insider_transactions.parquet"
_EMAIL_FILE = _ROOT / "secrets" / "edgar_contact.json"


def _resolve_email() -> str:
    """EMAIL env var -> secrets/edgar_contact.json -> empty string."""
    val = os.environ.get("EMAIL", "").strip()
    if val:
        return val
    try:
        payload = json.loads(_EMAIL_FILE.read_text(encoding="utf-8"))
        return payload.get("EMAIL", "").strip()
    except Exception:
        return ""


_EDGAR_HEADERS = {
    "User-Agent": f"HartQuant {_resolve_email()}",
    "Accept-Encoding": "gzip, deflate",
}
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


@lru_cache(maxsize=1)
def _load_cik_map() -> dict[str, str]:
    """Download the SEC ticker-to-CIK map once per session."""
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers=_EDGAR_HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    return {
        v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in resp.json().values()
    }


def _fetch_filings(
    cik: str, start: str, end: str, session: requests.Session
) -> list[dict]:
    """
    Return Form 4 filings in [start, end] for this CIK.
    Each entry has {filing_date, accession_nodash, primary_doc}.
    """
    try:
        resp = session.get(
            _SUBMISSIONS_URL.format(cik=cik),
            headers=_EDGAR_HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        recent = resp.json().get("filings", {}).get("recent", {})
    except Exception:
        return []

    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accnos = recent.get("accessionNumber", [])
    docs = recent.get("primaryDocument", [])

    out = []
    for form, fdate, acc, doc in zip(forms, dates, accnos, docs):
        if form != "4":
            continue
        if not (start <= fdate <= end):
            continue
        out.append(
            {
                "filing_date": fdate,
                "accession_nodash": acc.replace("-", ""),
                "primary_doc": doc,
            }
        )
    return out


def _parse_filing(
    cik: str, filing: dict, ticker: str, session: requests.Session
) -> list[dict]:
    """
    Download and parse one Form 4 XML. Returns a list of transaction dicts.
    Only open-market purchases (P) and sales (S) are kept; gifts/awards ignored.
    """
    acc = filing["accession_nodash"]
    doc = filing["primary_doc"]
    cik_int = int(cik)
    base = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc}"

    # Build candidate XML URLs in priority order:
    # 1. Primary doc if it's already XML
    # 2. Same name with .xml extension (wf-form4_xxx.htm -> wf-form4_xxx.xml)
    # 3. Generic form4.xml fallback
    candidates: list[str] = []
    if doc.lower().endswith(".xml"):
        candidates.append(f"{base}/{doc}")
    else:
        stem = doc.rsplit(".", 1)[0] if "." in doc else doc
        candidates.append(f"{base}/{stem}.xml")
    candidates.append(f"{base}/form4.xml")

    root = None
    for url in candidates:
        try:
            resp = session.get(url, headers=_EDGAR_HEADERS, timeout=15)
            if resp.status_code == 200:
                root = ET.fromstring(resp.content)
                break
        except Exception:
            continue

    if root is None:
        return []

    # Namespace-agnostic helper
    def _txt(el, tag: str) -> str:
        node = el.find(f".//{tag}")
        return node.text.strip() if node is not None and node.text else ""

    name = _txt(root, "rptOwnerName")
    role = _txt(root, "officerTitle") or "Director"

    rows = []
    for tx in root.findall(".//nonDerivativeTransaction"):
        code = _txt(tx, "transactionCode")
        if code not in ("P", "S"):  # open-market buy / sell only
            continue
        tx_date = _txt(tx, "transactionDate/value") or filing["filing_date"]
        try:
            shares = float(_txt(tx, "transactionShares/value").replace(",", ""))
            price = float(
                _txt(tx, "transactionPricePerShare/value").replace(",", "") or "0"
            )
        except ValueError:
            continue

        rows.append(
            {
                "date": tx_date[:10],
                "ticker": ticker,
                "insider_name": name,
                "role": role,
                "transaction": "buy" if code == "P" else "sell",
                "shares": shares,
                "price": price,
                "value": shares * price,
            }
        )
    return rows


def _add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = df["date"].dt.to_period("W").dt.start_time.dt.date
    df["signed_value"] = df.apply(
        lambda r: r["value"] if r["transaction"] == "buy" else -r["value"], axis=1
    )
    weekly = (
        df.groupby(["week", "ticker"])["signed_value"]
        .sum()
        .reset_index()
        .rename(columns={"week": "date", "signed_value": "net_buy_value"})
        .sort_values(["ticker", "date"])
    )

    def _zscore(s: pd.Series) -> pd.Series:
        roll = s.rolling(52, min_periods=4)
        return (s - roll.mean()) / (roll.std() + 1e-9)

    weekly["buy_z"] = weekly.groupby("ticker")["net_buy_value"].transform(_zscore)
    return weekly


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=365 * 3,
        help="Days of history to pull (default 1095 = 3 years). "
        "EDGAR recent submissions cover ~2 years; older filings may be sparse.",
    )
    parser.add_argument("--force", action="store_true", help="Re-pull even if parquet already exists.")
    args = parser.parse_args()

    if _OUT.exists() and not args.force:
        print(f"Skipping insider pull -- {_OUT} already exists (use --force to re-pull).")
        return

    manifest = pd.read_parquet(_MANIFEST)
    m = manifest.set_index("ticker")
    tickers = [t for t in manifest["ticker"] if not m.loc[t].get("is_etf", False)]
    print(f"Tickers : {len(tickers)}")

    end = date.today().isoformat()
    start = (date.today() - timedelta(days=args.lookback_days)).isoformat()
    print(f"Range   : {start} to {end}")

    print("Loading SEC ticker-to-CIK map ...")
    cik_map = _load_cik_map()

    session = requests.Session()
    all_rows = []
    found = 0

    for i, ticker in enumerate(tickers):
        cik = cik_map.get(ticker.upper())
        if cik is None:
            continue

        filings = _fetch_filings(cik, start, end, session)
        time.sleep(0.12)  # EDGAR rate limit: max 10 req/sec

        for filing in filings[:25]:  # cap per ticker to respect rate limits
            rows = _parse_filing(cik, filing, ticker, session)
            all_rows.extend(rows)
            time.sleep(0.12)

        if filings:
            found += 1

        if (i + 1) % 50 == 0 or (i + 1) == len(tickers):
            print(
                f"  [{i+1}/{len(tickers)}]  tickers with filings: {found}  transactions: {len(all_rows)}"
            )

    if not all_rows:
        print("No insider transactions found.")
        sys.exit(1)

    raw_df = pd.DataFrame(all_rows)
    weekly_df = _add_signals(raw_df)

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    weekly_df.to_parquet(_OUT, index=False)
    raw_df.to_parquet(_OUT.with_name("insider_transactions_raw.parquet"), index=False)

    print(f"\nSaved {len(weekly_df)} weekly rows to {_OUT}")
    print(f"Saved {len(raw_df)} raw transactions")
    print(f"  Tickers with activity : {weekly_df['ticker'].nunique()}")
    print(
        f"  Date range            : {weekly_df['date'].min()} to {weekly_df['date'].max()}"
    )


if __name__ == "__main__":
    main()
