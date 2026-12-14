"""
Download FINRA daily short sale volume per security via the FINRA developer API.

Auth flow (OAuth 2.0 client credentials):
  POST https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token?grant_type=client_credentials
  Authorization: Basic base64(client_id:client_secret)

Data endpoint (POST with JSON body):
  POST https://api.finra.org/data/group/OTCMarket/name/regShoDaily
  Authorization: Bearer {access_token}
  Body: dateRangeFilters + domainFilters (server-side ticker filter)

Probe endpoint (same schema, test data):
  POST https://api.finra.org/data/group/OTCMarket/name/regShoDailyMock

Requires subscription to OTC Market / Reg SHO Daily in the FINRA developer portal
(developer.finra.org -> your application -> subscribe to the Reg SHO Daily API).

Output
------
training_data/short_interest.parquet

Columns
-------
date           : trade report date
ticker         : stock ticker
short_interest : daily short sale volume (shares)
avg_daily_vol  : total daily volume (shares)
days_to_cover  : short_interest / avg_daily_vol  (short volume ratio)
short_pct_chg  : % change vs prior day
si_z           : 52-week z-score of days_to_cover

Usage
-----
python extract_data/pull_short_interest.py
python extract_data/pull_short_interest.py --start 2022-01-01
python extract_data/pull_short_interest.py --start 2020-01-01 --end 2026-06-01
"""

import argparse
import base64
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = _ROOT / "training_data" / "ticker_manifest.parquet"
_OUT = _ROOT / "training_data" / "short_interest.parquet"
_KEY_FILE = _ROOT / "secrets" / "finra_api_key.json"

_TOKEN_URL = "https://ews.fip.finra.org/fip/rest/ews/oauth2/access_token"
_API_BASE = "https://api.finra.org"
_ENDPOINT = "/data/group/OTCMarket/name/regShoDaily"
_ENDPOINT_MOCK = "/data/group/OTCMarket/name/regShoDaily"
_PAGE_SIZE = 1000
_TIMEOUT = (10, 30)  # (connect, read) seconds
_TICKER_BATCH = 250  # max tickers per domainFilters request

_token_cache: dict = {"token": None, "expires_at": 0.0}

_COL_MAP = {
    "securitiesinformationprocessorsymbolidentifier": "ticker",
    "tradereportdate": "date",
    "shortparquantity": "short_interest",
    "totalparquantity": "avg_daily_vol",
    "shortexemptparquantity": "short_exempt",
    # fallback names
    "issuesymbolidentifier": "ticker",
    "shortvolume": "short_interest",
    "totalvolume": "avg_daily_vol",
    "symbol": "ticker",
}


def _load_secrets() -> tuple[str, str]:
    try:
        data = json.loads(_KEY_FILE.read_text())
    except Exception as e:
        print(f"ERROR: Could not read {_KEY_FILE}: {e}")
        sys.exit(1)
    client_id = data.get("FINRA_CLIENT_ID") or data.get("FINRA_API_KEY", "")
    client_secret = data.get("FINRA_CLIENT_SECRET", "")
    if not client_id:
        print(f"ERROR: {_KEY_FILE} must contain FINRA_CLIENT_ID.")
        sys.exit(1)
    return client_id, client_secret


def _get_access_token(client_id: str, client_secret: str) -> str:
    now = time.time()
    if _token_cache["token"] and now < _token_cache["expires_at"]:
        return _token_cache["token"]
    creds = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode()
    try:
        resp = requests.post(
            _TOKEN_URL,
            params={"grant_type": "client_credentials"},
            headers={"Authorization": f"Basic {creds}", "Accept": "application/json"},
            timeout=_TIMEOUT,
        )
    except Exception as e:
        print(f"ERROR: Token request failed: {e}")
        sys.exit(1)
    if resp.status_code != 200:
        print(
            f"ERROR: Token request HTTP {resp.status_code}: {resp.text[:300]}\n"
            "  Check FINRA_CLIENT_ID / FINRA_CLIENT_SECRET in secrets/finra_api_key.json."
        )
        sys.exit(1)
    payload = resp.json()
    token = payload["access_token"]
    expires_in = int(payload.get("expires_in", 1800))
    _token_cache["token"] = token
    _token_cache["expires_at"] = now + expires_in - 60
    return token


def _post(
    endpoint: str, body: dict, token: str, session: requests.Session
) -> requests.Response:
    return session.post(
        f"{_API_BASE}{endpoint}",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        data=json.dumps(body),
        timeout=_TIMEOUT,
    )


def _fetch_chunk(
    start_str: str,
    end_str: str,
    ticker_batch: list[str],
    client_id: str,
    client_secret: str,
    session: requests.Session,
    verbose: bool = False,
) -> pd.DataFrame:
    """POST one month + one ticker batch, paginating through all results."""
    offset = 0
    frames = []

    while True:
        token = _get_access_token(client_id, client_secret)
        body = {
            "dateRangeFilters": [
                {
                    "fieldName": "tradeReportDate",
                    "startDate": start_str,
                    "endDate": end_str,
                }
            ],
            "domainFilters": [
                {"fieldName": "securitiesInformationProcessorSymbolIdentifier", "values": ticker_batch}
            ],
            "limit": _PAGE_SIZE,
            "offset": offset,
        }
        try:
            resp = _post(_ENDPOINT, body, token, session)
        except Exception as e:
            if verbose:
                print(f"    request error ({start_str}-{end_str}): {e}")
            break

        if resp.status_code == 401:
            _token_cache["token"] = None
            try:
                resp = _post(
                    _ENDPOINT,
                    body,
                    _get_access_token(client_id, client_secret),
                    session,
                )
            except Exception:
                break

        if resp.status_code != 200:
            if verbose:
                print(
                    f"    HTTP {resp.status_code} ({start_str}-{end_str}): {resp.text[:200]}"
                )
            break

        try:
            data = resp.json()
        except Exception:
            break

        if not data:
            break

        frames.append(pd.DataFrame(data))

        if len(data) < _PAGE_SIZE:
            break

        offset += _PAGE_SIZE
        time.sleep(0.05)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _parse(df: pd.DataFrame, tickers: set[str]) -> pd.DataFrame:
    if df.empty:
        return df
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={c: _COL_MAP.get(c, c) for c in df.columns})
    if not {"ticker", "short_interest"}.issubset(df.columns):
        return pd.DataFrame()
    df = df[df["ticker"].isin(tickers)].copy()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["short_interest"] = pd.to_numeric(df["short_interest"], errors="coerce")
    if "avg_daily_vol" in df.columns:
        df["avg_daily_vol"] = pd.to_numeric(df["avg_daily_vol"], errors="coerce")
        df["days_to_cover"] = df["short_interest"] / df["avg_daily_vol"].replace(
            0, float("nan")
        )
    else:
        df["avg_daily_vol"] = float("nan")
        df["days_to_cover"] = float("nan")
    keep = ["date", "ticker", "short_interest", "avg_daily_vol", "days_to_cover"]
    if "short_exempt" in df.columns:
        df["short_exempt"] = pd.to_numeric(df["short_exempt"], errors="coerce")
        keep.append("short_exempt")
    return df[keep].dropna(subset=["short_interest"])


def _add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["short_pct_chg"] = df.groupby("ticker")["short_interest"].pct_change()

    def _zscore(s: pd.Series) -> pd.Series:
        # 252-day window; min_periods=5 so partial windows still produce a z-score
        roll = s.rolling(252, min_periods=5)
        return (s - roll.mean()) / (roll.std() + 1e-9)

    df["si_z"] = df.groupby("ticker")["days_to_cover"].transform(_zscore)
    return df


def _month_chunks(start: date, end: date):
    cur = date(start.year, start.month, 1)
    while cur <= end:
        next_month = date(cur.year + (cur.month == 12), (cur.month % 12) + 1, 1)
        month_end = next_month - timedelta(days=1)
        yield max(cur, start).isoformat(), min(month_end, end).isoformat()
        cur = next_month


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=str, default="2022-01-01")
    parser.add_argument("--end", type=str, default=date.today().isoformat())
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-pull even if parquet already exists.")
    args = parser.parse_args()

    if _OUT.exists() and not args.force:
        print(f"Skipping short interest pull -- {_OUT} already exists (use --force to re-pull).")
        return

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    client_id, client_secret = _load_secrets()

    manifest = pd.read_parquet(_MANIFEST)
    tickers = set(manifest["ticker"].tolist())
    ticker_batches = [
        list(tickers)[i : i + _TICKER_BATCH]
        for i in range(0, len(tickers), _TICKER_BATCH)
    ]
    print(
        f"Tickers : {len(tickers)} ({len(ticker_batches)} batches of {_TICKER_BATCH})"
    )

    session = requests.Session()

    print("Obtaining FINRA access token ...")
    token = _get_access_token(client_id, client_secret)
    print(
        f"  Token OK (expires in ~{int((_token_cache['expires_at'] - time.time()) / 60)} min)"
    )

    print("Probing mock endpoint to verify schema ...")
    try:
        probe_resp = _post(
            _ENDPOINT_MOCK,
            {"limit": 5, "offset": 0},
            token,
            session,
        )
        if probe_resp.status_code == 200:
            probe_data = probe_resp.json()
            print(
                f"  Mock probe OK -- columns: {list(pd.DataFrame(probe_data).columns)}"
            )
        else:
            print(
                f"  Mock probe HTTP {probe_resp.status_code}: {probe_resp.text[:300]}\n"
                "  If 403: subscribe this application to Reg SHO Daily at developer.finra.org\n"
                "  (your app -> APIs -> subscribe to OTC Market / Reg SHO Daily)"
            )
            sys.exit(1)
    except Exception as e:
        print(f"  Mock probe failed: {e}")
        sys.exit(1)

    chunks = list(_month_chunks(start, end))
    total = len(chunks) * len(ticker_batches)
    print(
        f"Fetching {len(chunks)} months x {len(ticker_batches)} ticker batches = {total} requests"
    )

    frames = []
    req_num = 0
    for chunk_start, chunk_end in chunks:
        month_frames = []
        for batch in ticker_batches:
            req_num += 1
            raw = _fetch_chunk(
                chunk_start,
                chunk_end,
                batch,
                client_id,
                client_secret,
                session,
                verbose=args.verbose,
            )
            if not raw.empty:
                month_frames.append(raw)
            time.sleep(0.1)

        if not month_frames:
            if args.verbose:
                print(f"  {chunk_start}-{chunk_end}: no data")
            continue

        month_df = pd.concat(month_frames, ignore_index=True)
        parsed = _parse(month_df, tickers)
        if parsed.empty:
            continue

        frames.append(parsed)
        print(
            f"  {chunk_start}-{chunk_end}: {len(parsed)} rows, {parsed['ticker'].nunique()} tickers"
        )
        time.sleep(0.15)

    if not frames:
        print(
            "\nNo data fetched.\n"
            "  1. Subscribe this app to Reg SHO Daily at developer.finra.org\n"
            "  2. Run with --verbose to see per-request HTTP status"
        )
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["date", "ticker"]).sort_values(["ticker", "date"])
    df = _add_signals(df)

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_OUT, index=False)
    print(f"\nSaved {len(df)} rows to {_OUT}")
    print(f"  Tickers : {df['ticker'].nunique()}")
    print(f"  Dates   : {df['date'].min()} to {df['date'].max()}")


if __name__ == "__main__":
    main()
