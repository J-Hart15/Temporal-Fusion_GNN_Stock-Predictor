"""
Download and parse CFTC Commitment of Traders (COT) data.

Two report types are combined:
  1. Traders in Financial Futures (TFF) -- equity index futures
     Markets: S&P 500, NASDAQ-100, Russell 2000
     Spec proxy: Leveraged Money (hedge funds / CTAs)

  2. Disaggregated COT -- commodity futures
     Markets: WTI crude oil, gold
     Spec proxy: Managed Money

Together these give sector-relevant positioning signals:
  SP500      -> macro equity sentiment (all picks)
  NASDAQ100  -> tech / growth sector signal
  RUSSELL2000-> small/mid-cap appetite
  CRUDE_OIL  -> Energy sector signal
  GOLD       -> Materials / miners signal

Data source: CFTC Socrata open-data API (free, no key required)
  TFF endpoint         : gpe5-46if
  Disaggregated endpoint: kh3c-gbw2

Output
------
training_data/cot_equity.parquet

Columns
-------
date            : week ending date
market          : SP500 / NASDAQ100 / RUSSELL2000 / CRUDE_OIL / GOLD
open_interest   : total open contracts
net_spec        : spec long - spec short
net_spec_pct    : net_spec / open_interest
spec_change_1w  : week-over-week change in net_spec
spec_z          : rolling 52-week z-score of net_spec_pct
extreme_long    : True when spec_z > 1.5
extreme_short   : True when spec_z < -1.5

Usage
-----
python extract_data/pull_cot.py
python extract_data/pull_cot.py --start 2010-06-01
"""

import argparse
import sys
from pathlib import Path
from datetime import date

import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parents[1]
_OUT  = _ROOT / "training_data" / "cot_equity.parquet"

# -- Financial Futures (TFF) ----------------------------------------------------
_TFF_URL  = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
_TFF_MAP  = {
    "S&P 500 Consolidated":   "SP500",
    "NASDAQ-100 Consolidated": "NASDAQ100",
    "RUSSELL E-MINI":          "RUSSELL2000",
}

# -- Disaggregated COT (commodities) ------------------------------------------
_DISAGG_URL = "https://publicreporting.cftc.gov/resource/kh3c-gbw2.json"
# Partial substrings matched case-insensitively against contract_market_name
_DISAGG_MAP = {
    "CRUDE OIL": "CRUDE_OIL",
    "GOLD":      "GOLD",
}

_PAGE_SIZE = 50_000


# -- Fetch helpers --------------------------------------------------------------

def _paginate(url: str, where: str, session: requests.Session) -> pd.DataFrame:
    frames, offset = [], 0
    while True:
        resp = session.get(
            url,
            params={"$limit": _PAGE_SIZE, "$offset": offset, "$where": where,
                    "$order": "report_date_as_yyyy_mm_dd ASC"},
            timeout=60,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            break
        frames.append(pd.DataFrame(rows))
        if len(rows) < _PAGE_SIZE:
            break
        offset += _PAGE_SIZE
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fetch_tff(start: str, session: requests.Session) -> pd.DataFrame:
    market_filter = ", ".join(f"'{m}'" for m in _TFF_MAP)
    where = (
        f"contract_market_name in ({market_filter}) "
        f"AND report_date_as_yyyy_mm_dd >= '{start}T00:00:00.000'"
    )
    return _paginate(_TFF_URL, where, session)


def _fetch_disagg(start: str, session: requests.Session) -> pd.DataFrame:
    # Use OR-based substring matching for commodity names
    clauses = " OR ".join(
        f"upper(contract_market_name) like '%{k}%'" for k in _DISAGG_MAP
    )
    where = (
        f"({clauses}) "
        f"AND report_date_as_yyyy_mm_dd >= '{start}T00:00:00.000'"
    )
    return _paginate(_DISAGG_URL, where, session)


# -- Parse helpers --------------------------------------------------------------

def _parse_tff(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    raw["date"]   = pd.to_datetime(raw["report_date_as_yyyy_mm_dd"]).dt.date
    raw["market"] = raw["contract_market_name"].map(_TFF_MAP)
    for col in ("open_interest_all", "lev_money_positions_long", "lev_money_positions_short"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["net_spec"]       = raw["lev_money_positions_long"] - raw["lev_money_positions_short"]
    raw["open_interest"]  = raw["open_interest_all"]
    raw["net_spec_pct"]   = raw["net_spec"] / raw["open_interest"].replace(0, float("nan"))
    # Commercial hedger concept does not apply to financial futures
    raw["net_commercial"] = float("nan")
    raw["net_comm_pct"]   = float("nan")
    return raw[["date", "market", "open_interest", "net_spec", "net_spec_pct",
                "net_commercial", "net_comm_pct"]].dropna(subset=["market"])


def _parse_disagg(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    raw["date"] = pd.to_datetime(raw["report_date_as_yyyy_mm_dd"]).dt.date

    # Map contract names via partial match
    def _map_market(name: str) -> str | None:
        upper = str(name).upper()
        for key, label in _DISAGG_MAP.items():
            if key in upper:
                return label
        return None

    raw["market"] = raw["contract_market_name"].map(_map_market)
    raw = raw.dropna(subset=["market"])
    if raw.empty:
        return pd.DataFrame()

    for col in (
        "open_interest_all",
        "m_money_positions_long_all", "m_money_positions_short_all",
        "prod_merc_positions_long", "prod_merc_positions_short",
    ):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw["net_spec"]       = raw["m_money_positions_long_all"] - raw["m_money_positions_short_all"]
    raw["net_commercial"] = raw["prod_merc_positions_long"] - raw["prod_merc_positions_short"]
    raw["open_interest"]  = raw["open_interest_all"]
    raw["net_spec_pct"]   = raw["net_spec"] / raw["open_interest"].replace(0, float("nan"))
    raw["net_comm_pct"]   = raw["net_commercial"] / raw["open_interest"].replace(0, float("nan"))
    return raw[["date", "market", "open_interest", "net_spec", "net_spec_pct",
                "net_commercial", "net_comm_pct"]].dropna(subset=["net_spec"])


# -- Signal computation ---------------------------------------------------------

def _add_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["market", "date"]).reset_index(drop=True)
    df["spec_change_1w"] = df.groupby("market")["net_spec"].diff()

    def _zscore(s: pd.Series) -> pd.Series:
        roll = s.rolling(52, min_periods=10)
        return (s - roll.mean()) / (roll.std() + 1e-9)

    df["spec_z"]  = df.groupby("market")["net_spec_pct"].transform(_zscore)
    # comm_z: rolling z-score of commercial hedger net position (NaN for financial futures)
    df["comm_z"]  = df.groupby("market")["net_comm_pct"].transform(_zscore)
    df["extreme_long"]  = df["spec_z"] > 1.5
    df["extreme_short"] = df["spec_z"] < -1.5
    return df


# -- Main -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--force", action="store_true", help="Re-pull even if parquet already exists.")
    args = parser.parse_args()

    if _OUT.exists() and not args.force:
        print(f"Skipping COT pull -- {_OUT} already exists (use --force to re-pull).")
        return

    session = requests.Session()
    frames  = []

    print(f"Fetching TFF equity futures (SP500, NDX, RTY) ...")
    tff_raw = _fetch_tff(args.start, session)
    tff     = _parse_tff(tff_raw)
    if not tff.empty:
        print(f"  {len(tff)} TFF rows parsed")
        frames.append(tff)
    else:
        print("  WARNING: No TFF data parsed -- check market name mapping")

    print(f"Fetching Disaggregated COT (crude oil, gold) ...")
    disagg_raw = _fetch_disagg(args.start, session)
    disagg     = _parse_disagg(disagg_raw)
    if not disagg.empty:
        print(f"  {len(disagg)} commodity rows parsed")
        frames.append(disagg)
    else:
        print("  WARNING: No commodity COT data -- check contract name matching")

    if not frames:
        print("No data fetched.")
        sys.exit(1)

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["date", "market"]).sort_values(["market", "date"])
    df = _add_signals(df)

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {_OUT}")
    print(df.groupby("market")[["spec_z"]].agg(["count", "mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
