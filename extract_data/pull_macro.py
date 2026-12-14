"""
Pull macro context features from FRED (Federal Reserve Economic Data).

These are market-level signals used as regime context alongside COT data --
not per-stock signals, but useful for adjusting position sizing and
interpreting model scores in the current macro environment.

Requires a free FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html
Set FRED_API_KEY environment variable or save to secrets/fred_api_key.txt

Output
------
training_data/macro_features.parquet

Series pulled
-------------
VIX         : CBOE Volatility Index (market fear)
DGS10       : 10-Year Treasury yield
DGS2        : 2-Year Treasury yield
T10Y2Y      : 10Y-2Y yield curve spread (recession signal)
FEDFUNDS    : Federal Funds effective rate
BAMLH0A0HYM2: High yield credit spread (risk appetite)
SP500       : S&P 500 level (market regime)

Derived features
----------------
vix_z       : 52-week z-score of VIX
yield_curve : T10Y2Y spread (positive = normal, negative = inverted)
rate_regime : Fed Funds 26-week change (rising/falling)
risk_on     : composite score (low VIX + positive curve + tight spreads)

Usage
-----
python extract_data/pull_macro.py
python extract_data/pull_macro.py --start 2010-01-01
"""

import argparse
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

_ROOT = Path(__file__).resolve().parents[1]
_OUT = _ROOT / "training_data" / "macro_features.parquet"

SECRETS_DIR = Path(__file__).resolve().parents[1] / "secrets"
DEFAULT_KEY_PATH = SECRETS_DIR / "fred_api_key.json"

TOKEN_ENV_VARS = ("FRED_API_KEY",)
TOKEN_JSON_KEYS = (
    "FRED_API_KEY",
    "api_token",
    "apiKey",
    "api_key",
    "token",
    "key",
    "fred_api_key",
)

_FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

_SERIES = {
    "VIX": "VIXCLS",
    "DGS10": "DGS10",
    "DGS2": "DGS2",
    "T10Y2Y": "T10Y2Y",
    "FEDFUNDS": "FEDFUNDS",
    "HY_SPREAD": "BAMLH0A0HYM2",
    "SP500": "SP500",
}

# Series that are published at lower than daily frequency -- request their native
# frequency so FRED doesn't reject with 400. They get forward-filled to daily
# in the resample step below.
_SERIES_FREQ = {
    "FEDFUNDS": "m",  # monthly
}


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise FileNotFoundError(f"FRED key file not found: {path}")
    except json.JSONDecodeError:
        raise ValueError(f"FRED key file is not valid JSON: {path}")


def _resolve_key(
    token: str | None = None,
    *,
    token_path: str | Path | None = None,
    env_vars: tuple[str, ...] = TOKEN_ENV_VARS,
) -> str:
    """
    Resolve a FRED API token from (in order):
    1) explicit argument
    2) environment variables
    3) JSON file in quant_secrets/tiingo_api_token.json
    """
    if token and str(token).strip():
        return str(token).strip()

    for env_var in env_vars:
        value = os.getenv(env_var)
        if value and value.strip():
            return value.strip()

    path = (
        Path(token_path)
        if token_path
        else Path(os.getenv("FRED_API_KEY_PATH", DEFAULT_KEY_PATH))
    )
    payload = _load_json(path)
    if isinstance(payload, dict):
        for key in TOKEN_JSON_KEYS:
            value = payload.get(key)
            if value and str(value).strip():
                return str(value).strip()
    elif isinstance(payload, str) and payload.strip():
        return payload.strip()

    raise FileNotFoundError(
        "Fred API token not found. Set FRED_API_KEY"
        "or add it to secrets/fred_api_token.json."
    )


def _fetch_series(series_id: str, start: str, end: str, api_key: str, freq: str = "d") -> pd.Series:
    resp = requests.get(
        _FRED_BASE,
        params={
            "series_id": series_id,
            "observation_start": start,
            "observation_end": end,
            "api_key": api_key,
            "file_type": "json",
            "frequency": freq,
        },
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json().get("observations", [])
    s = pd.Series(
        {
            obs["date"]: float(obs["value"]) if obs["value"] != "." else float("nan")
            for obs in data
        },
        name=series_id,
        dtype=float,
    )
    s.index = pd.to_datetime(s.index)
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start",
        type=str,
        default=(date.today() - timedelta(days=16 * 365)).isoformat(),
        help="Start date YYYY-MM-DD (default 16 years ago).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=date.today().isoformat(),
    )
    parser.add_argument("--force", action="store_true", help="Re-pull even if parquet already exists.")
    args = parser.parse_args()

    if _OUT.exists() and not args.force:
        print(f"Skipping macro pull -- {_OUT} already exists (use --force to re-pull).")
        return

    api_key = _resolve_key()
    if not api_key:
        print(
            "FRED API key not found.\n"
            "Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html\n"
            "Then set FRED_API_KEY env var or save to secrets/fred_api_key.txt"
        )
        sys.exit(1)

    print(f"Pulling {len(_SERIES)} FRED series  ({args.start} to {args.end})")
    frames = {}
    for label, series_id in _SERIES.items():
        print(f"  {label} ({series_id}) ...", end=" ", flush=True)
        try:
            freq = _SERIES_FREQ.get(label, "d")
            s = _fetch_series(series_id, args.start, args.end, api_key, freq=freq)
            frames[label] = s
            print(f"{len(s)} obs")
        except Exception as e:
            print(f"FAILED ({e})")
        time.sleep(0.5)

    if not frames:
        print("No data fetched.")
        sys.exit(1)

    df = pd.DataFrame(frames)
    # limit=35 covers monthly series (FEDFUNDS) which have ~30-day gaps between obs
    df = df.resample("D").last().ffill(limit=35)

    # Derived features
    if "VIX" in df:
        roll = df["VIX"].rolling(252, min_periods=52)
        df["vix_z"] = (df["VIX"] - roll.mean()) / (roll.std() + 1e-9)
        df["vix_regime"] = pd.cut(
            df["VIX"],
            bins=[0, 15, 20, 30, 100],
            labels=["calm", "normal", "stressed", "crisis"],
        )

    if "T10Y2Y" in df:
        df["yield_curve"] = df["T10Y2Y"]  # positive = normal, negative = inverted

    if "FEDFUNDS" in df:
        df["rate_regime"] = df["FEDFUNDS"].diff(126)  # 6-month change in fed funds

    if all(c in df for c in ["VIX", "T10Y2Y", "HY_SPREAD"]):
        vix_norm = (df["VIX"] - df["VIX"].mean()) / (df["VIX"].std() + 1e-9)
        curve_norm = (df["T10Y2Y"] - df["T10Y2Y"].mean()) / (df["T10Y2Y"].std() + 1e-9)
        spread_norm = (df["HY_SPREAD"] - df["HY_SPREAD"].mean()) / (
            df["HY_SPREAD"].std() + 1e-9
        )
        # risk_on: positive = risk-on env (low VIX, normal curve, tight spreads)
        df["risk_on"] = -vix_norm + curve_norm - spread_norm

    df = df.reset_index().rename(columns={"index": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.date

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_OUT, index=False)
    print(f"\nSaved {len(df)} rows to {_OUT}")
    print(f"  Columns: {list(df.columns)}")
    print(f"\n  Latest readings:")
    print(df.tail(1).to_string(index=False))


if __name__ == "__main__":
    main()
