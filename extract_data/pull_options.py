"""
Pull options chain features per ticker using yfinance.

Uses ohlcv_master for current price (ATM strike lookup).
For each ticker with an active options market, pulls the front-month
chain (nearest expiry >= 7 calendar days out) and computes:

  iv_atm       : average call+put IV at nearest-to-money strike (annualized)
  pc_vol_ratio : total put volume / total call volume  (>1 = bearish)
  pc_oi_ratio  : total put OI / total call OI          (longer-term positioning)
  unusual_vol  : 1 if total options volume > total open interest

Appends to existing parquet to build daily history over time.

Output
------
training_data/options_features.parquet

Usage
-----
python extract_data/pull_options.py
python extract_data/pull_options.py --verbose
"""

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = _ROOT / "training_data" / "ticker_manifest.parquet"
_OHLCV    = _ROOT / "training_data" / "ohlcv_master.parquet"
_OUT      = _ROOT / "training_data" / "options_features.parquet"

_MIN_DAYS_TO_EXPIRY = 7
_SLEEP = 0.25  # seconds between tickers to avoid rate-limiting


def _get_features(ticker: str, price: float) -> dict | None:
    """Fetch front-month options chain and return feature dict, or None on failure."""
    try:
        tk = yf.Ticker(ticker)
        expiries = tk.options
    except Exception:
        return None

    if not expiries:
        return None

    today = date.today()
    front = None
    for exp in expiries:
        try:
            if (date.fromisoformat(exp) - today).days >= _MIN_DAYS_TO_EXPIRY:
                front = exp
                break
        except ValueError:
            continue

    if front is None:
        return None

    try:
        chain = tk.option_chain(front)
        calls = chain.calls
        puts  = chain.puts
    except Exception:
        return None

    if calls.empty or puts.empty:
        return None

    # ATM strike: nearest to current price
    strikes = calls["strike"].values
    atm_idx    = int(np.argmin(np.abs(strikes - price)))
    atm_strike = strikes[atm_idx]

    call_row = calls[calls["strike"] == atm_strike]
    put_row  = puts[puts["strike"] == atm_strike]
    if call_row.empty or put_row.empty:
        return None

    call_iv = float(call_row["impliedVolatility"].iloc[0])
    put_iv  = float(put_row["impliedVolatility"].iloc[0])
    if not (np.isfinite(call_iv) and np.isfinite(put_iv) and call_iv > 0 and put_iv > 0):
        return None

    iv_atm = (call_iv + put_iv) / 2.0

    total_call_vol = float(calls["volume"].fillna(0).sum())
    total_put_vol  = float(puts["volume"].fillna(0).sum())
    total_call_oi  = float(calls["openInterest"].fillna(0).sum())
    total_put_oi   = float(puts["openInterest"].fillna(0).sum())

    pc_vol_ratio = total_put_vol / max(total_call_vol, 1.0)
    pc_oi_ratio  = total_put_oi  / max(total_call_oi, 1.0)

    total_vol = total_call_vol + total_put_vol
    total_oi  = total_call_oi  + total_put_oi
    unusual_vol = 1.0 if (total_oi > 0 and total_vol > total_oi) else 0.0

    return {
        "iv_atm":       iv_atm,
        "pc_vol_ratio": pc_vol_ratio,
        "pc_oi_ratio":  pc_oi_ratio,
        "unusual_vol":  unusual_vol,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-pull even if today's data already exists.")
    args = parser.parse_args()

    today = date.today()
    if not args.force and _OUT.exists():
        existing_dates = pd.read_parquet(_OUT, columns=["date"])
        existing_dates["date"] = pd.to_datetime(existing_dates["date"]).dt.date
        if today in existing_dates["date"].values:
            print(f"Skipping options pull -- today's data already in {_OUT} (use --force to re-pull).")
            return

    manifest = pd.read_parquet(_MANIFEST)
    tickers = manifest["ticker"].tolist()

    # Get most recent close price per ticker from ohlcv_master
    ohlcv = pd.read_parquet(_OHLCV, columns=["date", "ticker", "adj_close"])
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.date
    latest_prices = (
        ohlcv.sort_values("date")
        .groupby("ticker")["adj_close"]
        .last()
        .to_dict()
    )

    rows  = []
    ok    = 0
    fail  = 0

    print(f"Tickers : {len(tickers)}")
    for i, ticker in enumerate(tickers):
        if i % 100 == 0:
            print(f"  [{i}/{len(tickers)}] ok={ok} fail={fail}", flush=True)

        price = latest_prices.get(ticker)
        if not price or not np.isfinite(price) or price <= 0:
            fail += 1
            continue

        result = _get_features(ticker, price)
        if result is None:
            fail += 1
            if args.verbose:
                print(f"    {ticker}: no options data")
        else:
            rows.append({"date": today, "ticker": ticker, **result})
            ok += 1

        time.sleep(_SLEEP)

    if not rows:
        print("No options data collected -- check yfinance connectivity.")
        return

    new_df = pd.DataFrame(rows)

    # Append to existing parquet (build daily history)
    if _OUT.exists():
        existing = pd.read_parquet(_OUT)
        existing["date"] = pd.to_datetime(existing["date"]).dt.date
        existing = existing[existing["date"] != today]  # allow same-day re-run
        new_df = pd.concat([existing, new_df], ignore_index=True)
        new_df = new_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    new_df.to_parquet(_OUT, index=False)

    today_df = new_df[new_df["date"] == today]
    print(f"\nSaved {len(new_df)} total rows -> {_OUT}")
    print(f"  Today's tickers  : {len(today_df)} / {len(tickers)}")
    print(f"  Failed / no opts : {fail}")
    print(f"  iv_atm  median   : {today_df['iv_atm'].median():.3f}")
    print(f"  pc_vol  median   : {today_df['pc_vol_ratio'].median():.3f}")
    print(f"  unusual activity : {int(today_df['unusual_vol'].sum())} tickers")


if __name__ == "__main__":
    main()
