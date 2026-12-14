"""
Incremental OHLCV top-up.

pull_tiingo_bulk.py has no incremental mode: it skips a ticker entirely if its
parquet exists, and --force re-pulls the full 16-year history of every ticker just
to add recent bars. This script fetches only bars newer than each ticker's last
cached date and appends them, then recombines ohlcv_master.

Reuses pull_tiingo_bulk's fetch (get_daily_prices) + _normalize_rows + _combine_ohlcv
so the appended rows and the master are byte-identical in schema to a full pull.

    python extract_data/pull_tiingo_incremental.py         # run from project root

Run add_tech_data.py + add_fundamental_features.py afterwards to re-enrich the
master (this step writes raw OHLCV only).
"""

import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # platform_apis
sys.path.insert(0, str(_HERE))         # pull_tiingo_bulk

from platform_apis.tiingo_api import get_daily_prices
from pull_tiingo_bulk import _normalize_rows, _combine_ohlcv, OHLCV_DIR

# Mirror the camelCase->snake rename and column set from pull_tiingo_bulk._pull_one
# so appended rows match the existing per-ticker schema exactly.
_RENAME = {
    "adjOpen": "adj_open", "adjHigh": "adj_high", "adjLow": "adj_low",
    "adjClose": "adj_close", "adjVolume": "adj_volume",
}
_KEEP = ["ticker", "date", "open", "high", "low", "close", "volume",
         "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]


def _fetch_new(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    payload = get_daily_prices(ticker, start_date=start, end_date=end)
    rows = _normalize_rows(payload)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["ticker"] = ticker.upper()
    df["date"] = pd.to_datetime(df.get("date", df.get("adjDate")),
                                errors="coerce", utc=True)
    df = df.rename(columns={k: v for k, v in _RENAME.items() if k in df.columns})
    return df[[c for c in _KEEP if c in df.columns]].dropna(subset=["date"])


def main() -> None:
    today = date.today()
    files = sorted(OHLCV_DIR.glob("*.parquet"))
    print(f"Incremental top-up: {len(files)} tickers, target end {today}", flush=True)

    updated = skipped = failed = added_rows = 0
    for i, p in enumerate(files, 1):
        ticker = p.stem
        try:
            cur = pd.read_parquet(p)
            cur["date"] = pd.to_datetime(cur["date"], utc=True)
            last = cur["date"].max()
            start = last.date() + timedelta(days=1)
            if start > today:
                skipped += 1
            else:
                new = _fetch_new(ticker, start.isoformat(), today.isoformat())
                new = new[new["date"] > last] if new is not None else None
                if new is None or new.empty:
                    skipped += 1
                else:
                    merged = (pd.concat([cur, new], ignore_index=True)
                              .drop_duplicates(subset=["date"], keep="last")
                              .sort_values("date"))
                    merged.to_parquet(p, index=False)
                    updated += 1
                    added_rows += len(new)
        except Exception as exc:
            print(f"  FAIL {ticker}: {exc}", flush=True)
            failed += 1
        if i % 100 == 0:
            print(f"  [{i}/{len(files)}] updated={updated} added_rows={added_rows} "
                  f"skipped={skipped} failed={failed}", flush=True)
        time.sleep(0.08)  # be polite to the Tiingo API

    print(f"Done: updated={updated} skipped={skipped} failed={failed} "
          f"new_rows={added_rows}", flush=True)

    print("Recombining ohlcv_master.parquet ...", flush=True)
    _combine_ohlcv({p.stem: True for p in files})


if __name__ == "__main__":
    main()
