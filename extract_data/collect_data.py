"""
Full data refresh pipeline -- pull and engineer everything in one command.

Steps
-----
Core (always run):
  1. pull_tiingo_bulk.py        -- OHLCV prices for all tickers
  2. add_tech_data.py           -- technical features + forward labels
  3. pull_fundamentals.py       -- quarterly fundamentals (EDGAR primary, yfinance fallback)
  4. add_fundamental_features.py -- merge fundamentals into ohlcv_master

Signals (optional, --signals flag):
  5. pull_cot.py                -- CFTC COT equity futures positioning
  6. pull_news_sentiment.py     -- Tiingo news sentiment per ticker
  7. pull_short_interest.py     -- FINRA daily short sale volume (from 2025-06-01)
  8. pull_macro.py              -- FRED macro context (VIX, rates, spreads)
  9. pull_insiders.py           -- SEC Form 4 insider transactions
 10. pull_options.py            -- yfinance options chain features (iv_atm, pc_ratio)

Usage
-----
python extract_data/collect_data.py                                       # core only, back to 2010
python extract_data/collect_data.py --date-start 2015-01-01              # custom start date
python extract_data/collect_data.py --stocks 400
python extract_data/collect_data.py --force                               # re-pull all cached
python extract_data/collect_data.py --signals                             # core + all signals
python extract_data/collect_data.py --signals --skip-insiders             # skip slow EDGAR

Signal history window matches --date-start so SI, macro, COT, and sentiment all cover
the same period as the OHLCV data. Set FRED_API_KEY env var before running.
"""

import argparse
import subprocess
import sys
import time
from datetime import date
from dateutil.relativedelta import relativedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_EXTRACT_DIR = _ROOT / "extract_data"
_TICKER_FILE = _EXTRACT_DIR / "mass_tickers_list.csv"


def _run(cmd: list[str], label: str, optional: bool = False) -> bool:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.monotonic()
    result = subprocess.run(cmd, cwd=_ROOT)
    elapsed = time.monotonic() - t0
    if result.returncode != 0:
        if optional:
            print(
                f"\n  WARNING: {label} failed -- continuing (exit {result.returncode})"
            )
            return False
        print(f"\n  ERROR: {label} failed (exit {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n  Done in {elapsed/60:.1f} min")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start",
        default="2010-01-01",
        help="Start date for all data pulls (default 2010-01-01).",
    )
    parser.add_argument(
        "--stocks",
        type=int,
        default=1000,
        help="Number of stocks to include (default 400).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-pull OHLCV even if parquet already exists.",
    )
    parser.add_argument(
        "--skip-fundamentals",
        action="store_true",
        help="Skip fundamentals pull (faster, use if Tiingo quota is tight).",
    )
    parser.add_argument(
        "--signals",
        action="store_true",
        help="Also pull all supplementary signal data (COT, news, short interest, macro, insiders).",
    )
    parser.add_argument(
        "--skip-insiders",
        action="store_true",
        help="Skip SEC insider pull (slow -- EDGAR rate limits).",
    )
    args = parser.parse_args()

    signal_start = args.start
    start_date = date.fromisoformat(signal_start)
    # FINRA regShoDaily API has data from ~2025-06-01; pulling earlier returns 204 No Content
    _FINRA_EARLIEST = date(2025, 6, 1)
    short_interest_start = max(
        start_date - relativedelta(years=1), _FINRA_EARLIEST
    ).isoformat()
    years_back = (date.today() - start_date).days // 365
    lookback_days = (date.today() - start_date).days

    py = sys.executable
    total_core = 4 if not args.skip_fundamentals else 2
    total_signals = (
        6 if (args.signals and not args.skip_insiders) else 5 if args.signals else 0
    )
    total = total_core + total_signals
    step = 0

    # -- Step 1: OHLCV ----------------------------------------------------------
    step += 1
    ohlcv_cmd = [
        py,
        str(_EXTRACT_DIR / "pull_tiingo_bulk.py"),
        "--years",
        str(years_back),
        "--stocks",
        str(args.stocks),
        "--ticker-file",
        str(_TICKER_FILE),
    ]
    if args.force:
        ohlcv_cmd.append("--force")
    _run(
        ohlcv_cmd,
        f"Step {step}/{total} -- Pull OHLCV  ({signal_start} to today, {args.stocks} stocks)",
    )

    # -- Step 2: Technical features ---------------------------------------------
    step += 1
    _run(
        [py, str(_EXTRACT_DIR / "add_tech_data.py")],
        f"Step {step}/{total} -- Engineer technical features + forward labels",
    )

    force_flag = ["--force"] if args.force else []

    if not args.skip_fundamentals:
        step += 1
        _run(
            [py, str(_EXTRACT_DIR / "pull_fundamentals.py")] + force_flag,
            f"Step {step}/{total} -- Pull fundamentals from EDGAR (yfinance fallback)",
        )
        step += 1
        _run(
            [py, str(_EXTRACT_DIR / "add_fundamental_features.py")],
            f"Step {step}/{total} -- Merge fundamentals into ohlcv_master",
        )
    else:
        print("\n  Steps 3-4 skipped (--skip-fundamentals)")
        step += 2

    # -- Signal data (optional) -------------------------------------------------
    if args.signals:
        step += 1
        _run(
            [py, str(_EXTRACT_DIR / "pull_cot.py"), "--start", signal_start] + force_flag,
            f"Step {step}/{total} -- Pull CFTC COT equity futures",
            optional=True,
        )

        step += 1
        # News sentiment is overlay-only -- 6 months is enough to warm sentiment_ma4
        sentiment_start = max(
            start_date - relativedelta(months=6), date.today() - relativedelta(months=6)
        ).isoformat()
        _run(
            [
                py,
                str(_EXTRACT_DIR / "pull_news_sentiment.py"),
                "--start",
                sentiment_start,
            ] + force_flag,
            f"Step {step}/{total} -- Pull Tiingo news sentiment (last 6 months)",
            optional=True,
        )

        step += 1
        _run(
            [
                py,
                str(_EXTRACT_DIR / "pull_short_interest.py"),
                "--start",
                short_interest_start,
            ] + force_flag,
            f"Step {step}/{total} -- Pull FINRA short interest ({signal_start} to today)",
            optional=True,
        )

        step += 1
        _run(
            [py, str(_EXTRACT_DIR / "pull_macro.py"), "--start", signal_start] + force_flag,
            f"Step {step}/{total} -- Pull FRED macro features ({signal_start} to today)",
            optional=True,
        )

        if not args.skip_insiders:
            step += 1
            _run(
                [
                    py,
                    str(_EXTRACT_DIR / "pull_insiders.py"),
                    "--lookback-days",
                    str(lookback_days),
                ] + force_flag,
                f"Step {step}/{total} -- Pull SEC Form 4 insider transactions",
                optional=True,
            )

        step += 1
        _run(
            [py, str(_EXTRACT_DIR / "pull_options.py")] + force_flag,
            f"Step {step}/{total} -- Pull options chain features (yfinance)",
            optional=True,
        )

    print(f"\n{'='*60}")
    print(f"  Data refresh complete.")
    print(f"  ohlcv_master.parquet is ready for graph building.")
    if args.signals:
        print(f"  Signal files saved to training_data/")
    print(f"\n  Next: python models/build_graphs.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
