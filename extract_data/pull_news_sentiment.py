"""
Pull Tiingo news for all tickers in the manifest and aggregate to a weekly
sentiment score per ticker.

Tiingo news articles don't include a sentiment score natively, so sentiment is
derived from a simple financial word lexicon (positive/negative word counts).
Article volume alone is also a useful signal -- sudden news spikes often precede
large price moves.

Output
------
training_data/news_sentiment.parquet

Columns
-------
week                  : Monday of the week (date)
ticker                : stock ticker
article_count         : number of articles that week
sentiment_score       : mean article sentiment  (-1 to +1)
sentiment_ma4         : 4-week moving average of sentiment_score
volume_spike          : article_count / 4-week mean (>2.0 = unusual attention)

Usage
-----
python stock_suggest/pull_news_sentiment.py
python stock_suggest/pull_news_sentiment.py --start 2024-01-01 --batch-size 50
"""

import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "platform_apis"))

from platform_apis.tiingo_api import request_json
from platform_apis.secrets import resolve_tiingo_token

_OUT          = _ROOT / "training_data" / "news_sentiment.parquet"
_MANIFEST     = _ROOT / "training_data" / "ticker_manifest.parquet"

# Simple financial sentiment lexicon
_POSITIVE = {
    "beat", "beats", "record", "growth", "profit", "upgrade", "raised",
    "strong", "surpassed", "outperform", "buyback", "dividend", "bullish",
    "rally", "surge", "gain", "upside", "positive", "approval", "approved",
    "partnership", "contract", "wins", "expands", "expansion",
}
_NEGATIVE = {
    "miss", "misses", "missed", "loss", "losses", "decline", "downgrade",
    "cut", "weak", "underperform", "lawsuit", "investigation", "recall",
    "warning", "lowered", "bearish", "drop", "plunge", "sell", "negative",
    "risk", "concern", "delay", "delayed", "violation", "fine", "fraud",
}


def _score_text(text: str) -> float:
    """Score a headline/description on [-1, +1] using word counts."""
    if not text:
        return 0.0
    words = text.lower().split()
    pos = sum(1 for w in words if w.strip(".,!?") in _POSITIVE)
    neg = sum(1 for w in words if w.strip(".,!?") in _NEGATIVE)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def _fetch_news(tickers: list[str], start: str, end: str) -> list[dict]:
    """Fetch news articles for a batch of tickers from Tiingo."""
    try:
        data = request_json(
            "GET",
            "/tiingo/news",
            params={
                "tickers": ",".join(tickers),
                "startDate": start,
                "endDate": end,
                "limit": 1000,
                "sortBy": "publishedDate",
            },
        )
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"    Warning: news fetch failed ({e})")
        return []


def _to_weekly(articles: list[dict]) -> pd.DataFrame:
    """Convert raw article list to weekly per-ticker sentiment rows."""
    if not articles:
        return pd.DataFrame()

    rows = []
    for art in articles:
        pub = art.get("publishedDate", "")
        if not pub:
            continue
        try:
            dt = datetime.fromisoformat(pub[:10]).date()
        except ValueError:
            continue

        # Week = Monday of that week
        week = dt - timedelta(days=dt.weekday())
        text = f"{art.get('title', '')} {art.get('description', '')}"
        score = _score_text(text)

        for ticker in art.get("tickers", []):
            rows.append({"week": week, "ticker": ticker.upper(), "score": score})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["week", "ticker"])
        .agg(article_count=("score", "count"), sentiment_score=("score", "mean"))
        .reset_index()
    )
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start", type=str,
        default=(date.today() - timedelta(days=365)).isoformat(),
        help="Start date YYYY-MM-DD (default: 1 year ago).",
    )
    parser.add_argument(
        "--end", type=str,
        default=date.today().isoformat(),
        help="End date YYYY-MM-DD (default: today).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=30,
        help="Tickers per API request (default 30).",
    )
    parser.add_argument("--force", action="store_true", help="Re-pull even if parquet already exists.")
    args = parser.parse_args()

    if _OUT.exists() and not args.force:
        print(f"Skipping news sentiment pull -- {_OUT} already exists (use --force to re-pull).")
        return

    # Verify token exists before starting
    resolve_tiingo_token()

    manifest = pd.read_parquet(_MANIFEST)
    tickers = [t for t in manifest["ticker"].tolist() if t != "SPY"]
    print(f"Tickers : {len(tickers)}  |  {args.start} -> {args.end}")

    batches = [tickers[i : i + args.batch_size] for i in range(0, len(tickers), args.batch_size)]
    all_frames = []

    for i, batch in enumerate(batches):
        print(f"  Batch {i+1}/{len(batches)}  ({batch[0]}...{batch[-1]})", end=" ", flush=True)
        articles = _fetch_news(batch, args.start, args.end)
        frame = _to_weekly(articles)
        if not frame.empty:
            all_frames.append(frame)
            print(f"-> {len(articles)} articles")
        else:
            print("-> 0 articles")
        time.sleep(0.15)

    if not all_frames:
        print("No news data fetched.")
        sys.exit(1)

    df = pd.concat(all_frames, ignore_index=True)

    # Re-aggregate in case the same ticker appeared in multiple batches
    df = (
        df.groupby(["week", "ticker"])
        .agg(article_count=("article_count", "sum"), sentiment_score=("sentiment_score", "mean"))
        .reset_index()
        .sort_values(["ticker", "week"])
    )

    # Add rolling signals per ticker
    def _rolling(grp: pd.DataFrame) -> pd.DataFrame:
        grp = grp.sort_values("week")
        grp["sentiment_ma4"] = grp["sentiment_score"].rolling(4, min_periods=1).mean()
        roll_count = grp["article_count"].rolling(4, min_periods=1).mean()
        grp["volume_spike"] = grp["article_count"] / roll_count.replace(0, 1)
        return grp

    df = (
        df.groupby("ticker", group_keys=True)
        .apply(_rolling, include_groups=False)
        .reset_index(level=0)
        .reset_index(drop=True)
    )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_OUT, index=False)

    print(f"\nSaved {len(df)} rows -> {_OUT}")
    print(f"  Tickers with news : {df['ticker'].nunique()}")
    print(f"  Date range        : {df['week'].min()} -> {df['week'].max()}")
    print(f"  Mean articles/wk  : {df['article_count'].mean():.1f}")


if __name__ == "__main__":
    main()
