"""
LLM qualitative check on top quantitative picks.

Technical and fundamental analysis uses features already present in the picks
DataFrame (embedded by generate_suggestions.py from ohlcv_master.parquet) --
no redundant yfinance price/info fetches.

Data sources:
  News        : Finnhub (FINNHUB_API_KEY env var) -> yfinance fallback
  Events      : EDGAR 8-K filings via data.sec.gov (last 45 days; free, no key)
  Earnings    : yfinance calendar (upcoming earnings within 10 days)
  Tech/Fund   : TS + FUND features from ohlcv_master (no re-fetch)
  COT         : sector-mapped spec z-scores from cot_equity.parquet

Requires GROQ_API_KEY in environment (free at console.groq.com).

Verdict flow
------------
Per-ticker pass  ->  GO / FLAG / SKIP
Post-processing  ->  upgrade top ~3 GO picks to BEST via a single follow-up call

-------------------------------------------------------------------------------
Sample LLM input (one ticker):
-------------------------------------------------------------------------------
As of 2026-06-06

GNN QUANT SIGNALS:
Ticker: NVDA (NVIDIA Corporation)
Sector: Information Technology
GNN pred score (z): +1.847
Direction: UP (confidence 82%)
Pred volatility: 0.0231
Short interest z-score: 0.42
COT positioning: S&P500 (z=+0.8); NASDAQ100 [!] CROWDED LONG (z=+1.9); Russell2000 (z=-0.3)

TECHNICAL ANALYSIS (score 78/100):
  Above SMA20 (+4.2% above $852.10), Above SMA50 (+9.8% above $812.44),
  SMA20 > SMA50 (+4.9% spread), Strong week +5.3%, Heavy volume 2.1x avg,
  Near 20d high (range pos 94%, breakout zone), MACD bullish crossover (hist +0.0231),
  Healthy RSI 61 (room to run)

FUNDAMENTAL ANALYSIS (score 68/100):
  Revenue growth 22%, EPS growth 35%, FCF yield 2.8%, Elevated P/E 52.1x

NEWS SENTIMENT (score 72/100, tone=positive, catalysts=2):
- [4h] NVDA Blackwell chip pricing above street expectations
- [2d] Jensen Huang: data center demand accelerating through 2026
- [6d] NVDA added to Goldman Sachs AI infrastructure conviction list

SEC 8-K FILINGS (last 90 days): No recent 8-K filings.
No earnings expected within 10 days.

-------------------------------------------------------------------------------
Sample LLM output:
-------------------------------------------------------------------------------
{
  "verdict": "GO",
  "confidence": "high",
  "reasons": [
    "GNN score +1.847z with 82% UP direction -- top decile signal",
    "MACD crossover + 2.1x volume + 94% range position = momentum confirmed",
    "Fresh AI catalyst (Blackwell pricing) < 5 hours old"
  ],
  "binary_event_risk": false,
  "thesis": "NVDA in confirmed uptrend driven by accelerating AI capex with fresh positive pricing catalyst",
  "catalyst": "Blackwell chip pricing above expectations -- signals margin expansion into next quarter",
  "risk_factor": "NASDAQ100 spec z=+1.9 (crowded long) -- mean-reversion risk on any market rotation",
  "setup_quality": "A",
  "primary_driver": "mixed",
  "disconfirming_evidence": "P/E 52x leaves little room for error; any guidance miss would compress multiple sharply",
  "position_size": "half",
  "position_rationale": "A-grade setup offset by NASDAQ100 crowding (z=+1.9); half position caps mean-reversion exposure"
}
-------------------------------------------------------------------------------
"""

import os
import json
import math
import time
import requests
import yfinance as yf
import pandas as pd
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from groq import Groq
from openai import OpenAI

_MODEL            = "llama-3.3-70b-versatile"
_PREFILTER_MODEL  = "llama-3.1-8b-instant"
_GROQ_BASE        = "https://api.groq.com/openai/v1"
_EDGAR_AGENT      = os.environ.get("EDGAR_USER_AGENT", "HartQuant")
_CIK_CACHE_PATH   = Path(__file__).resolve().parents[1] / "training_data" / ".edgar_cik_cache.json"
_CIK_CACHE_TTL    = 7  # days

_POSITIVE_KW = [
    "beat",
    "beats",
    "growth",
    "strong",
    "upgrade",
    "partnership",
    "launch",
    "breakthrough",
    "raised",
    "approval",
    "contract",
    "record",
    "expansion",
    "buyback",
    "acquisition",
    "profit",
    "raised guidance",
    "outlook raised",
]
_NEGATIVE_KW = [
    "miss",
    "misses",
    "decline",
    "weak",
    "downgrade",
    "lawsuit",
    "recall",
    "investigation",
    "probe",
    "delay",
    "cut",
    "warning",
    "fraud",
    "loss",
    "layoff",
    "departure",
    "resign",
    "guidance cut",
    "subpoena",
    "restatement",
]
_CATALYST_KW = [
    "earnings",
    "guidance",
    "approval",
    "launch",
    "contract",
    "deal",
    "merger",
    "acquisition",
    "fda",
    "ruling",
    "verdict",
    "partnership",
]

_SYSTEM = """\
You are a quant analyst's stock screening assistant for 5-trading-day holds.
Respond ONLY with valid JSON -- no markdown, no text outside the JSON:
{
  "verdict": "GO" | "FLAG" | "SKIP",
  "confidence": "high" | "medium" | "low",
  "reasons": ["reason 1", "reason 2"],
  "binary_event_risk": true | false,
  "thesis": "one-sentence investment thesis",
  "catalyst": "specific near-term catalyst",
  "risk_factor": "primary risk over next 5 days",
  "setup_quality": "A" | "B" | "C",
  "primary_driver": "technical" | "fundamental" | "news" | "mixed",
  "disconfirming_evidence": "strongest counterpoint to this setup",
  "position_size": "full" | "half" | "quarter",
  "position_rationale": "one sentence on sizing"
}

GO = signals align, no red flags | FLAG = proceed cautiously | SKIP = binary event / severe breakdown / accounting issue
A = strong multi-factor alignment | B = mixed net positive | C = weak or conflicting
full = strong setup + spec_z <= 1.0 | half = moderate OR spec_z > 1.0 | quarter = weak OR spec_z > 1.5 crowded long

binary_event_risk: true + SKIP if earnings/FDA/ruling within 5 trading days.
COT: spec_z > 1.5 = HEADWIND (reduce size). spec_z < -1.5 = TAILWIND (adds conviction).
GEX: call wall = dealer resistance above spot. put wall = dealer support below spot.
  long gamma (net>0) = dealers dampen moves. short gamma (net<0) = dealers amplify moves.

  For LONG (UP direction):
    HARD RULE -- call_dist% < 2.0: verdict MUST be FLAG, position_size MUST be quarter.
    HARD RULE -- abs(put_dist%) > 3*call_dist%: downgrade verdict one level (GO->FLAG, FLAG->SKIP), size <= half.
    Short gamma (net<0): downgrade size one step. Put wall close below + positive GEX: full size viable.
  For SHORT (DOWN direction):
    Close call wall is a tailwind (resistance caps rallies). Short gamma amplifies downside -- confirms.
    Crowded long (spec_z > 1.5) = squeeze risk = FLAG or SKIP. Put wall is the profit target, not a problem.

Default FLAG unless clearly strong. Be skeptical. No invented facts."""


# -- EDGAR ---------------------------------------------------------------------


@lru_cache(maxsize=1)
def _ticker_cik_map() -> dict[str, str]:
    # Check disk cache first (TTL = _CIK_CACHE_TTL days)
    if _CIK_CACHE_PATH.exists():
        try:
            cached = json.loads(_CIK_CACHE_PATH.read_text())
            age = (date.today() - date.fromisoformat(cached["_date"])).days
            if age < _CIK_CACHE_TTL:
                return cached["map"]
        except Exception:
            pass
    resp = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers={"User-Agent": _EDGAR_AGENT},
        timeout=15,
    )
    resp.raise_for_status()
    result = {v["ticker"]: str(v["cik_str"]).zfill(10) for v in resp.json().values()}
    try:
        _CIK_CACHE_PATH.write_text(json.dumps({"_date": date.today().isoformat(), "map": result}))
    except Exception:
        pass
    return result


def _fetch_edgar_8ks(ticker: str, as_of: date, lookback_days: int = 90) -> list[str]:
    """Fetch 8-K filings for the last lookback_days (default 90 -- covers a full quarter of events)."""
    try:
        cik = _ticker_cik_map().get(ticker.upper())
        if not cik:
            return []
        resp = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            headers={"User-Agent": _EDGAR_AGENT},
            timeout=15,
        )
        if resp.status_code != 200:
            return []
        recent = resp.json().get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        items = recent.get("items", [])
        descs = recent.get("primaryDocDescription", [])
        cutoff = as_of - timedelta(days=lookback_days)
        results = []
        for form, dt, item, desc in zip(forms, dates, items, descs):
            if form != "8-K":
                continue
            if date.fromisoformat(dt) < cutoff or date.fromisoformat(dt) > as_of:
                continue
            item_text = f" [{item}]" if item else ""
            results.append(f"8-K {dt}{item_text}: {desc or 'no description'}")
        return results
    except Exception:
        return []


# -- News ----------------------------------------------------------------------


def _fetch_finnhub_news(
    ticker: str, as_of: date, api_key: str
) -> list[tuple[str, float | None]]:
    try:
        from_date = (as_of - timedelta(days=7)).isoformat()
        resp = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={
                "symbol": ticker,
                "from": from_date,
                "to": as_of.isoformat(),
                "token": api_key,
            },
            timeout=10,
        )
        if resp.status_code != 200:
            return []
        return [
            (a["headline"], float(a["datetime"]) if a.get("datetime") else None)
            for a in resp.json()[:8]
            if a.get("headline")
        ]
    except Exception:
        return []


def _fetch_yfinance_news(ticker: str, n: int = 8) -> list[tuple[str, float | None]]:
    try:
        news = yf.Ticker(ticker).news or []
        return [
            (
                a.get("title", ""),
                (
                    float(a["providerPublishTime"])
                    if a.get("providerPublishTime")
                    else None
                ),
            )
            for a in news[:n]
            if a.get("title")
        ]
    except Exception:
        return []


def _fetch_headlines(
    ticker: str, as_of: date, finnhub_key: str | None
) -> list[tuple[str, float | None]]:
    if finnhub_key:
        headlines = _fetch_finnhub_news(ticker, as_of, finnhub_key)
        if headlines:
            return headlines
    return _fetch_yfinance_news(ticker)


def _fetch_upcoming_earnings(
    ticker: str, as_of: date, window_days: int = 21
) -> str | None:
    """
    Return a string like "earnings expected 2026-06-12" if within window_days, else None.
    Uses yfinance calendar (already imported for news fallback -- no extra dependency).
    """
    try:
        cal = yf.Ticker(ticker).calendar
        if cal is None or cal.empty:
            return None
        # yfinance calendar: rows are metrics, columns are dates
        # 'Earnings Date' appears as a row index in some versions
        if "Earnings Date" in cal.index:
            dates = pd.to_datetime(cal.loc["Earnings Date"]).dropna()
        elif "Earnings Date" in cal.columns:
            dates = pd.to_datetime(cal["Earnings Date"]).dropna()
        else:
            return None
        cutoff = as_of + timedelta(days=window_days)
        upcoming = [d.date() for d in dates if as_of <= d.date() <= cutoff]
        if upcoming:
            return f"earnings expected {min(upcoming).isoformat()}"
        return None
    except Exception:
        return None


# -- News recency helpers ------------------------------------------------------


def _recency_weight(unix_ts: float | None, as_of: date) -> float:
    """Decay weight by article age relative to as_of: 1.0 (<=1d) -> 0.8 -> 0.55 -> 0.35."""
    if unix_ts is None:
        return 0.5
    as_of_end = datetime(
        as_of.year, as_of.month, as_of.day, 23, 59, 59, tzinfo=timezone.utc
    ).timestamp()
    age_days = max(0.0, (as_of_end - unix_ts) / 86400)
    if age_days <= 1:
        return 1.0
    if age_days <= 3:
        return 0.8
    if age_days <= 7:
        return 0.55
    return 0.35


def _age_label(unix_ts: float | None, as_of: date) -> str:
    if unix_ts is None:
        return "?"
    as_of_end = datetime(
        as_of.year, as_of.month, as_of.day, 23, 59, 59, tzinfo=timezone.utc
    ).timestamp()
    age_days = max(0.0, (as_of_end - unix_ts) / 86400)
    if age_days < 1 / 24:
        return "<1h"
    if age_days < 1:
        return f"{age_days * 24:.0f}h"
    if age_days < 2:
        return "1d"
    return f"{int(age_days)}d"


def _format_hl_text(pairs: list[tuple[str, float | None]], as_of: date) -> str:
    if not pairs:
        return "None available."
    return "\n".join(f"- [{_age_label(ts, as_of)}] {h}" for h, ts in pairs)


# -- Analysis (from pre-computed features in picks row) ------------------------


def _safe_float(v) -> float | None:
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _analyze_technicals_from_row(row: pd.Series) -> dict:
    """
    Score technical momentum 0-100 from TS features already in the picks row.
    Feature units (from add_tech_data.py):
      ret_5d / ret_21d : fractional (0.05 = 5%)
      above_sma20/50   : 0/1 flag
      sma20_vs_50      : sma20/sma50 - 1, fractional
      vol_20d          : rolling std of ret_1d, fractional
      rel_volume       : volume / 20d avg volume
      near_20d_high    : 0/1 (close >= 20d high * 0.98)
      rsi_14           : 0-100
      macd_hist        : MACD histogram
      macd_cross_up    : 0/1 flag
      bb_position      : 0-1 within Bollinger Bands
    """
    score = 50
    signals: list[str] = []

    above_20 = float(row.get("above_sma20", 0))
    above_50 = float(row.get("above_sma50", 0))
    sma_ratio = float(row.get("sma20_vs_50", 0))
    close_val = _safe_float(row.get("close")) or 0.0
    sma20_val = _safe_float(row.get("sma_20")) or 0.0
    sma50_val = _safe_float(row.get("sma_50")) or 0.0

    if above_20 > 0.5:
        score += 8
        if sma20_val > 0 and close_val > 0:
            gap = (close_val - sma20_val) / sma20_val * 100
            signals.append(f"Above SMA20 (+{gap:.1f}% above ${sma20_val:.2f})")
        else:
            signals.append("Above SMA20")
    if above_50 > 0.5:
        score += 8
        if sma50_val > 0 and close_val > 0:
            gap = (close_val - sma50_val) / sma50_val * 100
            signals.append(f"Above SMA50 (+{gap:.1f}% above ${sma50_val:.2f})")
        else:
            signals.append("Above SMA50")
    if sma_ratio > 0:
        score += 4
        signals.append(f"SMA20 > SMA50 (+{sma_ratio*100:.1f}% spread)")

    week_pct = float(row.get("ret_5d", 0)) * 100
    month_pct = float(row.get("ret_21d", 0)) * 100

    if week_pct > 5:
        score += 12
        signals.append(f"Strong week +{week_pct:.1f}%")
    elif week_pct > 2:
        score += 7
        signals.append(f"Positive week +{week_pct:.1f}%")
    elif week_pct < -5:
        score -= 14
        signals.append(f"Weak week {week_pct:.1f}%")
    else:
        signals.append(f"Flat week {week_pct:+.1f}%")

    if month_pct > 10:
        score += 10
        signals.append(f"Strong month +{month_pct:.1f}%")
    elif month_pct < -8:
        score -= 10
        signals.append(f"Weak month {month_pct:.1f}%")

    rel_vol = float(row.get("rel_volume", 1.0))
    if rel_vol >= 1.8:
        score += 10
        signals.append(f"Heavy volume {rel_vol:.1f}x avg")
    elif rel_vol >= 1.3:
        score += 5
        signals.append(f"Above-avg volume {rel_vol:.1f}x avg")

    range_pos = float(row.get("range_position", 0.5))
    if float(row.get("near_20d_high", 0)) > 0.5:
        score += 8
        signals.append(f"Near 20d high (range pos {range_pos:.0%}, breakout zone)")

    daily_vol_pct = float(row.get("vol_20d", 0)) * 100
    if daily_vol_pct > 3:
        score -= 5
        signals.append(
            f"High daily vol {daily_vol_pct:.1f}%/day (wider moves expected)"
        )

    rsi = float(row.get("rsi_14", 50))
    if rsi > 70:
        score -= 5
        signals.append(f"Overbought RSI {rsi:.0f} (mean-reversion risk)")
    elif rsi < 35:
        score -= 5
        signals.append(f"Oversold RSI {rsi:.0f}")
    elif 50 < rsi < 65:
        score += 4
        signals.append(f"Healthy RSI {rsi:.0f} (room to run)")

    macd_h = _safe_float(row.get("macd_hist"))
    if float(row.get("macd_cross_up", 0)) > 0.5:
        score += 6
        hist_str = f" (hist {macd_h:+.4f})" if macd_h is not None else ""
        signals.append(f"MACD bullish crossover{hist_str}")
    elif macd_h is not None and macd_h < 0:
        signals.append(f"MACD histogram negative ({macd_h:+.4f})")

    bb_pos = float(row.get("bb_position", 0.5))
    if bb_pos > 0.85:
        score -= 4
        signals.append(f"Near upper Bollinger Band ({bb_pos:.0%} of band)")
    elif bb_pos < 0.15:
        score -= 3
        signals.append(f"Near lower Bollinger Band ({bb_pos:.0%} of band)")
    elif 0.4 < bb_pos < 0.7:
        score += 3

    metrics = {
        "close": round(close_val, 2),
        "week_return_pct": round(week_pct, 2),
        "month_return_pct": round(month_pct, 2),
        "sma20_gap_pct": (
            round((close_val - sma20_val) / sma20_val * 100, 2)
            if sma20_val > 0
            else None
        ),
        "sma50_gap_pct": (
            round((close_val - sma50_val) / sma50_val * 100, 2)
            if sma50_val > 0
            else None
        ),
        "sma20_vs_50_pct": round(sma_ratio * 100, 2),
        "rel_volume": round(rel_vol, 2),
        "range_position": round(range_pos, 3),
        "daily_vol_pct": round(daily_vol_pct, 2),
        "rsi_14": round(rsi, 1),
        "macd_hist": macd_h,
        "bb_position": round(bb_pos, 3),
    }
    return {"score": min(100, max(0, score)), "signals": signals, "metrics": metrics}


def _analyze_fundamentals_from_row(row: pd.Series) -> dict:
    """
    Score fundamental quality 0-100 from FUND_FEATURES already in the picks row.
    Values are 0.0 when absent (model default) -- those are treated as no-data.
    Feature units (from add_fundamental_features.py):
      pe_ratio / pb_ratio / ps_ratio : multiples
      eps_growth_yoy / rev_growth_yoy : fractional (0.15 = 15%)
      debt_to_equity                  : ratio
      roa                             : fractional (0.10 = 10%)
      fcf_yield                       : fractional (0.05 = 5%)
    """
    score = 50
    highlights: list[str] = []

    def _fv(col):
        v = row.get(col)
        if v is None:
            return None
        try:
            f = float(v)
            return f if (pd.notna(f) and f != 0.0) else None
        except (TypeError, ValueError):
            return None

    rev_growth = _fv("rev_growth_yoy")
    eps_growth = _fv("eps_growth_yoy")
    fcf_yield = _fv("fcf_yield")
    roa = _fv("roa")
    debt_to_eq = _fv("debt_to_equity")
    pe = _fv("pe_ratio")
    pb = _fv("pb_ratio")
    ps = _fv("ps_ratio")

    if rev_growth is not None:
        if rev_growth > 0.2:
            score += 15
            highlights.append(f"Revenue growth {rev_growth*100:.0f}%")
        elif rev_growth > 0.1:
            score += 8
            highlights.append(f"Revenue growth {rev_growth*100:.0f}%")
        elif rev_growth < 0:
            score -= 10
            highlights.append(f"Revenue declining {rev_growth*100:.0f}%")

    if eps_growth is not None:
        if eps_growth > 0.15:
            score += 10
            highlights.append(f"EPS growth {eps_growth*100:.0f}%")
        elif eps_growth < -0.1:
            score -= 8
            highlights.append(f"EPS declining {eps_growth*100:.0f}%")

    if fcf_yield is not None:
        if fcf_yield > 0.05:
            score += 8
            highlights.append(f"FCF yield {fcf_yield*100:.1f}%")
        elif fcf_yield < 0:
            score -= 6
            highlights.append(f"Negative FCF yield ({fcf_yield*100:.1f}%)")

    if roa is not None and roa > 0.10:
        score += 6
        highlights.append(f"ROA {roa*100:.0f}%")

    if debt_to_eq is not None:
        if debt_to_eq <= 1.0:
            score += 5
        elif debt_to_eq > 3.0:
            score -= 8
            highlights.append(f"Elevated leverage {debt_to_eq:.1f}x D/E")

    if pe is not None:
        if pe < 15:
            highlights.append(f"Low P/E {pe:.1f}x")
        elif pe > 50:
            score -= 5
            highlights.append(f"Elevated P/E {pe:.1f}x")

    if not any(v is not None for v in (rev_growth, eps_growth, fcf_yield, pe)):
        highlights.append("Fundamental data not yet available in ohlcv_master")

    metrics = {
        "pe_ratio": round(pe, 1) if pe is not None else None,
        "pb_ratio": round(pb, 2) if pb is not None else None,
        "ps_ratio": round(ps, 2) if ps is not None else None,
        "eps_growth_yoy": eps_growth,
        "rev_growth_yoy": rev_growth,
        "debt_to_equity": debt_to_eq,
        "roa": roa,
        "fcf_yield": fcf_yield,
    }
    return {
        "score": min(100, max(0, score)),
        "highlights": highlights,
        "metrics": metrics,
    }


def _score_news_sentiment(
    headline_pairs: list[tuple[str, float | None]], as_of: date
) -> dict:
    """Score news tone 0-100 via keyword matching weighted by article recency."""
    if not headline_pairs:
        return {
            "score": 50,
            "sentiment": "neutral",
            "catalyst_count": 0,
            "pos_hits": 0,
            "neg_hits": 0,
        }

    pos_total = neg_total = catalyst_count = 0
    weighted_net = 0.0

    for headline, ts in headline_pairs[:8]:
        w = _recency_weight(ts, as_of)
        text = headline.lower()
        pos = sum(1 for kw in _POSITIVE_KW if kw in text)
        neg = sum(1 for kw in _NEGATIVE_KW if kw in text)
        pos_total += pos
        neg_total += neg
        weighted_net += (pos - neg) * w
        if any(kw in text for kw in _CATALYST_KW):
            catalyst_count += 1

    score = 50.0
    if weighted_net > 2:
        score += 15
        sentiment = "positive"
    elif weighted_net > 0:
        score += 7
        sentiment = "positive"
    elif weighted_net < -2:
        score -= 15
        sentiment = "negative"
    elif weighted_net < 0:
        score -= 7
        sentiment = "negative"
    else:
        sentiment = "neutral"

    if catalyst_count >= 2:
        score += 8

    return {
        "score": min(100, max(0, round(score))),
        "sentiment": sentiment,
        "catalyst_count": catalyst_count,
        "pos_hits": pos_total,
        "neg_hits": neg_total,
    }


# -- BEST designation (post-processing pass) -----------------------------------


def _designate_best(
    go_candidates: list[dict],
    client,
    max_best: int = 3,
    corr_summary: str = "",
) -> tuple[set[str], str, dict]:
    """
    Single follow-up LLM call that reviews all GO-rated picks and selects at most
    max_best of them as BEST -- the ones with the strongest overall 5-day case.
    Also returns a one-sentence sector_note on which sectors look strongest/weakest.

    corr_summary: pre-computed pairwise correlation context (from _build_corr_summary).
    Returns (set of ticker strings to upgrade to BEST, sector_note string, token_usage dict).
    """
    if not go_candidates:
        return set(), "", {"prompt": 0, "completion": 0}

    lines = [
        f"- {c['ticker']} ({c.get('sector', '?')}): {c['llm_thesis']} "
        f"[tech={c['tech_score']}, fund={c['fund_score']}, news={c['news_score']}, quality={c['llm_setup_quality']}]"
        for c in go_candidates
    ]
    corr_block = (
        f"\nCORRELATION CONTEXT (60-day returns):\n{corr_summary}\n"
        "Avoid selecting multiple highly-correlated picks -- prefer diversified BEST set.\n"
        if corr_summary
        else ""
    )
    prompt = (
        f"From these {len(go_candidates)} GO-rated picks for a 5-trading-day hold, "
        f"select AT MOST {max_best} with the strongest overall case. "
        f"Be selective -- only include tickers with genuinely strong setups. "
        f"Also add sector_note: one sentence on which sectors look strongest or weakest across all picks. "
        f'Return JSON only: {{"best": ["TICKER1", ...], "sector_note": "..."}}\n\n'
        + "\n".join(lines)
        + corr_block
    )

    try:
        resp = client.chat.completions.create(
            model=_MODEL,
            max_tokens=200,
            messages=[
                {
                    "role": "system",
                    "content": "Return valid JSON only. No markdown, no explanation.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw.strip())
        tickers = result.get("best", [])
        sector_note = str(result.get("sector_note", ""))
        usage = {"prompt": 0, "completion": 0}
        if resp.usage:
            usage = {
                "prompt": resp.usage.prompt_tokens,
                "completion": resp.usage.completion_tokens,
            }
        return {str(t).upper().strip() for t in tickers[:max_best]}, sector_note, usage
    except Exception:
        return set(), "", {"prompt": 0, "completion": 0}


# -- Helpers -------------------------------------------------------------------


def _quant_summary(row: pd.Series) -> str:
    lines = [
        f"Ticker: {row['ticker']} ({row.get('name', '')})",
        f"Sector: {row.get('sector', 'Unknown')}",
        f"GNN pred score (z): {row['pred_score']:+.3f}",
        f"Direction: {row['direction']} (confidence {row['dir_conf']:.0%})",
        f"Pred volatility: {row['pred_vol']:.4f}",
    ]
    if "si_z" in row and pd.notna(row.get("si_z")):
        lines.append(f"Short interest z-score: {row['si_z']:.2f}")
    if row.get("squeeze_flag"):
        lines.append("SHORT SQUEEZE CANDIDATE")
    if "insider_buy_z" in row and row.get("insider_buy_z", 0) > 1.5:
        lines.append("INSIDER BUYING SIGNAL")
    if "sentiment_ma4" in row and pd.notna(row.get("sentiment_ma4")):
        lines.append(f"News sentiment MA4: {row['sentiment_ma4']:.3f}")
    if "macro_risk_on" in row and pd.notna(row.get("macro_risk_on")):
        lines.append(f"Macro risk-on: {row['macro_risk_on']:.2f}")
    if "iv_atm" in row and pd.notna(row.get("iv_atm")):
        lines.append(f"IV ATM: {row['iv_atm']:.3f}")
    if "pc_vol_ratio" in row and pd.notna(row.get("pc_vol_ratio")):
        lines.append(f"Put/call vol ratio: {row['pc_vol_ratio']:.2f}")
    if row.get("unusual_options"):
        lines.append("UNUSUAL OPTIONS FLOW")

    # -- COT positioning ----------------------------------------------------
    def _cot_tag(z, chg=None) -> str:
        if z is None or (isinstance(z, float) and math.isnan(z)):
            return ""
        vel = ""
        if chg is not None and not (isinstance(chg, float) and math.isnan(chg)):
            vel = ", building" if chg > 0 else ", unwinding"
        if z > 1.5:
            return f" [!] CROWDED LONG (z={z:+.1f}{vel})"
        if z < -1.5:
            return f" [^] CROWDED SHORT (z={z:+.1f}{vel}, contrarian bullish)"
        return f" (z={z:+.1f}{vel})"

    sp_z = _safe_float(row.get("cot_sp500_z"))
    ndx_z = _safe_float(row.get("cot_ndx_z"))
    rut_z = _safe_float(row.get("cot_rut_z"))
    sec_mkt = str(row.get("cot_sector_market") or "")
    sec_z = _safe_float(row.get("cot_sector_z"))
    sp_chg = _safe_float(row.get("cot_sp500_chg"))
    ndx_chg = _safe_float(row.get("cot_ndx_chg"))
    sec_chg = _safe_float(row.get("cot_sector_chg"))

    cot_parts: list[str] = []
    if sp_z is not None:
        cot_parts.append(f"S&P500{_cot_tag(sp_z, sp_chg)}")
    if ndx_z is not None and sec_mkt == "NASDAQ100":
        cot_parts.append(f"NASDAQ100{_cot_tag(ndx_z, ndx_chg)}")
    elif ndx_z is not None and sp_z is not None:
        # Always show NDX for context even for non-tech picks
        cot_parts.append(f"NDX{_cot_tag(ndx_z, ndx_chg)}")
    if sec_mkt and sec_mkt not in ("", "NASDAQ100") and sec_z is not None:
        cot_parts.append(f"{sec_mkt}{_cot_tag(sec_z, sec_chg)}")
    if rut_z is not None:
        cot_parts.append(f"Russell2000{_cot_tag(rut_z)}")

    if cot_parts:
        lines.append(f"COT positioning: {'; '.join(cot_parts)}")

    # Commercial hedger z-score: negative = heavy hedging (bearish), positive = light (bullish)
    # Only meaningful for Energy (crude oil) and Materials (gold) picks.
    crude_comm_z = _safe_float(row.get("cot_crude_comm_z"))
    gold_comm_z = _safe_float(row.get("cot_gold_comm_z"))
    if sec_mkt == "CRUDE_OIL" and crude_comm_z is not None:
        if crude_comm_z < -1.5:
            tag = " [!] HEAVY HEDGING (producers locking in prices, bearish)"
        elif crude_comm_z > 1.5:
            tag = " [^] LIGHT HEDGING (producers not hedging, bullish)"
        else:
            tag = ""
        lines.append(f"Crude commercial hedgers: z={crude_comm_z:+.1f}{tag}")
    elif sec_mkt == "GOLD" and gold_comm_z is not None:
        if gold_comm_z < -1.5:
            tag = " [!] HEAVY HEDGING (miners locking in prices, bearish)"
        elif gold_comm_z > 1.5:
            tag = " [^] LIGHT HEDGING (miners not hedging, bullish)"
        else:
            tag = ""
        lines.append(f"Gold commercial hedgers: z={gold_comm_z:+.1f}{tag}")

    # -- Options GEX walls -------------------------------------------------
    call_wall = _safe_float(row.get("gex_call_wall"))
    put_wall = _safe_float(row.get("gex_put_wall"))
    gex_net = _safe_float(row.get("gex_net"))
    gex_flip = _safe_float(row.get("gex_flip"))
    call_dist_pct = _safe_float(row.get("gex_call_dist_pct"))
    put_dist_pct = _safe_float(row.get("gex_put_dist_pct"))
    close_val = _safe_float(row.get("close")) or 0.0

    if call_wall is not None or put_wall is not None:
        call_exp = row.get("gex_call_wall_exp")
        put_exp = row.get("gex_put_wall_exp")
        gex_parts: list[str] = []
        if call_wall is not None and call_dist_pct is not None:
            exp_tag = f" [exp {call_exp}]" if call_exp else ""
            gex_parts.append(
                f"call wall ${call_wall:.2f} (+{call_dist_pct:.1f}%){exp_tag}"
            )
        if put_wall is not None and put_dist_pct is not None:
            exp_tag = f" [exp {put_exp}]" if put_exp else ""
            gex_parts.append(f"put wall ${put_wall:.2f} ({put_dist_pct:.1f}%){exp_tag}")
        if gex_net is not None:
            net_tag = (
                "long gamma (stabilizing)"
                if gex_net > 0
                else "[!] short gamma (amplifying)"
            )
            gex_parts.append(f"net GEX {gex_net:+.0f} -- {net_tag}")
        if gex_flip is not None:
            flip_rel = (
                "above spot"
                if gex_flip > close_val
                else "[!] below spot (vol risk zone)"
            )
            gex_parts.append(f"gamma flip ${gex_flip:.2f} ({flip_rel})")
        lines.append(f"Options GEX: {'; '.join(gex_parts)}")

    return "\n".join(lines)


def _parse(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        text = parts[1][4:].strip() if parts[1].startswith("json") else parts[1].strip()
    try:
        return json.loads(text)
    except Exception:
        return {
            "verdict": "FLAG",
            "confidence": "low",
            "reasons": [text[:200]],
            "binary_event_risk": False,
            "thesis": "",
            "catalyst": "",
            "risk_factor": "",
            "setup_quality": "C",
            "primary_driver": "mixed",
            "disconfirming_evidence": "",
        }


# -- Pre-filter (8b) -----------------------------------------------------------

_PREFILTER_SYSTEM = (
    "Triage stocks for a 5-day hold. Return SKIP only for clear disqualifiers: "
    "(1) earnings/FDA/ruling within 5 trading days, "
    "(2) severe breakdown -- stock down >15% recently AND below all SMAs, "
    "(3) active accounting fraud/restatement in recent news. "
    "Default CONTINUE when uncertain -- false SKIPs are worse than false CONTINUEs. "
    'Return JSON array in input order: [{"ticker":"X","action":"SKIP"|"CONTINUE","reason":"brief"}]'
)


def _prefilter_summary(g: dict) -> str:
    row = g["row"]
    t, n = g["tech"], g["news"]
    earn = "No earnings within 21d"
    if g["earnings"]:
        earn = g["earnings"]
    hl = "; ".join(h for h, _ in g["headlines"][:3]) if g["headlines"] else "none"
    return (
        f"Dir:{row['direction']} {row['dir_conf']:.0%} GNN:{row['pred_score']:+.2f}z "
        f"Tech:{t['score']} News:{n['score']}/{n['sentiment']}\n"
        f"{earn}\nHeadlines: {hl}"
    )


def _prefilter_batch(client, gathered: list[dict]) -> set[str]:
    """
    One 8b call to eliminate obvious SKIPs before the full 70b batch.
    Returns set of tickers to pre-skip. Conservative: only clear disqualifiers.
    """
    if not gathered:
        return set()
    sections = "\n\n".join(
        f"### {g['ticker']}\n{_prefilter_summary(g)}" for g in gathered
    )
    try:
        resp = _call_with_retry(lambda: client.chat.completions.create(
            model=_PREFILTER_MODEL,
            max_tokens=len(gathered) * 40,
            messages=[
                {"role": "system", "content": _PREFILTER_SYSTEM},
                {"role": "user",   "content": sections},
            ],
        ))
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        items = json.loads(raw.strip())
        return {str(r["ticker"]).upper() for r in items if r.get("action") == "SKIP"}
    except Exception:
        return set()  # on any failure, skip nothing (conservative)


# -- Batch helpers -------------------------------------------------------------

def _call_with_retry(fn, max_retries: int = 3):
    """Retry API call on 429 rate-limit with exponential backoff."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"    Rate limited -- retrying in {wait}s ...")
                time.sleep(wait)
                continue
            raise


def _batch_call(client, ticker_msgs: list[tuple[str, str]], max_tokens_each: int = 350) -> tuple[list[dict], dict]:
    """
    Single API call for all tickers. System prompt sent once.
    Returns (list of parsed dicts in ticker order, token_usage dict).
    Raises on failure so caller can fall back to sequential.
    """
    n = len(ticker_msgs)
    sections = "\n\n".join(
        f"### {ticker}\n{msg}" for ticker, msg in ticker_msgs
    )
    user_content = (
        f"Screen the {n} stocks below for a 5-trading-day hold.\n"
        f"Return a JSON ARRAY of exactly {n} objects in the same order as the ### headers.\n"
        f"Same JSON schema per object as instructed.\n\n"
        + sections
    )

    resp = _call_with_retry(lambda: client.chat.completions.create(
        model=_MODEL,
        max_tokens=n * max_tokens_each,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user",   "content": user_content},
        ],
    ))

    raw = resp.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    parsed = json.loads(raw.strip())
    if not isinstance(parsed, list) or len(parsed) != n:
        raise ValueError(f"Batch response had {len(parsed)} items, expected {n}")

    usage = {"prompt": 0, "completion": 0}
    if resp.usage:
        usage = {"prompt": resp.usage.prompt_tokens, "completion": resp.usage.completion_tokens}
    return parsed, usage


# -- Public API ----------------------------------------------------------------


def llm_check(
    picks: pd.DataFrame,
    as_of: date,
    api_key: str | None = None,
    finnhub_key: str | None = None,
    max_tokens: int = 500,
    corr_summary: str = "",
) -> tuple[pd.DataFrame, str]:
    """
    Screen each pick with Groq (llama-3.3-70b). Returns (picks_df, sector_note).

    Added columns on picks:
      llm_verdict        : BEST / GO / FLAG / SKIP
      llm_reason         : semicolon-joined reasons
      binary_event_risk  : bool
      llm_thesis         : one-sentence investment thesis
      llm_catalyst       : near-term catalyst
      llm_risk           : primary risk factor
      llm_setup_quality  : A / B / C
      llm_primary_driver : technical / fundamental / news / mixed
      tech_score         : 0-100 (from TS features)
      fund_score         : 0-100 (from FUND_FEATURES)
      news_score         : 0-100 (from headlines; recent articles weighted higher)

    sector_note: one sentence on which sectors look strongest/weakest (from BEST pass).

    Verdict flow:
      1. Per-ticker pass assigns GO / FLAG / SKIP.
      2. Single follow-up call upgrades the top ~3 GO picks to BEST.
    """
    client = OpenAI(
        api_key=api_key or os.environ.get("GROQ_API_KEY"),
        base_url=_GROQ_BASE,
    )
    _fh_key = finnhub_key or os.environ.get("FINNHUB_API_KEY")

    # -- Phase 1: gather all data (no API calls yet) ---------------------------
    gathered: list[dict] = []
    for _, row in picks.iterrows():
        ticker    = row["ticker"]
        headlines = _fetch_headlines(ticker, as_of, _fh_key)
        edgar_8ks = _fetch_edgar_8ks(ticker, as_of)
        earnings  = _fetch_upcoming_earnings(ticker, as_of)
        tech      = _analyze_technicals_from_row(row)
        fund      = _analyze_fundamentals_from_row(row)
        news      = _score_news_sentiment(headlines, as_of)

        hl_text    = _format_hl_text(headlines, as_of)
        edgar_text = "\n".join(f"- {e}" for e in edgar_8ks) if edgar_8ks else "No recent 8-K filings."
        earn_text  = f"UPCOMING EARNINGS: {earnings}" if earnings else "No earnings expected within 21 days."

        user_msg = (
            f"As of {as_of}\n\n"
            f"GNN QUANT SIGNALS:\n{_quant_summary(row)}\n\n"
            f"TECHNICAL ANALYSIS (score {tech['score']}/100):\n"
            f"  {', '.join(tech['signals']) or 'No notable signals'}\n\n"
            f"FUNDAMENTAL ANALYSIS (score {fund['score']}/100):\n"
            f"  {', '.join(fund['highlights']) or 'No fundamental data available'}\n\n"
            f"NEWS SENTIMENT (score {news['score']}/100, tone={news['sentiment']}, "
            f"catalysts={news['catalyst_count']}):\n{hl_text}\n\n"
            f"SEC 8-K FILINGS (last 90 days):\n{edgar_text}\n\n"
            f"{earn_text}"
        )
        gathered.append({
            "ticker": ticker, "row": row,
            "tech": tech, "fund": fund, "news": news,
            "user_msg": user_msg,
            "headlines": headlines,
            "earnings": earnings,
        })

    # -- Phase 2a: 8b pre-filter (one cheap call, eliminates obvious SKIPs) ----
    _prompt_tok = _completion_tok = 0
    prefilter_skips = _prefilter_batch(client, gathered)
    if prefilter_skips:
        print(f"    8b pre-filter: SKIP {sorted(prefilter_skips)} -- excluded from 70b batch")

    to_screen = [g for g in gathered if g["ticker"] not in prefilter_skips]

    # -- Phase 2b: sequential 70b calls (one per ticker, throttled to avoid rate limits) --
    # Batching 70b degrades quality -- the model produces template answers instead of
    # per-ticker analysis. Sequential with 2s sleep stays within Groq TPM limits given
    # the trimmed system prompt (~270 tokens vs ~900 before).
    _skip_parsed = {"verdict": "SKIP", "confidence": "low",
                    "reasons": ["Pre-filter: clear disqualifier (binary event or severe breakdown)"],
                    "binary_event_risk": True, "thesis": "", "catalyst": "",
                    "risk_factor": "", "setup_quality": "C", "primary_driver": "mixed",
                    "disconfirming_evidence": "", "position_size": "quarter",
                    "position_rationale": "pre-filtered SKIP"}
    _err = {"verdict": "FLAG", "confidence": "low", "reasons": ["LLM error"],
            "binary_event_risk": False, "thesis": "", "catalyst": "",
            "risk_factor": "", "setup_quality": "C", "primary_driver": "mixed",
            "disconfirming_evidence": ""}

    screened_parsed = []
    for i, g in enumerate(to_screen):
        if i > 0:
            time.sleep(2)
        try:
            resp = _call_with_retry(lambda msg=g["user_msg"]: client.chat.completions.create(
                model=_MODEL,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": _SYSTEM},
                          {"role": "user",   "content": msg}],
            ))
            if resp.usage:
                _prompt_tok     += resp.usage.prompt_tokens
                _completion_tok += resp.usage.completion_tokens
            screened_parsed.append(_parse(resp.choices[0].message.content))
        except Exception as e:
            screened_parsed.append({**_err, "reasons": [f"LLM error: {str(e)[:80]}"]})


    # Merge: pre-filtered SKIPs + screened results, preserving original order
    screened_map = {g["ticker"]: p for g, p in zip(to_screen, screened_parsed)}
    parsed_list = [
        screened_map[g["ticker"]] if g["ticker"] not in prefilter_skips else _skip_parsed
        for g in gathered
    ]

    # -- Phase 3: apply hard GEX rules and build results -----------------------
    results: list[dict] = []
    for g, parsed in zip(gathered, parsed_list):
        row       = g["row"]
        call_dist = _safe_float(row.get("gex_call_dist_pct"))
        put_dist  = _safe_float(row.get("gex_put_dist_pct"))

        direction = str(row.get("direction", "UP"))
        if direction == "UP":
            if call_dist is not None and call_dist < 2.0:
                if parsed.get("verdict") in ("GO", "BEST"):
                    parsed["verdict"] = "FLAG"
                parsed["position_size"] = "quarter"
                parsed.setdefault("reasons", []).insert(
                    0, f"[HARD RULE] call wall {call_dist:.1f}% above entry -- dealer resistance caps upside"
                )

            if (call_dist is not None and put_dist is not None
                    and call_dist > 0 and abs(put_dist) > 3 * call_dist):
                _downgrade = {"GO": "FLAG", "FLAG": "SKIP"}
                if parsed.get("verdict") in _downgrade:
                    parsed["verdict"] = _downgrade[parsed["verdict"]]
                if parsed.get("position_size") == "full":
                    parsed["position_size"] = "half"

        results.append({
            "ticker":              g["ticker"],
            "sector":              str(row.get("sector", "")),
            "llm_verdict":         parsed.get("verdict", "FLAG"),
            "llm_reason":          "; ".join(parsed.get("reasons", [])),
            "binary_event_risk":   bool(parsed.get("binary_event_risk", False)),
            "llm_thesis":          parsed.get("thesis", ""),
            "llm_catalyst":        parsed.get("catalyst", ""),
            "llm_risk":            parsed.get("risk_factor", ""),
            "llm_setup_quality":   parsed.get("setup_quality", "C"),
            "llm_primary_driver":  parsed.get("primary_driver", "mixed"),
            "llm_position_size":   parsed.get("position_size", "half"),
            "llm_position_rationale": parsed.get("position_rationale", ""),
            "tech_score":          g["tech"]["score"],
            "fund_score":          g["fund"]["score"],
            "news_score":          g["news"]["score"],
        })

    # -- BEST designation: one follow-up call across all GO picks --------------
    go_candidates = [r for r in results if r["llm_verdict"] == "GO"]
    best_tickers, sector_note, best_usage = _designate_best(
        go_candidates, client, corr_summary=corr_summary
    )
    _prompt_tok += best_usage["prompt"]
    _completion_tok += best_usage["completion"]
    _total_tok = _prompt_tok + _completion_tok
    print(
        f"  Token usage -- prompt: {_prompt_tok:,}  completion: {_completion_tok:,}"
        f"  total: {_total_tok:,}"
    )
    for r in results:
        if r["llm_verdict"] == "GO" and r["ticker"] in best_tickers:
            r["llm_verdict"] = "BEST"

    # -- Attach columns to picks DataFrame -------------------------------------
    cols = [
        "llm_verdict",
        "llm_reason",
        "binary_event_risk",
        "llm_thesis",
        "llm_catalyst",
        "llm_risk",
        "llm_setup_quality",
        "llm_primary_driver",
        "llm_position_size",
        "llm_position_rationale",
        "tech_score",
        "fund_score",
        "news_score",
    ]
    picks = picks.copy()
    for col in cols:
        picks[col] = [r[col] for r in results]
    return picks, sector_note
