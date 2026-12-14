# graph/build_graph.py
"""
Builds weekly HeteroData graph snapshots from OHLCV data.

Edge types (toggle each in EDGE_CONFIG below)
----------------------------------------------
same_sector    : undirected, from GICS sector in manifest
same_industry  : undirected, from GICS industry group (24 groups, more specific)
correlation    : undirected, signed -1..1, rebuilt weekly from rolling returns
leads          : directed A->B, signed corr + lag, from cross-correlation
co_ownership   : undirected, from institutional 13F co-holdings (needs input data)
news_sentiment : directed A->B, sentiment corr + lag (needs input data)

Toggling edges
--------------
Edit EDGE_CONFIG at the top of this file.  Set "enabled": False to exclude
an edge type entirely from new snapshots.  Existing snapshots are not affected.

Call get_active_edge_schema() to get the schema dict your GNN_Encoder needs
to build its HeteroConv layers dynamically.

Usage
-----
python graph/build_graph.py --ohlcv training_data/ohlcv_master.parquet \\
                             --manifest training_data/ticker_manifest.parquet \\
                             --out training_data/graph_snapshots/
"""

import os
import sys

import argparse
import pickle
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch_geometric.data import HeteroData

SNAPSHOT_DIR = Path("training_data/graph_snapshots")
CORR_WINDOW = 60  # days for rolling correlation
CORR_THRESH = 0.55  # min |corr| for correlation edges (signed, so +/-0.45)
TOP_K = 6  # max correlation neighbors per node
LAG_THRESH = 0.35  # min |corr| for lead-lag edges
MAX_LAG = 5  # days
MIN_COMPLETENESS = 0.95  # ticker must have this fraction of valid rows in the window
# to participate in correlation/lead-lag edges (57/60 days).
# Tickers below this threshold still get sector/industry edges.


# ===============================================================================
# EDGE CONFIG  <-  toggle edges here, nothing else needs to change
# ===============================================================================

EDGE_CONFIG: dict[str, dict] = {
    "same_sector": {
        "enabled": False,  # same_industry (24 groups) is strictly more specific
        "edge_dim": None,  # no edge attributes
        "directed": False,
        "description": "Stocks in the same GICS sector (11 groups)",
    },
    "same_industry": {
        "enabled": True,
        "edge_dim": None,  # no edge attributes
        "directed": False,
        "description": "Stocks in the same GICS industry group (24 groups, more specific)",
    },
    "correlation": {
        "enabled": True,
        "edge_dim": 1,  # [signed_corr]  range -1 to 1
        "directed": False,
        "description": "60-day rolling return correlation, signed (-1 to 1)",
    },
    "leads": {
        "enabled": True,
        "edge_dim": 2,  # [signed_corr, lag_days]
        "directed": True,
        "description": "Cross-correlation lead-lag: A[t] predicts B[t+lag]",
    },
    "co_ownership": {
        "enabled": False,  # needs 13F holdings data -- see build_co_ownership_edges()
        "edge_dim": 1,  # [overlap_score]
        "directed": False,
        "description": "Institutional co-ownership from SEC 13F filings",
    },
    "news_sentiment": {
        "enabled": False,  # needs sentiment DataFrame -- see build_news_sentiment_edges()
        "edge_dim": 2,  # [sentiment_corr, lag_days]
        "directed": True,
        "description": "Positive news in A predicts price move in B after lag days",
    },
}


def get_active_edge_schema() -> dict[str, dict]:
    """
    Returns the schema for all ENABLED edge types.
    GNN_Encoder reads this to build its HeteroConv layers dynamically.

    Example return value:
        {
            "same_sector":   {"edge_dim": None, "directed": False},
            "correlation":   {"edge_dim": 1,    "directed": False},
            "leads":         {"edge_dim": 2,    "directed": True},
        }
    """
    return {
        name: {"edge_dim": cfg["edge_dim"], "directed": cfg["directed"]}
        for name, cfg in EDGE_CONFIG.items()
        if cfg["enabled"]
    }


# ===============================================================================
# Sector / industry mappings
# ===============================================================================

_SECTOR_MAP: dict[str, int] = {
    "Technology": 0,
    "Internet/Software": 1,
    "Financials": 2,
    "Healthcare": 3,
    "Consumer_Discretionary": 4,
    "Consumer_Staples": 5,
    "Energy": 6,
    "Industrials": 7,
    "Materials": 8,
    "Real_Estate": 9,
    "Utilities": 10,
    "Communication": 11,
    "Biotech": 12,
    "market_etf": 13,
    "macro_etf": 14,
    "sector_etf": 15,
    "commodity_etf": 16,
    "mag7": 17,
}

# GICS 24 industry groups -- more specific than the 11 sectors above.
# Map manifest sector strings (or a separate manifest "industry_group" column)
# to one of the 24 GICS industry group names.
_INDUSTRY_GROUP_MAP: dict[str, int] = {
    # Energy (1)
    "Energy": 0,
    # Materials (1)
    "Materials": 1,
    # Industrials (3)
    "Capital Goods": 2,
    "Commercial & Professional Services": 3,
    "Transportation": 4,
    # Consumer Discretionary (4)
    "Automobiles & Components": 5,
    "Consumer Durables & Apparel": 6,
    "Consumer Services": 7,
    "Retailing": 8,
    # Consumer Staples (3)
    "Food & Staples Retailing": 9,
    "Food Beverage & Tobacco": 10,
    "Household & Personal Products": 11,
    # Healthcare (2)
    "Health Care Equipment & Services": 12,
    "Pharma Biotech & Life Sciences": 13,
    # Financials (4)
    "Banks": 14,
    "Diversified Financials": 15,
    "Insurance": 16,
    "Real Estate": 17,
    # Information Technology (3)
    "Software & Services": 18,
    "Technology Hardware & Equipment": 19,
    "Semiconductors & Equipment": 20,
    # Communication Services (2)
    "Telecommunication Services": 21,
    "Media & Entertainment": 22,
    # Utilities (1)
    "Utilities": 23,
    # Fallback buckets for our project-specific categories
    "Biotech": 13,  # -> Pharma Biotech
    "Internet/Software": 18,  # -> Software & Services
    "market_etf": 24,
    "macro_etf": 25,
    "sector_etf": 26,
    "commodity_etf": 27,
    "mag7": 18,  # mostly Software & Services
}

_MKTCAP_MAP: dict[str, int] = {"micro": 0, "small": 1, "mid": 2, "large": 3, "mega": 4}

# -- Sector -> industry group fallback  ----------------------------------------
# When the manifest has no "industry_group" column, infer from sector.
_SECTOR_TO_INDUSTRY_FALLBACK: dict[str, str] = {
    "Technology": "Software & Services",
    "Internet/Software": "Software & Services",
    "Financials": "Diversified Financials",
    "Healthcare": "Health Care Equipment & Services",
    "Biotech": "Pharma Biotech & Life Sciences",
    "Consumer_Discretionary": "Consumer Services",
    "Consumer_Staples": "Food Beverage & Tobacco",
    "Energy": "Energy",
    "Industrials": "Capital Goods",
    "Materials": "Materials",
    "Real_Estate": "Real Estate",
    "Utilities": "Utilities",
    "Communication": "Media & Entertainment",
    "market_etf": "market_etf",
    "macro_etf": "macro_etf",
    "sector_etf": "sector_etf",
    "commodity_etf": "commodity_etf",
    "mag7": "Software & Services",
}


def _get_industry_group(row: pd.Series | dict) -> str:
    """
    Resolve a ticker's GICS industry group string.
    Prefers the "industry_group" column in manifest if present,
    otherwise falls back to sector -> industry group mapping.
    """
    # Direct industry_group column (most specific)
    ig = (
        row.get("industry_group", "")
        if hasattr(row, "get")
        else getattr(row, "industry_group", "")
    )
    if ig and str(ig) not in ("", "nan", "None"):
        return str(ig)
    # Fallback via sector
    sector = (
        row.get("sector", "") if hasattr(row, "get") else getattr(row, "sector", "")
    )
    return _SECTOR_TO_INDUSTRY_FALLBACK.get(str(sector), "Software & Services")


# ===============================================================================
# Node features
# ===============================================================================


def build_node_features(manifest: pd.DataFrame, tickers: list[str]) -> Tensor:
    """
    Static node feature matrix [N, 5]:
        sector_id       (int, 0-17)
        industry_grp_id (int, 0-27, more specific than sector)
        mktcap_id       (int, 0-4)
        is_etf          (0 or 1)
        ticker_hash     (float 0-1, deterministic fingerprint)
    """
    rows = []
    m = manifest.set_index("ticker")
    for t in tickers:
        row = m.loc[t] if t in m.index else {}
        sector = _SECTOR_MAP.get(str(row.get("sector", "")), 0)
        ig = _get_industry_group(row)
        ig_id = _INDUSTRY_GROUP_MAP.get(ig, 18)  # default: Software & Services
        mktcap = _MKTCAP_MAP.get(str(row.get("mktcap_class", "large")), 3)
        is_etf = 1 if str(row.get("category", "")).endswith("etf") else 0
        t_hash = (hash(t) % 10000) / 10000.0
        rows.append([sector, ig_id, mktcap, is_etf, t_hash])
    return torch.tensor(rows, dtype=torch.float)


# ===============================================================================
# Edge builders
# ===============================================================================


def _undirected_pairs(
    groups: dict[str, list[int]],
) -> tuple[list[int], list[int]]:
    """Return src/dst for all undirected pairs within each group."""
    src, dst = [], []
    for members in groups.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                src += [members[i], members[j]]
                dst += [members[j], members[i]]
    return src, dst


def build_sector_edges(
    manifest: pd.DataFrame, tickers: list[str]
) -> tuple[Tensor, None]:
    """
    Undirected edges between stocks in the same GICS sector (11 groups).
    No edge attributes.
    """
    t2i = {t: i for i, t in enumerate(tickers)}
    m = manifest.set_index("ticker")
    by_sector: dict[str, list[int]] = {}
    for t in tickers:
        s = str(m.loc[t]["sector"]) if t in m.index else "unknown"
        by_sector.setdefault(s, []).append(t2i[t])
    src, dst = _undirected_pairs(by_sector)
    if not src:
        return torch.zeros((2, 0), dtype=torch.long), None
    return torch.tensor([src, dst], dtype=torch.long), None


def build_industry_edges(
    manifest: pd.DataFrame, tickers: list[str]
) -> tuple[Tensor, None]:
    """
    Undirected edges between stocks in the same GICS industry group (24 groups).

    More specific than same_sector -- e.g. NVDA and AMD share "Semiconductors"
    but NVDA and MSFT only share "Technology".

    Reads "industry_group" column from manifest if available.
    Falls back to _SECTOR_TO_INDUSTRY_FALLBACK if not.
    No edge attributes.
    """
    t2i = {t: i for i, t in enumerate(tickers)}
    m = manifest.set_index("ticker")
    by_industry: dict[str, list[int]] = {}
    for t in tickers:
        row = m.loc[t] if t in m.index else {}
        ig = _get_industry_group(row)
        by_industry.setdefault(ig, []).append(t2i[t])
    src, dst = _undirected_pairs(by_industry)
    if not src:
        return torch.zeros((2, 0), dtype=torch.long), None
    return torch.tensor([src, dst], dtype=torch.long), None


def build_correlation_edges(
    returns: pd.DataFrame,
    tickers: list[str],
    *,
    window: int = CORR_WINDOW,
    threshold: float = CORR_THRESH,
    top_k: int = TOP_K,
) -> tuple[Tensor, Tensor]:
    """
    Undirected edges for stocks whose 60-day return correlation exceeds the
    threshold by absolute value.  Edge attribute is the SIGNED correlation
    (-1 to 1), not the absolute value.

    Keeping the sign matters:
      +0.8  -> stocks move together (sector peers, e.g. MSFT <-> GOOGL)
      -0.7  -> stocks move inversely (e.g. GLD <-> SPY during risk-off)

    Vectorized: converts to numpy once, calls np.corrcoef (BLAS) once for the
    full NxN matrix instead of N pandas .corr() calls.  Rows with any NaN are
    dropped before corrcoef so the computation stays pure numpy.
    """
    t2i = {t: i for i, t in enumerate(tickers)}
    cols = [t for t in tickers if t in returns.columns]
    if len(cols) < 2:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))

    data = returns[cols].tail(window).values.astype(np.float64)

    # Drop tickers with insufficient history -- noisy correlations from sparse
    # data hurt model quality more than having no edge at all.
    completeness = (~np.isnan(data)).mean(axis=0)
    good = completeness >= MIN_COMPLETENESS
    cols = [c for c, g in zip(cols, good) if g]
    data = data[:, good]
    if len(cols) < 2:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))

    valid = data[~np.isnan(data).any(axis=1)]
    if valid.shape[0] < 2:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))

    corr = np.corrcoef(valid.T)  # (N, N) signed, diagonal = 1
    abs_corr = np.abs(corr)
    np.fill_diagonal(abs_corr, 0)  # exclude self-loops

    src, dst, weights = [], [], []
    for i, ti in enumerate(cols):
        row = abs_corr[i]
        above = np.where(row > threshold)[0]
        if len(above) == 0:
            continue
        top_idx = above[np.argsort(row[above])[-top_k:]]
        for j in top_idx:
            signed_val = float(corr[i, j])
            src += [t2i[ti], t2i[cols[j]]]
            dst += [t2i[cols[j]], t2i[ti]]
            weights += [signed_val, signed_val]

    if not src:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(weights, dtype=torch.float).unsqueeze(1),
    )


def build_lead_lag_edges(
    returns: pd.DataFrame,
    tickers: list[str],
    *,
    max_lag: int = MAX_LAG,
    threshold: float = LAG_THRESH,
) -> tuple[Tensor, Tensor]:
    """
    Directed edges A->B when A's return at time t correlates with B's return
    at time t+lag (A leads B).

    Edge attributes: [signed_corr, lag_days]
      signed_corr : positive = same direction, negative = inverse lead
      lag_days    : how many days A leads B (1-5)

    Vectorized: for each lag, stacks [returns | lagged_returns] into a
    (T x 2N) matrix, drops NaN rows, then calls np.corrcoef once to get the
    full (2N x 2N) matrix.  The upper-right (N x N) block is the cross-
    correlation matrix: cross[j, i] = corr(returns[:, j], lagged[:, i]).
    Scales to thousands of tickers with no inner Python loop over pairs.
    """
    t2i = {t: i for i, t in enumerate(tickers)}
    cols = [t for t in tickers if t in returns.columns]
    if len(cols) < 2:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2))

    ret_arr = returns[cols].values.astype(np.float64)  # (T, N)

    # Drop tickers with insufficient history before any lag computation.
    completeness = (~np.isnan(ret_arr)).mean(axis=0)
    good = completeness >= MIN_COMPLETENESS
    cols = [c for c, g in zip(cols, good) if g]
    ret_arr = ret_arr[:, good]
    N = len(cols)
    if N < 2:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2))

    src, dst, attrs = [], [], []

    for lag in range(1, max_lag + 1):
        lagged_arr = np.empty_like(ret_arr)
        lagged_arr[:lag] = np.nan
        lagged_arr[lag:] = ret_arr[:-lag]

        combined = np.hstack([ret_arr, lagged_arr])  # (T, 2N)
        valid = combined[~np.isnan(combined).any(axis=1)]
        if valid.shape[0] < 2:
            continue

        full_corr = np.corrcoef(valid.T)  # (2N, 2N)
        # cross[j, i] = corr(returns[:, j], lagged[:, i])
        # i.e. corr(response=tj, predictor=ti) -> edge ti -> tj
        cross = full_corr[:N, N:]  # (N, N)

        mask = np.abs(cross) > threshold
        np.fill_diagonal(mask, False)
        j_arr, i_arr = np.where(mask)

        for j_idx, i_idx in zip(j_arr, i_arr):
            src.append(t2i[cols[i_idx]])
            dst.append(t2i[cols[j_idx]])
            attrs.append([float(cross[j_idx, i_idx]), float(lag)])

    if not src:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2))
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(attrs, dtype=torch.float),
    )


def build_co_ownership_edges(
    holdings: pd.DataFrame,
    tickers: list[str],
    *,
    min_overlap: float = 0.1,
    top_k: int = 10,
) -> tuple[Tensor, Tensor]:
    """
    Undirected edges between stocks co-held by the same institutions.

    When Blackrock holds both NVDA and AMD with large positions, they're
    linked -- a forced liquidation of one affects the other.

    Edge attribute: [overlap_score] -- fraction of top institutions that hold
    both stocks, weighted by position size.

    How to enable
    -------------
    1. Set EDGE_CONFIG["co_ownership"]["enabled"] = True
    2. Pull 13F data (SEC EDGAR or a vendor) into a DataFrame with columns:
           holder   : institution name or CIK
           ticker   : stock ticker
           shares   : number of shares held
           quarter  : filing quarter (e.g. "2024Q4")
       Pass as holdings= argument when calling build_snapshot().

    If holdings is empty or None, returns empty tensors.

    Parameters
    ----------
    holdings    : DataFrame with [holder, ticker, shares, quarter]
    tickers     : universe of tickers (in graph order)
    min_overlap : min overlap_score to add an edge
    top_k       : max co-ownership neighbors per node
    """
    if holdings is None or holdings.empty:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))

    t2i = {t: i for i, t in enumerate(tickers)}
    # Use most recent quarter only
    latest = holdings["quarter"].max() if "quarter" in holdings.columns else None
    if latest is not None:
        holdings = holdings[holdings["quarter"] == latest]

    # Normalise shares per holder to get ownership weights
    holder_totals = holdings.groupby("holder")["shares"].sum().rename("total")
    holdings = holdings.join(holder_totals, on="holder")
    holdings["weight"] = holdings["shares"] / holdings["total"].clip(lower=1)

    # Build ticker->{holder: weight} map
    ticker_holders: dict[str, dict[str, float]] = {}
    for _, row in holdings.iterrows():
        t = row["ticker"]
        if t in t2i:
            ticker_holders.setdefault(t, {})[row["holder"]] = float(row["weight"])

    src, dst, weights = [], [], []
    ticker_list = [t for t in tickers if t in ticker_holders]

    for i, ti in enumerate(ticker_list):
        holders_i = ticker_holders[ti]
        scores: list[tuple[str, float]] = []
        for tj in ticker_list:
            if ti == tj:
                continue
            holders_j = ticker_holders[tj]
            # Overlap = sum of min(weight_i, weight_j) for shared holders
            common = set(holders_i) & set(holders_j)
            if not common:
                continue
            overlap = sum(min(holders_i[h], holders_j[h]) for h in common) / max(
                len(common), 1
            )
            if overlap > min_overlap:
                scores.append((tj, overlap))

        scores.sort(key=lambda x: x[1], reverse=True)
        for tj, score in scores[:top_k]:
            src += [t2i[ti], t2i[tj]]
            dst += [t2i[tj], t2i[ti]]
            weights += [score, score]

    if not src:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 1))
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(weights, dtype=torch.float).unsqueeze(1),
    )


def build_news_sentiment_edges(
    sentiment: pd.DataFrame,
    returns: pd.DataFrame,
    tickers: list[str],
    *,
    max_lag: int = MAX_LAG,
    threshold: float = 0.25,
) -> tuple[Tensor, Tensor]:
    """
    Directed edges A->B when positive sentiment about A predicts a price move
    in B after lag days.

    Captures supply-chain / sector-spillover news effects:
      e.g. positive TSMC news -> NVDA, AMD prices rise 2 days later.

    Edge attributes: [sentiment_corr, lag_days]

    How to enable
    -------------
    1. Set EDGE_CONFIG["news_sentiment"]["enabled"] = True
    2. Pull news sentiment into a DataFrame with columns:
           ticker     : stock ticker
           date       : publication date (datetime or date)
           sentiment  : float, typically -1 to 1 (negative -> positive)
       Pass as sentiment= argument when calling build_snapshot().

    Parameters
    ----------
    sentiment  : DataFrame with [ticker, date, sentiment]
    returns    : wide DataFrame (dates x tickers) of daily returns
    tickers    : universe of tickers (in graph order)
    max_lag    : max days A's sentiment leads B's return
    threshold  : min |corr| to add an edge
    """
    if sentiment is None or sentiment.empty:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2))

    t2i = {t: i for i, t in enumerate(tickers)}

    # Build wide sentiment matrix (dates x tickers)
    sentiment["date"] = pd.to_datetime(sentiment["date"])
    sent_wide = (
        sentiment.pivot_table(
            index="date", columns="ticker", values="sentiment", aggfunc="mean"
        )
        .reindex(returns.index)  # align to returns date index
        .fillna(0.0)
    )

    src, dst, attrs = [], [], []
    sent_cols = [t for t in tickers if t in sent_wide.columns]
    ret_cols = [t for t in tickers if t in returns.columns]

    for lag in range(1, max_lag + 1):
        lagged_sent = sent_wide[sent_cols].shift(lag)
        for ti in sent_cols:
            for tj in ret_cols:
                if ti == tj:
                    continue
                c = returns[tj].corr(lagged_sent[ti])
                if np.isfinite(c) and abs(c) > threshold:
                    src.append(t2i[ti])
                    dst.append(t2i[tj])
                    attrs.append([float(c), float(lag)])

    if not src:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2))
    return (
        torch.tensor([src, dst], dtype=torch.long),
        torch.tensor(attrs, dtype=torch.float),
    )


# ===============================================================================
# Snapshot builder
# ===============================================================================


def build_snapshot(
    as_of: date,
    ohlcv: pd.DataFrame,
    manifest: pd.DataFrame,
    tickers: list[str],
    *,
    holdings: Optional[pd.DataFrame] = None,  # for co_ownership edges
    sentiment: Optional[pd.DataFrame] = None,  # for news_sentiment edges
) -> HeteroData:
    """
    Assembles one HeteroData snapshot for a given date.

    Only builds edge types that are enabled in EDGE_CONFIG.
    The graph's edge_attr_dict is always populated for use in
    Fusion_GNNModel.forward().
    """
    end = pd.Timestamp(as_of, tz="UTC")
    start = end - pd.Timedelta(days=CORR_WINDOW + 10)
    mask = (ohlcv["date"] >= start) & (ohlcv["date"] <= end)
    chunk = ohlcv[mask].copy()

    close = chunk.pivot(index="date", columns="ticker", values="close")
    rets = close.pct_change(fill_method=None).dropna(how="all")

    g = HeteroData()
    g["stock"].x = build_node_features(manifest, tickers)

    # -- same_sector -----------------------------------------------------------
    if EDGE_CONFIG["same_sector"]["enabled"]:
        idx, _ = build_sector_edges(manifest, tickers)
        g["stock", "same_sector", "stock"].edge_index = idx

    # -- same_industry ---------------------------------------------------------
    if EDGE_CONFIG["same_industry"]["enabled"]:
        idx, _ = build_industry_edges(manifest, tickers)
        g["stock", "same_industry", "stock"].edge_index = idx

    # -- correlation (signed) --------------------------------------------------
    if EDGE_CONFIG["correlation"]["enabled"]:
        idx, attr = build_correlation_edges(rets, tickers)
        g["stock", "correlation", "stock"].edge_index = idx
        g["stock", "correlation", "stock"].edge_attr = attr

    # -- leads (directed, signed) ----------------------------------------------
    if EDGE_CONFIG["leads"]["enabled"]:
        idx, attr = build_lead_lag_edges(rets, tickers)
        g["stock", "leads", "stock"].edge_index = idx
        g["stock", "leads", "stock"].edge_attr = attr

    # -- co_ownership (needs external holdings data) ---------------------------
    if EDGE_CONFIG["co_ownership"]["enabled"]:
        idx, attr = build_co_ownership_edges(holdings or pd.DataFrame(), tickers)
        g["stock", "co_ownership", "stock"].edge_index = idx
        g["stock", "co_ownership", "stock"].edge_attr = attr

    # -- news_sentiment (needs external sentiment data) ------------------------
    if EDGE_CONFIG["news_sentiment"]["enabled"]:
        idx, attr = build_news_sentiment_edges(
            sentiment or pd.DataFrame(), rets, tickers
        )
        g["stock", "news_sentiment", "stock"].edge_index = idx
        g["stock", "news_sentiment", "stock"].edge_attr = attr

    # Build edge_attr_dict for Fusion_GNNModel.forward()
    g.edge_attr_dict = {
        rel: g[rel].edge_attr
        for rel in g.edge_types
        if hasattr(g[rel], "edge_attr") and g[rel].edge_attr is not None
    }
    return g


# ==============
# Snapshot store
# ==============


def save_snapshot(graph: HeteroData, as_of: date, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"graph_{as_of.isoformat()}.pkl"
    with open(path, "wb") as f:
        pickle.dump(graph, f)
    return path


def load_snapshot(as_of: date, snapshot_dir: Path) -> HeteroData | None:
    """Load exact date or nearest earlier weekly snapshot (searches back 10 days)."""
    for delta in range(0, 10):
        candidate = (
            snapshot_dir / f"graph_{(as_of - timedelta(days=delta)).isoformat()}.pkl"
        )
        if candidate.exists():
            with open(candidate, "rb") as f:
                return pickle.load(f)
    return None


def build_all_snapshots(
    ohlcv: pd.DataFrame,
    manifest: pd.DataFrame,
    tickers: list[str],
    out_dir: Path,
    start: date,
    end: date,
    freq_days: int = 7,
    *,
    holdings: Optional[pd.DataFrame] = None,
    sentiment: Optional[pd.DataFrame] = None,
) -> None:
    """Build weekly snapshots for the given date range, skipping existing files."""
    active = [name for name, cfg in EDGE_CONFIG.items() if cfg["enabled"]]
    print(f"Active edge types: {active}")

    current = start
    while current <= end:
        path = out_dir / f"graph_{current.isoformat()}.pkl"
        if not path.exists():
            print(f"  Building {current} ...", end=" ", flush=True)
            g = build_snapshot(
                current,
                ohlcv,
                manifest,
                tickers,
                holdings=holdings,
                sentiment=sentiment,
            )
            save_snapshot(g, current, out_dir)
            summary = []
            for rel in g.edge_types:
                n = g[rel].edge_index.shape[1]
                summary.append(f"{rel[1]}={n}")
            print(" | ".join(summary))
        current += timedelta(days=freq_days)


class _Tee:
    """Write to both the terminal and a log file on every print()."""

    def __init__(self, path: str):
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.__stdout__

    def write(self, data: str):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()


if __name__ == "__main__":
    sys.stdout = _Tee(str(Path(__file__).with_name("build_graphs_log.txt")))

    parser = argparse.ArgumentParser()
    parser.add_argument("--ohlcv", default="training_data/ohlcv_master.parquet")
    parser.add_argument("--manifest", default="training_data/ticker_manifest.parquet")
    parser.add_argument("--out", default="training_data/graph_snapshots")
    parser.add_argument("--start", default=None)  # change to all data begiining
    parser.add_argument("--end", default=date.today().isoformat())
    args = parser.parse_args()

    ohlcv = pd.read_parquet(args.ohlcv)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"], utc=True)
    manifest = pd.read_parquet(args.manifest)
    tickers = manifest["ticker"].tolist()

    # Clamp start to first date that has a full CORR_WINDOW of history
    data_start = ohlcv["date"].min().date()
    effective_start = data_start + timedelta(days=CORR_WINDOW + 10)
    if args.start is None:
        start = effective_start
        print(
            f"  --start not provided; using {start} (data start + {CORR_WINDOW} days)"
        )
    else:
        start = date.fromisoformat(args.start)
        if start < effective_start:
            print(
                f"  Adjusting --start to {effective_start} (need {CORR_WINDOW} days of history before first snapshot)"
            )
            start = effective_start

    build_all_snapshots(
        ohlcv,
        manifest,
        tickers,
        Path(args.out),
        start,
        date.fromisoformat(args.end),
    )
