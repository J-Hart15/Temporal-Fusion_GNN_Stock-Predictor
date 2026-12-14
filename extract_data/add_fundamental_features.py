# extract_data/add_fundamental_features.py
"""
Engineers fundamental features from fundamentals_quarterly.parquet and merges
them into ohlcv_master.parquet.

Features added:
  pe_ratio         Price / EPS_TTM  (computed from ohlcv close + quarterly EPS)
  pb_ratio         Price / Book value per share
  ps_ratio         Price / Revenue per share
  eps_growth_yoy   TTM EPS vs same period prior year
  rev_growth_yoy   TTM revenue vs same period prior year
  debt_to_equity   Total liabilities / equity
  roa              Net income / total assets
  fcf_yield        Free cash flow / market cap

Quarterly values are forward-filled to daily frequency with pd.merge_asof
(point-in-time safe -- only uses data known on each date).

Usage
-----
python extract_data/add_fundamental_features.py
python extract_data/add_fundamental_features.py --out training_data/ohlcv_master.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT          = Path(__file__).resolve().parents[1]
OHLCV_PATH    = ROOT / "training_data" / "ohlcv_master.parquet"
QUARTERLY_PATH = ROOT / "training_data" / "fundamentals_quarterly.parquet"

_FUND_COLS = [
    "pe_ratio", "pb_ratio", "ps_ratio",
    "eps_growth_yoy", "rev_growth_yoy",
    "debt_to_equity", "roa", "fcf_yield",
]


def _build_features(quarterly: pd.DataFrame, ohlcv: pd.DataFrame) -> pd.DataFrame:
    q = quarterly.copy().sort_values(["ticker", "date"])

    # TTM = trailing 12 months = sum of last 4 quarters
    for col in ("eps_diluted", "revenue", "net_income", "fcf"):
        if col in q.columns:
            q[f"{col}_ttm"] = q.groupby("ticker")[col].transform(
                lambda x: x.rolling(4, min_periods=1).sum()
            )

    # YoY growth (compare TTM to same TTM 4 quarters ago)
    if "eps_diluted_ttm" in q.columns:
        q["eps_1y"] = q.groupby("ticker")["eps_diluted_ttm"].shift(4)
        q["eps_growth_yoy"] = q["eps_diluted_ttm"] / (q["eps_1y"].abs() + 1e-9) - 1

    if "revenue_ttm" in q.columns:
        q["rev_1y"] = q.groupby("ticker")["revenue_ttm"].shift(4)
        q["rev_growth_yoy"] = q["revenue_ttm"] / (q["rev_1y"].abs() + 1e-9) - 1

    # Balance sheet ratios
    if "total_liabilities" in q.columns and "equity" in q.columns:
        q["debt_to_equity"] = q["total_liabilities"] / (q["equity"].abs() + 1e-9)

    if "net_income" in q.columns and "total_assets" in q.columns:
        q["roa"] = q["net_income"] / (q["total_assets"].abs() + 1e-9)

    keep = ["ticker", "date", "eps_diluted_ttm", "revenue_ttm", "equity",
            "total_assets", "fcf_ttm",
            "eps_growth_yoy", "rev_growth_yoy", "debt_to_equity", "roa",
            "shares_outstanding"]
    q = q[[c for c in keep if c in q.columns]].copy()

    # Forward-fill quarterly values onto the daily date spine
    close_col = "adj_close" if "adj_close" in ohlcv.columns else "close"
    daily_spine = (
        ohlcv[["ticker", "date", close_col, "volume"]]
        .drop_duplicates()
        .sort_values(["ticker", "date"])
    )

    parts = []
    for t, d_rows in daily_spine.groupby("ticker"):
        q_rows = q[q["ticker"] == t].sort_values("date")
        if q_rows.empty:
            continue
        merged = pd.merge_asof(
            d_rows.sort_values("date"),
            q_rows,
            on="date",
            direction="backward",
        )
        merged["ticker"] = t
        parts.append(merged)

    if not parts:
        return pd.DataFrame()

    filled = pd.concat(parts, ignore_index=True)

    # Shares outstanding: use actual EDGAR value when available, proxy otherwise
    has_shares = (
        "shares_outstanding" in filled.columns
        and filled["shares_outstanding"].notna().any()
    )
    if has_shares:
        shares = filled["shares_outstanding"].where(
            filled["shares_outstanding"].gt(0),
            other=filled.get("total_assets", pd.Series(dtype=float)) / (filled[close_col] + 1e-9),
        )
    else:
        shares = filled["total_assets"] / (filled[close_col] + 1e-9)

    # Price-based ratios
    if "eps_diluted_ttm" in filled.columns:
        filled["pe_ratio"] = filled[close_col] / (filled["eps_diluted_ttm"].abs() + 1e-9)
        filled.loc[filled["eps_diluted_ttm"].isna() | (filled["eps_diluted_ttm"] == 0), "pe_ratio"] = np.nan

    if "equity" in filled.columns:
        bvps = filled["equity"] / (shares + 1e-9)
        filled["pb_ratio"] = filled[close_col] / (bvps.abs() + 1e-9)

    if "revenue_ttm" in filled.columns:
        rev_per_share = filled["revenue_ttm"] / (shares + 1e-9)
        filled["ps_ratio"] = filled[close_col] / (rev_per_share.abs() + 1e-9)

    if "fcf_ttm" in filled.columns:
        mktcap = filled[close_col] * shares
        filled["fcf_yield"] = filled["fcf_ttm"] / (mktcap.abs() + 1e-9)

    keep_final = ["ticker", "date"] + [c for c in _FUND_COLS if c in filled.columns]
    return filled[keep_final]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ohlcv", default=str(OHLCV_PATH))
    parser.add_argument("--out",   default=None)
    args = parser.parse_args()

    if not QUARTERLY_PATH.exists():
        raise FileNotFoundError(f"Run pull_fundamentals.py first. Missing: {QUARTERLY_PATH}")

    print("Loading data ...")
    ohlcv    = pd.read_parquet(args.ohlcv)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.tz_localize(None)
    quarterly = pd.read_parquet(QUARTERLY_PATH)

    print("Building fundamental features ...")
    fund = _build_features(quarterly, ohlcv)

    if fund.empty:
        print("No fundamental features built -- check fundamentals_quarterly.parquet coverage.")
        return

    # Drop any pre-existing fund columns, then merge
    ohlcv = ohlcv.drop(columns=[c for c in _FUND_COLS if c in ohlcv.columns], errors="ignore")
    ohlcv = ohlcv.merge(fund, on=["ticker", "date"], how="left")

    # Clip to prevent gradient explosion from outliers
    for col in _FUND_COLS:
        if col in ohlcv.columns:
            ohlcv[col] = ohlcv[col].clip(-10, 10)

    out = args.out or args.ohlcv
    ohlcv.to_parquet(out, index=False)
    coverage = fund["ticker"].nunique()
    print(f"Saved -> {out}  ({len(ohlcv):,} rows, {coverage} tickers with fundamentals)")


if __name__ == "__main__":
    main()
