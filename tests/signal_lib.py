"""
Shared data loading for the signal-existence tests in this directory.

These are *research diagnostics*, not unit tests: they answer "does a tradable
cross-sectional signal exist at the weekly / 5-day horizon in these features, at
all, without the GNN?" See tests/README.md.

The heavy lifting all four tests share:
  - load ohlcv_master, keep only the columns a cross-sectional screen needs
  - reduce the daily panel to ONE cross-section per week (the last trading day of
    each ISO week) so the 5-day forward labels are ~non-overlapping and the weekly
    IC-series t-stats are honest (overlapping daily labels would inflate t by ~sqrt(5))
  - liquidity-filter the universe (close >= $5, ADV >= $1M) to match the model
  - market-adjust the label by SPY's forward return (removes broad-market beta)

The weekly panel is cached to the OS temp dir so re-runs / standalone runs are fast.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
PARQUET = _ROOT / "training_data" / "ohlcv_master.parquet"
_CACHE = Path(tempfile.gettempdir()) / "hartquant_weekly_panel.parquet"

# Reuse the model's own metric definitions so these tests report the same numbers
# the training loop does (model_run/metrics.py imports torch; one-time cost).
sys.path.insert(0, str(_ROOT / "model_run"))
from metrics import icir, ic_positive_rate, decile_spread  # noqa: E402

# Mirrors model_run/dataset.py TS_FEATURES (30) + FUND_FEATURES (8). Macro/COT
# features are constant across the cross-section on a given date, so they carry
# zero cross-sectional IC by construction -- intentionally excluded here.
TS_FEATURES = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_21d",
    "above_sma20", "above_sma50", "sma20_vs_50",
    "mom_10d", "mom_21d",
    "vol_20d", "vol_60d", "vol_ratio",
    "rel_volume", "volume_spike",
    "near_20d_high", "range_position",
    "atr_14", "rsi_14", "macd", "macd_signal", "macd_hist", "macd_cross_up",
    "bb_width", "bb_position",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_month_end",
]
FUND_FEATURES = [
    "pe_ratio", "pb_ratio", "ps_ratio", "eps_growth_yoy", "rev_growth_yoy",
    "debt_to_equity", "roa", "fcf_yield",
]
FEATURES = TS_FEATURES + FUND_FEATURES

# Known factor priors -- if the screen is wired correctly these should light up.
KNOWN_FACTORS = ["mom_21d", "mom_10d", "ret_21d", "ret_5d", "rsi_14"]

TARGET = "fwd_ret_5d"
MIN_CLOSE = 5.0
MIN_ADV = 1e6
MIN_NAMES = 30  # snapshots thinner than this are dropped from the cross-section


def build_weekly_panel() -> pd.DataFrame:
    """Build the market-adjusted weekly cross-section panel from ohlcv_master."""
    cols = ["ticker", "date", "close", "avg_dollar_volume", TARGET] + FEATURES
    df = pd.read_parquet(PARQUET, columns=cols)
    df["date"] = pd.to_datetime(df["date"], utc=True)

    # One snapshot per ISO week: the last trading day present that week.
    uniq = df[["date"]].drop_duplicates()
    uniq["yw"] = uniq["date"].dt.strftime("%G-%V")
    snap_dates = set(uniq.groupby("yw")["date"].max())
    df = df[df["date"].isin(snap_dates)].copy()

    # SPY forward return per snapshot -> market adjustment (removes market beta).
    spy = df[df["ticker"] == "SPY"].set_index("date")[TARGET]
    df = df[df["ticker"] != "SPY"]
    df["spy_fwd"] = df["date"].map(spy)

    # Liquidity filter + valid label.
    df = df[(df["close"] >= MIN_CLOSE) & (df["avg_dollar_volume"] >= MIN_ADV)]
    df = df[df[TARGET].notna() & df["spy_fwd"].notna()]

    # Market-adjusted forward return: the alpha label everything scores against.
    df["y"] = df[TARGET].astype("float64") - df["spy_fwd"].astype("float64")

    keep = ["date", "ticker", "y", TARGET] + FEATURES
    return df[keep].reset_index(drop=True)


def load_weekly_panel(force: bool = False) -> pd.DataFrame:
    """Load the weekly panel, using the temp cache unless force=True."""
    if _CACHE.exists() and not force:
        return pd.read_parquet(_CACHE)
    panel = build_weekly_panel()
    panel.to_parquet(_CACHE)
    return panel


def snapshot_groups(panel: pd.DataFrame):
    """Yield (date, group) for each weekly cross-section with >= MIN_NAMES names."""
    for dt, g in panel.groupby("date", sort=True):
        if len(g) >= MIN_NAMES:
            yield dt, g


def simple_tstat(series) -> float:
    """t-stat of the mean of a series (weekly IC / spread). ICIR * sqrt(N)."""
    a = np.asarray(series, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return 0.0
    return float(a.mean() / (a.std(ddof=1) / np.sqrt(len(a))))


def nw_tstat(series, maxlags: int = 4) -> float:
    """Newey-West (HAC) t-stat of the mean -- robust to any residual autocorrelation
    in the weekly series. Falls back to the simple t-stat if statsmodels is absent."""
    a = np.asarray(series, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return 0.0
    try:
        import statsmodels.api as sm
        res = sm.OLS(a, np.ones((len(a), 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags}
        )
        return float(res.tvalues[0])
    except Exception:
        return simple_tstat(a)


if __name__ == "__main__":
    p = load_weekly_panel(force="--rebuild" in sys.argv)
    n_snap = p["date"].nunique()
    print(f"weekly panel: {len(p):,} rows  |  {n_snap} snapshots  |  "
          f"{p['date'].min().date()} -> {p['date'].max().date()}")
    print(f"median names/snapshot: {int(p.groupby('date').size().median())}")
    print(f"features: {len(FEATURES)}  ({len(TS_FEATURES)} TS + {len(FUND_FEATURES)} fund)")
