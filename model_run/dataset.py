"""
Dataset utilities for training the Fusion GNN model.

Graph snapshots live in training_data/graph_snapshots/*.pkl
TS windows are the last seq_len trading days up to and including the snapshot date.
"""

import sys
from pathlib import Path
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "models"))
sys.path.insert(0, str(ROOT_DIR / "extract_data"))
from build_graphs import load_snapshot, _SECTOR_MAP, _MKTCAP_MAP
from add_tech_data import engineer

# ---------------------------------------------------------------------------
# Feature list -- must match the columns produced by extract_data/add_tech_data.py
# ---------------------------------------------------------------------------
TS_FEATURES = [
    # returns (5)
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_21d",
    # trend (3)
    "above_sma20",
    "above_sma50",
    "sma20_vs_50",
    # momentum (2)
    "mom_10d",
    "mom_21d",
    # volatility (3)
    "vol_20d",
    "vol_60d",
    "vol_ratio",
    # volume (2)
    "rel_volume",
    "volume_spike",
    # breakout (2)
    "near_20d_high",
    "range_position",
    # indicators (8)
    "atr_14",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "macd_cross_up",
    "bb_width",
    "bb_position",
    # calendar (5)  -- cyclical sin/cos; is_month_end stays binary
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_month_end",
]  # 30 total

# Fundamental features appended to extra_cont (semi-static, quarterly cadence).
# Added after running pull_fundamentals.py + add_fundamental_features.py.
# If absent from ohlcv_master, values default to 0.0 (model trains fine without them).
FUND_FEATURES = [
    "pe_ratio",  # valuation
    "pb_ratio",
    "ps_ratio",
    "eps_growth_yoy",  # earnings momentum
    "rev_growth_yoy",
    "debt_to_equity",  # balance sheet quality
    "roa",
    "fcf_yield",
]  # 8 total

# Market-level macro regime features (FRED daily, forward-filled to snapshots)
MACRO_FEATURES = ["vix_z", "yield_curve", "rate_regime", "risk_on"]  # 4 total

# COT positioning features (CFTC weekly, SP500 futures; forward-filled to daily)
COT_FEATURES = ["cot_sp500_z", "cot_sp500_chg"]  # 2 total

# Sector/size-relevant COT: each stock is mapped to the futures market most related
# to it (sector first, then small-cap size), and gets that market's large-spec
# z-score + a signed extreme flag (+1 extreme-long / -1 extreme-short / 0). Unlike
# market COT (constant across the cross-section), this varies by sector/size, so it
# can move the cross-sectional ranking through the normal additive cont_proj path.
# The sign is LEARNED: a negative weight = the crowding/contrarian read, a positive
# weight = positioning momentum. Only the tails carry signal, hence the extreme flag.
SECTOR_COT_FEATURES = ["sector_cot_z", "sector_cot_extreme"]  # 2 total

# Sector name -> COT market. Keys are normalized (underscores -> spaces). The manifest
# taxonomy is mixed GICS / ETF-proxy, so only the confident growth/energy/materials
# buckets are mapped; everything else falls through to the size tilt or neutral 0.
_SECTOR_TO_COT = {
    "Technology": "NASDAQ100",
    "Internet/Software": "NASDAQ100",
    "Semiconductors (VanEck)": "NASDAQ100",
    "Communication": "NASDAQ100",
    "Communication Services": "NASDAQ100",
    "Consumer Discretionary": "NASDAQ100",
    "Energy": "CRUDE_OIL",
    "Materials": "GOLD",
}
# Markets pulled from the COT data for the per-stock sector/size feature (not SP500,
# which is the market-wide regime signal handled by MACRO/COT_FEATURES + MacroFiLM).
_COT_SECTOR_MARKETS = ["NASDAQ100", "CRUDE_OIL", "GOLD", "RUSSELL2000"]


def _assign_cot_market(sector_name: str, mktcap_class: str) -> str | None:
    """Most-related futures market for a stock: sector mapping first, then small/micro
    cap -> Russell 2000 size tilt. None when neither applies (-> neutral 0 features)."""
    mkt = _SECTOR_TO_COT.get(str(sector_name).replace("_", " ").strip())
    if mkt:
        return mkt
    if str(mktcap_class) in ("small", "micro"):
        return "RUSSELL2000"
    return None

# NOT model features (overlay / LLM screen only):
#   si_z           -- only 1 year of history; training goes back to 2010. All training
#                    snapshots would see si_z=0.0 so model can't learn the signal.
#                    Used as squeeze flag in generate_suggestions.py overlay instead.
#   insider buy_z  -- too sparse (most ticker-weeks are zero) and EDGAR only covers ~2 years.
#   news sentiment -- noisy, limited historical depth. Score multiplier overlay only.
#   COT            -- market-level; regime already captured by macro features above.

SEQ_LEN = 60
PURGE_DAYS = 21
DIR_THRESH = 0.003  # +/-0.3% flat band for direction label

_EXCHANGE_MAP = {"NYSE": 0, "NASDAQ": 1}  # unknown -> 2


class ExtraContBuilder:
    """Owns the 20-element extra_cont vector layout.

    Layout:
        [vol_reg, pe_ratio, pb_ratio, ps_ratio, eps_growth_yoy,
         rev_growth_yoy, debt_to_equity, roa, fcf_yield,
         vix_z, yield_curve, rate_regime, risk_on,
         cot_sp500_z, cot_sp500_chg,
         fund_avail, mom_rank_10d, mom_rank_21d,
         sector_cot_z, sector_cot_extreme]

    log_adv is computed here but returned separately for ADV loss weighting
    (not included in the model's cont_input to avoid double-counting with the
    loss weight that already upweights liquid stocks).
    Positions 15-17 are placeholder 0.5 until patch_ranks() is called.
    """

    # Ordered names of every extra_cont position. DIM and the checkpoint feature
    # schema both derive from this, so the layout has a single source of truth.
    LAYOUT: list = (
        ["vol_reg"]
        + FUND_FEATURES
        + MACRO_FEATURES
        + COT_FEATURES
        + ["fund_avail", "mom_rank_10d", "mom_rank_21d"]
        + SECTOR_COT_FEATURES
    )
    DIM: int = len(LAYOUT)  # = 20

    @staticmethod
    def row(last, adv_mean: float, adv_std: float, macro_vals: list, cot_vals: list | None = None, sector_cot_vals: list | None = None) -> tuple:
        """Build per-ticker row. Returns (row[DIM], log_adv_val, fund_avail_flag)."""
        adv_raw = float(last.get("avg_dollar_volume", 1.0) or 1.0)
        log_adv = (np.log1p(max(adv_raw, 0.0)) - adv_mean) / adv_std
        vol_reg = float(last.get("vol_ratio", 1.0))
        log_adv = float(log_adv) if np.isfinite(log_adv) else 0.0
        vol_reg = float(vol_reg) if np.isfinite(vol_reg) else 1.0
        _pe_raw = last.get("pe_ratio", np.nan)
        fund_avail = 1.0 if pd.notna(_pe_raw) and float(_pe_raw) != 0.0 else 0.0
        fund_vals = []
        for _f in FUND_FEATURES:
            _v = float(last.get(_f, 0.0) or 0.0)
            fund_vals.append(_v if np.isfinite(_v) else 0.0)
        if cot_vals is None:
            cot_vals = [0.0] * len(COT_FEATURES)
        if sector_cot_vals is None:
            sector_cot_vals = [0.0] * len(SECTOR_COT_FEATURES)
        return [vol_reg] + fund_vals + macro_vals + cot_vals + [0.5, 0.5, 0.5] + sector_cot_vals, log_adv, fund_avail

    @staticmethod
    def patch_ranks(
        extra_list: list, cat0: list, ts_arr: np.ndarray, fund_avail_list: list
    ) -> None:
        """Compute sector momentum percentile ranks and patch positions 15-17 in-place."""
        _secs = np.array(cat0)
        _mom10 = ts_arr[:, -1, 8]  # TS_FEATURES[8] = mom_10d
        _mom21 = ts_arr[:, -1, 9]  # TS_FEATURES[9] = mom_21d
        _r10 = np.full(len(ts_arr), 0.5, dtype=np.float32)
        _r21 = np.full(len(ts_arr), 0.5, dtype=np.float32)
        for _s in np.unique(_secs):
            _m = _secs == _s
            if _m.sum() > 1:
                _r10[_m] = (np.argsort(np.argsort(_mom10[_m])) + 1.0) / (_m.sum() + 1.0)
                _r21[_m] = (np.argsort(np.argsort(_mom21[_m])) + 1.0) / (_m.sum() + 1.0)
        for _i in range(len(extra_list)):
            extra_list[_i][15] = float(fund_avail_list[_i])
            extra_list[_i][16] = float(_r10[_i])
            extra_list[_i][17] = float(_r21[_i])


def feature_schema() -> dict:
    """Canonical feature-layout fingerprint stamped into every checkpoint.

    Lets inference assert the model is being fed the exact features it was
    trained on, instead of silently truncating a mismatched extra_cont (which
    misaligns columns when the layout shifts, e.g. when log_adv was removed).
    """
    return {
        "ts_features": list(TS_FEATURES),
        "extra_cont_layout": list(ExtraContBuilder.LAYOUT),
        "extra_cont_dim": ExtraContBuilder.DIM,
    }


def assert_feature_schema(ckpt_schema: Optional[dict], where: str = "") -> None:
    """Verify a checkpoint's stamped schema matches the current code.

    Raises on mismatch -- a hard stop is safer than silently feeding misaligned
    features. Warns (does not raise) if the checkpoint predates schema stamping,
    since those checkpoints cannot be safely reconciled with the current layout
    and should be retrained.
    """
    _loc = f" ({where})" if where else ""
    current = feature_schema()
    if not ckpt_schema:
        print(
            f"  [schema] WARNING{_loc}: checkpoint has no feature_schema -- it predates "
            "feature-layout stamping. The extra_cont layout has changed since (log_adv "
            "removed), so predictions may be silently misaligned. Retrain to stamp it."
        )
        return
    for key in ("ts_features", "extra_cont_layout", "extra_cont_dim"):
        if ckpt_schema.get(key) != current[key]:
            raise ValueError(
                f"Feature schema mismatch{_loc} for '{key}':\n"
                f"  checkpoint: {ckpt_schema.get(key)}\n"
                f"  current   : {current[key]}\n"
                "Retrain the model or check out the matching code revision."
            )


def load_model(ckpt_path, device="cpu", where: str = "") -> tuple:
    """Load a checkpoint, verify its feature schema, and rebuild the model.

    Shared by backtest, generate_suggestions, and inspect_weights so the
    load + schema-check + state-dict logic lives in one place.

    strict=False: old checkpoints may lack newer keys (e.g. film.*); those
    params start at their init, which is correct.

    Returns (model, ckpt) -- ckpt is the full dict (model_cfg, horizon, ...).
    """
    from fusion_gnn_model import Fusion_GNNModel  # local import avoids an import cycle

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    assert_feature_schema(ckpt.get("feature_schema"), where)
    model_cfg = ckpt.get("model_cfg", MODEL_CFG)
    model = Fusion_GNNModel(**model_cfg).to(device)
    missing, _ = model.load_state_dict(ckpt["model_state"], strict=False)
    if missing:
        print(
            f"  [compat] missing keys (using defaults): {missing[:6]}"
            + (" ..." if len(missing) > 6 else "")
        )
    return model, ckpt


class SnapshotCache:
    """Preloads graph snapshots into RAM. Always serves CPU tensors."""

    def __init__(self):
        self._data: dict = {}

    def preload(self, dates, snapshot_dir: Path) -> "SnapshotCache":
        for d in dates:
            g = load_snapshot(d, snapshot_dir)
            if g is not None:
                self._data[d] = g
        return self

    def get(self, key):
        return self._data.get(key)

    def __len__(self) -> int:
        return len(self._data)


_GNN_OUT_DIM = 32

# Regime features for the MacroFiLM gate: market-wide macro + market COT. These are
# constant across the cross-section, so they belong in a multiplicative gate (where
# regime x stock interactions survive the CS-demeaned return target) rather than only
# the additive cont_proj. Indices derived from LAYOUT so there's one source of truth.
REGIME_FILM_FEATURES = MACRO_FEATURES + COT_FEATURES  # vix_z, yield_curve, rate_regime, risk_on, cot_sp500_z, cot_sp500_chg
MACRO_FILM_IDX = [ExtraContBuilder.LAYOUT.index(f) for f in REGIME_FILM_FEATURES]

# Hyperparameters passed to Fusion_GNNModel(**MODEL_CFG)
MODEL_CFG = dict(
    node_feat_dim=5,
    ts_feat_dim=len(TS_FEATURES),  # 30
    cat_vocab_sizes=[18, 5, 3],  # sector(18), mktcap(5), exchange(3)
    cat_embed_dim=8,
    cont_input_dim=_GNN_OUT_DIM + ExtraContBuilder.DIM,  # 32 + 20 = 52
    gnn_hidden=64,
    gnn_out_dim=_GNN_OUT_DIM,
    d_model=96,  # 128 OOMs on Colab T4 with 1009 stocks; 64 fits in ~6GB
    num_heads=2,
    lstm_layers=2,
    gnn_heads=4,
    dropout=0.15,  # was 0.30 -- everything flat (not overfit) in fold 1 -> underfitting a faint signal
    regime_idx=MACRO_FILM_IDX,  # extra_cont positions feeding the MacroFiLM gate
)


def load_features(ohlcv_path: str | Path) -> pd.DataFrame:
    """Load the OHLCV master parquet; engineer features in-memory if absent."""
    df = pd.read_parquet(ohlcv_path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    if "ret_1d" not in df.columns:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extract_data"))
        print("  [dataset] ret_1d not found -- engineering features in-memory.")
        print("  [dataset] Run add_tech_data.py and save to avoid this every run.")
        df = engineer(df)
        df["date"] = pd.to_datetime(df["date"], utc=True)
    missing = [f for f in TS_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(
            f"Missing feature columns: {missing}. Run add_tech_data.py first."
        )
    return df


def prepare_data(
    feat_df: pd.DataFrame,
    manifest: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """
    Precompute per-ticker sorted DataFrames and a flat metadata dict.
    Call once before the training loop.

    ticker_meta[t] keys:
        node_idx    : int  -- position in manifest / graph node index
        sector_id   : int  -- from _SECTOR_MAP (precomputed, not recomputed each call)
        mktcap_id   : int  -- from _MKTCAP_MAP
        exchange_id : int  -- from _EXCHANGE_MAP
        date_ints   : int64 ndarray of UTC nanoseconds for O(log n) searchsorted

    Eliminates per-call pandas .loc lookups, map lookups, t2i construction,
    and O(n) boolean date masks from build_batch.
    """
    by_ticker = {
        t: grp.sort_values("date").reset_index(drop=True)
        for t, grp in feat_df.groupby("ticker")
    }
    m = manifest.set_index("ticker")
    ticker_meta: dict[str, dict] = {}
    for i, t in enumerate(manifest["ticker"]):
        row = m.loc[t] if t in m.index else {}
        df = by_ticker.get(t)
        ticker_meta[t] = {
            "node_idx": i,
            "sector_id": _SECTOR_MAP.get(str(row.get("sector", "")), 0),
            "mktcap_id": _MKTCAP_MAP.get(str(row.get("mktcap_class", "large")), 3),
            "exchange_id": _EXCHANGE_MAP.get(str(row.get("exchange", "")), 2),
            "cot_market": _assign_cot_market(
                row.get("sector", ""), row.get("mktcap_class", "large")
            ),
            "date_ints": df["date"].astype("int64").values if df is not None else None,
        }
    return by_ticker, ticker_meta


def prepare_si_lookup(si_df: pd.DataFrame) -> dict[str, dict]:
    """
    Build per-ticker short interest lookup for O(log n) access in build_batch.
    Returns {ticker: {date_ints: int64[], si_z: float32[]}}.
    """
    si_df = si_df.copy()
    si_df["date"] = pd.to_datetime(si_df["date"], utc=True)
    lookup: dict[str, dict] = {}
    for ticker, grp in si_df.groupby("ticker"):
        grp = grp.sort_values("date")
        lookup[ticker] = {
            "date_ints": grp["date"].astype("int64").values,
            "si_z": grp["si_z"].fillna(0.0).values.astype(np.float32),
        }
    return lookup


def prepare_macro_lookup(macro_df: pd.DataFrame) -> dict:
    """
    Build date-indexed macro lookup for O(log n) per-snapshot access in build_batch.
    Returns {date_ints, vix_z, yield_curve, rate_regime, risk_on} as sorted arrays.
    """
    macro_df = macro_df.copy()
    macro_df["date"] = pd.to_datetime(macro_df["date"], utc=True)
    macro_df = macro_df.sort_values("date")
    out: dict = {"date_ints": macro_df["date"].astype("int64").values}
    for col in MACRO_FEATURES:
        if col in macro_df.columns:
            out[col] = macro_df[col].fillna(0.0).values.astype(np.float32)
        else:
            out[col] = np.zeros(len(macro_df), dtype=np.float32)
    return out


def prepare_cot_lookup(cot_df: pd.DataFrame) -> dict:
    """
    Build date-indexed COT lookup for O(log n) per-snapshot access in build_batch.
    Forward-fills weekly CFTC readings onto a common daily index.

    Returns, all sharing one `date_ints`:
        cot_sp500_z, cot_sp500_chg  -- market-wide regime (MACRO/COT_FEATURES path)
        {market: {spec_z, extreme}} for each market in _COT_SECTOR_MARKETS
                                    -- per-stock sector/size COT (SECTOR_COT_FEATURES)
    """
    cot_df = cot_df.copy()
    cot_df["date"] = pd.to_datetime(cot_df["date"], utc=True)
    if cot_df[cot_df["market"] == "SP500"].empty:
        return {}
    # One daily index spanning all markets so every series aligns to the same lookup.
    base = pd.DataFrame(
        {
            "date": pd.date_range(
                cot_df["date"].min(),
                cot_df["date"].max() + pd.Timedelta(days=14),
                freq="D",
                tz="UTC",
            )
        }
    )
    out: dict = {"date_ints": base["date"].astype("int64").values}

    # Market-wide regime: SP500 spec_z + rolling-z of weekly spec change.
    sp = cot_df[cot_df["market"] == "SP500"].sort_values("date").reset_index(drop=True)
    # spec_change_1w is a raw .diff() of net spec contracts (~1e4-1e5); z-score it on a
    # rolling 52-week window so it sits on the same ~[-3,3] scale as cot_sp500_z. Mirrors
    # pull_cot._zscore; rolling = leakage-safe.
    _roll = sp["spec_change_1w"].rolling(52, min_periods=10)
    sp = sp.assign(spec_change_z=(sp["spec_change_1w"] - _roll.mean()) / (_roll.std() + 1e-9))
    sp_daily = base.merge(
        sp[["date", "spec_z", "spec_change_z"]].rename(
            columns={"spec_z": "cot_sp500_z", "spec_change_z": "cot_sp500_chg"}
        ),
        on="date",
        how="left",
    ).ffill()
    for col in COT_FEATURES:
        out[col] = (
            sp_daily[col].fillna(0.0).values.astype(np.float32)
            if col in sp_daily.columns
            else np.zeros(len(base), dtype=np.float32)
        )

    # Per-market sector/size COT: large-spec z-score + signed extreme flag.
    for mkt in _COT_SECTOR_MARKETS:
        g = cot_df[cot_df["market"] == mkt].sort_values("date")
        if g.empty:
            continue
        g = g.assign(
            _extreme=g["extreme_long"].astype(float) - g["extreme_short"].astype(float)
        )
        md = base.merge(g[["date", "spec_z", "_extreme"]], on="date", how="left").ffill()
        out[mkt] = {
            "spec_z": md["spec_z"].fillna(0.0).values.astype(np.float32),
            "extreme": md["_extreme"].fillna(0.0).values.astype(np.float32),
        }
    return out


def build_scaler(
    feat_df: pd.DataFrame, last_train_date: date
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute z-score parameters from rows up to last_train_date (inclusive).
    Returns (ts_mean, ts_std, adv_mean, adv_std) all as float32/float.
    """
    cutoff = pd.Timestamp(last_train_date, tz="UTC")
    train_df = feat_df[feat_df["date"] <= cutoff]
    ts_mean = train_df[TS_FEATURES].mean().values.astype(np.float32)
    ts_std = train_df[TS_FEATURES].std().replace(0, 1.0).values.astype(np.float32)

    if "avg_dollar_volume" in train_df.columns:
        adv = np.log1p(train_df["avg_dollar_volume"].clip(lower=0).fillna(0).values)
    else:
        adv = np.zeros(1, dtype=np.float32)
    adv_mean = float(adv.mean())
    adv_std = float(adv.std()) if adv.std() > 0 else 1.0

    return ts_mean, ts_std, adv_mean, adv_std


def time_split(
    snapshot_dates: list[date],
    val_ratio: float = 0.20,
    purge_days: int = PURGE_DAYS,
) -> tuple[list[date], list[date]]:
    """
    Chronological split with a purge gap to prevent temporal leakage.
    Val snapshots within purge_days of the last train snapshot are excluded.
    """
    n = len(snapshot_dates)
    split_idx = int(n * (1 - val_ratio))
    train = snapshot_dates[:split_idx]
    raw_val = snapshot_dates[split_idx:]
    purge_end = train[-1] + timedelta(days=purge_days)
    val = [d for d in raw_val if d > purge_end]
    return train, val


def walk_forward_splits(
    snapshot_dates: list[date],
    min_train: int = 80,
    val_window: int = 13,
    step: int = 4,
    purge_days: int = PURGE_DAYS,
) -> list[tuple[list[date], list[date]]]:
    """
    Expanding-window walk-forward splits with purge gap.

    Each fold trains on snapshots[0:start_val] and evaluates on the next
    val_window snapshots (minus the purge buffer at the boundary).
    The training window grows by `step` snapshots each fold.

    With 148 snapshots, min_train=80, step=13, val_window=13:
        fold 1 : train 0..79  (80),  val ~83..92  (10 snapshots)
        fold 2 : train 0..92  (93),  val ~96..105 (10 snapshots)
        ...  ~5 folds total, ~50 val data points vs 27 with a fixed split.

    Returns list of (train_dates, val_dates) from oldest to newest.
    """
    folds = []
    start_val = min_train
    n = len(snapshot_dates)
    while start_val + val_window <= n:
        train = snapshot_dates[:start_val]
        purge_end = train[-1] + timedelta(days=purge_days)
        raw_val = snapshot_dates[start_val : start_val + val_window]
        val = [d for d in raw_val if d > purge_end]
        if len(val) >= 3:
            folds.append((train, val))
        start_val += step
    return folds


def build_batch(
    as_of: date,
    by_ticker: dict[str, pd.DataFrame],
    ticker_meta: dict[str, dict],
    snapshot_dir: Path,
    tickers: list[str],
    ts_mean: np.ndarray,
    ts_std: np.ndarray,
    adv_mean: float,
    adv_std: float,
    seq_len: int = SEQ_LEN,
    device: torch.device = torch.device("cpu"),
    snapshot_cache: Optional[dict] = None,
    horizon: int = 5,
    macro_lookup: Optional[dict] = None,
    cot_lookup: Optional[dict] = None,
    targets: bool = True,
) -> Optional[tuple]:
    """
    Build one batch from a single snapshot date.

    targets=True  (training/backtest): drops tickers with no forward label and
        returns (ts, graph, node_indices, cat_inputs, extra_cont, targets).
    targets=False (live inference): keeps every ticker with enough history (the
        latest snapshot has no forward labels yet) and returns
        (ts, graph, node_indices, cat_inputs, extra_cont, names, last_rows).

        ts           : [B, seq_len, ts_feat_dim]  z-scored float32
        graph        : HeteroData on device
        node_indices : [B] long -- which graph node each sample maps to
        cat_inputs   : [sector_ids, mktcap_ids, exchange_ids]  each [B] long
        extra_cont   : [B, 18]  (vol_ratio, fundx8, macrox4, cotx2, fund_avail, mom_ranksx2)
        targets      : {ret, raw_ret, direction, volatility}
                       horizon controls which fwd_ret_{horizon}d column is used
    """
    graph = (
        snapshot_cache.get(as_of)
        if snapshot_cache is not None
        else load_snapshot(as_of, snapshot_dir)
    )
    if graph is None:
        return None

    n_nodes = graph["stock"].x.shape[0]
    as_of_int = pd.Timestamp(as_of, tz="UTC").value  # int64 UTC nanoseconds
    _fwd_col = f"fwd_ret_{horizon}d"

    # SPY benchmark for market-adjusted returns (removes broad-market beta from labels)
    spy_fwd = 0.0
    if targets:
        _spy = by_ticker.get("SPY")
        if _spy is not None:
            _spy_cut = int(
                np.searchsorted(
                    _spy["date"].astype("int64").values, as_of_int, side="right"
                )
            )
            if _spy_cut > 0:
                _spy_row = _spy.iloc[_spy_cut - 1]
                _v = _spy_row.get(_fwd_col, np.nan)
                if pd.notna(_v):
                    spy_fwd = float(_v)

    # Macro and COT features are market-level -- same for every stock in this snapshot
    macro_vals = [0.0] * len(MACRO_FEATURES)
    if macro_lookup is not None:
        _mc = int(np.searchsorted(macro_lookup["date_ints"], as_of_int, side="right"))
        if _mc > 0:
            macro_vals = [
                (
                    float(macro_lookup[col][_mc - 1])
                    if np.isfinite(macro_lookup[col][_mc - 1])
                    else 0.0
                )
                for col in MACRO_FEATURES
            ]
    cot_vals = [0.0] * len(COT_FEATURES)
    _cc = 0  # COT row index for this snapshot; reused for per-stock sector COT below
    if cot_lookup and "date_ints" in cot_lookup:
        _cc = int(np.searchsorted(cot_lookup["date_ints"], as_of_int, side="right"))
        if _cc > 0:
            cot_vals = [
                float(cot_lookup[col][_cc - 1]) if np.isfinite(cot_lookup[col][_cc - 1]) else 0.0
                for col in COT_FEATURES
            ]

    ts_list, node_idx_list = [], []
    cat0, cat1, cat2 = [], [], []
    extra_list, log_adv_list, fund_avail_list = [], [], []
    ret_list, vol_list, dir_list, fwd_abs_list = [], [], [], []
    names, last_rows = [], {}  # inference outputs (targets=False)

    for t in tickers:
        meta = ticker_meta.get(t)
        if meta is None or meta["date_ints"] is None:
            continue
        if meta["node_idx"] >= n_nodes:
            continue

        # O(log n) window boundary -- avoids full boolean scan every call
        cut = int(np.searchsorted(meta["date_ints"], as_of_int, side="right"))
        if cut < seq_len:
            continue
        window = by_ticker[t].iloc[cut - seq_len : cut]

        last = window.iloc[-1]
        if targets:
            fwd = last.get(_fwd_col, np.nan)
            if pd.isna(fwd):
                continue

        # z-score TS features; NaN -> 0
        ts_np = window[TS_FEATURES].values.astype(np.float32)
        ts_np = np.nan_to_num((ts_np - ts_mean) / ts_std, nan=0.0)

        ts_list.append(ts_np)
        node_idx_list.append(meta["node_idx"])
        cat0.append(meta["sector_id"])
        cat1.append(meta["mktcap_id"])
        cat2.append(meta["exchange_id"])
        # Per-stock sector/size COT: pull this ticker's mapped market at the snapshot.
        sector_cot_vals = [0.0] * len(SECTOR_COT_FEATURES)
        _mkt = meta.get("cot_market")
        if _mkt and _cc > 0 and isinstance(cot_lookup, dict) and _mkt in cot_lookup:
            _mz = cot_lookup[_mkt]["spec_z"][_cc - 1]
            sector_cot_vals = [
                float(_mz) if np.isfinite(_mz) else 0.0,
                float(cot_lookup[_mkt]["extreme"][_cc - 1]),
            ]
        row, log_adv_val, fund_avail = ExtraContBuilder.row(
            last, adv_mean, adv_std, macro_vals, cot_vals, sector_cot_vals
        )
        extra_list.append(row)
        log_adv_list.append(log_adv_val)
        fund_avail_list.append(fund_avail)

        if not targets:
            # Live inference: no forward label exists yet -- keep the ticker and
            # carry its name + last row for output construction.
            names.append(t)
            last_rows[t] = last
            continue

        # market-adjusted return: remove broad-market beta so model learns alpha
        adj = float(fwd) - spy_fwd

        v20d = float(last.get("vol_20d", 0.01))
        v20d = v20d if np.isfinite(v20d) and v20d > 0 else 0.01

        # Forward realized vol over the horizon -- the label for the vol head.
        # std of the next `horizon` daily returns (as_of+1 .. as_of+horizon),
        # ddof=1 to match vol_20d's pandas rolling.std() scale. Trailing vol_20d
        # is itself an input feature, so using it as the target taught the head
        # to copy an input rather than forecast forward uncertainty.
        _fwd_rets = by_ticker[t]["ret_1d"].values[cut : cut + horizon].astype(np.float32)
        _fwd_rets = _fwd_rets[np.isfinite(_fwd_rets)]
        fwd_vol = float(_fwd_rets.std(ddof=1)) if _fwd_rets.shape[0] >= 2 else v20d
        fwd_vol = fwd_vol if np.isfinite(fwd_vol) and fwd_vol > 0 else v20d

        ret_list.append(adj)
        fwd_abs_list.append(float(fwd))  # absolute price move, for the direction label
        vol_list.append(fwd_vol)

    if len(ts_list) < (2 if targets else 1):
        return None

    _ts_arr = np.stack(ts_list)  # [B, seq_len, ts_feat_dim]
    ExtraContBuilder.patch_ranks(extra_list, cat0, _ts_arr, fund_avail_list)

    if not targets:
        # Live inference: model inputs only, no labels / CS-normalization.
        ts = torch.tensor(_ts_arr, dtype=torch.float32).to(device)
        node_idx = torch.tensor(node_idx_list, dtype=torch.long).to(device)
        cat_in = [
            torch.tensor(c, dtype=torch.long).to(device) for c in (cat0, cat1, cat2)
        ]
        extra = torch.tensor(extra_list, dtype=torch.float32).to(device)
        graph = graph.to(device)
        return ts, graph, node_idx, cat_in, extra, names, last_rows

    # Keep raw market-adjusted returns for portfolio/backtest calculations
    raw_ret = list(ret_list)

    # Global CS z-score: rank across all stocks in the snapshot (cross-sector signal)
    _a = np.array(ret_list, dtype=np.float32)
    _a_norm = (_a - _a.mean()) / (_a.std() + 1e-8)
    ret_list = _a_norm.tolist()

    # Within-sector CS z-score: rank within each sector (intra-sector stock-picking signal)
    # Gives the sector IC loss a clean signal about which stocks outperform sector peers.
    _secs_arr = np.array(cat0, dtype=np.int32)
    _sector_norm = np.zeros_like(_a_norm)
    for _s in np.unique(_secs_arr):
        _m = _secs_arr == _s
        if _m.sum() > 1:
            _sa = _a[_m]
            _sector_norm[_m] = (_sa - _sa.mean()) / (_sa.std() + 1e-8)
    sector_ret_list = _sector_norm.tolist()

    # Direction = ABSOLUTE forward price move (UP/FLAT/DOWN) within a +/-DIR_THRESH
    # flat band. This is intentionally NOT the cross-sectional rank used by ret/
    # sector_ret: the strategy places real long/short price trades, so a DOWN must
    # mean "price is expected to fall," not "underperforms peers." The prior
    # +/-0.43sigma rank split labeled ~1/3 of names DOWN every week regardless of
    # market drift, producing losing shorts in bull regimes.
    _fwd_abs = np.array(fwd_abs_list, dtype=np.float32)
    dir_list = np.where(
        _fwd_abs > DIR_THRESH, 2, np.where(_fwd_abs < -DIR_THRESH, 0, 1)
    ).tolist()

    ts = torch.tensor(np.stack(ts_list), dtype=torch.float32)
    node_idx = torch.tensor(node_idx_list, dtype=torch.long)
    cat_in = [
        torch.tensor(cat0, dtype=torch.long),
        torch.tensor(cat1, dtype=torch.long),
        torch.tensor(cat2, dtype=torch.long),
    ]
    extra = torch.tensor(extra_list, dtype=torch.float32)
    targets = {
        "ret":        torch.tensor(ret_list,        dtype=torch.float32),  # global CS z-score
        "sector_ret": torch.tensor(sector_ret_list, dtype=torch.float32),  # within-sector z-score
        "direction":  torch.tensor(dir_list,        dtype=torch.long),
        "volatility": torch.tensor(vol_list,        dtype=torch.float32),  # forward realized vol over horizon
        "raw_ret":    torch.tensor(raw_ret,         dtype=torch.float32),  # market-adj, unnormalized
        "log_adv":    torch.tensor(log_adv_list,    dtype=torch.float32),  # for ADV loss weighting only
    }

    ts = ts.to(device)
    node_idx = node_idx.to(device)
    cat_in = [c.to(device) for c in cat_in]
    extra = extra.to(device)
    targets = {k: v.to(device) for k, v in targets.items()}
    graph = graph.to(device)

    return ts, graph, node_idx, cat_in, extra, targets
