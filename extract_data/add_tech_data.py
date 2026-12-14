# extract_data/add_tech_data
"""
Adds ~40 technical and calendar features to the OHLCV master parquet.
Output is written back to the same file (or a new path with --out).

Usage
-----
python features/engineer.py \
    --ohlcv training_data/ohlcv_master.parquet \
    --out   training_data/ohlcv_master.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input : OHLCV dataframe with [date, ticker, open, high, low, close, volume]
    Output: same dataframe with ~40 additional feature columns
    All operations are grouped by ticker to prevent look-ahead across stocks.
    """
    df = df.sort_values(["ticker", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])

    close_col = "adj_close" if "adj_close" in df.columns else "close"
    vol_col   = "adj_volume" if "adj_volume" in df.columns else "volume"
    df["close"]  = df[close_col].astype(float)
    df["volume"] = df[vol_col].astype(float)

    g = df.groupby("ticker", group_keys=False)

    # -- Returns ---------------------------------------------------------------
    for n in [1, 3, 5, 10, 21]:
        df[f"ret_{n}d"] = g["close"].pct_change(n)

    # -- Trend / SMA -----------------------------------------------------------
    df["sma_20"]  = g["close"].transform(lambda x: x.rolling(20).mean())
    df["sma_50"]  = g["close"].transform(lambda x: x.rolling(50).mean())
    df["sma_200"] = g["close"].transform(lambda x: x.rolling(200).mean())
    df["above_sma20"]  = (df["close"] > df["sma_20"]).astype(float)
    df["above_sma50"]  = (df["close"] > df["sma_50"]).astype(float)
    df["sma20_vs_50"]  = df["sma_20"] / (df["sma_50"] + 1e-9) - 1

    # -- Momentum -------------------------------------------------------------
    df["mom_10d"] = g["close"].transform(lambda x: x / x.shift(10) - 1)
    df["mom_21d"] = g["close"].transform(lambda x: x / x.shift(21) - 1)

    # -- Volatility -----------------------------------------------------------
    df["vol_20d"]   = g["ret_1d"].transform(lambda x: x.rolling(20).std())
    df["vol_60d"]   = g["ret_1d"].transform(lambda x: x.rolling(60).std())
    df["vol_ratio"] = df["vol_20d"] / (df["vol_60d"] + 1e-9)

    # -- Volume ---------------------------------------------------------------
    df["vol_sma20"]    = g["volume"].transform(lambda x: x.rolling(20).mean())
    df["rel_volume"]   = df["volume"] / (df["vol_sma20"] + 1)
    df["volume_spike"] = (df["rel_volume"] > 2.0).astype(float)

    # -- Breakout / Range -----------------------------------------------------
    df["high_20d"]      = g["high"].transform(lambda x: x.rolling(20).max())
    df["low_20d"]       = g["low"].transform(lambda x: x.rolling(20).min())
    df["near_20d_high"] = (df["close"] >= df["high_20d"] * 0.98).astype(float)
    df["range_position"]= (
        (df["close"] - df["low_20d"])
        / (df["high_20d"] - df["low_20d"] + 1e-9)
    )

    # -- ATR ------------------------------------------------------------------
    try:
        df["atr_14"] = g.apply(
            lambda x: ta.atr(x["high"], x["low"], x["close"], length=14),
            include_groups=False,
        ).reset_index(level=0, drop=True)
    except:
        # Simple ATR approximation
        # shift(1) must be within-group or first row of each ticker gets wrong close
        prev_close = g["close"].shift(1)
        df["tr"] = np.maximum(
            df["high"] - df["low"],
            np.maximum(
                (df["high"] - prev_close).abs(),
                (df["low"]  - prev_close).abs(),
            ),
        )
        df["atr_14"] = g["tr"].transform(lambda x: x.rolling(14).mean())
        df.drop(columns=["tr"], inplace=True)

    # -- RSI ------------------------------------------------------------------
    try:
        df["rsi_14"] = g.apply(
            lambda x: ta.rsi(x["close"], length=14),
            include_groups=False,
        ).reset_index(level=0, drop=True)
    except:
        # Manual RSI
        def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
            delta = s.diff()
            gain  = delta.clip(lower=0).rolling(n).mean()
            loss  = (-delta.clip(upper=0)).rolling(n).mean()
            rs    = gain / (loss + 1e-9)
            return 100 - 100 / (1 + rs)
        df["rsi_14"] = g["close"].transform(_rsi)

    # -- MACD -----------------------------------------------------------------
    try:
        macd_df = g.apply(
            lambda x: ta.macd(x["close"]),
            include_groups=False,
        ).reset_index(level=0, drop=True)
        df["macd"]        = macd_df.get("MACD_12_26_9")
        df["macd_signal"] = macd_df.get("MACDs_12_26_9")
        df["macd_hist"]   = macd_df.get("MACDh_12_26_9")
    except:
        ema12 = g["close"].transform(lambda x: x.ewm(span=12).mean())
        ema26 = g["close"].transform(lambda x: x.ewm(span=26).mean())
        df["macd"]        = ema12 - ema26
        df["macd_signal"] = g["macd"].transform(lambda x: x.ewm(span=9).mean())
        df["macd_hist"]   = df["macd"] - df["macd_signal"]

    df["macd_cross_up"] = (
        (df["macd"] > df["macd_signal"])
        & (g["macd"].shift(1) <= g["macd_signal"].shift(1))
    ).astype(float)

    # -- Bollinger Bands (20d, 2 sigma) ----------------------------------------
    # Computed directly with pandas rolling: ta.bbands' output column names vary
    # by pandas_ta version (BBU_20_2.0 vs BBU_20_2.0_2.0), so the old .get() lookup
    # silently returned None and left all four bb_* columns NaN.
    std20 = g["close"].transform(lambda x: x.rolling(20).std())
    df["bb_upper"] = df["sma_20"] + 2 * std20
    df["bb_lower"] = df["sma_20"] - 2 * std20

    df["bb_width"]    = (df["bb_upper"] - df["bb_lower"]) / (df["sma_20"] + 1e-9)
    df["bb_position"] = (
        (df["close"] - df["bb_lower"])
        / (df["bb_upper"] - df["bb_lower"] + 1e-9)
    )

    # -- Avg dollar volume (static-ish, used as cont_input in model) -----------
    df["avg_dollar_volume"] = df["close"] * df["volume"]
    df["avg_dollar_volume"] = g["avg_dollar_volume"].transform(
        lambda x: x.rolling(20).mean()
    )

    # -- Calendar features (cyclical sin/cos encoding) -------------------------
    _dow   = df["date"].dt.dayofweek.astype(float)    # 0=Mon ... 4=Fri
    _month = df["date"].dt.month.astype(float)         # 1-12
    df["dow_sin"]      = np.sin(2 * np.pi * _dow / 5.0)
    df["dow_cos"]      = np.cos(2 * np.pi * _dow / 5.0)
    df["month_sin"]    = np.sin(2 * np.pi * (_month - 1) / 12.0)
    df["month_cos"]    = np.cos(2 * np.pi * (_month - 1) / 12.0)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(float)

    # -- Forward labels (masked during training via dataset.py) ---------------
    df["fwd_ret_1d"]  = g["close"].transform(lambda x: x.pct_change(1).shift(-1))
    df["fwd_ret_5d"]  = g["close"].transform(lambda x: x.pct_change(5).shift(-5))

    # Clip extreme values
    ret_cols = [c for c in df.columns if c.startswith("ret_") or c.startswith("fwd_")]
    df[ret_cols] = df[ret_cols].clip(-0.5, 0.5)

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ohlcv", default="training_data/ohlcv_master.parquet")
    parser.add_argument("--out",   default=None)
    args = parser.parse_args()

    print(f"Loading {args.ohlcv} ...")
    df = pd.read_parquet(args.ohlcv)
    print(f"  {len(df):,} rows, {df['ticker'].nunique()} tickers")

    print("Engineering features ...")
    df = engineer(df)
    print(f"  Done. Columns: {len(df.columns)}")

    out = args.out or args.ohlcv
    df.to_parquet(out, index=False)
    print(f"  Saved -> {out}")
