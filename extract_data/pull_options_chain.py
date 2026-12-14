"""
Compute per-ticker Options Gamma Exposure (GEX) walls.

GEX = OI x gamma x 100 x spot, summed across near-term expiries.
  Call options: +GEX  (dealers long delta; hedge by selling stock on up moves -> resistance)
  Put options : -GEX  (dealers short delta; hedge by buying stock on down moves -> support)

Expiry window: 0-21 DTE (current week + next two Fridays).
High gamma is concentrated in near-term weekly contracts, so far-dated options add
noise without improving wall accuracy for a 5-day hold horizon.

Key levels derived:
  call_wall     : strike above spot with highest net positive GEX
  put_wall      : strike below spot with most negative GEX
  call_wall_exp : expiry date of the dominant call wall contract
  put_wall_exp  : expiry date of the dominant put wall contract
  gex_net       : total net GEX (+= long gamma = stabilizing; -= short gamma = amplifying)
  gex_flip      : lowest strike where cumulative GEX crosses zero (below = amplified vol zone)

Source: yfinance (free, no key).
Gamma computed via Black-Scholes from implied volatility in the chain.

Usage
-----
python extract_data/pull_options_chain.py --tickers AAPL NVDA TSLA
python extract_data/pull_options_chain.py          # all tickers in manifest
"""

import math
import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import yfinance as yf
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
_OUT  = _ROOT / "training_data" / "options_gex.parquet"

# Focus on near-term contracts with highest gamma density.
# Weekly/biweekly expiries matter most for a 5-day hold.
_MAX_EXPIRY_DAYS = 21
_CONTRACT_MULT   = 100


# -- Black-Scholes gamma --------------------------------------------------------

def _bs_gamma(spot: float, strike: float, t_years: float, vol: float, r: float = 0.05) -> float:
    """BS gamma -- identical for calls and puts."""
    if t_years < 1e-6 or vol < 1e-4 or spot <= 0 or strike <= 0:
        return 0.0
    try:
        d1 = (math.log(spot / strike) + (r + 0.5 * vol ** 2) * t_years) / (vol * math.sqrt(t_years))
        return math.exp(-0.5 * d1 * d1) / (math.sqrt(2 * math.pi) * spot * vol * math.sqrt(t_years))
    except (ValueError, ZeroDivisionError):
        return 0.0


# -- Fetch ----------------------------------------------------------------------

def _fetch_yfinance(ticker: str, spot: float) -> pd.DataFrame | None:
    """
    Fetch per-strike GEX for near-term expiries via yfinance.
    Returns DataFrame [strike, gex, expiry] (not yet grouped by strike) or None on failure.
    The expiry column allows _compute_walls to identify which contract dominates each wall.
    """
    try:
        tk      = yf.Ticker(ticker)
        expiries = tk.options
        if not expiries:
            return None

        today  = date.today()
        cutoff = today + timedelta(days=_MAX_EXPIRY_DAYS)
        near   = [e for e in expiries if date.fromisoformat(e) <= cutoff]
        if not near:
            # No weeklies within window -- fall back to nearest available expiry
            near = list(expiries[:2])

        frames = []
        for exp_str in near:
            try:
                chain = tk.option_chain(exp_str)
                t_yrs = max(1 / 365, (date.fromisoformat(exp_str) - today).days / 365.0)
                for side, sign in [(chain.calls, +1), (chain.puts, -1)]:
                    df = side[["strike", "openInterest", "impliedVolatility"]].copy()
                    df = df.rename(columns={"impliedVolatility": "iv"})
                    df = df.dropna(subset=["strike", "openInterest", "iv"])
                    df = df[(df["openInterest"] > 0) & (df["iv"] > 0.01) & (df["iv"] < 5.0)]
                    if df.empty:
                        continue
                    df["gamma"] = df.apply(
                        lambda r, t=t_yrs: _bs_gamma(spot, r["strike"], t, r["iv"]),
                        axis=1,
                    )
                    df["gex"]    = sign * df["openInterest"] * df["gamma"] * _CONTRACT_MULT * spot
                    df["expiry"] = exp_str
                    df["side"]   = "call" if sign > 0 else "put"
                    frames.append(df[["strike", "gex", "expiry", "side"]])
            except Exception:
                continue

        if not frames:
            return None
        return pd.concat(frames, ignore_index=True)

    except Exception:
        return None


# -- Wall computation -----------------------------------------------------------

def _compute_walls(gex_raw: pd.DataFrame, spot: float) -> dict:
    """
    Derive gamma wall levels from per-strike, per-side, per-expiry GEX.

    gex_raw: DataFrame [strike, gex, expiry, side] from _fetch_yfinance.

    Call wall  = strike above spot with highest call-side GEX (calls only, not netted).
    Put wall   = strike below spot with most negative put-side GEX (puts only, not netted).
    Net GEX / gamma flip use the full combined GEX (standard market definition).

    Separating by side avoids a real wall being masked by opposing-side OI at the same strike.
    """
    nan = float("nan")

    # -- Call wall: call-side GEX only, strikes above spot ---------------------
    call_gex = (
        gex_raw[gex_raw["side"] == "call"]
        .groupby("strike")["gex"].sum()
        .reset_index()
    )
    call_above = call_gex[call_gex["strike"] > spot]
    call_wall  = (
        float(call_above.loc[call_above["gex"].idxmax(), "strike"])
        if not call_above.empty and call_above["gex"].max() > 0 else nan
    )

    # -- Put wall: put-side GEX only, strikes below spot ------------------------
    put_gex  = (
        gex_raw[gex_raw["side"] == "put"]
        .groupby("strike")["gex"].sum()
        .reset_index()
    )
    put_below = put_gex[put_gex["strike"] <= spot]
    put_wall  = (
        float(put_below.loc[put_below["gex"].idxmin(), "strike"])
        if not put_below.empty and put_below["gex"].min() < 0 else nan
    )

    # -- Net GEX + gamma flip: all sides combined -------------------------------
    net_gex    = gex_raw.groupby("strike")["gex"].sum().reset_index()
    net_gex    = net_gex.sort_values("strike").reset_index(drop=True)
    gex_net    = float(net_gex["gex"].sum())
    net_gex["_cum"] = net_gex["gex"].cumsum()
    # Gamma flip: first strike where cumsum crosses from negative to positive.
    # If cumsum never goes negative, the whole chain is in positive gamma -- no flip level.
    _neg = net_gex[net_gex["_cum"] < 0]
    _pos = net_gex[net_gex["_cum"] >= 0]
    gex_flip = float(_pos.iloc[0]["strike"]) if (not _neg.empty and not _pos.empty) else nan

    # -- Dominant expiry for each wall -----------------------------------------
    def _dominant_exp(wall_strike: float, side: str) -> str | None:
        if not math.isfinite(wall_strike):
            return None
        rows = gex_raw[(gex_raw["strike"] == wall_strike) & (gex_raw["side"] == side)]
        if rows.empty:
            return None
        idx = rows["gex"].idxmax() if side == "call" else rows["gex"].idxmin()
        return str(rows.loc[idx, "expiry"])

    def _r2(v):
        return round(v, 2) if math.isfinite(v) else nan

    return {
        "call_wall":     _r2(call_wall),
        "put_wall":      _r2(put_wall),
        "gex_net":       round(gex_net, 0),
        "gex_flip":      _r2(gex_flip),
        "call_wall_exp": _dominant_exp(call_wall, "call"),
        "put_wall_exp":  _dominant_exp(put_wall,  "put"),
    }


# -- Public API -----------------------------------------------------------------

_NAN_RESULT = {
    "call_wall":     float("nan"),
    "put_wall":      float("nan"),
    "gex_net":       float("nan"),
    "gex_flip":      float("nan"),
    "call_wall_exp": None,
    "put_wall_exp":  None,
}


def fetch_gex(ticker: str, spot: float) -> dict:
    """
    Fetch GEX walls for one ticker via yfinance.

    spot: current stock price used to classify strikes as above/below.
          In generate_suggestions.py this is row["close"] from the model's last window.

    Returns dict with keys: call_wall, put_wall, gex_net, gex_flip,
    call_wall_exp, put_wall_exp. Numeric values are NaN on failure.
    """
    if spot <= 0:
        return _NAN_RESULT.copy()

    gex_raw = _fetch_yfinance(ticker, spot)

    if gex_raw is None or gex_raw.empty:
        return _NAN_RESULT.copy()

    return _compute_walls(gex_raw, spot)


# -- Main -----------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tickers", nargs="+",
        help="Tickers to pull (default: all from ticker_manifest.parquet)",
    )
    args = parser.parse_args()

    manifest_path = _ROOT / "training_data" / "ticker_manifest.parquet"
    if args.tickers:
        tickers = args.tickers
    elif manifest_path.exists():
        tickers = pd.read_parquet(manifest_path)["ticker"].tolist()
    else:
        print("No tickers specified and ticker_manifest.parquet not found.")
        sys.exit(1)

    today   = date.today()
    records = []

    for t in tickers:
        # Use yfinance live price so walls are computed against current spot,
        # not a potentially stale close from ohlcv_master.
        try:
            spot = float(yf.Ticker(t).fast_info["lastPrice"])
        except Exception:
            print(f"  {t:8s}: could not fetch live price -- skipping")
            continue

        result           = fetch_gex(t, spot)
        result["ticker"] = t
        result["date"]   = today
        records.append(result)

        def _fv(v):
            return f"{v:.2f}" if (isinstance(v, float) and math.isfinite(v)) else "N/A"

        call_exp = result["call_wall_exp"] or "N/A"
        put_exp  = result["put_wall_exp"]  or "N/A"
        print(
            f"  {t:8s}: spot={_fv(spot):>8}  "
            f"call_wall={_fv(result['call_wall']):>8} [{call_exp}]  "
            f"put_wall={_fv(result['put_wall']):>8} [{put_exp}]  "
            f"gex_net={_fv(result['gex_net'])}"
        )

    if not records:
        print("No GEX data fetched.")
        sys.exit(1)

    df          = pd.DataFrame(records)
    df["date"]  = pd.to_datetime(df["date"]).dt.date

    if _OUT.exists():
        existing         = pd.read_parquet(_OUT)
        existing["date"] = pd.to_datetime(existing["date"]).dt.date
        df = (
            pd.concat([existing, df])
            .drop_duplicates(subset=["ticker", "date"], keep="last")
        )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_OUT, index=False)
    print(f"\nSaved {len(df)} rows -> {_OUT}")


if __name__ == "__main__":
    main()
