"""
Weekly picks log and outcome tracking.

log_picks(as_of, picks)  -- called by generate_suggestions.py after each run
update_outcomes()        -- CLI: fills actual_5d_ret once data is available

Log file: picks_log.json (project root)
"""

import json
import sys
import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_LOG_PATH = _ROOT / "stock_suggest" / "picks_log.json"
_OHLCV_PATH = _ROOT / "training_data" / "ohlcv_master.parquet"


def _load_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def _save_log(log: list[dict], path: Path) -> None:
    with open(path, "w") as f:
        json.dump(log, f, indent=2)


def log_picks(as_of: date, picks: pd.DataFrame, log_path: Path = _LOG_PATH) -> None:
    """Append this week's picks to the log. No-op if already logged for this date."""
    week_str = as_of.isoformat()
    log = _load_log(log_path)
    if any(e["week"] == week_str for e in log):
        return

    entries = []
    for _, row in picks.iterrows():
        verdict = row.get("llm_verdict")
        verdict_str = (
            str(verdict)
            if verdict and str(verdict) not in ("nan", "", "None")
            else None
        )
        entries.append(
            {
                "ticker": row["ticker"],
                "verdict": verdict_str,
                "pred_score": round(float(row["pred_score"]), 4),
                "direction": row["direction"],
                "entry": (
                    round(float(row["trade_entry"]), 2)
                    if pd.notna(row.get("trade_entry"))
                    else None
                ),
                "stop": (
                    round(float(row["trade_stop"]), 2)
                    if pd.notna(row.get("trade_stop"))
                    else None
                ),
                "target": (
                    round(float(row["trade_target"]), 2)
                    if pd.notna(row.get("trade_target"))
                    else None
                ),
                "actual_5d_ret": None,
            }
        )

    log.append({"week": week_str, "picks": entries})
    _save_log(log, log_path)
    print(f"  Logged {len(entries)} picks -> {log_path.name}")


def update_outcomes(
    ohlcv_path: Path = _OHLCV_PATH,
    log_path: Path = _LOG_PATH,
) -> None:
    """Fill actual_5d_ret for picks where outcome data is now in ohlcv_master."""
    log = _load_log(log_path)
    if not log:
        print("picks_log.json not found or empty.")
        return

    df = pd.read_parquet(ohlcv_path, columns=["ticker", "date", "fwd_ret_5d"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    lookup = (
        df.dropna(subset=["fwd_ret_5d"])
        .set_index(["ticker", "date"])["fwd_ret_5d"]
        .to_dict()
    )

    updated = 0
    for week_entry in log:
        week_date = date.fromisoformat(week_entry["week"])
        for pick in week_entry["picks"]:
            if pick["actual_5d_ret"] is not None:
                continue
            # Try up to 3 offsets to handle weekends / holidays
            for offset in range(3):
                val = lookup.get((pick["ticker"], week_date + timedelta(days=offset)))
                if val is not None:
                    pick["actual_5d_ret"] = round(float(val), 6)
                    updated += 1
                    break

    _save_log(log, log_path)
    print(f"Filled {updated} outcome(s).")
    _print_summary(log)


def _print_summary(log: list[dict]) -> None:
    for week_entry in log:
        filled = [p for p in week_entry["picks"] if p["actual_5d_ret"] is not None]
        if not filled:
            continue
        rets = [p["actual_5d_ret"] for p in filled]
        hit_rate = sum(1 for r in rets if r > 0) / len(rets)
        mean_ret = sum(rets) / len(rets)
        best_rets = [p["actual_5d_ret"] for p in filled if p.get("verdict") == "BEST"]
        best_str = (
            f"  BEST mean: {sum(best_rets)/len(best_rets):+.2%}" if best_rets else ""
        )
        print(
            f"  {week_entry['week']}: {len(filled)} picks  "
            f"hit={hit_rate:.0%}  mean={mean_ret:+.2%}{best_str}"
        )


if __name__ == "__main__":
    update_outcomes()
