"""
Test 2 -- Decile spread (economic read).

For each feature, sort the universe into deciles every week and measure the
top-decile-minus-bottom-decile realized forward return. Reuses the model's own
decile_spread() so the number matches what training reports.

A long/short decile book is market-neutral by construction (the SPY term cancels
between the two legs), so the spread is alpha. Reported gross, net of an assumed
round-trip cost, and annualized. Also reports the 10-bucket return profile of the
single best feature to check monotonicity -- a real factor should be roughly
monotone across deciles, not just top-vs-bottom.
"""

import numpy as np
import pandas as pd

from signal_lib import (
    FEATURES, load_weekly_panel, snapshot_groups, decile_spread,
    simple_tstat, nw_tstat,
)

WEEKS_PER_YEAR = 52
COST_PER_WEEK = 0.0020  # 20 bps/week all-in assumption for the L/S book


def weekly_spreads(panel: pd.DataFrame, feature: str) -> np.ndarray:
    out = []
    for _, g in snapshot_groups(panel):
        sub = g[[feature, "y"]].dropna()
        if len(sub) >= 20:
            out.append(decile_spread(sub[feature].values, sub["y"].values, q=10))
    return np.asarray(out, dtype=float)


def decile_profile(panel: pd.DataFrame, feature: str, q: int = 10) -> np.ndarray:
    """Mean forward return per decile bucket, averaged across snapshots."""
    buckets = np.zeros(q)
    counts = np.zeros(q)
    for _, g in snapshot_groups(panel):
        sub = g[[feature, "y"]].dropna()
        if len(sub) < q * 5:
            continue
        d = pd.qcut(sub[feature].rank(method="first"), q, labels=False)
        m = sub.groupby(d)["y"].mean()
        for b in range(q):
            if b in m.index:
                buckets[b] += m[b]
                counts[b] += 1
    return np.where(counts > 0, buckets / np.maximum(counts, 1), np.nan)


def run() -> dict:
    panel = load_weekly_panel()

    stats = []
    for f in FEATURES:
        s = weekly_spreads(panel, f)
        s = s[np.isfinite(s)]
        if len(s) < 2:
            continue
        mean_w = float(s.mean())
        stats.append({
            "feature": f,
            "mean_wk": mean_w,
            "ann_gross": mean_w * WEEKS_PER_YEAR,
            "ann_net": (abs(mean_w) - COST_PER_WEEK) * np.sign(mean_w) * WEEKS_PER_YEAR,
            "t_nw": nw_tstat(s),
        })
    res = pd.DataFrame(stats).sort_values("mean_wk", key=lambda x: x.abs(),
                                          ascending=False).reset_index(drop=True)

    print("=" * 88)
    print(f"TEST 2 -- Decile spread (top 10% minus bottom 10%, market-neutral L/S, "
          f"{COST_PER_WEEK*1e4:.0f}bps/wk cost)")
    print("=" * 88)
    print(f"{'feature':<16}{'wk_spread':>12}{'ann_gross':>12}{'ann_net':>12}{'t_NW':>8}")
    print("-" * 88)
    for _, r in res.iterrows():
        star = " *" if abs(r["t_nw"]) > 2 else ""
        print(f"{r['feature']:<16}{r['mean_wk']*1e4:>10.1f}bp"
              f"{r['ann_gross']:>11.1%}{r['ann_net']:>12.1%}{r['t_nw']:>8.1f}{star}")

    best = res.iloc[0]["feature"]
    prof = decile_profile(panel, best)
    mono = np.all(np.diff(prof) >= 0) or np.all(np.diff(prof) <= 0)
    print("-" * 88)
    print(f"best feature '{best}' decile profile (D1..D10, fwd_ret bps):")
    print("  " + "  ".join(f"{p*1e4:>6.1f}" for p in prof))
    print(f"  monotonic across deciles: {'YES' if mono else 'no (top/bottom only)'}")
    return {
        "best_feature": best,
        "best_ann_gross": float(res.iloc[0]["ann_gross"]),
        "best_ann_net": float(res.iloc[0]["ann_net"]),
        "best_t_nw": float(res.iloc[0]["t_nw"]),
        "monotonic": bool(mono),
    }


if __name__ == "__main__":
    run()
