"""
Test 1 -- Univariate IC screen (no model).

For every feature, compute the cross-sectional Spearman correlation with the
market-adjusted 5-day forward return at each weekly snapshot. Aggregate the weekly
IC series into mean IC, ICIR, IC>0 rate, and t-stats (simple + Newey-West).

This is the highest information-per-hour test: if NO single feature clears |t|>2,
the multivariate signal is almost certainly weak too. If the known factors
(momentum / short-term reversal) light up, the pipeline (labels, alignment,
market-adjust) is wired correctly and any weak GNN IC is a model problem, not a
dead market.

Spearman IC == Pearson correlation on within-snapshot ranks, so all features are
scored in one ranked-corr pass per snapshot.
"""

import numpy as np
import pandas as pd

from signal_lib import (
    FEATURES, KNOWN_FACTORS, load_weekly_panel, snapshot_groups,
    icir, ic_positive_rate, simple_tstat, nw_tstat,
)


def weekly_ic_matrix(panel: pd.DataFrame) -> pd.DataFrame:
    """[n_snapshot x n_feature] matrix of per-snapshot Spearman IC vs y."""
    rows, idx = [], []
    for dt, g in snapshot_groups(panel):
        ranks = g[FEATURES + ["y"]].rank()          # Spearman = Pearson on ranks
        rows.append(ranks.corr()["y"].drop("y"))    # pairwise-complete corr
        idx.append(dt)
    return pd.DataFrame(rows, index=idx)


def run() -> dict:
    panel = load_weekly_panel()
    M = weekly_ic_matrix(panel)
    n = len(M)

    stats = []
    for f in FEATURES:
        s = M[f]
        mean_ic = float(s.mean())
        stats.append({
            "feature": f,
            "mean_ic": mean_ic,
            "icir": icir(s.values),
            "ic_pos_rate": ic_positive_rate(s.values),
            "t_simple": simple_tstat(s.values),
            "t_nw": nw_tstat(s.values),
        })
    res = pd.DataFrame(stats).sort_values("mean_ic", key=lambda x: x.abs(),
                                          ascending=False).reset_index(drop=True)

    print("=" * 88)
    print(f"TEST 1 -- Univariate IC screen   ({n} weekly snapshots, market-adjusted fwd_ret_5d)")
    print("=" * 88)
    print(f"{'feature':<16}{'mean_IC':>10}{'ICIR':>8}{'IC>0':>8}{'t':>8}{'t_NW':>8}")
    print("-" * 88)
    for _, r in res.iterrows():
        star = " *" if abs(r["t_nw"]) > 2 else ""
        print(f"{r['feature']:<16}{r['mean_ic']:>10.4f}{r['icir']:>8.2f}"
              f"{r['ic_pos_rate']:>8.2f}{r['t_simple']:>8.1f}{r['t_nw']:>8.1f}{star}")

    sig = res[res["t_nw"].abs() > 2]
    known_sig = [f for f in KNOWN_FACTORS if f in set(sig["feature"])]
    best = res.iloc[0]
    print("-" * 88)
    print(f"features with |t_NW| > 2 : {len(sig)} / {len(FEATURES)}")
    print(f"known factors significant: {known_sig if known_sig else 'NONE (pipeline red flag)'}")
    print(f"strongest feature        : {best['feature']}  "
          f"(IC={best['mean_ic']:.4f}, t_NW={best['t_nw']:.1f})")
    return {
        "n_snapshots": n,
        "n_significant": int(len(sig)),
        "known_significant": known_sig,
        "best_feature": best["feature"],
        "best_ic": float(best["mean_ic"]),
        "best_t_nw": float(best["t_nw"]),
    }


if __name__ == "__main__":
    run()
