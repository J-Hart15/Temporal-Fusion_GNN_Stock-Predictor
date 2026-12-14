"""
Test 3 -- Fama-MacBeth cross-sectional regression (multivariate, linear).

Each week, cross-sectionally z-score the features and regress the market-adjusted
forward return on them jointly. Collect the per-week coefficient vector; the
average coefficient and its Newey-West t-stat are the classic factor-premium test.
With standardized features, a coefficient reads as "expected 5-day alpha per 1 sigma
of the feature, holding the others fixed." Also reports the mean cross-sectional R^2
-- how much of the weekly return dispersion the linear factor model spans.
"""

import numpy as np
import pandas as pd

from signal_lib import FEATURES, load_weekly_panel, snapshot_groups, nw_tstat


def weekly_coefficients(panel: pd.DataFrame):
    """Per-snapshot OLS coefficients (features z-scored within the snapshot)."""
    coefs, r2s, idx = [], [], []
    for dt, g in snapshot_groups(panel):
        X = g[FEATURES].astype("float64")
        mu, sd = X.mean(), X.std(ddof=0)
        Z = ((X - mu) / (sd + 1e-9)).clip(-5, 5).fillna(0.0).values
        y = g["y"].astype("float64").values
        A = np.column_stack([np.ones(len(y)), Z])   # intercept + factors
        # rcond truncates near-collinear directions (macd_hist = macd - macd_signal;
        # mom_21d ~ ret_21d) to the stable minimum-norm solution instead of returning
        # huge offsetting coefficients.
        beta, *_ = np.linalg.lstsq(A, y, rcond=1e-3)
        yhat = A @ beta
        ss_res = float(((y - yhat) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        coefs.append(beta[1:])                        # drop intercept
        r2s.append(1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan)
        idx.append(dt)
    return pd.DataFrame(coefs, columns=FEATURES, index=idx), np.asarray(r2s)


def run() -> dict:
    panel = load_weekly_panel()
    C, r2 = weekly_coefficients(panel)
    n = len(C)

    stats = []
    for f in FEATURES:
        s = C[f]
        stats.append({
            "feature": f,
            "mean_coef_bp": float(s.mean()) * 1e4,   # bps of 5d alpha per 1 sigma
            "t_nw": nw_tstat(s),
        })
    res = pd.DataFrame(stats).sort_values("t_nw", key=lambda x: x.abs(),
                                          ascending=False).reset_index(drop=True)

    print("=" * 88)
    print(f"TEST 3 -- Fama-MacBeth ({n} weekly cross-sectional regressions, features z-scored)")
    print("=" * 88)
    print(f"{'feature':<16}{'coef(bp/sigma)':>18}{'t_NW':>10}")
    print("-" * 88)
    for _, r in res.iterrows():
        star = " *" if abs(r["t_nw"]) > 2 else ""
        print(f"{r['feature']:<16}{r['mean_coef_bp']:>16.2f}bp{r['t_nw']:>10.1f}{star}")

    sig = res[res["t_nw"].abs() > 2]
    print("-" * 88)
    print(f"factors with |t_NW| > 2 : {len(sig)} / {len(FEATURES)}")
    print(f"mean cross-sectional R^2: {np.nanmean(r2):.4f}  "
          f"(fraction of weekly return dispersion the linear model spans)")
    return {
        "n_snapshots": n,
        "n_significant": int(len(sig)),
        "mean_r2": float(np.nanmean(r2)),
        "significant_factors": sig["feature"].tolist(),
    }


if __name__ == "__main__":
    run()
