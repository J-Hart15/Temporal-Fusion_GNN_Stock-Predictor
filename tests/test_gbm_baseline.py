"""
Test 4 -- Gradient-boosted baseline, walk-forward out-of-sample (the ceiling).

A HistGradientBoostingRegressor (sklearn; no lightgbm dependency) predicts the
market-adjusted 5-day forward return from the same features, evaluated strictly
out-of-sample with an expanding walk-forward window and a purge gap between train
and test so the overlapping 5-day labels can't leak.

This is the number the GNN must beat. It captures nonlinear + interaction signal a
linear Fama-MacBeth misses, so:
  - GBM OOS IC ~ 0            -> the signal is not in these features (fix data/labels)
  - GBM OOS IC >> model's IC  -> signal exists; the GNN is under-capturing it

Reports per-fold and pooled OOS IC / ICIR / t-stat and the OOS decile spread.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from signal_lib import (
    FEATURES, load_weekly_panel, decile_spread,
    icir, ic_positive_rate, simple_tstat, nw_tstat, MIN_NAMES,
)

INITIAL_FRAC = 0.50   # first half of snapshots seed the initial training window
N_FOLDS = 6           # walk-forward test blocks over the back half
PURGE_WEEKS = 1       # drop the snapshot adjacent to train end (5d label overlap)


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.05, max_iter=300,
        max_depth=6, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=42,
    )
    model.fit(train[FEATURES].astype("float32"), train["y"].astype("float32"))
    return model.predict(test[FEATURES].astype("float32"))


def run() -> dict:
    panel = load_weekly_panel()
    dates = np.array(sorted(panel["date"].unique()))
    n = len(dates)
    start = int(n * INITIAL_FRAC)
    fold_edges = np.linspace(start, n, N_FOLDS + 1, dtype=int)

    print("=" * 88)
    print(f"TEST 4 -- GBM walk-forward OOS  ({n} snapshots, {N_FOLDS} folds, "
          f"purge {PURGE_WEEKS}wk)")
    print("=" * 88)
    print(f"{'fold':<6}{'train_snaps':>12}{'test_snaps':>12}{'oos_IC':>10}{'IC>0':>8}")
    print("-" * 88)

    oos_ic, all_pred, all_y = [], [], []
    for k in range(N_FOLDS):
        te_lo, te_hi = fold_edges[k], fold_edges[k + 1]
        train_end = te_lo - PURGE_WEEKS
        if train_end <= 0 or te_lo >= te_hi:
            continue
        train_dates = set(dates[:train_end])
        test_dates = set(dates[te_lo:te_hi])
        tr = panel[panel["date"].isin(train_dates)]
        te = panel[panel["date"].isin(test_dates)]

        pred = _fit_predict(tr, te)
        te = te.assign(pred=pred)

        fold_ics = []
        for _, g in te.groupby("date"):
            if len(g) >= MIN_NAMES:
                r = g[["pred", "y"]].rank()
                fold_ics.append(float(r.corr()["y"]["pred"]))
                all_pred.append(g["pred"].values)
                all_y.append(g["y"].values)
        oos_ic.extend(fold_ics)
        fold_ics = np.asarray(fold_ics)
        print(f"{k+1:<6}{train_end:>12}{len(test_dates):>12}"
              f"{np.nanmean(fold_ics):>10.4f}{ic_positive_rate(fold_ics):>8.2f}")

    oos_ic = np.asarray(oos_ic)
    spreads = np.array([decile_spread(p, y) for p, y in zip(all_pred, all_y)])
    spreads = spreads[np.isfinite(spreads)]

    print("-" * 88)
    print(f"pooled OOS IC   : {np.nanmean(oos_ic):.4f}   "
          f"ICIR {icir(oos_ic):.2f}   IC>0 {ic_positive_rate(oos_ic):.2f}   "
          f"t {simple_tstat(oos_ic):.1f}   t_NW {nw_tstat(oos_ic):.1f}")
    print(f"OOS decile L/S  : {spreads.mean()*1e4:.1f} bp/wk  "
          f"({spreads.mean()*52:.1%} annualized gross)")
    return {
        "oos_ic": float(np.nanmean(oos_ic)),
        "oos_icir": float(icir(oos_ic)),
        "oos_t_nw": float(nw_tstat(oos_ic)),
        "oos_decile_ann": float(spreads.mean() * 52),
        "n_oos_snapshots": int(len(oos_ic)),
    }


if __name__ == "__main__":
    run()
