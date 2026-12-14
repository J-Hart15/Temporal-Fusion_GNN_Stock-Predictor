"""
Run all four signal-existence tests and print a combined verdict.

    python tests/run_all.py [--rebuild]

--rebuild forces the weekly panel cache to be rebuilt from ohlcv_master.
"""

import sys

from signal_lib import load_weekly_panel
import test_univariate_ic
import test_decile_spread
import test_fama_macbeth
import test_gbm_baseline


def main() -> None:
    load_weekly_panel(force="--rebuild" in sys.argv)  # build/refresh cache once

    r1 = test_univariate_ic.run()
    print()
    r2 = test_decile_spread.run()
    print()
    r3 = test_fama_macbeth.run()
    print()
    r4 = test_gbm_baseline.run()

    # Verdict. Signal is "established" if the model-free tests agree there is
    # consistent, out-of-sample cross-sectional predictability.
    univ_ok = r1["n_significant"] >= 3 and len(r1["known_significant"]) >= 1
    gbm_ok = r4["oos_ic"] > 0.02 and r4["oos_t_nw"] > 2

    print("\n" + "#" * 88)
    print("# VERDICT")
    print("#" * 88)
    print(f"  Univariate : {r1['n_significant']}/38 features |t_NW|>2, "
          f"known factors {r1['known_significant']}  -> {'PASS' if univ_ok else 'FAIL'}")
    print(f"  Fama-MacBeth: {r3['n_significant']}/38 factors |t_NW|>2, "
          f"mean R^2 {r3['mean_r2']:.4f}")
    print(f"  Decile best : {r2['best_feature']} {r2['best_ann_net']:.1%} net ann, "
          f"monotonic={r2['monotonic']}")
    print(f"  GBM OOS     : IC {r4['oos_ic']:.4f}  ICIR {r4['oos_icir']:.2f}  "
          f"t_NW {r4['oos_t_nw']:.1f}  -> {'PASS' if gbm_ok else 'FAIL'}")
    print("-" * 88)
    if univ_ok and gbm_ok:
        print("  SIGNAL ESTABLISHED. Model-free tests find consistent OOS cross-sectional")
        print(f"  predictability (GBM ceiling IC {r4['oos_ic']:.4f}). A GNN scoring ~0.02 is")
        print("  UNDER-CAPTURING -> the leverage is in training/architecture, not features.")
    elif univ_ok or gbm_ok:
        print("  MIXED. Some signal is present but weak/inconsistent -- likely tradable only")
        print("  after costs at small size, if at all. Confirm before more model work.")
    else:
        print("  NO ROBUST SIGNAL at the weekly/5d horizon in these features. Even known")
        print("  factors are flat -> check labels/alignment first; then features. No amount")
        print("  of GNN tuning recovers signal that isn't in the inputs.")
    print("#" * 88)


if __name__ == "__main__":
    main()
