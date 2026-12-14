"""Out-of-sample evaluation for the README Results table.

Each walk-forward fold checkpoint is scored only on snapshots after its own train_end
(up to the next fold's train_end); final.pt is scored on everything after its train_end.
The stitched windows form one out-of-sample record, summarized at the end.

    python scripts/run_oos_eval.py                       # best_model_5d_v7_wf
    python scripts/run_oos_eval.py --run best_model_5d_v6_wf
    python scripts/run_oos_eval.py --skip-baselines

Writes oos_results.log in the repo root.
"""

import argparse
import math
import re
import statistics
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "model_run" / "checkpoints"


def train_ends(run_dir: Path) -> tuple[list[tuple[int, str]], str]:
    import torch

    def end(p):
        return torch.load(p, map_location="cpu", weights_only=False)["train_end"]

    folds = sorted(
        (int(re.sub(r"\D", "", p.stem)), end(p)) for p in run_dir.glob("wf_fold*.pt")
    )
    return folds, end(run_dir / "final.pt")


def next_day(d: str) -> str:
    return (date.fromisoformat(d) + timedelta(days=1)).isoformat()


def summarize(text: str) -> dict:
    """Pool the 'Snapshots' / 'Mean IC' / 'Hit Rate' blocks printed by backtest.py."""
    blocks = re.findall(
        r"Snapshots\s*:\s*(\d+)\s*\n\s*Mean IC\s*:\s*([+-]?\d+\.\d+)\s*\n\s*Hit Rate\s*:\s*(\d+\.\d+)",
        text,
    )
    n = [int(b[0]) for b in blocks]
    ic = [float(b[1]) for b in blocks]
    hit = [float(b[2]) for b in blocks]
    weeks = sum(n)
    out = {
        "periods": len(ic),
        "weeks": weeks,
        "pooled_ic": sum(a * w for a, w in zip(ic, n)) / weeks,
        "pooled_hit": sum(a * w for a, w in zip(hit, n)) / weeks,
        "positive": sum(a > 0 for a in ic),
    }
    if len(ic) >= 2:
        icir = statistics.mean(ic) / statistics.stdev(ic)
        out.update(icir=icir, t=icir * math.sqrt(len(ic)))
    return out


def run(cmd: list[str], header: str, log) -> str:
    print(header)
    log.write(header + "\n")
    proc = subprocess.run(
        [sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True
    )
    out = proc.stdout + proc.stderr
    print(out)
    log.write(out + "\n")
    log.flush()
    if proc.returncode:
        sys.exit(f"Failed ({proc.returncode}): {' '.join(cmd)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="best_model_5d_v7_wf")
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    folds, final_end = train_ends(CKPT_DIR / args.run)
    if len(folds) < 2:
        sys.exit(f"Need at least 2 wf_fold*.pt checkpoints in {CKPT_DIR / args.run}")

    gnn_out = []
    with open(ROOT / "oos_results.log", "w", encoding="utf-8") as log:
        log.write(f"OOS eval for {args.run}  ({date.today()})\n")
        log.write(f"train_end per checkpoint: {dict(folds)} final={final_end}\n")

        # 1. each fold model on the weeks between its train_end and the next fold's
        for (k, end), (_, nxt) in zip(folds, folds[1:]):
            start = next_day(end)
            gnn_out.append(run(
                ["model_run/backtest.py", "--checkpoint", f"{args.run}/wf_fold{k}.pt",
                 "--start", start, "--end", nxt],
                f"\n===== FOLD {k}  OOS {start} -> {nxt} =====", log))

        # 2. final.pt on everything after its train_end (+ rolling 13-week ICIR)
        start = next_day(final_end)
        gnn_out.append(run(
            ["model_run/backtest.py", "--checkpoint", f"{args.run}/final.pt",
             "--start", start, "--walk-forward"],
            f"\n===== FINAL  OOS {start} -> latest =====", log))

        # 3. model-free baselines (GBM walk-forward OOS IC is the bar to beat)
        if not args.skip_baselines:
            run(["tests/run_all.py"], "\n===== MODEL-FREE BASELINES =====", log)

        s = summarize("\n".join(gnn_out))
        lines = [
            "\n===== STITCHED OUT-OF-SAMPLE SUMMARY (GNN) =====",
            f"  periods          : {s['periods']}  ({s['positive']} with IC > 0)",
            f"  weeks            : {s['weeks']}",
            f"  pooled mean IC   : {s['pooled_ic']:+.4f}",
            f"  pooled hit rate  : {s['pooled_hit']:.3f}",
        ]
        if "icir" in s:
            lines.append(f"  ICIR across periods: {s['icir']:.2f}  (t = {s['t']:.2f}, n = {s['periods']})")
        summary = "\n".join(lines)
        print(summary)
        log.write(summary + "\n")
    print(f"\nDone -> {ROOT / 'oos_results.log'}")


def _selftest():
    sample = (
        "  Snapshots        : 52\n  Mean IC          : +0.0190\n  Hit Rate         : 0.508\n"
        "  Snapshots        : 102\n  Mean IC          : -0.0100\n  Hit Rate         : 0.400\n"
    )
    s = summarize(sample)
    assert s["periods"] == 2 and s["weeks"] == 154 and s["positive"] == 1
    assert abs(s["pooled_ic"] - (0.019 * 52 - 0.01 * 102) / 154) < 1e-12
    assert abs(s["pooled_hit"] - (0.508 * 52 + 0.4 * 102) / 154) < 1e-12
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        _selftest()
    else:
        main()
