"""
Training script for the Fusion GNN model.

Usage
-----
python run/train.py
python run/train.py --epochs 100 --lr 3e-4 --device cuda
python run/train.py --epochs 50  --val-ratio 0.15 --top-k 15

Outputs
-------
run/checkpoints/best_model.pt  -- saved whenever val IC improves
run/train_log.txt               -- full training log (also printed to terminal)
"""

import sys
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import argparse
import random
from pathlib import Path
from datetime import date

import numpy as np
import torch
import pandas as pd

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

# -- Module path setup ----------------------------------------------------------
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "models"))
sys.path.insert(0, str(_ROOT / "stock_suggest"))
sys.path.insert(0, str(_ROOT / "extract_data"))

from fusion_gnn_model import Fusion_GNNModel, multi_task_loss


def _adv_weight(log_adv: torch.Tensor, lo: float = 0.5, hi: float = 1.5) -> torch.Tensor:
    """Liquidity importance weight for the per-sample loss.

    Percentile rank of log_adv within the batch, mapped linearly to [lo, hi]
    (most-liquid name gets hi/lo = 3x the least-liquid). Bounded, monotone, and
    scale-free -- so it behaves identically across walk-forward folds even though
    build_scaler refits adv_mean/adv_std each fold.

    Replaces softmax(log_adv) * B: exponentiating z-scored volume (z ~ +/-3) gave
    the top names ~e^6 ~ 400x the weight, so the loss was dominated by a handful
    of mega-caps and starved of gradient on the rest of the cross-section -- the
    part the ranking signal actually needs.
    """
    n = log_adv.shape[0]
    if n < 2:
        return torch.ones_like(log_adv)
    ranks = log_adv.argsort().argsort().to(log_adv.dtype)  # 0..n-1
    return lo + (hi - lo) * (ranks / (n - 1))


def _batch_to_device(batch, device):
    """Move a pre-built CPU batch tuple to device just-in-time."""
    ts, graph, node_idx, cat_in, extra, targets = batch
    return (
        ts.to(device),
        graph.to(device),
        node_idx.to(device),
        [c.to(device) for c in cat_in],
        extra.to(device),
        {k: v.to(device) for k, v in targets.items()},
    )


from dataset import (
    load_features,
    prepare_data,
    build_scaler,
    time_split,
    walk_forward_splits,
    build_batch,
    prepare_macro_lookup,
    prepare_cot_lookup,
    feature_schema,
    MODEL_CFG,
    PURGE_DAYS,
    SnapshotCache,
)
from metrics import (
    ic, hit_rate, long_only_sharpe, max_drawdown,
    icir, ic_positive_rate, decile_spread,
    direction_stats, direction_confusion, direction_calibration,
)
import build_graphs

# -- Default paths --------------------------------------------------------------
_OHLCV_PATH = _ROOT / "training_data" / "ohlcv_master.parquet"
_MANIFEST_PATH = _ROOT / "training_data" / "ticker_manifest.parquet"
_SNAPSHOT_DIR = _ROOT / "training_data" / "graph_snapshots"
_CKPT_DIR = Path(__file__).parent / "checkpoints"
_MACRO_PATH = _ROOT / "training_data" / "macro_features.parquet"
_COT_PATH   = _ROOT / "training_data" / "cot_equity.parquet"


def _make_param_groups(model, weight_decay: float) -> list[dict]:
    _no_decay_last = {"ln_w", "ln_b", "b2", "b1", "b45"}
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        last = name.rsplit(".", 1)[-1]
        if (
            param.dim() == 1
            or last.endswith("bias")
            or last in _no_decay_last
            or "embedding" in name.lower()
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class _Tee:
    """Write every print() to both the terminal and a log file."""

    def __init__(self, path: str):
        self._file = open(path, "a", encoding="utf-8")
        self._stdout = sys.__stdout__

    def write(self, data: str):
        self._stdout.write(data)
        self._file.write(data)
        # Flush every write so progress is visible live -- otherwise stdout is
        # block-buffered on Kaggle and the whole run dumps at once at the end.
        self._stdout.flush()
        self._file.flush()

    def flush(self):
        self._stdout.flush()
        self._file.flush()


def _acquire_singleton_lock():
    """Take an exclusive, OS-released lock so a second train.py can't run.

    A duplicate launch puts two processes on one GPU, halving throughput. The
    lock is held by the open file descriptor, so the OS frees it automatically
    when this process exits -- even on crash -- leaving no stale lock to clean up.
    Returns the open file handle, which the caller must keep referenced.
    """
    lock_path = Path(__file__).with_name(".train.lock")
    handle = open(lock_path, "w")
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(
            "Another train.py is already running (lock held). Exiting to avoid "
            "two processes sharing the GPU."
        )
        sys.exit(1)
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def _make_fold_scheduler(optimizer, epochs: int, warmup_ep: int, base_lr: float):
    """Per-fold warm-restart schedule: linear warmup then cosine to a small floor.

    Rebuilt each fold on the same optimizer. base_lr is preserved across folds via
    each param group's 'initial_lr' (set once when the first schedule is created),
    so every fold's cosine starts from the full LR again -- unlike a single global
    cosine, which decayed to ~0 before the recent folds trained.
    """
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup_ep, 1), eta_min=base_lr * 0.05
    )
    if warmup_ep <= 0:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_ep
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_ep]
    )


def _ensure_stock_suggest_on_path() -> bool:
    """Put the directory holding generate_suggestions.py on sys.path.

    The module-top insert of _ROOT/"stock_suggest" only works when stock_suggest
    is a sibling of the repo root. On Kaggle it is often mounted read-only under
    /kaggle/input/<dataset>/, so search there too. Returns True if found.
    """
    candidates = [_ROOT / "stock_suggest", _ROOT.parent / "stock_suggest"]
    _kaggle_in = Path("/kaggle/input")
    if _kaggle_in.exists():
        candidates += sorted(_kaggle_in.glob("*/stock_suggest"))
        candidates += sorted(_kaggle_in.glob("*/*/stock_suggest"))
    for c in candidates:
        if (c / "generate_suggestions.py").exists():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return True
    return False


def _get_snapshot_dates(snapshot_dir: Path) -> list[date]:
    paths = sorted(snapshot_dir.glob("graph_*.pkl"))
    return [date.fromisoformat(p.stem.replace("graph_", "")) for p in paths]


@torch.no_grad()
def evaluate(
    model: Fusion_GNNModel,
    val_dates: list[date],
    by_ticker,
    ticker_meta,
    snapshot_dir: Path,
    tickers: list[str],
    ts_mean: np.ndarray,
    ts_std: np.ndarray,
    adv_mean: float,
    adv_std: float,
    top_k: int,
    device: torch.device,
    snapshot_cache: dict = None,
    val_batches: list = None,
    horizon: int = 5,
    macro_lookup: dict = None,
    cot_lookup: dict = None,
) -> dict:

    model.eval()

    all_pred_ret, all_actual_ret = [], []
    all_pred_dir, all_actual_dir, all_dir_probs = [], [], []
    weekly_port_rets = []
    weekly_ics, weekly_spreads = [], []  # per-snapshot, for ICIR / long-short stats

    _source = (
        val_batches
        if val_batches is not None
        else (
            build_batch(
                d,
                by_ticker,
                ticker_meta,
                snapshot_dir,
                tickers,
                ts_mean,
                ts_std,
                adv_mean,
                adv_std,
                device=device,
                snapshot_cache=snapshot_cache,
                horizon=horizon,
                macro_lookup=macro_lookup,
                cot_lookup=cot_lookup,
            )
            for d in val_dates
        )
    )
    for batch in _source:
        if batch is None:
            continue
        if batch[0].device.type == "cpu":
            batch = _batch_to_device(batch, device)
        ts, graph, node_idx, cat_in, extra, targets = batch

        preds = model(ts, graph, node_idx, cat_in, extra)

        pred_ret = preds["ret"].cpu().numpy()
        actual_ret = targets["ret"].cpu().numpy()
        raw_ret = targets["raw_ret"].cpu().numpy()
        dir_probs = torch.softmax(preds["direction"].float(), dim=1).cpu().numpy()
        pred_dir = dir_probs.argmax(axis=1)
        actual_dir = targets["direction"].cpu().numpy()

        all_pred_ret.append(pred_ret)
        all_actual_ret.append(actual_ret)
        all_pred_dir.append(pred_dir)
        all_actual_dir.append(actual_dir)
        all_dir_probs.append(dir_probs)

        # per-snapshot ranking quality (pooling IC across weeks hides week-to-week
        # variance; ICIR / pos-rate need the per-week series)
        weekly_ics.append(ic(pred_ret, actual_ret))
        weekly_spreads.append(decile_spread(pred_ret, raw_ret))

        if len(pred_ret) >= top_k:
            top_idx = np.argsort(pred_ret)[-top_k:]
            weekly_port_rets.append(float(raw_ret[top_idx].mean()))

    model.train()

    if not all_pred_ret:
        return {
            "ic": 0.0, "hit_rate": 0.0, "sharpe": 0.0, "max_dd": 0.0,
            "icir": 0.0, "ic_pos_rate": 0.0, "decile_spread": 0.0, "ls_sharpe": 0.0,
            "dir_macro_f1": 0.0, "dir_balanced_acc": 0.0,
            "dir_down_precision": 0.0, "dir_down_recall": 0.0,
            "dir_up_precision": 0.0, "dir_up_recall": 0.0,
            "dir_brier": 0.0, "dir_ece": 0.0,
            "dir_confusion": np.zeros((3, 3), dtype=int).tolist(),
        }

    all_pred_ret = np.concatenate(all_pred_ret)
    all_actual_ret = np.concatenate(all_actual_ret)
    all_pred_dir = np.concatenate(all_pred_dir)
    all_actual_dir = np.concatenate(all_actual_dir)
    all_dir_probs = np.concatenate(all_dir_probs)
    wpr = np.array(weekly_port_rets)
    spreads = np.array(weekly_spreads, dtype=float)
    spreads = spreads[np.isfinite(spreads)]

    return {
        "ic": ic(all_pred_ret, all_actual_ret),
        "hit_rate": hit_rate(all_pred_dir, all_actual_dir),
        "sharpe": long_only_sharpe(wpr),
        "max_dd": max_drawdown(wpr),
        "icir": icir(weekly_ics),
        "ic_pos_rate": ic_positive_rate(weekly_ics),
        "decile_spread": float(spreads.mean()) if len(spreads) else 0.0,
        "ls_sharpe": long_only_sharpe(spreads),  # annualized Sharpe of the long-short spread
        **direction_stats(all_pred_dir, all_actual_dir),
        **direction_calibration(all_dir_probs, all_actual_dir),
        "dir_confusion": direction_confusion(all_pred_dir, all_actual_dir).tolist(),
    }


def _wandb_extra_metrics(vm: dict) -> dict:
    """Scalar additions for W&B (drops the confusion matrix, which is not a scalar)."""
    return {k: v for k, v in vm.items() if k != "dir_confusion" and not isinstance(v, list)}


def main() -> None:
    _lock_handle = _acquire_singleton_lock()  # noqa: F841 -- held for process lifetime

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=3e-3, help="AdamW weight decay")
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument(
        "--top-k", type=int, default=10, help="Long-only portfolio size for Sharpe"
    )
    parser.add_argument(
        "--eval-every", type=int, default=1, help="Validate every N epochs"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default="best_model.pt")
    parser.add_argument(
        "--train-start",
        type=str,
        default=None,
        help="Ignore snapshots before this date, e.g. 2021-01-01.",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default=None,
        help="Ignore snapshots after this date -- use to reserve a holdout period, e.g. 2025-11-01.",
    )
    parser.add_argument(
        "--edges",
        type=str,
        default=None,
        help="Comma-separated edge types to enable, e.g. 'same_sector,same_industry,correlation'. "
        "Overrides EDGE_CONFIG in build_graphs.py. Default: use EDGE_CONFIG as-is.",
    )
    parser.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run expanding-window walk-forward cross-validation.",
    )
    parser.add_argument(
        "--wf-min-train",
        type=int,
        default=416,
        help="Walk-forward: minimum training snapshots for the first fold (~8 years of weekly data).",
    )
    parser.add_argument(
        "--wf-step",
        type=int,
        default=52,
        help="Walk-forward: snapshots to advance per fold (~1 year).",
    )
    parser.add_argument(
        "--wf-val-window",
        type=int,
        default=52,
        help="Walk-forward: val snapshots per fold (~1 year).",
    )
    parser.add_argument(
        "--replay-k",
        type=int,
        default=80,
        help="Walk-forward: historical snapshots to replay alongside new data each fold. 0 = no replay.",
    )
    parser.add_argument(
        "--no-gnn",
        action="store_true",
        help="Disable GNN component -- train TFT-only baseline for comparison.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="hartquant-fusion-gnn",
        help="W&B project name.",
    )
    parser.add_argument(
        "--wandb-run",
        type=str,
        default=None,
        help="W&B run name. Defaults to checkpoint stem.",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging.",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable gradient checkpointing on TFT to reduce VRAM. Allows d_model=128 on 6GB GPUs at ~20%% speed cost.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile (requires Triton; not supported on Windows).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from --checkpoint if it exists.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Forward return date in trading days.",
    )
    args = parser.parse_args()

    # If --checkpoint is a bare filename (no directory), put it in _CKPT_DIR
    _ckpt = Path(args.checkpoint)
    if _ckpt.parent == Path("."):
        _ckpt = _CKPT_DIR / _ckpt
    args.checkpoint = str(_ckpt)

    # Build model config -- optionally disable GNN for baseline comparison
    model_cfg = dict(MODEL_CFG)
    if args.no_gnn:
        model_cfg["use_gnn"] = False
    if args.grad_checkpoint:
        model_cfg["use_checkpoint"] = True

    # W&B Flag
    _use_wandb = _WANDB_AVAILABLE and not args.no_wandb
    if _use_wandb:
        _run_name = args.wandb_run or Path(args.checkpoint).stem
        wandb.init(
            project=args.wandb_project,
            name=_run_name,
            config={
                "epochs": args.epochs,
                "lr": args.lr,
                "wd": args.wd,
                "top_k": args.top_k,
                "walk_forward": args.walk_forward,
                "no_gnn": args.no_gnn,
                "seed": args.seed,
                **model_cfg,
            },
            reinit=True,
        )

    # Logging
    log_path = Path(__file__).with_name("train_log.txt")
    sys.stdout = _Tee(str(log_path))

    print(f"Checkpoint: {args.checkpoint}")

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Edge config override -- must happen before Fusion_GNNModel is instantiated
    if args.edges:

        enabled = {e.strip() for e in args.edges.split(",")}
        for name in build_graphs.EDGE_CONFIG:
            build_graphs.EDGE_CONFIG[name]["enabled"] = name in enabled
        print(f"Edge override : {sorted(enabled)}")

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device : {device}")
    _amp_enabled = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=_amp_enabled)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Data
    print("Loading features ...")

    feat_df = load_features(_OHLCV_PATH)
    manifest = pd.read_parquet(_MANIFEST_PATH)
    tickers = manifest["ticker"].tolist()

    print("Preparing data structures ...")
    by_ticker, ticker_meta = prepare_data(feat_df, manifest)

    macro_lookup = None
    if _MACRO_PATH.exists():
        print(f"Loading macro features ...")
        macro_lookup = prepare_macro_lookup(pd.read_parquet(_MACRO_PATH))
    cot_lookup = prepare_cot_lookup(pd.read_parquet(_COT_PATH)) if _COT_PATH.exists() else None

    snapshot_dates = _get_snapshot_dates(_SNAPSHOT_DIR)
    if not snapshot_dates:
        raise RuntimeError(f"No snapshots found in {_SNAPSHOT_DIR}")
    if args.train_start:
        cutoff = date.fromisoformat(args.train_start)
        snapshot_dates = [d for d in snapshot_dates if d >= cutoff]
        if not snapshot_dates:
            raise RuntimeError(
                f"No snapshots on or after --train-start {args.train_start}"
            )
    if args.train_end:
        end_dt = date.fromisoformat(args.train_end)
        snapshot_dates = [d for d in snapshot_dates if d <= end_dt]
        if not snapshot_dates:
            raise RuntimeError(
                f"No snapshots on or before --train-end {args.train_end}"
            )
    print(
        f"Snapshots : {len(snapshot_dates)}  ({snapshot_dates[0]} -> {snapshot_dates[-1]})"
    )

    if args.walk_forward:
        folds = walk_forward_splits(
            snapshot_dates,
            min_train=args.wf_min_train,
            val_window=args.wf_val_window,
            step=args.wf_step,
        )
        if not folds:
            raise RuntimeError(
                "Not enough snapshots for walk-forward with current settings."
            )
        print(
            f"\nWalk-forward : {len(folds)} folds  "
            f"(min_train={args.wf_min_train}, step={args.wf_step}, val_window={args.wf_val_window})"
        )
        for i, (tr, va) in enumerate(folds):
            print(
                f"  fold {i+1}: train {tr[0]} -> {tr[-1]} ({len(tr)} snaps)  "
                f"val {va[0]} -> {va[-1]} ({len(va)} snaps)"
            )

        # Fold checkpoints go in checkpoints/<name>/wf_fold{N}.pt
        _ckpt_base = Path(args.checkpoint)
        ckpt_dir = _ckpt_base.parent / _ckpt_base.stem
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        # Pre-load all snapshots into RAM -- eliminates repeated pickle reads
        print("Pre-loading graph snapshots ...")
        _all_wf_dates = sorted({d for tr, va in folds for d in tr + va})
        snapshot_cache = SnapshotCache().preload(_all_wf_dates, _SNAPSHOT_DIR)
        print(f"  Cached {len(snapshot_cache)} snapshots on CPU.")

        # One model, one optimizer -- trained continuously across all folds
        model = Fusion_GNNModel(**model_cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters: {n_params:,}\n")
        if args.compile and hasattr(torch, "compile"):
            try:
                model = torch.compile(model)
                print("torch.compile: enabled")
            except Exception as _e:
                print(f"torch.compile: disabled ({_e})")
        optimizer = torch.optim.AdamW(_make_param_groups(model, args.wd), lr=args.lr)
        # LR schedule is rebuilt per fold (warm restart) -- see _make_fold_scheduler.
        # A single cosine over all folds decayed LR to ~0 before the recent folds
        # trained, so the most relevant data updated at near-zero LR. Each fold now
        # gets its own warmup + cosine from the full base LR.
        _warmup_ep = min(3, args.epochs // 5)

        fold_ics, fold_hits, fold_sharpes = [], [], []
        prev_train_size = 0
        seen_dates = []
        vm = {}
        _start_fold = 0

        # Resume from last completed fold if checkpoints already exist
        _existing = sorted(
            ckpt_dir.glob("wf_fold*.pt"),
            key=lambda p: int(p.stem.replace("wf_fold", "")),
        )
        if _existing:
            _last_ckpt = torch.load(
                _existing[-1], map_location=device, weights_only=False
            )
            model.load_state_dict(_last_ckpt["model_state"])
            _start_fold = _last_ckpt["fold"]
            # No scheduler fast-forward needed: each fold builds a fresh schedule.
            print(f"  Resumed : {_existing[-1].name}  (skipping folds 1-{_start_fold})")

        for i, (train_dates_fold, val_dates_fold) in enumerate(folds):
            new_dates = train_dates_fold[prev_train_size:]
            prev_train_size = len(train_dates_fold)

            # Always accumulate seen_dates so replay pool is correct on resume
            seen_dates.extend(new_dates)
            if i < _start_fold:
                continue

            if seen_dates and args.replay_k > 0:
                replay = random.sample(seen_dates, min(args.replay_k, len(seen_dates)))
                train_batch = new_dates + replay
                random.shuffle(train_batch)
            else:
                train_batch = new_dates

            ts_mean, ts_std, adv_mean, adv_std = build_scaler(
                feat_df, train_dates_fold[-1]
            )

            print(f"\n{'='*65}")
            print(
                f"  Fold {i+1}/{len(folds)}  |  new={len(new_dates)}  replay={len(train_batch)-len(new_dates)}  val={len(val_dates_fold)}"
            )
            print(f"{'='*65}")

            best_fold_ic = -np.inf
            best_fold_vm: dict = {}
            best_fold_state = None

            _cpu = torch.device("cpu")
            # Pre-build this fold's batches once on CPU. The scaler is fixed for
            # the fold, so the tensors don't change across epochs -- rebuilding
            # them every epoch repeated the pandas/tensor assembly 35x for no
            # reason. Mirrors the single-split path below.
            fold_batches = []
            for _d in train_batch:
                _b = build_batch(
                    _d,
                    by_ticker,
                    ticker_meta,
                    _SNAPSHOT_DIR,
                    tickers,
                    ts_mean,
                    ts_std,
                    adv_mean,
                    adv_std,
                    device=_cpu,
                    snapshot_cache=snapshot_cache,
                    macro_lookup=macro_lookup,
                    cot_lookup=cot_lookup,
                )
                if _b is not None:
                    fold_batches.append(_b)

            # Fresh warm-restart schedule for this fold (full base LR -> cosine floor)
            scheduler = _make_fold_scheduler(
                optimizer, args.epochs, _warmup_ep, args.lr
            )

            for epoch in range(args.epochs):
                model.train()
                total_loss = 0.0
                n_batches = 0
                # Per-task loss sums so we can see which head is (not) learning --
                # the blended total is dominated by ListMLE's large constant floor
                # and hides whether ret/direction/ic are actually improving.
                task_sums = {"ret": 0.0, "direction": 0.0, "ic": 0.0, "volatility": 0.0}
                random.shuffle(fold_batches)
                for batch in fold_batches:
                    ts, graph, node_idx, cat_in, extra, targets = _batch_to_device(
                        batch, device
                    )
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.float16,
                        enabled=_amp_enabled,
                    ):
                        preds = model(ts, graph, node_idx, cat_in, extra)
                        _adv_w = _adv_weight(targets["log_adv"])
                        loss, _parts = multi_task_loss(preds, targets, weights=_adv_w)
                    if not torch.isfinite(loss):
                        continue
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    total_loss += loss.item()
                    for _k in task_sums:
                        task_sums[_k] += _parts[_k].item()
                    n_batches += 1
                scheduler.step()

                avg_loss = total_loss / max(n_batches, 1)
                task_avg = {k: v / max(n_batches, 1) for k, v in task_sums.items()}
                if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
                    vm = evaluate(
                        model,
                        val_dates_fold,
                        by_ticker,
                        ticker_meta,
                        _SNAPSHOT_DIR,
                        tickers,
                        ts_mean,
                        ts_std,
                        adv_mean,
                        adv_std,
                        args.top_k,
                        device,
                        snapshot_cache=snapshot_cache,
                        val_batches=None,
                        horizon=args.horizon,
                        macro_lookup=macro_lookup,
                        cot_lookup=cot_lookup,
                    )
                    print(
                        f"  fold={i+1}/{len(folds)}  ep={epoch+1:3d}  loss={avg_loss:.4f}"
                        f"  IC={vm['ic']:+.3f}  hit={vm['hit_rate']:.3f}  sharpe={vm['sharpe']:.2f}"
                        f"  [ret={task_avg['ret']:.3f} dir={task_avg['direction']:.3f}"
                        f" ic={task_avg['ic']:.3f} vol={task_avg['volatility']:.3f}]"
                    )
                    print(
                        f"      ICIR={vm['icir']:+.2f} pos={vm['ic_pos_rate']:.2f}"
                        f" spread={vm['decile_spread']:+.4f} LSsharpe={vm['ls_sharpe']:.2f}"
                        f" | dirF1={vm['dir_macro_f1']:.3f} bAcc={vm['dir_balanced_acc']:.3f}"
                        f" DOWNp/r={vm['dir_down_precision']:.2f}/{vm['dir_down_recall']:.2f}"
                        f" ECE={vm['dir_ece']:.3f}"
                    )
                    if _use_wandb:
                        _global_ep = i * args.epochs + (epoch + 1)
                        wandb.log(
                            {
                                "fold": i + 1,
                                "epoch": _global_ep,
                                "train_loss": avg_loss,
                                "loss_ret": task_avg["ret"],
                                "loss_direction": task_avg["direction"],
                                "loss_ic": task_avg["ic"],
                                "loss_volatility": task_avg["volatility"],
                                "val_IC": vm["ic"],
                                "hit_rate": vm["hit_rate"],
                                "sharpe": vm["sharpe"],
                                **_wandb_extra_metrics(vm),
                            }
                        )
                    if vm["ic"] > best_fold_ic:
                        best_fold_ic = vm["ic"]
                        best_fold_vm = dict(vm)
                        best_fold_state = {
                            k: v.cpu().clone() for k, v in model.state_dict().items()
                        }

            # Restore best-IC model state so the next fold starts from the best
            # generalizing weights, not the most overfit end-of-training state.
            if best_fold_state is not None:
                model.load_state_dict(
                    {k: v.to(device) for k, v in best_fold_state.items()}
                )
            vm = best_fold_vm or vm

            fold_ics.append(vm.get("ic", 0.0))
            fold_hits.append(vm.get("hit_rate", 0.0))
            fold_sharpes.append(vm.get("sharpe", 0.0))
            print(
                f"  >> Fold {i+1} final  IC={vm.get('ic', 0):+.4f}  "
                f"hit={vm.get('hit_rate', 0):.3f}  sharpe={vm.get('sharpe', 0):.2f}  "
                f"ICIR={vm.get('icir', 0):+.2f}  spread={vm.get('decile_spread', 0):+.4f}  "
                f"dirF1={vm.get('dir_macro_f1', 0):.3f}  DOWNp={vm.get('dir_down_precision', 0):.2f}"
            )
            if _use_wandb:
                wandb.log({"fold_IC": vm.get("ic", 0.0), "fold": i + 1})

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "fold": i + 1,
                    "train_end": train_dates_fold[-1].isoformat(),
                    "model_cfg": model_cfg,
                    "horizon": args.horizon,
                    "feature_schema": feature_schema(),
                },
                ckpt_dir / f"wf_fold{i+1}.pt",
            )

            # Forward prediction: generate picks for the first unseen date of this fold.
            # Saved to forward_predictions.csv -- compare to actual returns later for
            # honest OOS evaluation (no leakage: model has never seen val_dates_fold[0]).
            if val_dates_fold:
                try:
                    if not _ensure_stock_suggest_on_path():
                        raise ModuleNotFoundError(
                            "stock_suggest/ not found (looked next to the repo and "
                            "under /kaggle/input) -- deploy it to enable forward picks"
                        )
                    from generate_suggestions import generate as _gen_suggestions

                    _fwd_date = val_dates_fold[0]
                    model.eval()
                    _fwd_result = _gen_suggestions(
                        model,
                        _fwd_date,
                        by_ticker,
                        ticker_meta,
                        manifest,
                        tickers,
                        ts_mean,
                        ts_std,
                        adv_mean,
                        adv_std,
                        args.top_k,
                        device,
                        horizon=args.horizon,
                        macro_lookup=macro_lookup,
                        cot_lookup=cot_lookup,
                        no_signals=True,
                    )
                    model.train()
                    if _fwd_result is not None:
                        _, _fwd_picks, *_ = _fwd_result
                        _fwd_picks = _fwd_picks.copy()
                        _fwd_picks["fold"] = i + 1
                        _fwd_picks["prediction_date"] = _fwd_date.isoformat()
                        _fwd_picks["train_end"] = train_dates_fold[-1].isoformat()
                        _fwd_path = ckpt_dir / "forward_predictions.csv"
                        _fwd_picks.to_csv(
                            _fwd_path,
                            mode="a",
                            header=not _fwd_path.exists(),
                            index=False,
                        )
                        print(
                            f"  >> Forward picks ({_fwd_date}, {len(_fwd_picks)} stocks) -> {_fwd_path.name}"
                        )
                except Exception as _e:
                    print(f"  >> Forward prediction skipped: {_e}")

        final_ckpt = ckpt_dir / "final.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "model_cfg": model_cfg,
                "horizon": args.horizon,
                "train_end": folds[-1][0][
                    -1
                ].isoformat(),  # last training date across all folds
                "feature_schema": feature_schema(),
            },
            final_ckpt,
        )
        print(f"\n  Final model saved -> {final_ckpt}")

        ics = np.array(fold_ics)
        mean_ic = float(ics.mean())
        std_ic = float(ics.std(ddof=1)) if len(ics) > 1 else 0.0
        icir = mean_ic / std_ic if std_ic > 0 else 0.0
        tstat = icir * np.sqrt(len(ics))

        print(f"\n{'='*65}")
        print(f"  Walk-forward summary  ({len(folds)} folds)")
        print(f"  IC per fold  : {[f'{v:+.3f}' for v in fold_ics]}")
        print(f"  Mean IC      : {mean_ic:+.4f}")
        print(f"  Std  IC      : {std_ic:.4f}")
        print(f"  ICIR         : {icir:.2f}   (target > 0.5)")
        print(f"  IC t-stat    : {tstat:.2f}   (target > 2.0 for significance)")
        print(f"  Mean hit     : {np.mean(fold_hits):.3f}")
        print(f"  Mean sharpe  : {np.mean(fold_sharpes):.2f}")
        print(f"{'='*65}")
        if _use_wandb:
            wandb.summary["wf_mean_IC"] = mean_ic
            wandb.summary["wf_ICIR"] = icir
            wandb.summary["wf_IC_tstat"] = tstat
            wandb.finish()
        return  # skip single-split training below

    train_dates, val_dates = time_split(
        snapshot_dates, val_ratio=args.val_ratio, purge_days=PURGE_DAYS
    )
    print(f"Train     : {len(train_dates)} snapshots  (last: {train_dates[-1]})")
    print(f"Purge gap : {PURGE_DAYS} days")
    print(f"Val       : {len(val_dates)} snapshots  (first: {val_dates[0]})")

    # Single-split training (default)
    print("Building scaler from training data ...")
    ts_mean, ts_std, adv_mean, adv_std = build_scaler(feat_df, train_dates[-1])

    # Pre-load all snapshots into RAM -- eliminates repeated pickle reads
    print("Pre-loading graph snapshots ...")
    snapshot_cache = SnapshotCache().preload(train_dates + val_dates, _SNAPSHOT_DIR)
    print(f"  Cached {len(snapshot_cache)} snapshots on CPU.")

    # Model
    model = Fusion_GNNModel(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}\n")
    if args.compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
            print("torch.compile: enabled")
        except Exception as _e:
            print(f"torch.compile: disabled ({_e})")

    optimizer = torch.optim.AdamW(_make_param_groups(model, args.wd), lr=args.lr)
    _warmup_ep = min(5, args.epochs // 4)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=_warmup_ep
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(args.epochs - _warmup_ep, 1)
            ),
        ],
        milestones=[_warmup_ep],
    )

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.suffix != ".pt":
        ckpt_path = ckpt_path.with_suffix(".pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_val_ic = -np.inf
    if args.resume and ckpt_path.exists():
        _ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(_ckpt["model_state"])
        if "optimizer_state" in _ckpt:
            optimizer.load_state_dict(_ckpt["optimizer_state"])
        if "scheduler_state" in _ckpt:
            scheduler.load_state_dict(_ckpt["scheduler_state"])
        if "scaler_state" in _ckpt:
            scaler.load_state_dict(_ckpt["scaler_state"])
        start_epoch = _ckpt.get("epoch", 0)
        best_val_ic = _ckpt.get("best_val_ic", -np.inf)
        print(f"Resumed from epoch {start_epoch}  (best IC so far: {best_val_ic:.4f})")

    # Pre-build all batches on CPU -- pandas ops run once; moved to device per step
    _cpu = torch.device("cpu")
    print("Pre-building training batches ...")
    _train_batches = []
    for _d in train_dates:
        _b = build_batch(
            _d,
            by_ticker,
            ticker_meta,
            _SNAPSHOT_DIR,
            tickers,
            ts_mean,
            ts_std,
            adv_mean,
            adv_std,
            device=_cpu,
            snapshot_cache=snapshot_cache,
            macro_lookup=macro_lookup,
            cot_lookup=cot_lookup,
        )
        if _b is not None:
            _train_batches.append(_b)
    print(f"  {len(_train_batches)} valid training batches.")

    print("Pre-building validation batches ...")
    _val_batches = []
    for _d in val_dates:
        _b = build_batch(
            _d,
            by_ticker,
            ticker_meta,
            _SNAPSHOT_DIR,
            tickers,
            ts_mean,
            ts_std,
            adv_mean,
            adv_std,
            device=_cpu,
            snapshot_cache=snapshot_cache,
            macro_lookup=macro_lookup,
            cot_lookup=cot_lookup,
        )
        if _b is not None:
            _val_batches.append(_b)
    print(f"  {len(_val_batches)} valid validation batches.")

    print("=" * 65)
    print(
        f"  {'Epoch':>5}  {'train_loss':>10}  {'val_IC':>7}  {'hit':>6}  {'sharpe':>7}  {'max_dd':>8}"
    )
    print("=" * 65)

    # Eval loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        random.shuffle(_train_batches)

        for batch in _train_batches:
            ts, graph, node_idx, cat_in, extra, targets = _batch_to_device(
                batch, device
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=_amp_enabled
            ):
                preds = model(ts, graph, node_idx, cat_in, extra)
                _adv_w = _adv_weight(targets["log_adv"])
                loss, _ = multi_task_loss(preds, targets, weights=_adv_w)

            if not torch.isfinite(loss):
                continue  # skip corrupted batch, don't update weights

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)

        if (epoch + 1) % args.eval_every == 0 or epoch == 0:
            vm = evaluate(
                model,
                val_dates,
                by_ticker,
                ticker_meta,
                _SNAPSHOT_DIR,
                tickers,
                ts_mean,
                ts_std,
                adv_mean,
                adv_std,
                args.top_k,
                device,
                snapshot_cache=snapshot_cache,
                val_batches=_val_batches,
                horizon=args.horizon,
                macro_lookup=macro_lookup,
                cot_lookup=cot_lookup,
            )
            print(
                f"  {epoch+1:5d}  {avg_loss:10.4f}  {vm['ic']:7.3f}  "
                f"{vm['hit_rate']:6.3f}  {vm['sharpe']:7.3f}  {vm['max_dd']:8.4f}"
            )
            print(
                f"      ICIR={vm['icir']:+.2f} pos={vm['ic_pos_rate']:.2f}"
                f" spread={vm['decile_spread']:+.4f} LSsharpe={vm['ls_sharpe']:.2f}"
                f" | dirF1={vm['dir_macro_f1']:.3f} bAcc={vm['dir_balanced_acc']:.3f}"
                f" DOWNp/r={vm['dir_down_precision']:.2f}/{vm['dir_down_recall']:.2f}"
                f" ECE={vm['dir_ece']:.3f}  cm={vm['dir_confusion']}"
            )

            if _use_wandb:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "train_loss": avg_loss,
                        "val_IC": vm["ic"],
                        "hit_rate": vm["hit_rate"],
                        "sharpe": vm["sharpe"],
                        "max_dd": vm["max_dd"],
                        **_wandb_extra_metrics(vm),
                    }
                )

            if vm["ic"] > best_val_ic:
                best_val_ic = vm["ic"]
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": scaler.state_dict(),
                        "best_val_ic": best_val_ic,
                        "val_metrics": vm,
                        "model_cfg": model_cfg,
                        "horizon": args.horizon,
                        "train_end": train_dates[-1].isoformat(),
                        "feature_schema": feature_schema(),
                    },
                    ckpt_path,
                )

                print(f" checkpoint saved (IC={best_val_ic:.4f})")

    print("=" * 65)
    print(f"  Training complete.  Best val IC = {best_val_ic:.4f}")
    print(f"  Checkpoint : {ckpt_path}")
    if _use_wandb:
        wandb.summary["best_val_IC"] = best_val_ic
        wandb.finish()


if __name__ == "__main__":
    main()
