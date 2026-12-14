"""
Optuna hyperparameter search for the Fusion GNN model.

Objective: maximize val IC on a single chronological split.
Each trial runs a short training run (--epochs-per-trial, default 30) and
returns the best val IC observed during that run.

Usage
-----
python model_run/tune.py --n-trials 50
python model_run/tune.py --n-trials 100 --epochs-per-trial 40 --train-start 2022-01-01
python model_run/tune.py --n-trials 50 --wandb-project hartquant-tune

Results are saved to model_run/checkpoints/tune_best.pt for the best trial.
"""

import sys
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import optuna
from optuna.samplers import TPESampler

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "models"))

from fusion_gnn_model import Fusion_GNNModel, multi_task_loss
from build_graphs import load_snapshot
from dataset import (
    load_features,
    prepare_data,
    build_scaler,
    time_split,
    build_batch,
    MODEL_CFG,
    PURGE_DAYS,
    SnapshotCache,
)
from metrics import ic, hit_rate, long_only_sharpe

_OHLCV_PATH = _ROOT / "training_data" / "ohlcv_master.parquet"
_MANIFEST_PATH = _ROOT / "training_data" / "ticker_manifest.parquet"
_SNAPSHOT_DIR = _ROOT / "training_data" / "graph_snapshots"
_CKPT_DIR = Path(__file__).parent / "checkpoints"


def _make_param_groups(model, weight_decay: float) -> list[dict]:
    _no_decay_last = {"ln_w", "ln_b", "b2", "b1", "b45"}
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        last = name.rsplit(".", 1)[-1]
        if (param.dim() == 1
                or last.endswith("bias")
                or last in _no_decay_last
                or "embedding" in name.lower()):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _get_snapshot_dates(snapshot_dir: Path):
    from datetime import date

    paths = sorted(snapshot_dir.glob("graph_*.pkl"))
    return [date.fromisoformat(p.stem.replace("graph_", "")) for p in paths]


@torch.no_grad()
def _eval(
    model,
    val_dates,
    by_ticker,
    ticker_meta,
    ts_mean,
    ts_std,
    adv_mean,
    adv_std,
    top_k,
    device,
    snapshot_cache=None,
):
    model.eval()
    all_pred, all_actual = [], []
    port_rets = []
    for d in val_dates:
        batch = build_batch(
            d,
            by_ticker,
            ticker_meta,
            _SNAPSHOT_DIR,
            list(ticker_meta.keys()),
            ts_mean,
            ts_std,
            adv_mean,
            adv_std,
            device=device,
            snapshot_cache=snapshot_cache,
        )
        if batch is None:
            continue
        ts, graph, node_idx, cat_in, extra, targets = batch
        preds = model(ts, graph, node_idx, cat_in, extra)
        pr = preds["ret"].cpu().numpy()
        ar = targets["ret"].cpu().numpy()
        rr = targets["raw_ret"].cpu().numpy()
        all_pred.append(pr)
        all_actual.append(ar)
        if len(pr) >= top_k:
            port_rets.append(float(rr[np.argsort(pr)[-top_k:]].mean()))
    model.train()
    if not all_pred:
        return 0.0, {}
    val_ic = ic(np.concatenate(all_pred), np.concatenate(all_actual))
    sharpe = long_only_sharpe(np.array(port_rets)) if len(port_rets) >= 2 else 0.0
    return val_ic, {"val_IC": val_ic, "sharpe": sharpe}


def _objective(
    trial: optuna.Trial,
    by_ticker,
    ticker_meta,
    feat_df,
    train_dates,
    val_dates,
    epochs_per_trial: int,
    top_k: int,
    device: torch.device,
    use_wandb: bool,
    wandb_project: str,
    snapshot_cache=None,
) -> float:
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    wd = trial.suggest_float("wd", 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.4)
    d_model = trial.suggest_categorical("d_model", [64, 128])
    num_heads = trial.suggest_categorical("num_heads", [2, 4])

    ts_mean, ts_std, adv_mean, adv_std = build_scaler(feat_df, train_dates[-1])

    cfg = dict(MODEL_CFG)
    cfg["dropout"] = dropout
    cfg["d_model"] = d_model
    cfg["num_heads"] = num_heads

    model = Fusion_GNNModel(**cfg).to(device)
    optimizer = torch.optim.AdamW(_make_param_groups(model, wd), lr=lr)
    _warmup = min(5, epochs_per_trial // 4)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=_warmup
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(epochs_per_trial - _warmup, 1)
            ),
        ],
        milestones=[_warmup],
    )

    _amp_enabled = device.type == "cuda"
    trial_scaler = torch.cuda.amp.GradScaler(enabled=_amp_enabled)
    tickers = list(ticker_meta.keys())
    best_ic = -np.inf

    # Pre-build batches once -- eliminates epochs_per_trial x len(train_dates) pandas calls
    _trial_batches = []
    for _d in train_dates:
        _b = build_batch(_d, by_ticker, ticker_meta, _SNAPSHOT_DIR, tickers,
                         ts_mean, ts_std, adv_mean, adv_std,
                         device=device, snapshot_cache=snapshot_cache)
        if _b is not None:
            _trial_batches.append(_b)

    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=f"trial-{trial.number}",
            config={
                "lr": lr,
                "wd": wd,
                "dropout": dropout,
                "d_model": d_model,
                "num_heads": num_heads,
                "epochs_per_trial": epochs_per_trial,
            },
            reinit=True,
            group="optuna",
        )

    for epoch in range(epochs_per_trial):
        model.train()
        for batch in _trial_batches:
            ts, graph, node_idx, cat_in, extra, targets = batch
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=_amp_enabled):
                preds = model(ts, graph, node_idx, cat_in, extra)
                loss, _ = multi_task_loss(preds, targets)
            trial_scaler.scale(loss).backward()
            trial_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            trial_scaler.step(optimizer)
            trial_scaler.update()
        scheduler.step()

        # Eval every 5 epochs and at the final epoch
        if (epoch + 1) % 5 == 0 or epoch == epochs_per_trial - 1:
            val_ic, metrics = _eval(
                model,
                val_dates,
                by_ticker,
                ticker_meta,
                ts_mean,
                ts_std,
                adv_mean,
                adv_std,
                top_k,
                device,
                snapshot_cache=snapshot_cache,
            )
            if use_wandb:
                wandb.log({"epoch": epoch + 1, **metrics})
            best_ic = max(best_ic, val_ic)

            # Prune clearly losing trials early
            trial.report(val_ic, epoch)
            if trial.should_prune():
                if use_wandb:
                    wandb.finish(quiet=True)
                raise optuna.TrialPruned()

    if use_wandb:
        wandb.summary["best_val_IC"] = best_ic
        wandb.finish(quiet=True)

    return best_ic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--epochs-per-trial", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--train-start", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", type=str, default="hartquant-tune")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    use_wandb = _WANDB_AVAILABLE and not args.no_wandb

    print("Loading data ...")
    feat_df = load_features(_OHLCV_PATH)
    manifest = pd.read_parquet(_MANIFEST_PATH)
    by_ticker, ticker_meta = prepare_data(feat_df, manifest)

    snapshot_dates = _get_snapshot_dates(_SNAPSHOT_DIR)
    if args.train_start:
        from datetime import date

        cutoff = date.fromisoformat(args.train_start)
        snapshot_dates = [d for d in snapshot_dates if d >= cutoff]

    train_dates, val_dates = time_split(
        snapshot_dates, val_ratio=args.val_ratio, purge_days=PURGE_DAYS
    )
    print(
        f"Train: {len(train_dates)} snaps | Val: {len(val_dates)} snaps | Device: {device}"
    )

    print("Pre-loading graph snapshots ...")
    snapshot_cache = SnapshotCache().preload(train_dates + val_dates, _SNAPSHOT_DIR)
    print(f"  Cached {len(snapshot_cache)} snapshots on CPU.")

    sampler = TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    _study_db = f"sqlite:///{_CKPT_DIR / 'tune.db'}"
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name="fusion-gnn-ic",
        storage=_study_db,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: _objective(
            trial,
            by_ticker,
            ticker_meta,
            feat_df,
            train_dates,
            val_dates,
            args.epochs_per_trial,
            args.top_k,
            device,
            use_wandb,
            args.wandb_project,
            snapshot_cache=snapshot_cache,
        ),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\nBest trial #{best.number}  IC = {best.value:.4f}")
    print("  Params:")
    for k, v in best.params.items():
        print(f"    {k}: {v}")

    # Save best params alongside a summary checkpoint placeholder
    _CKPT_DIR.mkdir(parents=True, exist_ok=True)
    import json

    results = {
        "best_ic": best.value,
        "best_params": best.params,
        "n_trials": args.n_trials,
        "epochs_per_trial": args.epochs_per_trial,
    }
    out_path = _CKPT_DIR / "tune_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved -> {out_path}")
    print("Run train.py with the best params above to train a full model.")


if __name__ == "__main__":
    main()
