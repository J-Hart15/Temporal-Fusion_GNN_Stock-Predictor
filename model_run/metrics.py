"""
Evaluation metrics for the Fusion GNN model.

IC and hit_rate use TorchMetrics functional API internally.
All functions accept numpy arrays and return float scalars.
"""

import numpy as np
import torch
import torchmetrics.functional.regression as tmr
import torchmetrics.functional.classification as tmc


def ic(pred: np.ndarray, actual: np.ndarray) -> float:
    """Information coefficient: Spearman correlation between predicted and actual returns."""
    if len(pred) < 2:
        return 0.0
    p = torch.tensor(pred, dtype=torch.float32)
    a = torch.tensor(actual, dtype=torch.float32)
    r = tmr.spearman_corrcoef(p, a)
    v = float(r)
    return v if np.isfinite(v) else 0.0


def hit_rate(pred_dir: np.ndarray, actual_dir: np.ndarray) -> float:
    """Fraction of correctly predicted directions (0=down, 1=flat, 2=up)."""
    if len(pred_dir) == 0:
        return 0.0
    p = torch.tensor(pred_dir, dtype=torch.long)
    a = torch.tensor(actual_dir, dtype=torch.long)
    return float(tmc.multiclass_accuracy(p, a, num_classes=3, average="micro"))


def long_only_sharpe(weekly_rets: np.ndarray) -> float:
    """Annualized Sharpe of a weekly-rebalanced long-only portfolio."""
    if len(weekly_rets) < 2:
        return 0.0
    mu = float(np.mean(weekly_rets))
    sigma = float(np.std(weekly_rets, ddof=1))
    return mu / sigma * np.sqrt(52) if sigma > 0 else 0.0


def icir(weekly_ics: np.ndarray) -> float:
    """Information ratio of IC: mean(weekly IC) / std(weekly IC).

    Judges signal *consistency*, not magnitude -- a decent mean IC with high
    week-to-week variance (ICIR ~ 0) will not trade. Non-finite weeks dropped.
    """
    a = np.asarray(weekly_ics, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return 0.0
    mu, sigma = float(a.mean()), float(a.std(ddof=1))
    return mu / sigma if sigma > 0 else 0.0


def ic_positive_rate(weekly_ics: np.ndarray) -> float:
    """Fraction of snapshots with IC > 0 -- how often the rank points the right way."""
    a = np.asarray(weekly_ics, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    return float((a > 0).mean())


def decile_spread(pred: np.ndarray, raw_ret: np.ndarray, q: int = 10) -> float:
    """Top-quantile minus bottom-quantile mean raw return for one snapshot.

    Ranks names by predicted score, longs the top 1/q and shorts the bottom 1/q,
    and returns the realized spread -- the economically meaningful read on whether
    the ranking monetizes. NaN when there are fewer than `q` names to form quantiles.
    """
    n = len(pred)
    k = n // q
    if k == 0:
        return float("nan")
    order = np.argsort(pred)
    top = float(np.mean(raw_ret[order[-k:]]))
    bottom = float(np.mean(raw_ret[order[:k]]))
    return top - bottom


def direction_stats(pred_dir: np.ndarray, actual_dir: np.ndarray) -> dict:
    """Imbalance-robust direction metrics for {0=down, 1=flat, 2=up}.

    Macro-F1 and balanced accuracy weight all three classes equally (immune to the
    up-heavy label mix); per-class precision/recall expose whether DOWN/short calls
    are actually right, which micro-accuracy hides.
    """
    if len(pred_dir) == 0:
        return {
            "dir_macro_f1": 0.0, "dir_balanced_acc": 0.0,
            "dir_down_precision": 0.0, "dir_down_recall": 0.0,
            "dir_up_precision": 0.0, "dir_up_recall": 0.0,
        }
    p = torch.tensor(pred_dir, dtype=torch.long)
    a = torch.tensor(actual_dir, dtype=torch.long)
    prec = tmc.multiclass_precision(p, a, num_classes=3, average=None)
    rec = tmc.multiclass_recall(p, a, num_classes=3, average=None)
    return {
        "dir_macro_f1": float(tmc.multiclass_f1_score(p, a, num_classes=3, average="macro")),
        "dir_balanced_acc": float(tmc.multiclass_accuracy(p, a, num_classes=3, average="macro")),
        "dir_down_precision": float(prec[0]),  # when it says short, how often price fell
        "dir_down_recall": float(rec[0]),
        "dir_up_precision": float(prec[2]),
        "dir_up_recall": float(rec[2]),
    }


def direction_confusion(pred_dir: np.ndarray, actual_dir: np.ndarray) -> np.ndarray:
    """3x3 confusion matrix (rows = true {down,flat,up}, cols = predicted)."""
    if len(pred_dir) == 0:
        return np.zeros((3, 3), dtype=int)
    p = torch.tensor(pred_dir, dtype=torch.long)
    a = torch.tensor(actual_dir, dtype=torch.long)
    return tmc.multiclass_confusion_matrix(p, a, num_classes=3).numpy()


def direction_calibration(probs: np.ndarray, actual_dir: np.ndarray, n_bins: int = 10) -> dict:
    """Brier score and ECE for the direction head, which feeds LLM position sizing.

    Brier = mean squared error of the full softmax vs the one-hot label (lower better).
    ECE = expected calibration error on the predicted-class confidence (how far the
    "75% UP" claims are from a 75% realized hit rate).
    """
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(actual_dir, dtype=int)
    if len(y) == 0:
        return {"dir_brier": 0.0, "dir_ece": 0.0}
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    brier = float(((probs - onehot) ** 2).sum(axis=1).mean())
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            ece += abs(correct[m].mean() - conf[m].mean()) * m.sum()
    return {"dir_brier": brier, "dir_ece": float(ece / len(y))}


def max_drawdown(weekly_rets: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (negative value, closer to 0 is better)."""
    if len(weekly_rets) == 0:
        return 0.0
    cum = np.cumprod(1.0 + weekly_rets)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return float(dd.min())
