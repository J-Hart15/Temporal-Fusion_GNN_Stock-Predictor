"""
Inspect learned weights in a trained Fusion GNN checkpoint.

Sections
--------
Static (no data required):
  1  SectorFiLM gamma/beta  -- per-sector scale/shift learned on TFT context
  2  cont_proj norms     -- L2 norm per extra_cont column -> feature importance proxy
  3  Head weight norms   -- which d_model dims drive ret vs direction predictions

Data-driven (pass --batch to activate):
  4  Temporal VSN        -- mean selection weight over each of the 30 TS features
  5  Temporal attention  -- which lag steps the model attends to most
  6  COT/regime sensitivity -- signed input gradient: did the model learn the COT
                            signal as contrarian (fade crowding) or momentum?

Usage
-----
python model_run/inspect_weights.py --checkpoint checkpoints/best_model_v6/final.pt
python model_run/inspect_weights.py --checkpoint checkpoints/best_model_v6/final.pt --batch
"""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(ROOT / "model_run"))

from fusion_gnn_model import Fusion_GNNModel
from dataset import (
    TS_FEATURES,
    ExtraContBuilder,
    MODEL_CFG,
)
from build_graphs import _SECTOR_MAP

# -------------------------------------------------------------------------
# Labels for the extra_cont dims (positions after the 32 GNN dims).
# Sourced from ExtraContBuilder.LAYOUT so it can never drift from the model input.
# -------------------------------------------------------------------------
_EXTRA_LABELS = list(ExtraContBuilder.LAYOUT)

_ID_TO_SECTOR = {v: k for k, v in _SECTOR_MAP.items()}


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------


def _bar(val: float, max_val: float, width: int = 28) -> str:
    if max_val <= 0:
        return "." * width
    filled = int(round(val / max_val * width))
    return "#" * filled + "." * (width - filled)


def _hdr(title: str) -> None:
    print("\n" + "=" * 62)
    print(f"  {title}")
    print("=" * 62)


def load_model(ckpt_path: Path) -> tuple[Fusion_GNNModel, dict]:
    from dataset import load_model as _load_model

    model, ckpt = _load_model(ckpt_path, "cpu", "inspect_weights")
    model.eval()
    return model, ckpt.get("model_cfg", MODEL_CFG)


# -------------------------------------------------------------------------
# Section 1 -- SectorFiLM gamma / beta
# -------------------------------------------------------------------------


def section_film(model: Fusion_GNNModel, d_model: int) -> None:
    _hdr("1. SectorFiLM  gamma = scale,  beta = shift applied to TFT context")

    W = model.film.embed.weight.detach()  # [n_sectors, 2*d_model]
    gamma = W[:, :d_model]  # [n_sectors, d_model]
    beta = W[:, d_model:]
    g_mag = gamma.abs().mean(dim=1)  # mean |gamma| per sector
    b_mag = beta.abs().mean(dim=1)
    max_g = g_mag.max().item()

    if max_g < 1e-6:
        print("\n  [NOTE] All gamma/beta are zero -- this checkpoint predates SectorFiLM")
        print("         (film.embed.weight was missing; layer loaded as identity).")
        print("         Retrain with v6 to get meaningful sector weights.")
        return

    print(f"\n  {'Sector':<25} {'|gamma| mean':>12}  {'bar':<28}  {'|beta| mean':>11}")
    print(f"  {'-'*25} {'-'*9}  {'-'*28}  {'-'*9}")
    for idx in g_mag.argsort(descending=True):
        name = _ID_TO_SECTOR.get(idx.item(), f"sector_{idx.item()}")
        print(
            f"  {name:<25} {g_mag[idx].item():>9.4f}  "
            f"{_bar(g_mag[idx].item(), max_g):<28}  {b_mag[idx].item():>9.4f}"
        )

    top = g_mag.argmax().item()
    bot = g_mag.argmin().item()
    print(
        f"\n  Largest  |gamma| -> {_ID_TO_SECTOR.get(top, top)}  ({g_mag[top]:.4f})  "
        f"-- model learned strongest sector-specific weighting here"
    )
    print(
        f"  Smallest |gamma| -> {_ID_TO_SECTOR.get(bot, bot)}  ({g_mag[bot]:.4f})  "
        f"-- closest to identity transform"
    )


# -------------------------------------------------------------------------
# Section 2 -- cont_proj column L2 norms
# -------------------------------------------------------------------------


def section_cont_proj(model: Fusion_GNNModel, gnn_out: int) -> None:
    _hdr("2. cont_proj column L2 norms  (proxy: which static dims matter most)")

    W = model.static_encoder.cont_proj.weight.detach()  # [d_model, cont_dim]
    col_norms = W.norm(dim=0)  # [cont_dim]
    gnn_n = col_norms[:gnn_out]
    extra_n = col_norms[gnn_out:]
    labels = _EXTRA_LABELS[: len(extra_n)]
    max_norm = col_norms.max().item()

    print(f"\n  GNN embedding block  ({gnn_out} dims)")
    print(
        f"    mean={gnn_n.mean():.4f}  min={gnn_n.min():.4f}  "
        f"max={gnn_n.max():.4f}  std={gnn_n.std():.4f}"
    )
    print(f"    (individual GNN dims don't have semantic labels)")

    print(f"\n  Extra continuous block  ({len(extra_n)} dims)")
    print(f"  {'Feature':<22} {'norm':>8}  {'bar'}")
    print(f"  {'-'*22} {'-'*8}  {'-'*28}")
    for i in extra_n.argsort(descending=True):
        nm = labels[i] if i < len(labels) else f"extra[{i}]"
        print(
            f"  {nm:<22} {extra_n[i].item():>8.4f}  {_bar(extra_n[i].item(), max_norm)}"
        )


# -------------------------------------------------------------------------
# Section 3 -- PredictionHead output weight norms
# -------------------------------------------------------------------------


def section_head(model: Fusion_GNNModel, d_model: int) -> None:
    _hdr("3. PredictionHead  (which d_model dims drive each output)")

    ret_w = model.head.ret.weight.detach().squeeze(0)  # [d_model]
    dir_w = model.head.direction.weight.detach()  # [3, d_model]
    vol_w = model.head.vol.weight.detach().squeeze(0)  # [d_model]

    # Per-dimension contribution to each head
    ret_abs = ret_w.abs()
    dir_abs = dir_w.abs().mean(dim=0)  # mean across 3 classes
    vol_abs = vol_w.abs()
    max_val = max(ret_abs.max().item(), dir_abs.max().item(), vol_abs.max().item())

    print(f"\n  Showing top-10 d_model dimensions by |weight| for each output head.")
    print(
        f"  (A dimension appearing in both ret and direction suggests a shared signal.)\n"
    )

    for label, vec in [
        ("ret", ret_abs),
        ("direction (mean)", dir_abs),
        ("volatility", vol_abs),
    ]:
        top10 = vec.argsort(descending=True)[:10]
        vals = [f"d{i}={vec[i]:.3f}" for i in top10]
        print(f"  {label:<20}  {', '.join(vals)}")

    # Overlap: dims in top-20 for both ret and direction
    top20_ret = set(ret_abs.argsort(descending=True)[:20].tolist())
    top20_dir = set(dir_abs.argsort(descending=True)[:20].tolist())
    overlap = sorted(top20_ret & top20_dir)
    print(f"\n  Dims in top-20 for both ret AND direction: {overlap}")


# -------------------------------------------------------------------------
# Section 4 -- Temporal VSN selection weights  (forward hook)
# -------------------------------------------------------------------------


def section_temporal_vsn(model: Fusion_GNNModel, batch: dict) -> None:
    _hdr("4. Temporal VSN  (mean selection weight over batch x time)")

    captured = []

    def _hook(module, inp, out):
        # _VariableSelectionNetwork returns (combined, weights)
        # weights shape: [B, T, num_vars] for temporal VSN
        captured.append(out[1].detach().cpu())

    handle = model.temporal_fusion.temporal_vsn.register_forward_hook(_hook)
    with torch.no_grad():
        model(
            batch["ts"],
            batch["graph"],
            batch["node_idx"],
            batch["cat_inputs"],
            batch["extra_cont"],
        )
    handle.remove()

    w = torch.cat(captured, dim=0).mean(dim=(0, 1))  # [30]
    max_w = w.max().item()

    print(f"\n  {'Feature':<22} {'weight':>8}  {'bar'}")
    print(f"  {'-'*22} {'-'*8}  {'-'*28}")
    for i in w.argsort(descending=True):
        nm = TS_FEATURES[i] if i < len(TS_FEATURES) else f"ts[{i}]"
        print(f"  {nm:<22} {w[i].item():>8.4f}  {_bar(w[i].item(), max_w)}")

    # Feature group summary
    groups = {
        "returns  (ret_1/3/5/10/21d)": list(range(0, 5)),
        "trend    (sma, sma_spread)": list(range(5, 8)),
        "momentum (mom_10/21d)": list(range(8, 10)),
        "volatility (vol_20/60, ratio)": list(range(10, 13)),
        "volume  (rel_vol, spike)": list(range(13, 15)),
        "breakout (hi20d, range_pos)": list(range(15, 17)),
        "indicators (atr,rsi,macd,bb)": list(range(17, 25)),
        "calendar (dow_sin/cos,month_sin/cos,me)": list(range(25, 30)),
    }
    print("\n  Group summary:")
    max_g = max(w[idxs].mean().item() for idxs in groups.values())
    for grp_name, idxs in groups.items():
        grp_w = w[idxs].mean().item()
        print(f"    {grp_name:<40} {grp_w:.4f}  {_bar(grp_w, max_g)}")


# -------------------------------------------------------------------------
# Section 5 -- Temporal attention weights  (forward hook)
# -------------------------------------------------------------------------


def section_attention(model: Fusion_GNNModel, batch: dict) -> None:
    _hdr("5. Temporal attention  (final step attending back, mean over batch)")

    captured = []

    def _hook(module, inp, out):
        # Temporal_Fusion returns (context [B,d], attn_w [B,T,T])
        captured.append(out[1].detach().cpu())

    handle = model.temporal_fusion.register_forward_hook(_hook)
    with torch.no_grad():
        model(
            batch["ts"],
            batch["graph"],
            batch["node_idx"],
            batch["cat_inputs"],
            batch["extra_cont"],
        )
    handle.remove()

    attn = torch.cat(captured, dim=0).mean(dim=0)  # [T, T]
    last_row = attn[-1]  # [T] -- last step attending back
    T = last_row.shape[0]

    # Bucket by lag
    buckets = [
        ("last 5d   (t-4 -> t)", last_row[-5:].mean().item()),
        ("last 10d  (t-9 -> t-5)", last_row[-10:-5].mean().item()),
        ("last 21d  (t-20 -> t-10)", last_row[-21:-10].mean().item()),
        ("older     (t-60 -> t-21)", last_row[:-21].mean().item()),
    ]
    max_b = max(v for _, v in buckets)

    print(f"\n  Lag bucket attention (T={T}):")
    for label, val in buckets:
        print(f"    {label:<35} {val:.4f}  {_bar(val, max_b)}")

    top3 = last_row.argsort(descending=True)[:5]
    print(f"\n  Top-5 attended positions (0=oldest, {T-1}=most recent):")
    for pos in top3:
        lag = T - 1 - pos.item()
        print(
            f"    pos {pos.item():>3d}  (t-{lag:<3})  weight={last_row[pos].item():.4f}"
        )


# -------------------------------------------------------------------------
# Section 6 -- COT / regime input sensitivity  (signed input gradient)
# -------------------------------------------------------------------------


def section_cot_sensitivity(model: Fusion_GNNModel, batch: dict) -> None:
    _hdr("6. COT / regime sensitivity  (signed d(pred)/d(feature), mean over batch)")

    extra = batch["extra_cont"].clone().detach().requires_grad_(True)
    preds = model(
        batch["ts"], batch["graph"], batch["node_idx"], batch["cat_inputs"], extra
    )
    # Mean signed input gradient: how a marginal bump in each feature moves the
    # predicted return and the P(up) logit, averaged across the cross-section. Sign
    # is what the COT question is about -- norm (section 2) only gives magnitude.
    g_ret = torch.autograd.grad(preds["ret"].sum(), extra, retain_graph=True)[0].mean(0)
    g_up = torch.autograd.grad(preds["direction"][:, 2].sum(), extra)[0].mean(0)

    labels = _EXTRA_LABELS[: extra.shape[1]]
    focus = [
        f
        for f in (
            "sector_cot_z", "sector_cot_extreme",
            "cot_sp500_z", "cot_sp500_chg",
            "vix_z", "yield_curve", "rate_regime", "risk_on",
        )
        if f in labels
    ]
    if not focus:
        print("\n  [NOTE] This checkpoint has no COT/regime features in extra_cont")
        print("         (predates them). Retrain to populate this section.")
        return

    print(f"\n  {'Feature':<20} {'d ret':>10}  {'d P(up)':>10}   read")
    print(f"  {'-'*20} {'-'*10}  {'-'*10}")
    for f in focus:
        i = labels.index(f)
        gr = g_ret[i].item()
        read = ""
        if f.startswith("sector_cot") or f.startswith("cot_"):
            read = "contrarian" if gr < 0 else "momentum"
        print(f"  {f:<20} {gr:>+10.4f}  {g_up[i].item():>+10.4f}   {read}")

    print("\n  Read: for positioning features, d(ret)<0 = the model fades crowding")
    print("        (contrarian), d(ret)>0 = it rides positioning (momentum).")
    print("  Caveat: local sensitivity on THIS snapshot, not a global coefficient.")


# -------------------------------------------------------------------------
# Batch loader  (for --batch mode)
# -------------------------------------------------------------------------


def _load_latest_batch(cfg: dict, date_override: str | None = None) -> dict | None:
    try:
        import pandas as pd
        from datetime import date as date_cls
        from dataset import (
            load_features,
            prepare_data,
            build_scaler,
            build_batch,
            SnapshotCache,
            prepare_macro_lookup,
            prepare_cot_lookup,
        )

        data_dir = ROOT / "training_data"
        snap_dir = data_dir / "graph_snapshots"
        ohlcv_path = data_dir / "ohlcv_master.parquet"
        mfst_path = data_dir / "ticker_manifest.parquet"

        for p in (ohlcv_path, mfst_path, snap_dir):
            if not p.exists():
                print(f"  [--batch] Not found: {p}")
                return None

        snaps = sorted(snap_dir.glob("*.pkl"))
        if not snaps:
            print("  [--batch] No snapshot .pkl files found.")
            return None

        if date_override:
            as_of = date_cls.fromisoformat(date_override)
        else:
            # Default: 30 snaps before latest so fwd_ret_5d is already populated
            snap = snaps[max(0, len(snaps) - 30)]
            stem = snap.stem
            as_of = date_cls.fromisoformat(stem.split("_", 1)[-1] if "_" in stem else stem)
        print(f"  [--batch] Loading snapshot {as_of}  ({len(snaps)} total available)")

        manifest = pd.read_parquet(mfst_path)
        feat_df = load_features(ohlcv_path)
        by_ticker, ticker_meta = prepare_data(feat_df, manifest)
        ts_mean, ts_std, adv_mean, adv_std = build_scaler(feat_df, as_of)

        snap_cache = SnapshotCache().preload([as_of], snap_dir)
        tickers = list(ticker_meta.keys())

        # Optional signal lookups
        macro_lookup, cot_lookup = None, None
        macro_path = data_dir / "macro_features.parquet"
        cot_path = data_dir / "cot_equity.parquet"
        if macro_path.exists():
            macro_lookup = prepare_macro_lookup(pd.read_parquet(macro_path))
        if cot_path.exists():
            cot_lookup = prepare_cot_lookup(pd.read_parquet(cot_path))

        result = build_batch(
            as_of,
            by_ticker,
            ticker_meta,
            snapshot_dir=snap_dir,
            tickers=tickers,
            ts_mean=ts_mean,
            ts_std=ts_std,
            adv_mean=adv_mean,
            adv_std=adv_std,
            snapshot_cache=snap_cache,
            macro_lookup=macro_lookup,
            cot_lookup=cot_lookup,
            device=torch.device("cpu"),
        )
        if result is None:
            print("  [--batch] build_batch returned None.")
            return None

        ts, graph, node_idx, cat_inputs, extra_cont, _ = result

        # Trim extra_cont if checkpoint was trained with fewer dims
        expected_extra = cfg.get("cont_input_dim", 51) - cfg.get("gnn_out_dim", 32)
        if extra_cont.shape[1] > expected_extra:
            extra_cont = extra_cont[:, :expected_extra]

        print(
            f"  [--batch] Batch: {ts.shape[0]} stocks  ts={tuple(ts.shape)}  extra={tuple(extra_cont.shape)}"
        )
        return {
            "ts": ts,
            "graph": graph,
            "node_idx": node_idx,
            "cat_inputs": cat_inputs,
            "extra_cont": extra_cont,
        }

    except Exception as e:
        import traceback

        print(f"  [--batch] Failed to load batch: {e}")
        traceback.print_exc()
        return None


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Fusion GNN checkpoint weights."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to .pt checkpoint (or stem under model_run/checkpoints/).",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run a forward pass on a snapshot for VSN + attention.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Snapshot date YYYY-MM-DD for --batch (default: 30 snaps before latest to ensure fwd returns exist).",
    )
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        ckpt_path = ROOT / "model_run" / "checkpoints" / args.checkpoint
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    print(f"\nCheckpoint : {ckpt_path}")
    model, cfg = load_model(ckpt_path)

    d_model = cfg.get("d_model", 96)
    gnn_out = cfg.get("gnn_out_dim", 32)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters : {n_params:,}")
    print(
        f"d_model={d_model}  gnn_out={gnn_out}  cont_input_dim={cfg.get('cont_input_dim', '?')}"
    )

    section_film(model, d_model)
    section_cont_proj(model, gnn_out)
    section_head(model, d_model)

    if args.batch:
        batch = _load_latest_batch(cfg, args.date)
        if batch is not None:
            section_temporal_vsn(model, batch)
            section_attention(model, batch)
            section_cot_sensitivity(model, batch)
        else:
            print("\n  [--batch] Skipping data-driven sections (batch load failed).")
    else:
        print("\n  [Tip: run with --batch to add temporal VSN + attention analysis]")

    print("\n" + "=" * 62 + "\n")


if __name__ == "__main__":
    main()
