"""
HartQuant Fusion Model
======================
Heterogeneous GNN  ->  StaticCovariateEncoder  ->  Temporal_Fusion  ->  PredictionHead

Stage 1 -- GNN_Encoder
    Heterogeneous GAT over three edge types:
        * (stock, correlation, stock)   edge_attr: [corr_coeff]           shape (E, 1)
        * (stock, leads,       stock)   edge_attr: [corr_coeff, lag_days]  shape (E, 2)
        * (stock, same_sector, stock)   no edge_attr
    Input  : node feature matrix x  [N_stocks, node_feat_dim]
    Output : graph embeddings        [N_stocks, gnn_out_dim]

Stage 2 -- StaticCovariateEncoder
    Encodes time-invariant stock metadata into four TFT context vectors:
        cs  ->  temporal VSN context
        ce  ->  static enrichment (every time step after LSTM)
        ch  ->  LSTM h0   [lstm_layers, B, d_model]
        cc  ->  LSTM c0   [lstm_layers, B, d_model]

Stage 3 -- Temporal_Fusion  (paper-faithful TFT decoder, Lim et al. 2020)
    (1) Per-variable projection -> d_model
    (2) Temporal VSN  (Eq. 6-8)   context = cs
    (3) LSTM  initialized with ch / cc
    (4) Gated skip over LSTM  (Eq. 17)   GLU
    (5) Static enrichment  (Eq. 18)      GRN + ce
    (6) Interpretable MHA + causal mask  (Eq. 13-16, S.4.5.3)
       Post-attention gate  (Eq. 20)   GLU
    (7) Position-wise FF  (Eq. 21)       GRN
    (8) Final long-range skip  (Eq. 22)  GLU back to phi_tilde

Stage 4 -- PredictionHead  (multi-task)
    ret         regression   (horizon return, CS-normalized)
    direction   3-class      (up / flat / down)
    volatility  regression   (always positive via softplus)

Stage 5 -- Fusion_GNNModel  ties all stages together
"""

import sys
from pathlib import Path
import os

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_geometric.nn import GATv2Conv, HeteroConv
from torch_geometric.data import HeteroData

# Import the schema function from build_graphs
sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from build_graphs import get_active_edge_schema


class GNN_Encoder(nn.Module):
    """
    Two-layer heterogeneous GAT.

    Edge types and their edge_dims are read from EDGE_CONFIG in build_graphs.py
    via get_active_edge_schema().  Toggle edges there -- the encoder adapts.

    concat=False -> output is always [N, out_channels] regardless of head count.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = dropout

        schema = get_active_edge_schema()
        # schema = {
        #   "same_sector":   {"edge_dim": None, "directed": False},
        #   "same_industry": {"edge_dim": None, "directed": False},
        #   "correlation":   {"edge_dim": 1,    "directed": False},
        #   "leads":         {"edge_dim": 2,    "directed": True},
        #   ...
        # }

        def _make_conv(in_ch: int, out_ch: int, edge_dim: Optional[int]) -> GATv2Conv:
            return GATv2Conv(
                in_ch,
                out_ch,
                heads=heads,
                concat=False,
                edge_dim=edge_dim,
                dropout=dropout,
            )

        # Layer 1: node_feat_dim -> hidden_channels
        conv1_dict = {
            ("stock", name, "stock"): _make_conv(
                node_feat_dim, hidden_channels, cfg["edge_dim"]
            )
            for name, cfg in schema.items()
        }
        # Layer 2: hidden_channels -> out_channels
        conv2_dict = {
            ("stock", name, "stock"): _make_conv(
                hidden_channels, out_channels, cfg["edge_dim"]
            )
            for name, cfg in schema.items()
        }

        self.conv1 = HeteroConv(conv1_dict, aggr="mean")
        self.conv2 = HeteroConv(conv2_dict, aggr="mean")
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(out_channels)

        # Store active edge names so forward() knows which relations to pass attrs for
        self._schema = schema

    def forward(
        self,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict[tuple, Tensor],
        edge_attr_dict: Optional[dict[tuple, Tensor]] = None,
    ) -> Tensor:
        """
        Parameters
        ----------
        x_dict          : {"stock": Tensor[N, node_feat_dim]}
        edge_index_dict : {("stock", rel_name, "stock"): Tensor[2, E]}
        edge_attr_dict  : {("stock", rel_name, "stock"): Tensor[E, edge_dim]} | None

        Returns
        -------
        Tensor[N, out_channels]
        """
        # Pass edge_attr as positional arg to HeteroConv (not **kwargs --
        # tuple keys break ** unpacking, which was the original TypeError)
        if edge_attr_dict:
            out1 = self.conv1(x_dict, edge_index_dict, edge_attr_dict)
        else:
            out1 = self.conv1(x_dict, edge_index_dict)

        out1 = {
            k: F.dropout(F.gelu(self.norm1(v)), p=self.dropout, training=self.training)
            for k, v in out1.items()
        }

        if edge_attr_dict:
            out2 = self.conv2(out1, edge_index_dict, edge_attr_dict)
        else:
            out2 = self.conv2(out1, edge_index_dict)

        out2 = {k: self.norm2(v) for k, v in out2.items()}
        return out2["stock"]  # [N, out_channels]


# ===================================================================
# Part 2 -- TFT Primitives
# Paper: Temporal Fusion Transformers for Interpretable Multi-horizon
#        Time Series Forecasting (Lim et al. 2020)
# ===================================================================


class _GatedLinearUnit(nn.Module):
    """
    Paper Eq. 5:
        GLU_omega(gamma) = sigma(W4,omega . gamma + b4,omega)  *  (W5,omega . gamma + b5,omega)

    Fused: one Linear(d, 2d) -> chunk(2) instead of two Linear(d, d).
    Same parameter count and expressivity; one GEMM instead of two.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.W45 = nn.Linear(d_model, 2 * d_model)

    def forward(self, x: Tensor) -> Tensor:
        gate, val = self.W45(x).chunk(2, dim=-1)
        return torch.sigmoid(gate) * val


class _GatedResidualNetwork(nn.Module):
    """
    Paper Eq. 2-4:
        eta2 = ELU(W2.a + W3.c + b2)
        eta1 = W1.eta2 + b1
        GRN(a,c) = LayerNorm( a_d + GLU( Dropout(eta1) ) )

    Dropout on eta1 BEFORE GLU (paper S.3.1).
    input_adapter projects a -> d_model when dims differ so the skip is clean.
    W3 bias=False because b2 already covers the additive offset for that branch.

    Parameters
    ----------
    input_dim   : dimension of primary input a
    d_model     : internal / output dimension
    context_dim : dimension of optional context vector c  (None = no context)
    dropout     : applied to eta1 before GLU
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        context_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_adapter = (
            nn.Linear(input_dim, d_model) if input_dim != d_model else nn.Identity()
        )
        self.W2 = nn.Linear(d_model, d_model)
        self.W3 = nn.Linear(context_dim, d_model, bias=False) if context_dim else None
        self.W1 = nn.Linear(d_model, d_model)
        self.GLU = _GatedLinearUnit(d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, a: Tensor, c: Optional[Tensor] = None) -> Tensor:
        a_d = self.input_adapter(a)
        n2 = self.W2(a_d)
        if c is not None and self.W3 is not None:
            n2 = n2 + self.W3(c)
        n2 = F.elu(n2)
        n1 = self.dropout(self.W1(n2))  # dropout on eta1 BEFORE GLU
        GRN = self.GLU(n1) + a_d  # skip connection on a_d
        return self.layer_norm(GRN)


class _BatchedGRN(nn.Module):
    """
    F independent GRNs processed in parallel via batched matmuls.
    Replaces ModuleList([GRN(d,d) for _ in range(F)]) -- 3 einsum calls vs Fx4 kernels.
    No context branch, no input projection (input_dim == d_model path only).

    Input:  [..., F, d_model]
    Output: [..., F, d_model]
    """

    def __init__(self, num_vars: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        _b = 1.0 / math.sqrt(d_model)  # matches Linear(d, d) kaiming init bound
        self.W2 = nn.Parameter(torch.empty(num_vars, d_model, d_model))
        self.b2 = nn.Parameter(torch.empty(num_vars, d_model))
        self.W1 = nn.Parameter(torch.empty(num_vars, d_model, d_model))
        self.b1 = nn.Parameter(torch.empty(num_vars, d_model))
        self.W45 = nn.Parameter(
            torch.empty(num_vars, d_model, 2 * d_model)
        )  # fused GLU
        self.b45 = nn.Parameter(torch.empty(num_vars, 2 * d_model))
        self.ln_w = nn.Parameter(torch.ones(num_vars, d_model))  # per-var LN affine
        self.ln_b = nn.Parameter(torch.zeros(num_vars, d_model))
        self.dropout = nn.Dropout(dropout)
        for p in (self.W2, self.b2, self.W1, self.b1, self.W45, self.b45):
            nn.init.uniform_(p, -_b, _b)

    def forward(self, x: Tensor) -> Tensor:
        # x: [..., F, d_model]
        n2 = F.elu(torch.einsum("...fd,fde->...fe", x, self.W2) + self.b2)
        n1 = self.dropout(torch.einsum("...fd,fde->...fe", n2, self.W1) + self.b1)
        g, v = (torch.einsum("...fd,fde->...fe", n1, self.W45) + self.b45).chunk(
            2, dim=-1
        )
        skip = x + torch.sigmoid(g) * v
        # Per-variable LayerNorm (normalise over d_model, separate affine per variable)
        mean = skip.mean(dim=-1, keepdim=True)
        var = skip.var(dim=-1, keepdim=True, unbiased=False)
        return (skip - mean) / (var + 1e-5).sqrt() * self.ln_w + self.ln_b


class _VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network (S.4.2).
    Input x : [..., num_vars * d_model]  (each variable pre-projected to d_model)
    Context  : [..., d_model]            (cs from StaticCovariateEncoder)
    """

    def __init__(
        self,
        d_model: int,
        num_vars: int,
        context_dim: Optional[int] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_vars = num_vars
        self.batched_grn = _BatchedGRN(num_vars, d_model, dropout=dropout)
        self.weight_grn = _GatedResidualNetwork(
            d_model * num_vars,
            num_vars,
            context_dim=context_dim,
            dropout=dropout,
        )

    def forward(
        self, x: Tensor, context: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor]:
        per_feat = self.batched_grn(x.view(*x.shape[:-1], self.num_vars, self.d_model))
        weights = torch.softmax(self.weight_grn(x, context), dim=-1).unsqueeze(-1)
        combined = (per_feat * weights).sum(dim=-2)
        return combined, weights.squeeze(-1)


class _InterpretableMHA(nn.Module):
    """
    Interpretable Multi-Head Attention (S.4.4, Eq. 13-16).
    Shared value weights across heads + causal masking (S.4.5.3).
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_head = d_model // num_heads
        self.num_heads = num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, self.d_head)  # shared across heads
        self.W_h = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        # Cached causal mask -- allocated once, reused every forward pass
        self.register_buffer(
            "_causal_mask", torch.empty(0, dtype=torch.bool), persistent=False
        )

    def forward(self, x: Tensor, mask: bool = True) -> tuple[Tensor, Tensor]:
        B, T, _ = x.shape
        Q = self.W_q(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.num_heads, self.d_head).transpose(1, 2)
        V = self.W_v(x)  # [B, T, d_head]  shared

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Causal mask -- position i cannot attend to j > i  (S.4.5.3)
        if mask:
            if self._causal_mask.shape[0] != T:
                self._causal_mask = torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
                )
            scores = scores.masked_fill(
                self._causal_mask.unsqueeze(0).unsqueeze(0), float("-inf")
            )

        attn = self.drop(torch.softmax(scores, dim=-1))  # [B, H, T, T]
        V_exp = V.unsqueeze(1).expand(B, self.num_heads, T, self.d_head)
        out = self.W_h(
            torch.matmul(attn, V_exp).mean(dim=1).repeat(1, 1, self.num_heads)
        )
        return out, attn.mean(dim=1)  # [B, T, d_model], [B, T, T]


# ========================================
# Part 3 -- Static Covariate Encoder  (S.4.3)
# ========================================


class StaticCovariateEncoder(nn.Module):
    """
    Encodes time-invariant stock metadata into four TFT context vectors (S.4.3).

    Categorical inputs (each -> nn.Embedding -> linear proj to d_model):
        sector, mktcap_class, exchange  (extend cat_vocab_sizes for more)

    Continuous inputs (projected as one block to d_model):
        GNN embedding + any extra continuous statics (log_adv, vol_regime, ...)

    Outputs
    -------
    cs : [B, d_model]             temporal VSN context
    ce : [B, d_model]             static enrichment context
    ch : [lstm_layers, B, d_model] LSTM h0
    cc : [lstm_layers, B, d_model] LSTM c0
    """

    def __init__(
        self,
        cat_vocab_sizes: list[int],
        cat_embed_dim: int,
        cont_input_dim: int,
        d_model: int,
        lstm_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm_layers = lstm_layers

        # Categorical: embed -> project to d_model
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(vocab, cat_embed_dim) for vocab in cat_vocab_sizes]
        )
        self.cat_projs = nn.ModuleList(
            [nn.Linear(cat_embed_dim, d_model) for _ in cat_vocab_sizes]
        )

        # Continuous block -> d_model
        self.cont_proj = nn.Linear(cont_input_dim, d_model)

        # Static VSN over all variables
        n_vars = len(cat_vocab_sizes) + 1  # one per cat + one for cont block
        self.static_vsn = _VariableSelectionNetwork(
            d_model=d_model,
            num_vars=n_vars,
            context_dim=None,
            dropout=dropout,
        )

        # Four GRNs -> four context vectors
        self.grn_cs = _GatedResidualNetwork(d_model, d_model, dropout=dropout)
        self.grn_ce = _GatedResidualNetwork(d_model, d_model, dropout=dropout)
        self.grn_ch = nn.ModuleList(
            [
                _GatedResidualNetwork(d_model, d_model, dropout=dropout)
                for _ in range(lstm_layers)
            ]
        )
        self.grn_cc = nn.ModuleList(
            [
                _GatedResidualNetwork(d_model, d_model, dropout=dropout)
                for _ in range(lstm_layers)
            ]
        )

    def forward(
        self,
        cat_inputs: list[Tensor],  # list of [B] int64, one per categorical var
        cont_input: Tensor,  # [B, cont_input_dim]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Embed + project each categorical to d_model
        projected = [
            proj(emb(idx))
            for emb, proj, idx in zip(self.cat_embeddings, self.cat_projs, cat_inputs)
        ]
        projected.append(self.cont_proj(cont_input))

        # Static VSN
        vsn_input = torch.cat(projected, dim=-1)
        static_ctx, _ = self.static_vsn(vsn_input)

        # Four context vectors
        cs = self.grn_cs(static_ctx)
        ce = self.grn_ce(static_ctx)
        ch = torch.stack([g(static_ctx) for g in self.grn_ch])  # [L, B, d]
        cc = torch.stack([g(static_ctx) for g in self.grn_cc])
        return cs, ce, ch, cc


# ==================================================
# Part 4 -- Temporal Fusion Decoder  (paper-faithful)
# ==================================================


class Temporal_Fusion(nn.Module):
    """
    TFT temporal fusion decoder (Lim et al. 2020).

    Inputs
    ------
    ts : [B, T, ts_feat_dim]   past time-series features
    cs : [B, d_model]          VSN context          (from StaticCovariateEncoder)
    ce : [B, d_model]          enrichment context   (from StaticCovariateEncoder)
    ch : [L, B, d_model]       LSTM h0              (from StaticCovariateEncoder)
    cc : [L, B, d_model]       LSTM c0              (from StaticCovariateEncoder)

    Flow
    ----
    (1) Per-variable proj -> d_model
    (2) Temporal VSN  (Eq. 6-8)        context = cs     -> xi_tilde
    (3) LSTM  (h0=ch, c0=cc)                            -> phi
    (4) Gated skip over LSTM  (Eq.17)  GLU              -> phi_tilde
    (5) Static enrichment  (Eq.18)     GRN + ce         -> theta
    (6) Interpretable MHA + causal mask (Eq.13-16)      -> beta
       Post-attention gate  (Eq.20)  GLU              -> delta
    (7) Position-wise FF  (Eq.21)      GRN              -> psi
    (8) Final long-range skip (Eq.22)  GLU back to phi_tilde   -> psi_tilde

    Output
    ------
    context : [B, d_model]   last time step of psi_tilde  -> PredictionHead
    attn_w  : [B, T, T]      interpretable attention weights
    """

    def __init__(
        self,
        ts_feat_dim: int,
        d_model: int = 128,
        num_heads: int = 4,
        lstm_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.lstm_layers = lstm_layers
        self.ts_feat_dim = ts_feat_dim

        # (1) Per-variable projection: 1 scalar -> d_model  (batched: 1 kernel vs F)
        self.proj_weight = nn.Parameter(torch.empty(ts_feat_dim, d_model))
        self.proj_bias = nn.Parameter(torch.empty(ts_feat_dim, d_model))
        nn.init.uniform_(self.proj_weight, -1.0, 1.0)  # matches Linear(1, d_model) init
        nn.init.uniform_(self.proj_bias, -1.0, 1.0)

        # (2) Temporal VSN  (context = cs)
        self.temporal_vsn = _VariableSelectionNetwork(
            d_model=d_model,
            num_vars=ts_feat_dim,
            context_dim=d_model,
            dropout=dropout,
        )

        # (3) LSTM encoder  (h0/c0 from StaticCovariateEncoder)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # (4) Gated skip over LSTM  (Eq. 17)  -- GLU, not GRN
        self.lstm_skip_glu = _GatedLinearUnit(d_model)
        self.lstm_skip_norm = nn.LayerNorm(d_model)

        # (5) Static enrichment  (Eq. 18)  -- GRN with ce as context
        self.static_enrichment = _GatedResidualNetwork(
            d_model, d_model, context_dim=d_model, dropout=dropout
        )

        # (6)a Interpretable MHA  (Eq. 13-16)
        self.attention = _InterpretableMHA(d_model, num_heads, dropout)

        # (6)b Post-attention gating  (Eq. 20)  -- GLU, not GRN
        self.attn_skip_glu = _GatedLinearUnit(d_model)
        self.attn_skip_norm = nn.LayerNorm(d_model)

        # Position-wise feed-forward  (Eq. 21)  -- GRN, no context
        self.ff_grn = _GatedResidualNetwork(d_model, d_model, dropout=dropout)

        # Final long-range skip back to phi_tilde  (Eq. 22)  -- GLU, not GRN
        self.final_skip_glu = _GatedLinearUnit(d_model)
        self.final_skip_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ts: Tensor,  # [B, T, ts_feat_dim]
        cs: Tensor,  # [B, d_model]
        ce: Tensor,  # [B, d_model]
        ch: Tensor,  # [lstm_layers, B, d_model]
        cc: Tensor,  # [lstm_layers, B, d_model]
    ) -> tuple[Tensor, Tensor]:
        B, T, F = ts.shape

        # (1) Project each feature scalar -> d_model  (single batched multiply)
        ts_proj = (
            ts[..., None] * self.proj_weight + self.proj_bias
        )  # [B, T, F, d_model]
        ts_flat = ts_proj.reshape(B, T, F * self.d_model)

        # (2) Temporal VSN with cs
        cs_t = cs.unsqueeze(1).expand(B, T, -1)
        xi_tilde, _ = self.temporal_vsn(ts_flat, cs_t)  # xi_tilde  [B,T,d]

        # (3) LSTM with ch / cc
        phi, _ = self.lstm(xi_tilde, (ch, cc))  # phi  [B,T,d]

        # (4) Gated skip over LSTM  (Eq. 17)
        phi_tilde = self.lstm_skip_norm(
            xi_tilde + self.lstm_skip_glu(phi)
        )  # phi_tilde  [B,T,d]

        # (5) Static enrichment  (Eq. 18)
        ce_t = ce.unsqueeze(1).expand(B, T, -1)
        theta = self.static_enrichment(phi_tilde, ce_t)  # theta  [B,T,d]

        # (6)a MHA with causal mask  (Eq. 13-16, S.4.5.3)
        beta, attn_w = self.attention(theta, mask=True)  # beta  [B,T,d]

        # (6)b Post-attention gate  (Eq. 20)
        delta = self.attn_skip_norm(theta + self.attn_skip_glu(beta))  # delta  [B,T,d]

        # (7) Position-wise FF  (Eq. 21)
        psi = self.ff_grn(delta)  # psi  [B,T,d]

        # (8) Final long-range skip back to phi_tilde  (Eq. 22)
        psi_tilde = self.final_skip_norm(
            phi_tilde + self.final_skip_glu(psi)
        )  # psi_tilde  [B,T,d]

        context = psi_tilde[:, -1, :]  # [B, d_model]
        return context, attn_w


# =====================================
# Part 5 -- Prediction Head  (multi-task)
# =====================================


class PredictionHead(nn.Module):
    """
    Three simultaneous outputs from the context vector:
        ret        : horizon return    (regression, CS-normalized target)
        direction  : up / flat / down  (3-class logits, derived from CS-normalized ret)
        volatility : uncertainty       (positive via softplus)
    """

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.ret = nn.Linear(d_model, 1)
        self.direction = nn.Linear(d_model, 3)
        self.vol = nn.Linear(d_model, 1)

    def forward(self, h: Tensor) -> dict[str, Tensor]:
        h = self.drop(h)
        return {
            "ret": self.ret(h).squeeze(-1),
            "direction": self.direction(h),
            "volatility": F.softplus(self.vol(h)).squeeze(-1),
        }


# ====================================================
# Part 6 -- Fusion_GNNModel  (ties everything together)
# ====================================================


class SectorFiLM(nn.Module):
    """
    Feature-wise Linear Modulation conditioned on sector embedding.

    Applies a learned per-sector (gamma, beta) scale-and-shift to the TFT
    context vector so the model can learn sector-specific signal weights
    (e.g. momentum persistence differs between tech and utilities).

    Initialized as identity: gamma=0, beta=0  ->  output = (1+0)*x + 0 = x.
    This means training starts from the same point as a model without FiLM.
    """

    def __init__(self, num_sectors: int, d_model: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(num_sectors, d_model * 2)
        nn.init.zeros_(self.embed.weight)

    def forward(self, context: Tensor, sector_ids: Tensor) -> Tensor:
        gb = self.embed(sector_ids)          # [B, 2*d_model]
        gamma, beta = gb.chunk(2, dim=-1)
        return (1.0 + gamma) * context + beta


class MacroFiLM(nn.Module):
    """
    FiLM gate conditioned on date-level regime features (macro + market COT).

    These regime signals are identical across every stock on a date, so feeding
    them additively (via cont_proj) only shifts the whole cross-section -- and that
    shift is lost when the return target is cross-sectionally demeaned. A
    multiplicative gate instead re-weights each stock's context by the regime:

        context' = (1 + gamma(m)) * context + beta(m)

    The (1+gamma)*context term scales each stock's deviation from the cross-section,
    so regime x stock interactions survive demeaning and can move the ranking
    (the beta(m) shift is still constant and cancels -- that part is unchanged).

    gamma/beta come from a small MLP on the regime vector. The final layer is
    zero-initialized so the gate starts as identity: (1+0)*context + 0 = context,
    i.e. training begins identical to a model without it.
    """

    def __init__(self, regime_dim: int, d_model: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(regime_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_model * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context: Tensor, regime: Tensor) -> Tensor:
        gamma, beta = self.net(regime).chunk(2, dim=-1)
        return (1.0 + gamma) * context + beta


class Fusion_GNNModel(nn.Module):
    """
    Full pipeline:
        GNN_Encoder + StaticCovariateEncoder -> Temporal_Fusion -> SectorFiLM -> MacroFiLM -> PredictionHead

    Parameters
    ----------
    node_feat_dim   : static node features per stock in graph
    ts_feat_dim     : time-series features per time step
    cat_vocab_sizes : vocab size per categorical static  e.g. [18, 5, 3]
                      cat_vocab_sizes[0] is used for the FiLM sector conditioning
    cat_embed_dim   : shared embedding dim for categoricals
    cont_input_dim  : gnn_out_dim + n_extra_continuous_statics
    gnn_hidden      : GNN intermediate channels
    gnn_out_dim     : GNN output channels  (part of cont_input)
    d_model         : hidden dim throughout TFT and head
    num_heads       : attention heads  (d_model must be divisible)
    lstm_layers     : LSTM depth
    gnn_heads       : GAT attention heads
    dropout         : applied throughout
    use_checkpoint  : enable gradient checkpointing on TFT to reduce VRAM at cost of speed
    """

    def __init__(
        self,
        node_feat_dim: int,
        ts_feat_dim: int,
        cat_vocab_sizes: list[int],
        cat_embed_dim: int,
        cont_input_dim: int,
        gnn_hidden: int = 64,
        gnn_out_dim: int = 32,
        d_model: int = 128,
        num_heads: int = 4,
        lstm_layers: int = 2,
        gnn_heads: int = 4,
        dropout: float = 0.4,
        use_gnn: bool = True,
        use_checkpoint: bool = False,
        regime_idx: Optional[list[int]] = None,
    ) -> None:
        super().__init__()
        self.gnn_out_dim = gnn_out_dim
        self.use_gnn = use_gnn
        self.use_checkpoint = use_checkpoint

        self.gnn = GNN_Encoder(
            node_feat_dim=node_feat_dim,
            hidden_channels=gnn_hidden,
            out_channels=gnn_out_dim,
            heads=gnn_heads,
            dropout=dropout,
        )
        self.static_encoder = StaticCovariateEncoder(
            cat_vocab_sizes=cat_vocab_sizes,
            cat_embed_dim=cat_embed_dim,
            cont_input_dim=cont_input_dim,
            d_model=d_model,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )
        self.temporal_fusion = Temporal_Fusion(
            ts_feat_dim=ts_feat_dim,
            d_model=d_model,
            num_heads=num_heads,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )
        self.film = SectorFiLM(cat_vocab_sizes[0], d_model)
        # Regime gate -- conditions on date-level macro/COT features pulled from
        # extra_cont by index. None -> disabled (keeps old checkpoints loadable).
        if regime_idx:
            self.register_buffer(
                "regime_idx", torch.tensor(regime_idx, dtype=torch.long)
            )
            self.macro_film = MacroFiLM(len(regime_idx), d_model)
        else:
            self.regime_idx = None
            self.macro_film = None
        self.head = PredictionHead(d_model=d_model, dropout=dropout)

    def forward(
        self,
        ts: Tensor,
        graph: HeteroData,
        node_indices: Tensor,
        cat_inputs: list[Tensor],
        extra_cont: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """
        Parameters
        ----------
        ts           : [B, seq_len, ts_feat_dim]
        graph        : HeteroData -- today's graph snapshot
        node_indices : [B] int64 -- which graph node each batch item maps to
        cat_inputs   : list of [B] int64 -- one per categorical static variable
                       e.g. [sector_ids, mktcap_class_ids, exchange_ids]
        extra_cont   : [B, n_extra] float -- optional extra continuous statics
                       (log_avg_dollar_volume, vol_regime, ...)
        """
        # Stage 1: GNN (skipped when use_gnn=False -- zeros replace the embedding)
        if self.use_gnn:
            edge_attr = {
                rel: graph[rel].edge_attr
                for rel in graph.edge_types
                if hasattr(graph[rel], "edge_attr") and graph[rel].edge_attr is not None
            }
            edge_attr = edge_attr if edge_attr else None
            gnn_all = self.gnn(graph.x_dict, graph.edge_index_dict, edge_attr)
            gnn_embed = gnn_all[node_indices]  # [B, gnn_out_dim]
        else:
            gnn_embed = torch.zeros(ts.shape[0], self.gnn_out_dim, device=ts.device)

        # Build continuous static vector: GNN embed + optional extras
        cont = (
            torch.cat([gnn_embed, extra_cont], dim=-1)
            if extra_cont is not None
            else gnn_embed
        )

        # Stage 2: Static covariate encoder
        cs, ce, ch, cc = self.static_encoder(cat_inputs, cont)

        # Stage 3: Temporal fusion (optionally checkpointed to reduce VRAM)
        if self.use_checkpoint and self.training:
            from torch.utils.checkpoint import checkpoint as _ckpt
            context, _ = _ckpt(self.temporal_fusion, ts, cs, ce, ch, cc, use_reentrant=False)
        else:
            context, _ = self.temporal_fusion(ts, cs, ce, ch, cc)

        # Stage 3.5: FiLM sector conditioning -- learned per-sector scale+shift
        context = self.film(context, cat_inputs[0])

        # Stage 3.6: Macro regime gate -- multiplicative so date-level regime
        # signals can re-weight the cross-section (additive macro in cont_proj is
        # lost under the CS-demeaned return target). Skipped if disabled / no extras.
        if self.macro_film is not None and extra_cont is not None:
            context = self.macro_film(context, extra_cont[:, self.regime_idx])

        # Stage 4: Predict
        return self.head(context)

    @torch.no_grad()
    def predict(
        self,
        ts: Tensor,
        graph: HeteroData,
        node_indices: Tensor,
        cat_inputs: list[Tensor],
        extra_cont: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:

        was_training = self.training
        self.eval()
        out = self.forward(ts, graph, node_indices, cat_inputs, extra_cont)
        if was_training:
            self.train()
        return out


# ====
# Loss
# ====


def _ic_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Negative Pearson correlation -- used for sector IC (small per-sector batches)."""
    pred_z = (pred - pred.mean()) / (pred.std() + 1e-8)
    tgt_z = (target - target.mean()) / (target.std() + 1e-8)
    return -torch.mean(pred_z * tgt_z)


def _listmle_loss(pred: Tensor, target: Tensor, temperature: float = 2.0) -> Tensor:
    """
    ListMLE listwise ranking loss (Xia et al. 2008).

    Computes the negative log-likelihood of the optimal permutation (sorted by
    true return descending). Gradient concentrates on the top of the ranking,
    which aligns with a long-only strategy that only trades the top-k stocks.

    temperature : controls gradient spread across ranks. Higher T -> more uniform
                  gradient (closer to Pearson IC); lower T -> more top-heavy.
                  T=2.0 works well for ~400-stock batches.

    O(n) via torch.logcumsumexp -- no loops.
    """
    order = target.argsort(descending=True)
    pred_sorted = pred[order] / temperature
    # log-sum-exp from position i to end, computed in one pass by flipping
    cumlogsumexp = torch.logcumsumexp(pred_sorted.flip(0), dim=0).flip(0)
    return -(pred_sorted - cumlogsumexp).mean()


def multi_task_loss(
    preds: dict[str, Tensor],
    targets: dict[str, Tensor],
    weights: Optional[Tensor] = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """
    weights : [B] per-sample importance weights (e.g. proportional to liquidity).
              Applied to the regression and direction losses so the model learns
              to prioritise getting liquid stocks right. Ranking losses are
              unweighted (rank-based by construction).
              When None, all samples contribute equally (original behaviour).
    """
    if weights is not None:
        w = (weights / (weights.sum() + 1e-8)) * weights.shape[0]
        ret_loss = (F.huber_loss(preds["ret"], targets["ret"], delta=0.10, reduction="none") * w).mean()
        dir_loss = (F.cross_entropy(preds["direction"], targets["direction"].long(), label_smoothing=0.10, reduction="none") * w).mean()
    else:
        ret_loss = F.huber_loss(preds["ret"], targets["ret"], delta=0.10)
        dir_loss = F.cross_entropy(preds["direction"], targets["direction"].long(), label_smoothing=0.10)

    # Global ranking: ListMLE concentrates gradient on top-ranked stocks (the ones
    # the strategy actually trades). Sector IC uses Pearson -- per-sector batches
    # (~20-40 stocks) are too small for ListMLE's top-heavy gradient to be stable.
    ic_global = _listmle_loss(preds["ret"], targets["ret"])
    ic_sector = (
        _ic_loss(preds["ret"], targets["sector_ret"])
        if "sector_ret" in targets
        else ic_global
    )

    losses = {
        "ret":        ret_loss,
        "direction":  dir_loss,
        "volatility": F.huber_loss(preds["volatility"], targets["volatility"], delta=0.02),
        "ic":         ic_global,
        "ic_sector":  ic_sector,
    }
    # Weights rebalanced after the fold-1 per-task diagnosis: the Huber ret loss was
    # pinning the regression head at the cross-sectional mean (ret term frozen at the
    # ~0.063 predict-mean floor) while ListMLE's faint gradient couldn't force a
    # ranking. Cut Huber to a light scale-anchor and let ListMLE drive the ordering.
    # ListMLE (55%): top-heavy ranking signal across full universe -- primary IC objective
    # Direction CE (30%): the head that actually learns; confidence for LLM sizing
    # Huber (10%): light calibration only, keeps pred scale sane (was 35%)
    # Volatility (5%): trivially solved; kept minimal
    # Sector IC dropped: per-sector batches (20-40 stocks) too small for stable Pearson gradient
    total = (
        0.10 * losses["ret"]
        + 0.55 * losses["ic"]
        + 0.30 * losses["direction"]
        + 0.05 * losses["volatility"]
    )
    return total, losses


# ==========
# Smoke test
# ==========


def _synthetic_graph(n: int, feat_dim: int, dev: torch.device) -> HeteroData:
    g = HeteroData()
    g["stock"].x = torch.randn(n, feat_dim, device=dev)

    def pair(k: int) -> Tensor:
        s = torch.randint(0, n, (k,), device=dev)
        d = torch.randint(0, n, (k,), device=dev)
        return torch.stack([torch.cat([s, d]), torch.cat([d, s])])

    g["stock", "correlation", "stock"].edge_index = pair(20)
    g["stock", "correlation", "stock"].edge_attr = torch.randn(40, 1, device=dev)
    g["stock", "leads", "stock"].edge_index = torch.stack(
        [
            torch.randint(0, n, (15,), device=dev),
            torch.randint(0, n, (15,), device=dev),
        ]
    )
    g["stock", "leads", "stock"].edge_attr = torch.randn(15, 2, device=dev)
    g["stock", "same_sector", "stock"].edge_index = pair(10)
    g["stock", "same_industry", "stock"].edge_index = pair(8)
    return g


class _Tee:
    """Write to both the terminal and a log file on every print()."""

    def __init__(self, path: str):
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.__stdout__

    def write(self, data: str):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()


if __name__ == "__main__":
    _log_path = Path(__file__).with_name("model_output_log.txt")
    sys.stdout = _Tee(str(_log_path))

    print("=" * 60)
    print("  Fusion GNN Model - smoke test")
    print("=" * 60)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {dev}\n")

    # Dimensions
    N, B, T = 50, 8, 30
    NODE_F = 16
    TS_F = 20
    GNN_OUT = 32
    N_EXTRA = 2  # log_adv + vol_regime
    CAT_V = [11, 5, 3]  # sector(11), mktcap(5), exchange(3)
    CAT_EMB = 8

    model = Fusion_GNNModel(
        node_feat_dim=NODE_F,
        ts_feat_dim=TS_F,
        cat_vocab_sizes=CAT_V,
        cat_embed_dim=CAT_EMB,
        cont_input_dim=GNN_OUT + N_EXTRA,
        gnn_out_dim=GNN_OUT,
        d_model=128,
        num_heads=4,
        lstm_layers=2,
    ).to(dev)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters : {n_params:,}\n")

    ts = torch.randn(B, T, TS_F, device=dev)
    node_idx = torch.randint(0, N, (B,), device=dev)
    graph = _synthetic_graph(N, NODE_F, dev)
    cat_inputs = [torch.randint(0, v, (B,), device=dev) for v in CAT_V]
    extra_cont = torch.randn(B, N_EXTRA, device=dev)
    targets = {
        "ret": torch.randn(B, device=dev),
        "direction": torch.randint(0, 3, (B,), device=dev),
        "volatility": torch.rand(B, device=dev).abs(),
    }

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt.zero_grad()
    preds = model(ts, graph, node_idx, cat_inputs, extra_cont)
    loss, per_task = multi_task_loss(preds, targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    print("  Forward + backward : OK")
    print(f"  Total loss         : {loss.item():.4f}")
    for k, v in per_task.items():
        print(f"    {k:<12} : {v.item():.4f}")

    print("\n  Output shapes:")
    for k, v in preds.items():
        print(f"    {k:<12} : {tuple(v.shape)}")

    model.predict(ts, graph, node_idx, cat_inputs, extra_cont)
    print("\n  Inference (no_grad) : OK")
    print("=" * 60)
