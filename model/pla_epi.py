"""
PLA-EPI: Path- and Locus-Aware Enhancer-Promoter Interaction Network
====================================================================
Unified architecture combining:
1. Multi-Scale DNA & Epigenomic Backbone (LegNeXt-DEC5.2):
   - Vocabulary-Fused D-LoRA Foundation Adapters (Rank 8, Alpha 16) on frozen Nucleotide Transformer embeddings.
   - InceptionWideStem1D_M5 with multi-scale kernels [7, 15, 31], DualPoolingSE1D, and DropPath1D.
   - BalancedEpigenomicEncoder with Pre-Norm residual self-attention and separate pool LayerNorms.
   - Full-Rank-16 Bilinear Attention Network (BAN) Core associative pooling.
   - InceptionNeXt2DBlock (48 dynamic contact channels) with GeMPool2d(p=3.0) and TopKContactGeometryEncoder2D.
   - BoundedEnergyGatedFusion bounded strictly in [0.85, 1.15].
   - EpiCrossGate Readout Head with SwiGLU 352-D Highway.
2. PLA-EPI Locus-Geometry Extension (67-D Leakage-Free 500bp Chromatin + Coordinate Features):
   - LocusGeometryEncoder: 16-dim Gaussian RBF over log1p(abs_dist) + 67-dim locus/chromatin features -> 64-D z_locus.
   - LocusGeoReadoutHead: zero-init residual conditioning on 2D contact projections, z_cls, z_contact,
     and expanded SwiGLU fusion (352 + 64 = 416-D).
3. SmoothAsymmetricHardNegRankingLoss with Logit-L2 Regularization (lambda=1e-4).
"""

import itertools
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import epintlm as _epintlm
from .epintlm import BCELossSafe, ImprovedAttention


# ---------------------------------------------------------------------------
# Pretrained Foundation Embedding Loader
# ---------------------------------------------------------------------------
def load_base_embedding() -> torch.Tensor:
    p = _epintlm.require_embedding_file()
    emb = torch.tensor(np.load(p), dtype=torch.float32)
    if emb.ndim != 2 or tuple(emb.shape) not in ((4096, 1280), (4097, 1280)):
        raise ValueError(
            f"Invalid pretrained 6-mer embedding shape {tuple(emb.shape)} in '{p}'; "
            "expected (4096, 1280) or (4097, 1280)."
        )
    if emb.size(0) == 4096:
        pad = torch.zeros(1, emb.size(1), dtype=emb.dtype)
        emb = torch.cat([emb, pad], dim=0)
    print(f"[PLA-EPI] Loaded pretrained 6-mer embedding from {p}: shape {tuple(emb.shape)}", flush=True)
    return emb


def _register_contiguous_conv2d_grad_hooks(module: nn.Module) -> None:
    """Register contiguous grad hooks on 1x1 Conv2d weights to eliminate DDP bucket stride warnings."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1):
            if not getattr(m.weight, "_has_contig_hook", False):
                m.weight.register_hook(lambda g: g.contiguous())
                m.weight._has_contig_hook = True


# ---------------------------------------------------------------------------
# Innovation 1: Decomposed Low-Rank Adaptation (D-LoRA) for DNA Embeddings
# ---------------------------------------------------------------------------
class DLoRAAdapter(nn.Module):
    """
    Decomposed Low-Rank Adaptation (D-LoRA) for Pretrained Foundation Embeddings:
        Delta_E(ids) = scale * Linear_B(Dropout(Embedding_A(ids)))
    - `lora_A`: (num_embeddings, rank) initialized with N(0, 0.02), padding_idx=0 zeroed.
    - `lora_B`: (rank, embedding_dim) initialized to exact zeros so Delta_E = 0 at step 0,
      guaranteeing 100% preservation of the pretrained Nucleotide Transformer representation
      at initialization while allowing continuous task-specific adaptation from Epoch 1.
    - `forward_fused`: fuses `base_weight + delta_w` in vocabulary space (4097 x 1280) prior
      to `F.embedding(input_ids, ...)` lookup, cutting D-LoRA FLOPs by 23.4x during batch training.
    """
    def __init__(
        self,
        num_embeddings: int = 4097,
        embedding_dim: int = 1280,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)

        self.lora_A = nn.Embedding(num_embeddings, rank, padding_idx=0)
        self.lora_B = nn.Linear(rank, embedding_dim, bias=False)
        self.drop = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02)
        if self.lora_A.padding_idx is not None:
            with torch.no_grad():
                self.lora_A.weight[self.lora_A.padding_idx].zero_()
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.drop(self.lora_A(input_ids))) * self.scale

    def forward_fused(self, input_ids: torch.Tensor, base_weight: torch.Tensor) -> torch.Tensor:
        if input_ids.numel() <= self.num_embeddings:
            return F.embedding(input_ids, base_weight) + self.forward(input_ids)
        delta_w = self.lora_B(self.drop(self.lora_A.weight)) * self.scale
        return F.embedding(input_ids, base_weight + delta_w)


# ---------------------------------------------------------------------------
# Biological Reverse-Complement Engine (D-3 Innovation)
# ---------------------------------------------------------------------------
class ReverseComplementEngine(nn.Module):
    """
    Biological Reverse-Complement (RC) Engine for 6-mer Nucleotide Transformer sequences.

    Vocabulary: 4096 6-mer tokens (all ACGT combinations of length 6) + index 4096 (unk/null).
    Reverse-Complement (RC) mapping:
      - Perfect 1-to-1 bijection on 0..4095: k-mer -> reverse sequence of complementary bases (A<->T, C<->G).
      - Involution: RC(RC(token)) == token for all tokens in 0..4096.
      - Fixed point on unknown token: RC(4096) = 4096.
    """
    def __init__(self):
        super().__init__()
        rc_table = self._build_rc_table()
        self.register_buffer("rc_table", rc_table, persistent=True)

    @staticmethod
    def _build_rc_table() -> torch.Tensor:
        bases = ["A", "C", "G", "T"]
        kmers = ["".join(p) for p in itertools.product(bases, repeat=6)]
        kmer2id = {k: i for i, k in enumerate(kmers)}
        comp = {"A": "T", "C": "G", "G": "C", "T": "A"}

        rc_table = torch.empty(4097, dtype=torch.long)
        for i, k in enumerate(kmers):
            rc_k = "".join(comp[b] for b in reversed(k))
            rc_table[i] = kmer2id[rc_k]
        rc_table[4096] = 4096
        return rc_table

    def reverse_complement(self, seq_tensor: torch.Tensor) -> torch.Tensor:
        return torch.flip(self.rc_table[seq_tensor], dims=[-1])

    def forward(self, seq_tensor: torch.Tensor) -> torch.Tensor:
        return self.reverse_complement(seq_tensor)


# ---------------------------------------------------------------------------
# Loss Function — SmoothAsymmetricHardNegRankingLossDEC5_2
# ---------------------------------------------------------------------------
def smooth_soft_clip(diff: torch.Tensor, tau0: float = 3.0, tau_max: float = 6.0) -> torch.Tensor:
    """
    C^1-continuous soft clip of the lower tail of pairwise logit differences:
      diff >= -tau0 : d = min(diff, +tau_max)   (identity, upper side hard-clamped at +tau_max)
      diff <  -tau0 : d = -tau0 - (tau_max - tau0) * tanh((-diff - tau0) / (tau_max - tau0))
    Value and first derivative (== 1) match at diff = -tau0; the lower tail is bounded at -tau_max
    but keeps a strictly positive (decaying) gradient instead of a hard zero-gradient clamp.
    """
    span = float(tau_max - tau0)
    lower = -tau0 - span * torch.tanh((-diff - tau0) / span)
    upper = torch.clamp(diff, max=float(tau_max))
    return torch.where(diff < -tau0, lower, upper)


class SmoothAsymmetricHardNegRankingLossDEC5_2(nn.Module):
    """
    DEC-5.2 training loss (standalone, inherits directly from nn.Module):
      loss_bce   = sum(w * BCEWithLogits(z, y)) / sum(w),
                   w = 1 + lambda_hard_neg * (1 - y) * sigmoid(z).detach() ** gamma_neg (pos_weight = 1.0)
      loss_rank  = mean_{pos i, neg j} temp * softplus((margin - soft_clip(z_i - z_j)) / temp)
      loss_logit = logit_reg * torch.mean(torch.square(z))
      total      = loss_bce + lambda_rank * loss_rank + loss_logit

    Defaults (DEC-5.2):
      pos_weight = 1.0, lambda_hard_neg = 0.25, gamma_neg = 1.5,
      margin = 1.0, temperature = 0.5, tau0 = 3.0, tau_max = 6.0, lambda_rank = 0.15,
      logit_reg = 1e-4, label_smoothing = 0.0.
      Finite check & clamp for extreme logits (+-50.0).
    """
    def __init__(
        self,
        pos_weight: float = 1.0,
        label_smoothing: float = 0.0,
        logit_reg: float = 1e-4,
        lambda_hard_neg: float = 0.25,
        gamma_neg: float = 1.5,
        margin: float = 1.0,
        temperature: float = 0.5,
        tau0: float = 3.0,
        tau_max: float = 6.0,
        lambda_rank: float = 0.15,
        max_logit: float = 50.0,
    ):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.label_smoothing = float(label_smoothing)
        self.logit_reg = float(logit_reg)
        self.lambda_hard_neg = float(lambda_hard_neg)
        self.gamma_neg = float(gamma_neg)
        self.margin = float(margin)
        self.temperature = float(temperature)
        self.tau0 = float(tau0)
        self.tau_max = float(tau_max)
        self.lambda_rank = float(lambda_rank)
        self.max_logit = float(max_logit)

    def hard_neg_weights(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Detached per-sample hard-negative re-weighting w = 1 + l * (1 - y) * p^gamma (no gradient path)."""
        p_det = torch.sigmoid(z.detach())
        return (1.0 + self.lambda_hard_neg * (1.0 - y) * p_det.pow(self.gamma_neg)).detach()

    def rank_term(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pos_mask = y > 0.5
        neg_mask = ~pos_mask
        if not (bool(pos_mask.any()) and bool(neg_mask.any())):
            return z.sum() * 0.0
        diff = z[pos_mask].unsqueeze(1) - z[neg_mask].unsqueeze(0)  # (P, N)
        d = smooth_soft_clip(diff, self.tau0, self.tau_max)
        t = self.temperature
        return (F.softplus((self.margin - d) / t) * t).mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, is_logits: bool = True) -> torch.Tensor:
        z = logits.reshape(-1).float()
        y = targets.reshape(-1).float()
        if y.numel() == 0:
            return z.sum() * 0.0
        if not is_logits:
            z = torch.logit(torch.clamp(z, min=1e-6, max=1.0 - 1e-6), eps=1e-6)

        # Finite check & clamp for extreme logits (+-50.0)
        if not torch.isfinite(z).all():
            z = torch.nan_to_num(z, nan=0.0, posinf=self.max_logit, neginf=-self.max_logit)
        z = torch.clamp(z, min=-self.max_logit, max=self.max_logit)

        device_type = z.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            y_t = y * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
            pw = None
            if self.pos_weight != 1.0:
                pw = torch.tensor(self.pos_weight, dtype=z.dtype, device=z.device)
            bce = F.binary_cross_entropy_with_logits(z, y_t, pos_weight=pw, reduction="none")
            w = self.hard_neg_weights(z, y)
            loss_bce = (w * bce).sum() / w.sum().clamp_min(1e-6)
            if self.logit_reg > 0.0:
                loss_logit = self.logit_reg * torch.mean(z ** 2)
            else:
                loss_logit = z.sum() * 0.0
            loss_rank = self.rank_term(z, y)
            return loss_bce + self.lambda_rank * loss_rank + loss_logit


SmoothAsymmetricHardNegRankingLoss = SmoothAsymmetricHardNegRankingLossDEC5_2


# ---------------------------------------------------------------------------
# Stochastic Depth & Dual-Pooling SE Components (1D & 2D)
# ---------------------------------------------------------------------------
class DropPath(nn.Module):
    """Stochastic Depth (DropPath) regularization per sample for N-D tensors (B, ...)."""
    def __init__(self, drop_prob: float = 0.10):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor.div_(keep_prob)
        return x * random_tensor


DropPath1D = DropPath
DropPath2D = DropPath


class DualPoolingSE1D(nn.Module):
    """
    Dual-Pooling Squeeze-and-Excitation 1D Channel Attention Block:
        s = sigmoid( MLP(AvgPool1d(x)) + MLP(MaxPool1d(x)) ),  y = x * s
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, reduced, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv1d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.max_pool = nn.AdaptiveMaxPool1d(1)

    def _mlp(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc[3](F.silu(self.fc[1](z)))

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        z_avg = self.fc[0](x)
        z_max = self.max_pool(x)
        return self.fc[4](self._mlp(z_avg) + self._mlp(z_max))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class DualPoolingSE2D(nn.Module):
    """
    Dual-Pooling Squeeze-and-Excitation 2D Channel Attention Block:
        s = sigmoid( MLP(AdaptiveAvgPool2d(x)) + MLP(AdaptiveMaxPool2d(x)) ),  y = x * s
    """
    def __init__(self, channels: int = 48, reduction: int = 4):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
        )
        self.sigmoid = nn.Sigmoid()
        _register_contiguous_conv2d_grad_hooks(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_avg = self.mlp(self.avg_pool(x).contiguous())
        z_max = self.mlp(self.max_pool(x).contiguous())
        gate = self.sigmoid(z_avg + z_max)
        return x * gate


# ---------------------------------------------------------------------------
# 64-D Multi-Scale Token Mixer: InceptionDWConv1d
# ---------------------------------------------------------------------------
class InceptionDWConv1d(nn.Module):
    """
    64-D Multi-Scale Token Mixer (InceptionNeXt-1D).
    Splits in_channels=64 into 4 equal memory-aligned banks [16, 16, 16, 16].
    """
    def __init__(
        self,
        in_channels: int = 64,
        kernels: Tuple[int, int, int] = (7, 15, 31),
    ):
        super().__init__()
        if in_channels % 4 != 0:
            raise ValueError(f"in_channels ({in_channels}) must be divisible by 4.")
        c_bank = in_channels // 4
        self.split_channels = (c_bank, c_bank, c_bank, c_bank)
        k7, k15, k31 = kernels

        self.dw_k7 = nn.Conv1d(
            c_bank, c_bank, kernel_size=k7, padding=(k7 - 1) // 2, groups=c_bank, bias=False
        )
        self.dw_k15 = nn.Conv1d(
            c_bank, c_bank, kernel_size=k15, padding=(k15 - 1) // 2, groups=c_bank, bias=False
        )
        self.dw_k31 = nn.Conv1d(
            c_bank, c_bank, kernel_size=k31, padding=(k31 - 1) // 2, groups=c_bank, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_id, x_k7, x_k15, x_k31 = torch.split(x, self.split_channels, dim=1)
        return torch.cat(
            [x_id, self.dw_k7(x_k7), self.dw_k15(x_k15), self.dw_k31(x_k31)],
            dim=1,
        )


# ---------------------------------------------------------------------------
# Stem: InceptionWideStem1D with Dual-Pooling SE (M-5 Innovation)
# ---------------------------------------------------------------------------
class InceptionWideStem1D_M5(nn.Module):
    """
    Multi-Scale Stem for Pretrained DNA Foundation Embeddings (M-5).
    """
    def __init__(
        self,
        in_channels: int = 1280,
        embed_dim: int = 64,
        stem_kernel_size: int = 31,
        expansion: int = 4,
        dropout: float = 0.45,
        drop_path: float = 0.10,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.stem_kernel_size = stem_kernel_size
        hidden_dim = embed_dim * expansion  # 256

        # Stage 1: 1280-D Multi-Scale RepDW Scan (k=31, k=15, k=7)
        self.dw_stem_k31, self.bn_stem_k31 = self._make_dw_bn(in_channels, 31)
        self.dw_stem_k15, self.bn_stem_k15 = self._make_dw_bn(in_channels, 15)
        self.dw_stem_k7, self.bn_stem_k7 = self._make_dw_bn(in_channels, 7)

        init_scales = torch.log(torch.tensor([0.5, 0.3, 0.2], dtype=torch.float32)).view(3, 1, 1)
        self.stem_scale_logits = nn.Parameter(init_scales.repeat(1, in_channels, 1))
        self.act_stem = nn.SiLU(inplace=True)
        self.dw_stem_reparam: Optional[nn.Conv1d] = None

        # Stage 2: Pointwise Channel Compression (1280 -> 64)
        self.pw_proj = nn.Conv1d(in_channels, embed_dim, kernel_size=1, bias=False)
        self.bn_proj = nn.BatchNorm1d(embed_dim)
        self.act_proj = nn.SiLU(inplace=True)

        # Stage 3: 64-D InceptionNeXt-1D Block with DualPoolingSE1D
        self.inception_dw = InceptionDWConv1d(embed_dim, kernels=(7, 15, 31))
        self.bn_inc = nn.BatchNorm1d(embed_dim)

        self.pw_expand = nn.Sequential(
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.se = DualPoolingSE1D(hidden_dim, reduction=4)
        self.pw_contract = nn.Sequential(
            nn.Conv1d(hidden_dim, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(embed_dim),
        )
        self.layer_scale = nn.Parameter(torch.ones(1, embed_dim, 1) * 0.5)
        self.drop_path = DropPath1D(drop_prob=drop_path)

        # Stage 4: Pooling and Normalization
        self.maxpool = nn.MaxPool1d(kernel_size=20, stride=20)
        self.bn_out = nn.BatchNorm1d(embed_dim)
        self.dropout = nn.Dropout(p=dropout)

    @staticmethod
    def _make_dw_bn(channels: int, kernel_size: int) -> Tuple[nn.Conv1d, nn.BatchNorm1d]:
        return (
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, groups=channels, bias=True),
            nn.BatchNorm1d(channels),
        )

    @staticmethod
    def _fuse_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[torch.Tensor, torch.Tensor]:
        w = conv.weight
        b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
        mean = bn.running_mean
        var_sqrt = torch.sqrt(bn.running_var + bn.eps)
        gamma = bn.weight
        beta = bn.bias
        factor = gamma / var_sqrt
        w_fused = w * factor.view(-1, 1, 1)
        b_fused = (b - mean) * factor + beta
        return w_fused, b_fused

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Fuse the 3 multi-scale branches, BNs, and scale-gates into a single DWConv1d at inference."""
        if self.dw_stem_reparam is not None:
            return

        scales = F.softmax(self.stem_scale_logits, dim=0)
        branches = (
            (self.dw_stem_k31, self.bn_stem_k31, 0),
            (self.dw_stem_k15, self.bn_stem_k15, 8),
            (self.dw_stem_k7, self.bn_stem_k7, 12),
        )
        w_final = 0
        b_final = 0
        for idx, (conv, bn, pad) in enumerate(branches):
            w_b, b_b = self._fuse_conv_bn(conv, bn)
            if pad > 0:
                w_b = F.pad(w_b, (pad, pad))
            w_final = w_final + scales[idx].view(-1, 1, 1) * w_b
            b_final = b_final + scales[idx].view(-1) * b_b

        reparam_conv = nn.Conv1d(
            self.in_channels,
            self.in_channels,
            kernel_size=31,
            padding=15,
            groups=self.in_channels,
            bias=True,
        ).to(device=w_final.device, dtype=w_final.dtype)
        reparam_conv.weight.data.copy_(w_final)
        reparam_conv.bias.data.copy_(b_final)
        self.dw_stem_reparam = reparam_conv

        del self.dw_stem_k31, self.bn_stem_k31
        del self.dw_stem_k15, self.bn_stem_k15
        del self.dw_stem_k7, self.bn_stem_k7
        del self.stem_scale_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dw_stem_reparam is not None:
            h_wide = self.act_stem(self.dw_stem_reparam(x))
        else:
            u31 = self.bn_stem_k31(self.dw_stem_k31(x))
            u15 = self.bn_stem_k15(self.dw_stem_k15(x))
            u7 = self.bn_stem_k7(self.dw_stem_k7(x))
            scales = F.softmax(self.stem_scale_logits, dim=0)
            h_wide = self.act_stem(scales[0] * u31 + scales[1] * u15 + scales[2] * u7)

        h_stem = self.act_proj(self.bn_proj(self.pw_proj(h_wide)))
        h_dw = self.bn_inc(self.inception_dw(h_stem))
        h_exp = self.pw_expand(h_dw)
        h_se = self.se(h_exp)
        h_res = self.pw_contract(h_se)
        h_rect = F.silu(h_stem + self.drop_path(self.layer_scale * h_res))

        pooled = self.maxpool(h_rect)
        return self.dropout(self.bn_out(pooled))


# ---------------------------------------------------------------------------
# DEC-5 (A): BalancedEpigenomicEncoder (Single Unified Class)
# ---------------------------------------------------------------------------
class BalancedEpigenomicEncoder(nn.Module):
    """
    DEC-5 Balanced Epigenomic Encoder:
    - Nonlinear Log1p Normalization & 2D Epigenetic Spatial Layout Preservation.
    - Residual cross-mark mixing: `x = x + cross_mark(LN(x))` (both branches).
    - Pre-Norm residual self-attention for BOTH branches: `x = x + attn(LN(x))`, where LN is the
      pre-norm inside `ImprovedAttention` (`self_attn_en.norm` / `self_attn_pr.norm`).
    - Separate `LayerNorm(embed_dim)` on `e_pool` (`norm_pool_en`) and `p_pool` (`norm_pool_pr`)
      before `pool_to_token`, so both branches enter the token projection at the same scale.
    """
    def __init__(self, embed_dim: int = 64, num_heads: int = 8, dropout: float = 0.05):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        # 1. LayerNorm on 5 marks
        self.norm_marks_en = nn.LayerNorm(5)
        self.norm_marks_pr = nn.LayerNorm(5)

        # 2. Cross-Mark Correlation Projection (MLP) on 5 marks
        self.cross_mark_en = self._make_cross_mark_mlp()
        self.cross_mark_pr = self._make_cross_mark_mlp()

        # 3. 2D Depthwise Convolution across adjacent nucleosomes (bins x marks)
        self.dw_conv_en = nn.Conv2d(1, 1, kernel_size=3, padding=1, groups=1, bias=True)
        self.bn_conv_en = nn.BatchNorm2d(1)
        self.dw_conv_pr = nn.Conv2d(1, 1, kernel_size=3, padding=1, groups=1, bias=True)
        self.bn_conv_pr = nn.BatchNorm2d(1)
        self.act_conv = nn.SiLU(inplace=True)

        # 4. Linear projection from 5 marks to embed_dim=64
        self.proj_en = nn.Linear(5, embed_dim)
        self.proj_pr = nn.Linear(5, embed_dim)

        # 5. Spatial Multi-Head Attention across chromatin bins
        self.self_attn_en = ImprovedAttention(embed_dim, num_heads=num_heads, dropout=dropout)
        self.self_attn_pr = ImprovedAttention(embed_dim, num_heads=num_heads, dropout=dropout)

        # 6. Global context readout pooling
        self.pool_to_token = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

        # Aliases for architectural audit & state_dict key compatibility
        self.cross_mark_mlp_en = self.cross_mark_en
        self.cross_mark_mlp_pr = self.cross_mark_pr
        self.ln_marks_en = self.norm_marks_en
        self.ln_marks_pr = self.norm_marks_pr
        self.conv2d_en = self.dw_conv_en
        self.conv2d_pr = self.dw_conv_pr

        # 7. Separate pool LayerNorms before token projection
        self.norm_pool_en = nn.LayerNorm(embed_dim)
        self.norm_pool_pr = nn.LayerNorm(embed_dim)

    @staticmethod
    def _make_cross_mark_mlp() -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 5),
        )

    def _encode_branch(
        self,
        raw: torch.Tensor,
        norm_marks: nn.LayerNorm,
        cross_mark: nn.Module,
        dw_conv: nn.Conv2d,
        bn_conv: nn.BatchNorm2d,
        proj: nn.Linear,
        self_attn: ImprovedAttention,
        norm_pool: nn.LayerNorm,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        cross = raw + cross_mark(norm_marks(raw))
        x_2d = cross.unsqueeze(1)
        spread = (x_2d + self.act_conv(bn_conv(dw_conv(x_2d)))).squeeze(1)
        emb = proj(spread).transpose(0, 1)
        att, w = self_attn(emb, emb, emb, need_weights=False)
        ref = emb + att
        pool = norm_pool(ref.mean(dim=0))
        return ref, pool, w

    def forward(
        self, gene_data: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
        B = gene_data.size(0)

        gene_data_log = torch.log1p(torch.clamp(gene_data, min=0.0))
        enh_raw = gene_data_log[:, :30].contiguous().view(B, 5, 6).transpose(1, 2).contiguous()
        pro_raw = gene_data_log[:, 30:55].contiguous().view(B, 5, 5).transpose(1, 2).contiguous()

        e_ref, e_pool, w_en = self._encode_branch(
            enh_raw, self.norm_marks_en, self.cross_mark_en,
            self.dw_conv_en, self.bn_conv_en, self.proj_en, self.self_attn_en, self.norm_pool_en,
        )
        p_ref, p_pool, w_pr = self._encode_branch(
            pro_raw, self.norm_marks_pr, self.cross_mark_pr,
            self.dw_conv_pr, self.bn_conv_pr, self.proj_pr, self.self_attn_pr, self.norm_pool_pr,
        )
        gene_token = self.pool_to_token(torch.cat([e_pool, p_pool], dim=-1)).unsqueeze(0)  # (1, B, 64)

        return gene_token, e_ref, p_ref, (w_en, w_pr)


# ---------------------------------------------------------------------------
# Bilinear Attention Core Engine (BAN from LegNeXt-D23)
# ---------------------------------------------------------------------------
class BilinearAttentionCore(nn.Module):
    """
    Low-Rank Bilinear Attention Network (BAN) Core Engine.
    """
    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        rank: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.rank = rank
        self.scale = 1.0 / math.sqrt(rank)

        self.proj_q = nn.Linear(embed_dim, num_heads * rank, bias=False)
        self.proj_k = nn.Linear(embed_dim, num_heads * rank, bias=False)
        self.proj_u = nn.Linear(embed_dim, num_heads * rank, bias=False)
        self.proj_v = nn.Linear(embed_dim, num_heads * rank, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(num_heads * rank, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Le, _ = u.shape
        Lp = v.size(1)
        H, r = self.num_heads, self.rank

        q = self.proj_q(u).view(B, Le, H, r).transpose(1, 2)
        k = self.proj_k(v).view(B, Lp, H, r).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        w_ban = F.softmax(scores.float().view(B, H, -1), dim=-1).view(B, H, Le, Lp).type_as(scores)
        w_ban_drop = self.attn_dropout(w_ban)

        p_val = self.proj_u(u).view(B, Le, H, r).transpose(1, 2)
        q_val = self.proj_v(v).view(B, Lp, H, r).transpose(1, 2)

        q_att = torch.matmul(w_ban_drop, q_val)
        f_hadamard = p_val * q_att
        f_glimpse = f_hadamard.sum(dim=2)

        f_ban = self.norm(self.out_proj(f_glimpse.reshape(B, H * r)))
        return f_ban, w_ban


# ---------------------------------------------------------------------------
# Generalized Mean Pooling (GeM) 2D
# ---------------------------------------------------------------------------
class GeMPool2d(nn.Module):
    """
    Generalized Mean Pooling (GeM) 2D:
        z = ( 1/(H*W) * sum_{i,j} clamp(x_ij, min=eps)^p )^(1/p)
    """
    def __init__(self, p: float = 3.0, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p) if learnable else float(p)
        self.eps = eps
        self.learnable = learnable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0).float() if self.learnable else max(float(self.p), 1.0)
        pooled = x.float().clamp(min=self.eps).pow(p).mean(dim=(-2, -1))
        return pooled.clamp(min=self.eps).pow(1.0 / p).to(x.dtype)


# ---------------------------------------------------------------------------
# InceptionNeXt 2D Multi-Scale Contact Interaction Block (Fix 1D: momentum=0.05)
# ---------------------------------------------------------------------------
class InceptionNeXt2DBlock(nn.Module):
    """
    Multi-Scale 2D InceptionNeXt Interaction Block (DEC-4):
    - Splits 48-channel 2D interaction tensor into 3 banks of 16 channels (3x3, 5x5, 7x7).
    - Uses BatchNorm2d(momentum=0.05) on all BatchNorm2d layers for smooth running stats.
    - Inverted Bottleneck expansion (48 -> 96 -> 48) with DualPoolingSE2D, LayerScale, and DropPath2D.
    """
    def __init__(self, in_channels: int = 48, expansion: int = 2, drop_path: float = 0.10):
        super().__init__()
        if in_channels % 3 != 0:
            raise ValueError(f"in_channels ({in_channels}) must be divisible by 3.")
        c_bank = in_channels // 3  # 16

        self.branch3 = nn.Conv2d(c_bank, c_bank, kernel_size=3, padding=1, bias=False)
        self.branch5 = nn.Conv2d(c_bank, c_bank, kernel_size=5, padding=2, bias=False)
        self.branch7 = nn.Conv2d(c_bank, c_bank, kernel_size=7, padding=3, bias=False)
        self.bn_branches = nn.BatchNorm2d(in_channels, momentum=0.05, track_running_stats=True)

        hidden_dim = in_channels * expansion  # 96
        self.pw_expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim, momentum=0.05, track_running_stats=True),
            nn.SiLU(inplace=True),
        )
        self.se = DualPoolingSE2D(hidden_dim, reduction=4)
        self.pw_contract = nn.Sequential(
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels, momentum=0.05, track_running_stats=True),
        )
        self.layer_scale = nn.Parameter(torch.ones(1, in_channels, 1, 1) * 0.5)
        self.drop_path = DropPath2D(drop_prob=drop_path)
        _register_contiguous_conv2d_grad_hooks(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        x1, x2, x3 = torch.split(x, 16, dim=1)
        h_mix = torch.cat(
            [
                self.branch3(x1.contiguous()),
                self.branch5(x2.contiguous()),
                self.branch7(x3.contiguous()),
            ],
            dim=1,
        )
        h_mix = self.bn_branches(h_mix).contiguous()

        h_exp = self.pw_expand(h_mix)
        h_se = self.se(h_exp).contiguous()
        h_res = self.pw_contract(h_se)
        return F.silu(x + self.drop_path(self.layer_scale * h_res))


# ---------------------------------------------------------------------------
# Top-K Contact Peak Geometry (Log-RBF + Energy Gate) & BoundedEnergyGatedFusion
# ---------------------------------------------------------------------------
class TopKContactGeometryEncoder2D(nn.Module):
    """
    2D Spatial Contact Peak Geometry Encoder (DEC-4 — Fix 1B):
    - Selects top-K (K=12) focal contact peaks on the 149 x 99 contact map by FP32 channel L2 energy.
    - Non-collapsing Log-RBF widths: `widths = (torch.exp(self.log_rbf_widths) * 0.35).clamp(min=0.05, max=2.0)`.
    - Learnable Sigmoid Energy Confidence Gate (`energy_gate_scale`, `energy_gate_bias`) suppresses
      noise amplification on low-energy/negative maps and guarantees exact `0.0` on all-zero maps.
    """
    def __init__(
        self,
        in_channels: int = 48,
        out_dim: int = 48,
        num_rbf: int = 16,
        max_peaks: int = 12,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_dim = out_dim
        self.num_rbf = num_rbf
        self.max_peaks = max_peaks

        self.rbf_centers = nn.Parameter(torch.linspace(0.0, 2.8, num_rbf))
        self.log_rbf_widths = nn.Parameter(torch.zeros(num_rbf))
        self.energy_gate_scale = nn.Parameter(torch.tensor(2.0))
        self.energy_gate_bias = nn.Parameter(torch.tensor(-1.0))

        self.out_proj = nn.Sequential(
            nn.Linear(in_channels + num_rbf, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )
        nn.init.zeros_(self.out_proj[0].bias)

    @property
    def rbf_widths(self) -> torch.Tensor:
        return (torch.exp(self.log_rbf_widths) * 0.35).clamp(min=0.05, max=2.0)

    def forward(self, contact_map: torch.Tensor) -> torch.Tensor:
        B, C, H, W = contact_map.shape
        if self.max_peaks <= 0:
            return torch.zeros(B, self.out_dim, device=contact_map.device, dtype=contact_map.dtype)

        k = min(self.max_peaks, H * W)

        # FP32 channel-wise L2 energy for AMP FP16 overflow safety
        energy_flat = contact_map.float().pow(2).sum(dim=1).view(B, -1)  # (B, H*W)
        topk_vals, topk_idx = torch.topk(energy_flat, k=k, dim=-1)       # (B, K)

        mean_peak_energy = topk_vals.mean(dim=-1, keepdim=True) / float(C)  # [B, 1]
        energy_conf = torch.sigmoid(
            self.energy_gate_scale * torch.log1p(mean_peak_energy) + self.energy_gate_bias
        )  # [B, 1]

        # Differentiable softmax confidence weights over the K peaks
        peak_weights = F.softmax(topk_vals / math.sqrt(float(C)), dim=-1)  # (B, K) in FP32

        # Gather channel features at the K peaks
        feat_flat = contact_map.view(B, C, -1)
        idx_exp = topk_idx.unsqueeze(1).expand(-1, C, -1)
        peak_features = feat_flat.gather(2, idx_exp).transpose(1, 2)     # (B, K, C)

        # Decode normalized [-1, 1]^2 2D coordinates on the 149 x 99 grid
        e_idx = topk_idx // W
        p_idx = topk_idx % W
        positions = torch.stack(
            [
                2.0 * e_idx.float() / max(H - 1, 1) - 1.0,
                2.0 * p_idx.float() / max(W - 1, 1) - 1.0,
            ],
            dim=-1,
        )  # (B, K, 2)

        # Pairwise Euclidean distances & non-collapsing Log-RBF projection
        diff = positions.unsqueeze(2) - positions.unsqueeze(1)           # (B, K, K, 2)
        distances = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)           # (B, K, K)
        d = distances.unsqueeze(-1)                                      # (B, K, K, 1)
        centers = self.rbf_centers.view(1, 1, 1, self.num_rbf)
        widths = self.rbf_widths.view(1, 1, 1, self.num_rbf)
        rbf = torch.exp(-((d - centers) ** 2) / (2.0 * (widths ** 2)))   # (B, K, K, num_rbf)

        pair_weights = (peak_weights.unsqueeze(2) * peak_weights.unsqueeze(1)).unsqueeze(-1)  # (B, K, K, 1)
        # Activity factor vanishes to exact 0.0 when mean_peak_energy == 0.0 (all-zero input map)
        activity_gate = mean_peak_energy / (mean_peak_energy + 1e-8)     # [B, 1]
        rbf_feat = (rbf * pair_weights).sum(dim=(1, 2)) * activity_gate  # (B, num_rbf)

        pw = peak_weights.type_as(peak_features).unsqueeze(-1)           # (B, K, 1)
        atom_feat = (peak_features * pw).sum(dim=1)                      # (B, C)

        geom_feat = torch.cat([atom_feat, rbf_feat.type_as(atom_feat)], dim=-1)  # (B, C + num_rbf)
        return self.out_proj(geom_feat) * energy_conf.type_as(atom_feat)


class BoundedEnergyGatedFusion(nn.Module):
    """
    DEC-5 (B): Bounded Energy-Gated Fusion (Single Unified Class):
      fused_contact = a * (1 + s * g) + s * (g * b_mod)          (residual pose-affinity combination)
      u             = LayerNorm(dim)(fused_contact)
      e_hat         = log1p(|fused_contact|)                      (log-amplitude removed by the LN)
      z_contact     = u * (1 + max_mod * tanh(W_e(e_hat)))        (factor in [1 - max_mod, 1 + max_mod] = [0.85, 1.15])
    `W_e` (weight & bias) is zero-initialised -> factor == 1.0 exactly at init.
    """
    def __init__(self, dim: int = 48, max_mod: float = 0.15):
        super().__init__()
        self.norm_a = nn.LayerNorm(dim)
        self.norm_b = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim * 2, dim)
        self.proj_b = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.geom_scale = nn.Parameter(torch.tensor(0.25))
        nn.init.constant_(self.gate.bias, -1.0)

        self.max_mod = float(max_mod)
        self.norm_out = nn.LayerNorm(dim)
        self.W_e = nn.Linear(dim, dim)
        nn.init.zeros_(self.W_e.weight)
        nn.init.zeros_(self.W_e.bias)

    def energy_factor(self, fused_contact: torch.Tensor) -> torch.Tensor:
        e_hat = torch.log1p(fused_contact.abs())
        return 1.0 + self.max_mod * torch.tanh(self.W_e(e_hat))

    def forward(self, a: torch.Tensor, b: torch.Tensor, return_factor: bool = False):
        a_norm = self.norm_a(a)
        b_norm = self.norm_b(b)
        g = torch.sigmoid(self.gate(torch.cat([a_norm, b_norm], dim=-1)))
        b_mod = self.proj_b(b_norm)
        scale = self.geom_scale.clamp(0.05, 1.0)
        fused_contact = a * (1.0 + scale * g) + scale * (g * b_mod)

        u = self.norm_out(fused_contact)
        factor = self.energy_factor(fused_contact)
        z_contact = u * factor
        if return_factor:
            return z_contact, factor
        return z_contact


# ---------------------------------------------------------------------------
# Proposal Rank 2: EpiCrossGate (Lightweight Epigenetic Cross-Attention)
# ---------------------------------------------------------------------------
class EpiCrossGate(nn.Module):
    """
    Epi-CrossGate: Lightweight Epigenetic Cross-Attention Gating (Proposal Rank 2)
    =============================================================================
    Directly connects the 48-channel 2D contact representation (z_contact) with the
    11 high-resolution spatial epigenetic bins (epi_bins in R^{B, 11, 64}) from BalancedEpigenomicEncoder.

    Mechanism:
      - Query: norm_contact(z_contact).unsqueeze(1) in R^{B, 1, 48}
      - Key / Value: proj_epi(norm_epi(epi_bins)) in R^{B, 11, 48}
      - MultiheadAttention(embed_dim=48, num_heads=4, dropout=0.1, batch_first=True) -> attn_out (B, 48)
      - Gate projection: gate = Sigmoid(Linear(48, 48)(attn_out))
      - Modulated cross-feature: z_epi_cross = LayerNorm(z_contact * gate + 0.2 * attn_out) (B, 48)

    Parameter count: exactly 15,152 params.
    """
    def __init__(self, contact_dim: int = 48, epi_dim: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.contact_dim = contact_dim
        self.epi_dim = epi_dim
        self.num_heads = num_heads

        self.norm_contact = nn.LayerNorm(contact_dim)
        self.norm_epi = nn.LayerNorm(epi_dim)

        self.proj_epi = nn.Linear(epi_dim, contact_dim, bias=False)
        self.mha = nn.MultiheadAttention(embed_dim=contact_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        self.gate_proj = nn.Sequential(
            nn.Linear(contact_dim, contact_dim),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(contact_dim)

    def forward(self, z_contact: torch.Tensor, epi_bins: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.norm_contact(z_contact).unsqueeze(1)  # (B, 1, 48)
        kv = self.proj_epi(self.norm_epi(epi_bins))    # (B, 11, 48)

        attn_out, w_attn = self.mha(query=q, key=kv, value=kv)  # attn_out: (B, 1, 48), w_attn: (B, 1, 11)
        attn_out = attn_out.squeeze(1)  # (B, 48)

        gate = self.gate_proj(attn_out)  # (B, 48)
        z_epi_cross = self.out_norm(z_contact * gate + 0.2 * attn_out)  # (B, 48)
        return z_epi_cross, w_attn


# ---------------------------------------------------------------------------
# Residual SwiGLU MLP Block
# ---------------------------------------------------------------------------
class SwiGLUBlock(nn.Module):
    """
    Residual SwiGLU MLP Block:
        SwiGLU(x) = (x W_gate + b_gate) * SiLU(x W_up + b_up)
        out = Dropout(SwiGLU(LayerNorm(x)) W_down + b_down) + res_proj(x)
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        dropout: float = 0.2,
        res_from_norm: bool = False,
    ):
        super().__init__()
        self.res_from_norm = bool(res_from_norm)
        self.norm = nn.LayerNorm(in_features)
        self.fc_gate = nn.Linear(in_features, hidden_features)
        self.fc_up = nn.Linear(in_features, hidden_features)
        self.fc_down = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.res_proj = (
            nn.Linear(in_features, out_features)
            if in_features != out_features
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate = self.fc_gate(h)
        up = F.silu(self.fc_up(h))
        swiglu = gate * up
        out = self.dropout(self.fc_down(swiglu))
        return self.res_proj(h if self.res_from_norm else x) + out


# ---------------------------------------------------------------------------
# Hybrid BAN-Guided 2D ContactNeXt Readout Head (DEC-5.2)
# ---------------------------------------------------------------------------
class HybridBANContactNeXtReadoutHead(nn.Module):
    """
    Hybrid BAN-Guided 2D ContactNeXt Readout Head (DEC-5.2):
    =======================================================
    Combines:
      1. Stream 1 (Global [CLS] Cross-Attention):
         Attends over all 249 tokens -> `z_cls` (B, 64) and `logit_global` (B, 1).
      2. Stream 2 (Full-Rank-16 Bilinear Attention Glimpse - BAN):
         Computes 4-head rank-16 associative bilinear pooling `f_ban` (B, 64) and
         pairwise attention map `w_ban` (B, 4, 149, 99), plus epigenetic gating `f_ban_gated` (B, 64).
      3. Stream 3 (BAN-Guided Multi-Scale 2D ContactNeXt + Log-RBF Energy-Gated Geometry + BoundedEnergyGatedFusion):
         Constructs the 48-channel 2D contact map `m_2d` (B, 48, 149, 99) with `BatchNorm2d(momentum=0.05)`,
         refines with `InceptionNeXt2DBlock`, extracts intensity peaks via `GeMPool2d(p=3.0)` (`z_gem`)
         and 2D spatial peak RBF geometry via `TopKContactGeometryEncoder2D` (`z_geom`), fuses them via
         `BoundedEnergyGatedFusion` (`z_contact`), and applies `EpiCrossGate` (`z_epi_cross`).
      4. Unified 352-D Residual SwiGLU Classifier:
         Concatenates `[z_contact, z_epi_cross, f_ban, f_ban_gated, g, z_cls]` (352-D) ->
         `SwiGLU(352 -> 224 -> 128)` -> `SwiGLU(128 -> 128 -> 64)` -> Multi-Sample Dropout.
    """
    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        ban_rank: int = 16,
        drop_path: float = 0.10,
        gem_p: float = 3.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        contact_dynamic_channels = 48

        # 1. Stream 1: Global [CLS] Cross-Attention Stream
        self.cls_global = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.cross_attn_global = nn.MultiheadAttention(embed_dim, num_heads=num_heads, batch_first=False)
        self.norm_global = nn.LayerNorm(embed_dim)
        self.head_global = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(32, 1),
        )

        # 2. Stream 2: Low-Rank Bilinear Attention Network (BAN) Core & Epigenetic Gate
        self.ban = BilinearAttentionCore(
            embed_dim=embed_dim, num_heads=num_heads, rank=ban_rank, dropout=0.1
        )
        self.gate_ban = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )

        # 3. Stream 3: BAN-Guided 2D ContactNeXt + Top-K Contact Geometry Stream
        self.proj_e = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.LayerNorm(16),
        )
        self.proj_p = nn.Sequential(
            nn.Linear(embed_dim, 16),
            nn.LayerNorm(16),
        )
        self.ban_2d_proj = nn.Sequential(
            nn.Conv2d(num_heads, contact_dynamic_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(contact_dynamic_channels, momentum=0.05, track_running_stats=True),
            nn.SiLU(inplace=True),
        )
        self.ban_2d_scale = nn.Parameter(torch.ones(1, contact_dynamic_channels, 1, 1) * 0.2)

        self.inception_2d = InceptionNeXt2DBlock(
            in_channels=contact_dynamic_channels, expansion=2, drop_path=drop_path
        )
        self.gem_pool = GeMPool2d(p=gem_p, learnable=True)
        self.contact_geometry = TopKContactGeometryEncoder2D(
            in_channels=contact_dynamic_channels,
            out_dim=contact_dynamic_channels,
            num_rbf=16,
            max_peaks=12,
        )
        self.contact_fusion = BoundedEnergyGatedFusion(contact_dynamic_channels, max_mod=0.15)

        # 4. DEC-5.2 Upgrade: EpiCrossGate replaces scalar gate_epi
        self.epi_cross_gate = EpiCrossGate(
            contact_dim=contact_dynamic_channels,
            epi_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
        )

        # 5. Unified 2-Layer Residual SwiGLU Classifier:
        self.swiglu1 = SwiGLUBlock(in_features=352, hidden_features=224, out_features=128, dropout=0.2, res_from_norm=True)
        self.swiglu2 = SwiGLUBlock(in_features=128, hidden_features=128, out_features=64, dropout=0.2)
        self.norm_final = nn.LayerNorm(64)

        # 6. Multi-Sample Dropout Readout
        self.ms_dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4)])
        self.out_contact = nn.Linear(64, 1)

        _register_contiguous_conv2d_grad_hooks(self)

    def forward(
        self,
        stacked_norm: torch.Tensor,
        e_rep: torch.Tensor,
        p_rep: torch.Tensor,
        gene_token: torch.Tensor,
        enh_bins: Optional[torch.Tensor] = None,
        pro_bins: Optional[torch.Tensor] = None,
        epi_bins: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = stacked_norm.size(1)

        # --- Stream 1: Global [CLS] Cross-Attention Stream ---
        q_cls = self.cls_global.expand(-1, B, -1)
        attn_cls, w_readout = self.cross_attn_global(query=q_cls, key=stacked_norm, value=stacked_norm)
        z_cls = self.norm_global(q_cls + attn_cls).squeeze(0)  # (B, 64)
        logit_global = self.head_global(z_cls)  # (B, 1)

        # Batch-first sequence representations
        u = e_rep.transpose(0, 1).contiguous()  # (B, 149, 64)
        v = p_rep.transpose(0, 1).contiguous()  # (B, 99, 64)
        g = gene_token.squeeze(0)               # (B, 64)

        # --- Stream 2: Global Bilinear Attention Glimpse (BAN) ---
        f_ban, w_ban = self.ban(u, v)           # f_ban: (B, 64), w_ban: (B, 4, 149, 99)
        f_ban_gated = f_ban * self.gate_ban(g)  # (B, 64)

        # --- Stream 3: BAN-Guided Multi-Scale 2D ContactNeXt + Top-K Geometry ---
        e_16 = self.proj_e(u)  # (B, 149, 16)
        p_16 = self.proj_p(v)  # (B, 99, 16)

        # Memory-efficient channel-first construction (B, 48, 149, 99)
        e_ch = e_16.transpose(1, 2).unsqueeze(-1)  # (B, 16, 149, 1)
        p_ch = p_16.transpose(1, 2).unsqueeze(-2)  # (B, 16, 1, 99)

        m_2d = torch.cat([
            e_ch * p_ch,
            torch.abs(e_ch - p_ch),
            0.5 * (e_ch + p_ch),
        ], dim=1)  # (B, 48, 149, 99)

        # Inject scale-normalized 4-head BAN attention prior into the 2D contact tensor
        w_ban_norm = (w_ban * float(u.size(1) * v.size(1))).contiguous()
        m_2d = (m_2d + self.ban_2d_scale * self.ban_2d_proj(w_ban_norm)).contiguous()

        # Multi-Scale InceptionNeXt 2D Scan + GeM + Top-K Contact Geometry + BoundedEnergyGatedFusion
        m_refined = self.inception_2d(m_2d)                  # (B, 48, 149, 99)
        z_gem = self.gem_pool(m_refined)                     # (B, 48)
        z_geom = self.contact_geometry(m_refined)            # (B, 48)
        z_contact, energy_factor = self.contact_fusion(z_gem, z_geom, return_factor=True)  # (B, 48) bounded

        # --- Stream 4: DEC-5.2 Epi-CrossGate ---
        if epi_bins is None:
            if enh_bins is not None and pro_bins is not None:
                e_b = enh_bins.transpose(0, 1) if enh_bins.dim() == 3 and enh_bins.size(0) == 6 else enh_bins
                p_b = pro_bins.transpose(0, 1) if pro_bins.dim() == 3 and pro_bins.size(0) == 5 else pro_bins
                epi_bins = torch.cat([e_b, p_b], dim=1)  # (B, 11, 64)
            else:
                epi_bins = gene_token.transpose(0, 1).repeat(1, 11, 1)

        z_epi_cross, w_epi_cross = self.epi_cross_gate(z_contact, epi_bins)  # (B, 48)

        # --- Unified Fusion & 2-Layer Residual SwiGLU Classifier ---
        fused = torch.cat([z_contact, z_epi_cross, f_ban, f_ban_gated, g, z_cls], dim=-1)  # (B, 352)
        h1 = self.swiglu1(fused)                                                        # (B, 128)
        h2 = self.swiglu2(h1)                                                           # (B, 64)
        h_norm = self.norm_final(h2)                                                    # (B, 64)

        logit_contact = torch.stack(
            [self.out_contact(drop(h_norm)) for drop in self.ms_dropouts], dim=0
        ).mean(dim=0)

        logits_fp32 = 0.5 * logit_global.float() + 0.5 * logit_contact.float()
        probs = torch.sigmoid(logits_fp32)

        gem_p_val = self.gem_pool.p.detach() if self.gem_pool.learnable else torch.tensor(float(self.gem_pool.p))

        return probs, {
            "logits_fp32": logits_fp32,
            "w_readout": w_readout.detach(),
            "w_ban": w_ban.detach(),
            "w_contact_map": m_refined.mean(dim=1).detach(),
            "w_contact_raw": m_2d.mean(dim=1).detach(),
            "gem_p": gem_p_val,
            "energy_factor": energy_factor.detach(),
            "w_epi_cross": w_epi_cross.detach() if w_epi_cross is not None else None,
        }


# ---------------------------------------------------------------------------
# Unified Architecture: LegNeXt-DEC5.2
# ---------------------------------------------------------------------------
class LegNeXt_DEC5_2(nn.Module):
    """
    Model DEC-5.2: LegNeXt-DEC5.2 (Epi-CrossGate Readout + SmoothAsymmetricHardNegRankingLossDEC5_2)
    ================================================================================================
    Standalone implementation with zero external model dependencies.
    """
    def __init__(
        self,
        embed_dim: int = 64,
        stem_kernel_size: int = 31,
        num_heads: int = 8,
        expansion: int = 4,
        stem_dropout: float = 0.45,
        attn_dropout: float = 0.05,
        drop_path: float = 0.10,
        readout_heads: int = 4,
        ban_rank: int = 16,
        rc_prob: float = 0.5,
        rc_inference: bool = True,
        gem_p: float = 3.0,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        use_dlora: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.uses_genomic_distance = False
        self.rc_prob = float(rc_prob)
        self.rc_inference = bool(rc_inference)
        self.use_dlora = bool(use_dlora)

        # 1. Biological Reverse-Complement Engine (D-3 Innovation)
        self.rc_engine = ReverseComplementEngine()

        # 2. Foundation DNA Embeddings (Frozen initially) + Trainable D-LoRA Adapters
        embedding_matrix = load_base_embedding()
        self.embedding_en = nn.Embedding(4097, 1280)
        self.embedding_pr = nn.Embedding(4097, 1280)
        self.embedding_en.weight = nn.Parameter(embedding_matrix.clone(), requires_grad=False)
        self.embedding_pr.weight = nn.Parameter(embedding_matrix.clone(), requires_grad=False)

        if self.use_dlora:
            self.lora_en = DLoRAAdapter(
                num_embeddings=4097,
                embedding_dim=1280,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
            self.lora_pr = DLoRAAdapter(
                num_embeddings=4097,
                embedding_dim=1280,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
            )
        else:
            self.lora_en = None
            self.lora_pr = None

        # 3. Multi-Scale InceptionNeXt-1D Stems with Dual-Pooling SE (M-5 Golden Base)
        stem_kwargs = dict(
            in_channels=1280,
            embed_dim=embed_dim,
            stem_kernel_size=stem_kernel_size,
            expansion=expansion,
            dropout=stem_dropout,
            drop_path=drop_path,
        )
        self.enhancer_stem = InceptionWideStem1D_M5(**stem_kwargs)
        self.promoter_stem = InceptionWideStem1D_M5(**stem_kwargs)

        # 4. DEC-5 Balanced Epigenomic Encoder (Pre-Norm residual attention + separate pool LNs)
        self.epi_encoder = BalancedEpigenomicEncoder(
            embed_dim=embed_dim, num_heads=num_heads, dropout=attn_dropout
        )

        # 5. Bidirectional GRU Context
        self.gru1 = nn.GRU(input_size=embed_dim, hidden_size=embed_dim // 2, bidirectional=True, num_layers=2)
        self.gru2 = nn.GRU(input_size=embed_dim, hidden_size=embed_dim // 2, bidirectional=True, num_layers=2)

        # 6. Dual Self & Cross Attention + Post-Attention LN Fix
        self.self_attn_en = ImprovedAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=attn_dropout)
        self.self_attn_pr = ImprovedAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=attn_dropout)
        self.cross_attn_en = ImprovedAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=attn_dropout)
        self.cross_attn_pr = ImprovedAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=attn_dropout)
        self.norm_e_rep = nn.LayerNorm(embed_dim)
        self.norm_p_rep = nn.LayerNorm(embed_dim)
        self.norm_stacked = nn.LayerNorm(embed_dim)

        # 7. Hybrid BAN-Guided 2D ContactNeXt Readout Head & Loss
        self.readout_head = HybridBANContactNeXtReadoutHead(
            embed_dim=embed_dim,
            num_heads=readout_heads,
            ban_rank=ban_rank,
            drop_path=drop_path,
            gem_p=gem_p,
        )
        self.criterion = BCELossSafe()
        self.ranking_criterion = SmoothAsymmetricHardNegRankingLossDEC5_2()

    def count_trainable_params(self) -> int:
        """Return total number of active trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_params(self) -> int:
        """Return total number of parameters (trainable + frozen)."""
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def reparameterize(self) -> None:
        """Fuse multi-scale 1280-D stem branches in both stems for zero-overhead inference."""
        self.enhancer_stem.reparameterize()
        self.promoter_stem.reparameterize()

    def reverse_complement(self, seq_tensor: torch.Tensor) -> torch.Tensor:
        """Convenience method to reverse-complement a sequence tensor."""
        return self.rc_engine.reverse_complement(seq_tensor)

    def forward_single(
        self,
        enhancer_ids: torch.Tensor,
        promoter_ids: torch.Tensor,
        gene_data: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Executes a single forward pass combining Vocabulary-Fused D-LoRA + D-23 Backbone + Hybrid BAN-ContactNeXt DEC-5.2 Decoder.
        """
        # 1. Foundation Embedding lookup + Vocabulary-Space Fused D-LoRA Adaptation
        if self.use_dlora and self.lora_en is not None and self.lora_pr is not None:
            emb_en = self.lora_en.forward_fused(enhancer_ids, self.embedding_en.weight)
            emb_pr = self.lora_pr.forward_fused(promoter_ids, self.embedding_pr.weight)
        else:
            emb_en = self.embedding_en(enhancer_ids)
            emb_pr = self.embedding_pr(promoter_ids)
        e_emb = emb_en.permute(0, 2, 1)  # (B, 1280, L_e)
        p_emb = emb_pr.permute(0, 2, 1)  # (B, 1280, L_p)

        # 2. Epigenetic encoding (Log1p + 2D Matrix Layout + DWConv Spreading + Spatial MHA)
        gene_token, enh_bins, pro_bins, epi_weights = self.epi_encoder(gene_data)  # (1, B, 64)

        # 3. Multi-Scale Stem with Dual-Pooling SE
        e_stem = self.enhancer_stem(e_emb).permute(2, 0, 1)  # (149, B, 64)
        p_stem = self.promoter_stem(p_emb).permute(2, 0, 1)  # (99, B, 64)

        # 4. BiGRU context
        e_gru, _ = self.gru1(e_stem)  # (149, B, 64)
        p_gru, _ = self.gru2(p_stem)  # (99, B, 64)

        # 5. Self & Cross Attention + Post-Attention LN Fix
        e_self, w_e_self = self.self_attn_en(e_gru, e_gru, e_gru, need_weights=False)
        p_self, w_p_self = self.self_attn_pr(p_gru, p_gru, p_gru, need_weights=False)
        e_cross, w_e_cross = self.cross_attn_en(e_gru, p_gru, p_gru, need_weights=False)
        p_cross, w_p_cross = self.cross_attn_pr(p_gru, e_gru, e_gru, need_weights=False)

        e_rep = self.norm_e_rep(e_gru + e_self + e_cross)  # (149, B, 64)
        p_rep = self.norm_p_rep(p_gru + p_self + p_cross)  # (99, B, 64)

        # 6. Readout via Hybrid BAN-ContactNeXt + Top-K Contact Geometry + EpiCrossGate
        stacked = torch.cat([e_rep, p_rep, gene_token], dim=0)  # (249, B, 64)
        stacked_norm = self.norm_stacked(stacked)

        probs, readout_dict = self.readout_head(stacked_norm, e_rep, p_rep, gene_token, enh_bins=enh_bins, pro_bins=pro_bins)

        attn_dict = {
            "w_e_self": w_e_self,
            "w_p_self": w_p_self,
            "w_e_cross": w_e_cross,
            "w_p_cross": w_p_cross,
            "w_epi_en": epi_weights[0],
            "w_epi_pr": epi_weights[1],
            **readout_dict,
        }
        return probs, attn_dict

    def forward(
        self,
        enhancer_ids: torch.Tensor,
        promoter_ids: torch.Tensor,
        gene_data: torch.Tensor,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Unified Forward pass for LegNeXt-DEC5.2:
        - In Training Mode (self.training=True):
            Stochastic Reverse-Complement augmentation on (E, P) pairs with probability rc_prob.
        - In Evaluation / Inference Mode (self.training=False):
            If rc_inference is True:
              RC Equivariant Dual-Strand Inference:
                probs = 0.5 * forward(E, P, G) + 0.5 * forward(RC(E), RC(P), G)
            If rc_inference is False:
              Single forward pass.
        """
        if enhancer_ids.ndim == 1:
            enhancer_ids = enhancer_ids.unsqueeze(0)
        if promoter_ids.ndim == 1:
            promoter_ids = promoter_ids.unsqueeze(0)
        if gene_data.ndim == 1:
            gene_data = gene_data.unsqueeze(0)

        if self.training:
            if self.rc_prob > 0.0:
                B = enhancer_ids.size(0)
                flip_mask = torch.rand(B, device=enhancer_ids.device) < self.rc_prob
                if flip_mask.any():
                    e_rc = self.rc_engine.reverse_complement(enhancer_ids)
                    p_rc = self.rc_engine.reverse_complement(promoter_ids)
                    enhancer_ids = torch.where(flip_mask.unsqueeze(1), e_rc, enhancer_ids)
                    promoter_ids = torch.where(flip_mask.unsqueeze(1), p_rc, promoter_ids)

            return self.forward_single(enhancer_ids, promoter_ids, gene_data)

        else:
            if "eval_rc_consensus" in kwargs and kwargs["eval_rc_consensus"] is not None:
                use_rc = bool(kwargs["eval_rc_consensus"])
            elif "use_rc" in kwargs and kwargs["use_rc"] is not None:
                use_rc = bool(kwargs["use_rc"])
            elif "eval_rc_consensus" in self.__dict__:
                use_rc = bool(self.__dict__["eval_rc_consensus"])
            else:
                use_rc = bool(self.rc_inference)

            if use_rc:
                probs_fwd, attn_fwd = self.forward_single(enhancer_ids, promoter_ids, gene_data)
                e_rc = self.rc_engine.reverse_complement(enhancer_ids)
                p_rc = self.rc_engine.reverse_complement(promoter_ids)
                probs_rc, attn_rc = self.forward_single(e_rc, p_rc, gene_data)

                probs = 0.5 * probs_fwd + 0.5 * probs_rc

                attn_dict = dict(attn_fwd)
                if "logits_fp32" in attn_fwd and "logits_fp32" in attn_rc:
                    attn_dict["logits_fp32"] = 0.5 * attn_fwd["logits_fp32"] + 0.5 * attn_rc["logits_fp32"]
                if "w_contact_map" in attn_fwd and "w_contact_map" in attn_rc:
                    attn_dict["w_contact_map_rc"] = attn_rc["w_contact_map"]
                if "w_ban" in attn_fwd and "w_ban" in attn_rc:
                    attn_dict["w_ban_rc"] = attn_rc["w_ban"]
                if "w_epi_cross" in attn_fwd and "w_epi_cross" in attn_rc:
                    attn_dict["w_epi_cross_rc"] = attn_rc["w_epi_cross"]
                return probs, attn_dict
            else:
                return self.forward_single(enhancer_ids, promoter_ids, gene_data)


# ---------------------------------------------------------------------------
# PLA-EPI Locus-Geometry Components & Unified PLAEPI Model
# ---------------------------------------------------------------------------
class LocusGeometryEncoder(nn.Module):
    """
    Encodes genomic distance (16-dim Gaussian RBF over log1p(abs_dist))
    concatenated with locus competition + intervening 500bp chromatin features
    (default 67-D -> 16 + 67 = 83-D) -> LayerNorm -> Linear -> SiLU -> Dropout -> Linear(64).
    When `use_rbf=False`, omits the Gaussian RBF branch (no unused parameters for DDP)
    and projects the 67-D locus/chromatin features directly.
    """

    def __init__(
        self,
        num_locus_feats: int = 67,
        num_rbf: int = 16,
        out_dim: int = 64,
        dropout: float = 0.15,
        use_rbf: bool = True,
    ):
        super().__init__()
        self.num_locus_feats = num_locus_feats
        self.num_rbf = num_rbf
        self.out_dim = out_dim
        self.use_rbf = bool(use_rbf)

        if self.use_rbf:
            d_min = math.log1p(5e3)
            d_max = math.log1p(2e6)
            centers = torch.linspace(d_min, d_max, num_rbf, dtype=torch.float32)
            spacing = (d_max - d_min) / max(num_rbf - 1, 1)
            self.register_buffer("rbf_centers", centers, persistent=True)
            self.log_sigma = nn.Parameter(torch.full((num_rbf,), math.log(spacing), dtype=torch.float32))
            in_dim = num_rbf + num_locus_feats
        else:
            self.register_buffer("rbf_centers", None, persistent=False)
            self.log_sigma = None
            in_dim = num_locus_feats

        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, locus_feats: torch.Tensor) -> torch.Tensor:
        feats_fp32 = torch.nan_to_num(locus_feats.float(), nan=0.0, posinf=50.0, neginf=-50.0)
        if self.use_rbf:
            log_dist = feats_fp32[:, 0:1]
            sigma = torch.exp(self.log_sigma.clamp(min=-7.0, max=2.5)).clamp(min=1e-3, max=10.0).unsqueeze(0)
            rbf = torch.exp(-0.5 * ((log_dist - self.rbf_centers.unsqueeze(0)) / sigma) ** 2)
            combined = torch.cat([rbf, feats_fp32], dim=-1).to(dtype=self.net[0].weight.dtype)
        else:
            combined = feats_fp32.to(dtype=self.net[0].weight.dtype)
        return self.net(combined)


class LocusGeoReadoutHead(HybridBANContactNeXtReadoutHead):
    """
    Extends HybridBANContactNeXtReadoutHead with locus-geometry conditioning:
      - Adds a 16-D spatial bias from z_locus to the 2D contact projections (e_16, p_16)
      - Adds residual biases from z_locus to z_cls (64-D) and z_contact (48-D)
      - Appends z_locus (64-D) directly into the unified SwiGLU fusion (352 + 64 = 416-D)
    When `use_residual_readout=False`, omits the three zero-init residual projection layers
    (no unused parameters for DDP) and performs plain concatenation of z_locus into SwiGLU.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        ban_rank: int = 16,
        drop_path: float = 0.10,
        gem_p: float = 3.0,
        locus_dim: int = 64,
        use_residual_readout: bool = True,
    ):
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            ban_rank=ban_rank,
            drop_path=drop_path,
            gem_p=gem_p,
        )
        self.locus_dim = int(locus_dim)
        self.use_residual_readout = bool(use_residual_readout)

        if self.use_residual_readout:
            self.locus_to_16 = nn.Linear(locus_dim, 16)
            self.locus_to_cls = nn.Linear(locus_dim, embed_dim)
            self.locus_to_contact = nn.Linear(locus_dim, 48)

            nn.init.zeros_(self.locus_to_16.weight)
            nn.init.zeros_(self.locus_to_16.bias)
            nn.init.zeros_(self.locus_to_cls.weight)
            nn.init.zeros_(self.locus_to_cls.bias)
            nn.init.zeros_(self.locus_to_contact.weight)
            nn.init.zeros_(self.locus_to_contact.bias)
        else:
            self.locus_to_16 = None
            self.locus_to_cls = None
            self.locus_to_contact = None

        self.swiglu1 = SwiGLUBlock(
            in_features=352 + locus_dim,
            hidden_features=224,
            out_features=128,
            dropout=0.2,
            res_from_norm=True,
        )
        _register_contiguous_conv2d_grad_hooks(self)

    def forward(
        self,
        stacked_norm: torch.Tensor,
        e_rep: torch.Tensor,
        p_rep: torch.Tensor,
        gene_token: torch.Tensor,
        enh_bins: Optional[torch.Tensor] = None,
        pro_bins: Optional[torch.Tensor] = None,
        epi_bins: Optional[torch.Tensor] = None,
        z_locus: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = stacked_norm.size(1)
        if z_locus is None:
            z_locus = torch.zeros(
                (B, self.locus_dim),
                device=stacked_norm.device,
                dtype=stacked_norm.dtype,
            )

        q_cls = self.cls_global.expand(-1, B, -1)
        attn_cls, w_readout = self.cross_attn_global(query=q_cls, key=stacked_norm, value=stacked_norm)
        z_cls = self.norm_global(q_cls + attn_cls).squeeze(0)
        if self.use_residual_readout and self.locus_to_cls is not None:
            z_cls = z_cls + self.locus_to_cls(z_locus)
        logit_global = self.head_global(z_cls)

        u = e_rep.transpose(0, 1).contiguous()
        v = p_rep.transpose(0, 1).contiguous()
        g = gene_token.squeeze(0)

        f_ban, w_ban = self.ban(u, v)
        f_ban_gated = f_ban * self.gate_ban(g)

        e_16 = self.proj_e(u)
        p_16 = self.proj_p(v)
        if self.use_residual_readout and self.locus_to_16 is not None:
            locus_16 = self.locus_to_16(z_locus).unsqueeze(1)
            e_16 = e_16 + locus_16
            p_16 = p_16 + locus_16

        e_ch = e_16.transpose(1, 2).unsqueeze(-1)
        p_ch = p_16.transpose(1, 2).unsqueeze(-2)

        m_2d = torch.cat([
            e_ch * p_ch,
            torch.abs(e_ch - p_ch),
            0.5 * (e_ch + p_ch),
        ], dim=1)

        w_ban_norm = (w_ban * float(u.size(1) * v.size(1))).contiguous()
        m_2d = (m_2d + self.ban_2d_scale * self.ban_2d_proj(w_ban_norm)).contiguous()

        m_refined = self.inception_2d(m_2d)
        z_gem = self.gem_pool(m_refined)
        z_geom = self.contact_geometry(m_refined)
        z_contact, energy_factor = self.contact_fusion(z_gem, z_geom, return_factor=True)
        if self.use_residual_readout and self.locus_to_contact is not None:
            z_contact = z_contact + self.locus_to_contact(z_locus)

        if epi_bins is None:
            if enh_bins is not None and pro_bins is not None:
                e_b = enh_bins.transpose(0, 1) if enh_bins.dim() == 3 and enh_bins.size(0) == 6 else enh_bins
                p_b = pro_bins.transpose(0, 1) if pro_bins.dim() == 3 and pro_bins.size(0) == 5 else pro_bins
                epi_bins = torch.cat([e_b, p_b], dim=1)
            else:
                epi_bins = gene_token.transpose(0, 1).repeat(1, 11, 1)

        z_epi_cross, w_epi_cross = self.epi_cross_gate(z_contact, epi_bins)

        fused = torch.cat([z_contact, z_epi_cross, f_ban, f_ban_gated, g, z_cls, z_locus], dim=-1)
        h1 = self.swiglu1(fused)
        h2 = self.swiglu2(h1)
        h_norm = self.norm_final(h2)

        logit_contact = torch.stack(
            [self.out_contact(drop(h_norm)) for drop in self.ms_dropouts], dim=0
        ).mean(dim=0)

        logits_fp32 = 0.5 * logit_global.float() + 0.5 * logit_contact.float()
        probs = torch.sigmoid(logits_fp32)

        gem_p_val = self.gem_pool.p.detach() if self.gem_pool.learnable else torch.tensor(float(self.gem_pool.p))

        return probs, {
            "logits_fp32": logits_fp32,
            "w_readout": w_readout.detach(),
            "w_ban": w_ban.detach(),
            "w_contact_map": m_refined.mean(dim=1).detach(),
            "w_contact_raw": m_2d.mean(dim=1).detach(),
            "gem_p": gem_p_val,
            "energy_factor": energy_factor.detach(),
            "w_epi_cross": w_epi_cross.detach() if w_epi_cross is not None else None,
        }


def _resolve_locus_feats_tensor(
    batch_size: int,
    device: torch.device,
    dist_data: Optional[torch.Tensor],
    locus_feats: Optional[torch.Tensor],
    num_locus_feats: int = 67,
) -> torch.Tensor:
    if locus_feats is not None:
        if locus_feats.ndim == 1:
            locus_feats = locus_feats.unsqueeze(0)
        if locus_feats.size(-1) != num_locus_feats:
            raise ValueError(
                f"Expected locus_feats with last dim {num_locus_feats}, got shape {tuple(locus_feats.shape)}"
            )
        return locus_feats
    feats = torch.zeros((batch_size, num_locus_feats), device=device, dtype=torch.float32)
    if dist_data is not None:
        d = torch.nan_to_num(dist_data.float().reshape(batch_size), nan=0.0, posinf=1e9, neginf=-1e9)
        abs_log = torch.log1p(d.abs())
        feats[:, 0] = abs_log
        if num_locus_feats > 1:
            feats[:, 1] = torch.sign(d) * abs_log
    return feats


class PLAEPI(LegNeXt_DEC5_2):
    """
    PLA-EPI: Path- and Locus-Aware Enhancer-Promoter Interaction Network.
    LegNeXt-DEC5.2 backbone augmented with Genomic Distance RBF +
    67-D leakage-free locus competition & 500bp intervening chromatin encoder.

    Ablation flags (all default True -> exact 11,676,378-param full PLA-EPI):
      - `use_locus=False`: backbone-only (omits locus_encoder & keeps 352-D readout head)
      - `use_rbf=False`: omits 16-D Gaussian RBF distance encoding in LocusGeometryEncoder
      - `use_dlora=False`: omits D-LoRA adapters on DNA embeddings
      - `use_residual_readout=False`: omits zero-init residual projections in LocusGeoReadoutHead
    """

    def __init__(
        self,
        embed_dim: int = 64,
        stem_kernel_size: int = 31,
        num_heads: int = 8,
        expansion: int = 4,
        stem_dropout: float = 0.45,
        attn_dropout: float = 0.05,
        drop_path: float = 0.10,
        readout_heads: int = 4,
        ban_rank: int = 16,
        rc_prob: float = 0.5,
        rc_inference: bool = True,
        gem_p: float = 3.0,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        locus_dim: int = 67,
        use_locus: bool = True,
        use_rbf: bool = True,
        use_dlora: bool = True,
        use_residual_readout: bool = True,
    ):
        super().__init__(
            embed_dim=embed_dim,
            stem_kernel_size=stem_kernel_size,
            num_heads=num_heads,
            expansion=expansion,
            stem_dropout=stem_dropout,
            attn_dropout=attn_dropout,
            drop_path=drop_path,
            readout_heads=readout_heads,
            ban_rank=ban_rank,
            rc_prob=rc_prob,
            rc_inference=rc_inference,
            gem_p=gem_p,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_dlora=use_dlora,
        )
        self.use_locus = bool(use_locus)
        self.use_rbf = bool(use_rbf)
        self.use_residual_readout = bool(use_residual_readout)
        self.uses_genomic_distance = self.use_locus
        self.uses_locus_features = self.use_locus
        self.locus_dim = int(locus_dim)

        if self.use_locus:
            self.locus_encoder = LocusGeometryEncoder(
                num_locus_feats=self.locus_dim,
                num_rbf=16,
                out_dim=embed_dim,
                dropout=0.15,
                use_rbf=self.use_rbf,
            )
            self.readout_head = LocusGeoReadoutHead(
                embed_dim=embed_dim,
                num_heads=readout_heads,
                ban_rank=ban_rank,
                drop_path=drop_path,
                gem_p=gem_p,
                locus_dim=embed_dim,
                use_residual_readout=self.use_residual_readout,
            )
        else:
            self.locus_encoder = None

    def _resolve_locus_feats(
        self,
        batch_size: int,
        device: torch.device,
        dist_data: Optional[torch.Tensor],
        locus_feats: Optional[torch.Tensor],
    ) -> torch.Tensor:
        return _resolve_locus_feats_tensor(
            batch_size, device, dist_data, locus_feats, num_locus_feats=self.locus_dim
        )

    def forward_single(
        self,
        e_ids: torch.Tensor,
        p_ids: torch.Tensor,
        gene_data: torch.Tensor,
        dist_data: Optional[torch.Tensor] = None,
        locus_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.use_dlora and self.lora_en is not None and self.lora_pr is not None:
            emb_en = self.lora_en.forward_fused(e_ids, self.embedding_en.weight)
            emb_pr = self.lora_pr.forward_fused(p_ids, self.embedding_pr.weight)
        else:
            emb_en = self.embedding_en(e_ids)
            emb_pr = self.embedding_pr(p_ids)
        e_emb = emb_en.permute(0, 2, 1)
        p_emb = emb_pr.permute(0, 2, 1)

        gene_token, enh_bins, pro_bins, epi_weights = self.epi_encoder(gene_data)

        e_stem = self.enhancer_stem(e_emb).permute(2, 0, 1)
        p_stem = self.promoter_stem(p_emb).permute(2, 0, 1)

        e_gru, _ = self.gru1(e_stem)
        p_gru, _ = self.gru2(p_stem)

        e_self, w_e_self = self.self_attn_en(e_gru, e_gru, e_gru, need_weights=False)
        p_self, w_p_self = self.self_attn_pr(p_gru, p_gru, p_gru, need_weights=False)
        e_cross, w_e_cross = self.cross_attn_en(e_gru, p_gru, p_gru, need_weights=False)
        p_cross, w_p_cross = self.cross_attn_pr(p_gru, e_gru, e_gru, need_weights=False)

        e_rep = self.norm_e_rep(e_gru + e_self + e_cross)
        p_rep = self.norm_p_rep(p_gru + p_self + p_cross)

        stacked = torch.cat([e_rep, p_rep, gene_token], dim=0)
        stacked_norm = self.norm_stacked(stacked)

        if self.use_locus and self.locus_encoder is not None:
            resolved_locus = self._resolve_locus_feats(
                e_ids.size(0), e_ids.device, dist_data, locus_feats
            )
            z_locus = self.locus_encoder(resolved_locus)
            probs, readout_dict = self.readout_head(
                stacked_norm,
                e_rep,
                p_rep,
                gene_token,
                enh_bins=enh_bins,
                pro_bins=pro_bins,
                z_locus=z_locus,
            )
        else:
            probs, readout_dict = self.readout_head(
                stacked_norm,
                e_rep,
                p_rep,
                gene_token,
                enh_bins=enh_bins,
                pro_bins=pro_bins,
            )

        attn_dict = {
            "w_e_self": w_e_self,
            "w_p_self": w_p_self,
            "w_e_cross": w_e_cross,
            "w_p_cross": w_p_cross,
            "w_epi_en": epi_weights[0],
            "w_epi_pr": epi_weights[1],
            **readout_dict,
        }
        return probs, attn_dict

    def forward(
        self,
        e_ids: torch.Tensor,
        p_ids: torch.Tensor,
        gene_data: torch.Tensor,
        dist_data: Optional[torch.Tensor] = None,
        locus_feats: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if e_ids.ndim == 1:
            e_ids = e_ids.unsqueeze(0)
        if p_ids.ndim == 1:
            p_ids = p_ids.unsqueeze(0)
        if gene_data.ndim == 1:
            gene_data = gene_data.unsqueeze(0)

        if self.training:
            if self.rc_prob > 0.0:
                B = e_ids.size(0)
                flip_mask = torch.rand(B, device=e_ids.device) < self.rc_prob
                if flip_mask.any():
                    e_rc = self.rc_engine.reverse_complement(e_ids)
                    p_rc = self.rc_engine.reverse_complement(p_ids)
                    e_ids = torch.where(flip_mask.unsqueeze(1), e_rc, e_ids)
                    p_ids = torch.where(flip_mask.unsqueeze(1), p_rc, p_ids)

            return self.forward_single(
                e_ids, p_ids, gene_data, dist_data=dist_data, locus_feats=locus_feats
            )

        else:
            if "eval_rc_consensus" in kwargs and kwargs["eval_rc_consensus"] is not None:
                use_rc = bool(kwargs["eval_rc_consensus"])
            elif "use_rc" in kwargs and kwargs["use_rc"] is not None:
                use_rc = bool(kwargs["use_rc"])
            elif "eval_rc_consensus" in self.__dict__:
                use_rc = bool(self.__dict__["eval_rc_consensus"])
            else:
                use_rc = bool(self.rc_inference)

            if use_rc:
                probs_fwd, attn_fwd = self.forward_single(
                    e_ids, p_ids, gene_data, dist_data=dist_data, locus_feats=locus_feats
                )
                e_rc = self.rc_engine.reverse_complement(e_ids)
                p_rc = self.rc_engine.reverse_complement(p_ids)
                probs_rc, attn_rc = self.forward_single(
                    e_rc, p_rc, gene_data, dist_data=dist_data, locus_feats=locus_feats
                )

                probs = 0.5 * probs_fwd + 0.5 * probs_rc

                attn_dict = dict(attn_fwd)
                if "logits_fp32" in attn_fwd and "logits_fp32" in attn_rc:
                    attn_dict["logits_fp32"] = 0.5 * attn_fwd["logits_fp32"] + 0.5 * attn_rc["logits_fp32"]
                if "w_contact_map" in attn_fwd and "w_contact_map" in attn_rc:
                    attn_dict["w_contact_map_rc"] = attn_rc["w_contact_map"]
                if "w_ban" in attn_fwd and "w_ban" in attn_rc:
                    attn_dict["w_ban_rc"] = attn_rc["w_ban"]
                if "w_epi_cross" in attn_fwd and "w_epi_cross" in attn_rc:
                    attn_dict["w_epi_cross_rc"] = attn_rc["w_epi_cross"]
                return probs, attn_dict
            else:
                return self.forward_single(
                    e_ids, p_ids, gene_data, dist_data=dist_data, locus_feats=locus_feats
                )


def build_dec5_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 1e-3,
    emb_lr: Optional[float] = None,
    emb_lr_ratio: float = 0.35,
    include_epi_cross_gate_no_decay: bool = False,
    verbose: bool = False,
) -> List[Dict]:
    """
    Parameter-Group Partitioning for LegNeXt-DEC5.2:
    1. Backbone Group (decay_params): lr = base_lr, weight_decay = weight_decay
    2. Fragile / Gate / Norm Group (no_decay_params): lr = base_lr, weight_decay = 0.0
    3. Pretrained Token Embedding Group (emb_params): lr = effective_emb_lr, weight_decay = 0.0
    """
    effective_emb_lr = emb_lr if emb_lr is not None else base_lr * emb_lr_ratio
    base_no_decay = [
        "ban_2d_scale",
        "log_rbf_widths",
        "rbf_centers",
        "gem_p",
        "gem_pool.p_",
        "layer_scale",
        "stem_scale",
        "channel_scale",
        "energy_gate",
        "geom_scale",
        "log_sigma",
        "log_eps",
        "logit_tau",
        "raw_tau_",
        "dustbin",
        "radial_",
        "saliency_",
    ]
    if include_epi_cross_gate_no_decay:
        base_no_decay.append("epi_cross_gate")
    no_decay_substrings = tuple(base_no_decay)

    norm_module_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.LocalResponseNorm,
    )
    if hasattr(nn, "RMSNorm"):
        norm_module_types = norm_module_types + (nn.RMSNorm,)
    norm_param_ids = {
        id(p)
        for mod in model.modules()
        if isinstance(mod, norm_module_types) or "RMSNorm" in type(mod).__name__
        for p in mod.parameters(recurse=False)
    }

    decay_params, no_decay_params, emb_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name:
            emb_params.append(param)
        elif (
            param.ndim <= 1
            or (param.squeeze().ndim <= 1 and not name.endswith(".weight"))
            or id(param) in norm_param_ids
            or name == "bias"
            or name.endswith(".bias")
            or name.endswith(".in_proj_bias")
            or any(sub in name for sub in no_decay_substrings)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay, "name": "backbone_decay"},
        {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0, "name": "fragile_no_decay"},
    ]
    if emb_params:
        groups.append({"params": emb_params, "lr": effective_emb_lr, "weight_decay": 0.0, "name": "embedding_no_decay"})

    if verbose:
        print(f"[DEC-5 OPTIMIZER] Group 0 (Backbone Decay, WD={weight_decay}): {sum(p.numel() for p in decay_params):,} params ({len(decay_params)} tensors, LR={base_lr:.6e})")
        print(f"[DEC-5 OPTIMIZER] Group 1 (No-Decay Fragile/Norms/Biases, WD=0.0): {sum(p.numel() for p in no_decay_params):,} params ({len(no_decay_params)} tensors, LR={base_lr:.6e})")
        if emb_params:
            print(f"[DEC-5 OPTIMIZER] Group 2 (Pretrained Embeddings, WD=0.0): {sum(p.numel() for p in emb_params):,} params ({len(emb_params)} tensors, LR={effective_emb_lr:.6e})")
    return groups


def build_legnext_dec5_2(**kwargs) -> LegNeXt_DEC5_2:
    """Factory used by train.py (`--model dec5_2`)."""
    return LegNeXt_DEC5_2(**kwargs)


build_pla_epi_param_groups = build_dec5_param_groups


ABLATION_MODES: Tuple[str, ...] = (
    "full",
    "no_locus",
    "locus7_only",
    "no_spatial8",
    "path60_only",
    "no_epigen55",
    "no_dlora",
    "simple_concat",
    "bce_only",
)


def get_ablation_model_kwargs(ablation: str = "full") -> Dict[str, object]:
    """Return `PLAEPI` constructor kwargs for a given ablation mode."""
    mode = str(ablation).strip().lower()
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation mode '{ablation}'. Expected one of {ABLATION_MODES}.")
    if mode == "no_locus":
        return {"use_locus": False}
    if mode == "path60_only":
        return {"use_rbf": False}
    if mode == "no_dlora":
        return {"use_dlora": False}
    if mode == "simple_concat":
        return {"use_rbf": False, "use_residual_readout": False}
    return {}


def apply_ablation_input_masks(
    ablation: str,
    g_data: torch.Tensor,
    locus_feats: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply deterministic input zero-masking for a given ablation mode (used in both train & eval)."""
    mode = str(ablation).strip().lower()
    if mode == "full" or mode in ("no_dlora", "simple_concat", "bce_only"):
        return g_data, locus_feats
    if mode == "no_locus":
        return g_data, torch.zeros_like(locus_feats)
    if mode == "locus7_only":
        masked = locus_feats.clone()
        masked[:, 7:67] = 0.0
        return g_data, masked
    if mode == "no_spatial8":
        masked = locus_feats.clone()
        masked[:, 27:67] = 0.0
        return g_data, masked
    if mode == "path60_only":
        masked = locus_feats.clone()
        masked[:, 0:7] = 0.0
        return g_data, masked
    if mode == "no_epigen55":
        return torch.zeros_like(g_data), locus_feats
    raise ValueError(f"Unknown ablation mode '{ablation}'. Expected one of {ABLATION_MODES}.")


def build_pla_epi(ablation: str = "full", **kwargs) -> PLAEPI:
    """Factory for PLA-EPI (`--model pla_epi`), with optional ablation configuration."""
    ablation_kwargs = get_ablation_model_kwargs(ablation)
    ablation_kwargs.update(kwargs)
    return PLAEPI(**ablation_kwargs)
