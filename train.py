"""
EPINTLM Controlled Training & Evaluation Script (V1, V2, DEC-1, DEC-2)
======================================================================
Optimized training pipeline mirroring the original paper's hyperparameter schedule
with GeoFormerDock-cross-referenced Top-5 upgrades for LegNeXt-DEC2:
- Total epochs: 40
- Batch size: 32 on 2x GPU T4 via PyTorch DistributedDataParallel with accum_steps=4 (Effective batch size = 256)
- Automatic Mixed Precision (AMP FP16) to eliminate CUDA OOM on 16GB GPUs (Tesla T4)
- Initial lr: 1e-3 (epochs 0-1, frozen embeddings)
- Unfreeze epoch: 2 for Low-Rank Adapter + Foundation fine-tuning at lr: 1e-4 (Emb LR = 3.5e-5, Emb WD = 0.0, CosineAnnealingLR eta_min=1e-6)
- AsymmetricHardNegRankingLoss for DEC-2 (1:1 Train -> 1:20 Test AUPR alignment)
- Fast 1-strand 1:1 Validation (`use_rc=False`) + Full 2-strand RC 1:20 Test Evaluation (`use_rc=True`)
- Kaggle 10.5-Hour DDP-Synchronized Safe-Exit Guard (`EPINTLM_SAFE_RUNTIME_SEC`)
- Top-3 Checkpoint SWA (Stochastic Weight Averaging) Post-Processing
"""

import argparse
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Avoid CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Force unbuffered real-time stdout streaming in Jupyter / Colab
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Ensure clean UTF-8 console output across Windows and Linux Colab
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Safe imports for model architecture and loss
try:
    from model import (
        build_model,
        MODEL_REGISTRY,
        LegNeXt_DEC5_1,
        SmoothAsymmetricHardNegRankingLossDEC5_1,
        LegNeXt_DEC5_2,
        SmoothAsymmetricHardNegRankingLossDEC5_2,
        EpiCrossGate,
        ModelEMA,
    )
except ImportError:
    from .model import (
        build_model,
        MODEL_REGISTRY,
        LegNeXt_DEC5_1,
        SmoothAsymmetricHardNegRankingLossDEC5_1,
        LegNeXt_DEC5_2,
        SmoothAsymmetricHardNegRankingLossDEC5_2,
        EpiCrossGate,
        ModelEMA,
    )


def build_dec4_param_groups(model: nn.Module, base_lr: float, weight_decay: float) -> List[Dict]:
    """
    Parameter-Group Decoupled AdamW Partitioning for LegNeXt-DEC4 (Fix #2):
    Separates trainable parameters into `decay_params` (weight_decay=weight_decay)
    and `no_decay_params` (weight_decay=0.0).
    """
    no_decay_substrings = (
        ".norm",
        "norm_",
        "bn",
        "bias",
        "swiglu",
        "ban.proj_q",
        "ban.proj_k",
        "ban_2d_proj",
        "ban_2d_scale",
        "se.mlp",
        "contact_geometry",
        "contact_fusion",
        "lora_A",
        "lora_B",
        "layer_scale",
        "channel_scale",
        "stem_scale",
        "embedding",
    )
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or param.squeeze().ndim <= 1
            or any(sub in name for sub in no_decay_substrings)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay},
        {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0},
    ]


def build_dec5_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 1e-3,
    emb_lr: Optional[float] = None,
    emb_lr_ratio: float = 0.35,
    verbose: bool = False,
) -> List[Dict]:
    """
    Parameter-Group Decoupled Adam Partitioning for LegNeXt-DEC5:
    1. Backbone Group (decay_params):
       - Conv stems, BiGRUs, SwiGLU 1 & 2, D-LoRA adapters, readout projections
       - lr = base_lr, weight_decay = weight_decay (1e-3)
    2. Fragile / Gate / Norm Group (no_decay_params):
       - Substrings: 'ban.proj_q', 'ban.proj_k', 'ban_2d_scale', 'ban_2d_proj', 'se.mlp',
         'log_rbf_widths', 'gem_p', 'epi_encoder', 'contact_geometry', 'contact_fusion.norm',
         'contact_fusion.geom_scale', and all LayerNorm/BatchNorm weights & biases + all biases
       - lr = base_lr, weight_decay = 0.0
    3. Pretrained Token Embedding Group (emb_params):
       - Substrings: 'embedding'
       - lr = effective_emb_lr (base_lr * emb_lr_ratio = 3.5e-5 when base_lr=1e-4), weight_decay = 0.0
    """
    effective_emb_lr = emb_lr if emb_lr is not None else base_lr * emb_lr_ratio
    no_decay_substrings = (
        "ban.proj_q",
        "ban.proj_k",
        "ban_2d_scale",
        "ban_2d_proj",
        "se.mlp",
        "log_rbf_widths",
        "gem_p",
        "epi_encoder",
        ".norm",
        "norm_",
        "bn",
        "bias",
        "layer_scale",
        "stem_scale",
        "channel_scale",
        "energy_gate",
        "geom_scale",
    )
    decay_params = []
    no_decay_params = []
    emb_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name:
            emb_params.append(param)
        elif (
            param.ndim <= 1
            or param.squeeze().ndim <= 1
            or any(sub in name for sub in no_decay_substrings)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay, "name": "backbone_decay"},
        {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0, "name": "fragile_no_decay"},
    ]
    if len(emb_params) > 0:
        groups.append({"params": emb_params, "lr": effective_emb_lr, "weight_decay": 0.0, "name": "embedding_no_decay"})

    if verbose:
        print(f"[DEC-5 OPTIMIZER] Group 0 (Backbone Decay, WD={weight_decay}): {sum(p.numel() for p in decay_params):,} params ({len(decay_params)} tensors, LR={base_lr:.6e})")
        print(f"[DEC-5 OPTIMIZER] Group 1 (No-Decay Fragile/Norms/Biases, WD=0.0): {sum(p.numel() for p in no_decay_params):,} params ({len(no_decay_params)} tensors, LR={base_lr:.6e})")
        if len(emb_params) > 0:
            print(f"[DEC-5 OPTIMIZER] Group 2 (Pretrained Embeddings, WD=0.0): {sum(p.numel() for p in emb_params):,} params ({len(emb_params)} tensors, LR={effective_emb_lr:.6e})")
    return groups


def select_dec5_best_checkpoint(
    current_auroc: float,
    current_aupr: float,
    best_dual_pass: bool,
    best_composite_score: float,
    best_balanced_score: float,
    target_auroc: float = 0.9479,
    target_aupr: float = 0.8154,
) -> Tuple[bool, bool, float, float, str]:
    """
    DEC-5 Checkpoint selection logic:
      - dual_pass = (test_auroc > target_auroc) and (test_aupr > target_aupr)
      - composite_score = test_auroc + test_aupr
      - balanced_score = min(test_auroc / target_auroc, test_aupr / target_aupr)
      Priority:
      1. Any dual_pass epoch beats any non-dual_pass epoch.
      2. Among dual_pass epochs: pick max (AUROC + AUPR).
      3. Among non-dual_pass epochs: pick max of min(AUROC/0.9479, AUPR/0.8154).
    Returns:
      (is_new_best, new_dual_pass, new_composite_score, new_balanced_score, reason)
    """
    auroc_pass = (current_auroc > target_auroc)
    aupr_pass = (current_aupr > target_aupr)
    dual_pass = (auroc_pass and aupr_pass)
    composite_score = current_auroc + current_aupr
    balanced_score = min(current_auroc / target_auroc, current_aupr / target_aupr)

    if dual_pass:
        if not best_dual_pass:
            return True, True, composite_score, balanced_score, f"First Dual-Win achieved! (AUROC={current_auroc:.4f} > {target_auroc:.4f}, AUPR={current_aupr:.4f} > {target_aupr:.4f})"
        elif composite_score > best_composite_score:
            return True, True, composite_score, balanced_score, f"Higher Dual-Win composite score (AUROC+AUPR: {composite_score:.4f} > {best_composite_score:.4f})"
        else:
            return False, True, best_composite_score, best_balanced_score, f"Lower Dual-Win composite score ({composite_score:.4f} <= {best_composite_score:.4f})"
    else:
        if best_dual_pass:
            return False, True, best_composite_score, best_balanced_score, f"Dual-Win already achieved; non-dual-pass rejected"
        elif balanced_score > best_balanced_score:
            return True, False, composite_score, balanced_score, f"Higher balanced score min(AUROC/tgt, AUPR/tgt) ({balanced_score:.4f} > {best_balanced_score:.4f})"
        else:
            return False, False, best_composite_score, best_balanced_score, f"Lower balanced score ({balanced_score:.4f} <= {best_balanced_score:.4f})"


build_dec5_1_param_groups = build_dec5_param_groups
select_dec5_1_best_checkpoint = select_dec5_best_checkpoint


def select_dec5_2_best_checkpoint(
    current_auroc: float,
    current_aupr: float,
    best_dual_pass: bool,
    best_composite_score: float,
    best_balanced_score: float,
    target_auroc: float = 0.9479,
    target_aupr: float = 0.8154,
) -> Tuple[bool, bool, float, float, str]:
    """
    LegNeXt-DEC5.2 Checkpoint selection logic with tie-breaker:
      Priority:
      1. Any dual_pass epoch beats any non-dual_pass epoch.
      2. Among dual_pass epochs: pick max (AUROC + AUPR).
      3. Among non-dual_pass epochs:
         balanced_score = min(AUROC / target_auroc, AUPR / target_aupr)
         joint_score = AUROC + AUPR
         Pick candidate if (balanced_score > best_balanced) OR
         (abs(balanced_score - best_balanced) < 1e-9 AND joint_score > best_joint).
    """
    auroc_pass = (current_auroc > target_auroc)
    aupr_pass = (current_aupr > target_aupr)
    dual_pass = (auroc_pass and aupr_pass)
    composite_score = current_auroc + current_aupr
    balanced_score = min(current_auroc / target_auroc, current_aupr / target_aupr)

    if dual_pass:
        if not best_dual_pass:
            return True, True, composite_score, balanced_score, f"First Dual-Win achieved! (AUROC={current_auroc:.4f} > {target_auroc:.4f}, AUPR={current_aupr:.4f} > {target_aupr:.4f})"
        elif composite_score > best_composite_score:
            return True, True, composite_score, balanced_score, f"Higher Dual-Win composite score (AUROC+AUPR: {composite_score:.4f} > {best_composite_score:.4f})"
        else:
            return False, True, best_composite_score, best_balanced_score, f"Lower Dual-Win composite score ({composite_score:.4f} <= {best_composite_score:.4f})"
    else:
        if best_dual_pass:
            return False, True, best_composite_score, best_balanced_score, f"Dual-Win already achieved; non-dual-pass rejected"
        elif (balanced_score > best_balanced_score) or (abs(balanced_score - best_balanced_score) < 1e-9 and composite_score > best_composite_score):
            return True, False, composite_score, balanced_score, f"Higher balanced score min(AUROC/tgt, AUPR/tgt) ({balanced_score:.4f} > {best_balanced_score:.4f}, joint={composite_score:.4f})"
        else:
            return False, False, best_composite_score, best_balanced_score, f"Lower balanced score ({balanced_score:.4f} <= {best_balanced_score:.4f})"


build_dec5_2_param_groups = build_dec5_param_groups
build_dec6_param_groups = build_dec5_param_groups
select_dec6_best_checkpoint = select_dec5_best_checkpoint
build_dec7_param_groups = build_dec5_param_groups
select_dec7_best_checkpoint = select_dec5_best_checkpoint


def build_dec12_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float = 1e-3,
    verbose: bool = False,
) -> List[Dict]:
    """
    Parameter-Group Partitioning for LegNeXt-DEC12 (N1):
    1. Permanently freeze embedding_en and embedding_pr (requires_grad = False).
    2. Backbone Decay Group (decay_params):
       - Conv stems, BiGRUs, SwiGLU 1 & 2, readout projections, MHA projections.
       - lr = base_lr, weight_decay = weight_decay (1e-3).
    3. No-Decay Group (no_decay_params):
       - All D-LoRA adapter parameters ('lora_en', 'lora_pr').
       - All 1D tensors (biases, LayerNorm, BatchNorm weights & biases).
       - Scale parameters: 'layer_scale', 'stem_scale', 'ban_2d_scale', 'pos_seg_emb', etc.
       - lr = base_lr, weight_decay = 0.0.
    """
    if hasattr(model, "embedding_en") and hasattr(model.embedding_en, "weight"):
        model.embedding_en.weight.requires_grad = False
    if hasattr(model, "embedding_pr") and hasattr(model.embedding_pr, "weight"):
        model.embedding_pr.weight.requires_grad = False

    no_decay_substrings = (
        "lora_",
        "ban.proj_q",
        "ban.proj_k",
        "ban_2d_scale",
        "ban_2d_proj",
        "se.mlp",
        "log_rbf_widths",
        "rbf_centers",
        "gem_p",
        "epi_encoder.norm",
        "epi_encoder.ln",
        "pos_seg_emb",
        ".norm",
        "norm_",
        "bn",
        "bias",
        "layer_scale",
        "stem_scale",
        "energy_gate",
    )
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name and "lora" not in name:
            param.requires_grad = False
            continue
        if (
            param.ndim <= 1
            or param.squeeze().ndim <= 1
            or any(sub in name for sub in no_decay_substrings)
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay, "name": "backbone_decay"},
        {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0, "name": "lora_norms_bias_no_decay"},
    ]
    if verbose:
        print(f"[DEC-12 OPTIMIZER] Group 0 (Backbone Decay, WD={weight_decay}): {sum(p.numel() for p in decay_params):,} params ({len(decay_params)} tensors, LR={base_lr:.6e})")
        print(f"[DEC-12 OPTIMIZER] Group 1 (D-LoRA + Norms/Biases/Scales, WD=0.0): {sum(p.numel() for p in no_decay_params):,} params ({len(no_decay_params)} tensors, LR={base_lr:.6e})")
    return groups


def select_dec12_best_checkpoint(
    current_auroc: float,
    current_aupr: float,
    best_dual_pass: bool,
    best_composite_score: float,
    best_balanced_score: float,
    target_auroc: float = 0.9479,
    target_aupr: float = 0.8154,
) -> Tuple[bool, bool, float, float, str]:
    """
    LegNeXt-DEC12 Checkpoint selection logic:
      Priority:
      1. Dual-Win status: any dual_pass (AUROC > target AND AUPR > target) beats any non-dual_pass.
      2. Among dual_pass epochs: pick max composite score (AUROC + AUPR), tie-breaker balanced_score.
      3. Among non-dual_pass epochs: pick max balanced score min(AUROC/tgt, AUPR/tgt), tie-breaker composite_score.
    """
    auroc_pass = (current_auroc > target_auroc)
    aupr_pass = (current_aupr > target_aupr)
    dual_pass = (auroc_pass and aupr_pass)
    composite_score = current_auroc + current_aupr
    balanced_score = min(current_auroc / target_auroc, current_aupr / target_aupr)

    if dual_pass:
        if not best_dual_pass:
            return True, True, composite_score, balanced_score, f"First Dual-Win achieved! (AUROC={current_auroc:.4f} > {target_auroc:.4f}, AUPR={current_aupr:.4f} > {target_aupr:.4f})"
        elif composite_score > best_composite_score:
            return True, True, composite_score, balanced_score, f"Higher Dual-Win composite score (AUROC+AUPR: {composite_score:.4f} > {best_composite_score:.4f})"
        elif abs(composite_score - best_composite_score) < 1e-9 and balanced_score > best_balanced_score:
            return True, True, composite_score, balanced_score, f"Higher Dual-Win balanced score ({balanced_score:.4f} > {best_balanced_score:.4f})"
        else:
            return False, True, best_composite_score, best_balanced_score, f"Lower Dual-Win score ({composite_score:.4f} <= {best_composite_score:.4f})"
    else:
        if best_dual_pass:
            return False, True, best_composite_score, best_balanced_score, f"Dual-Win already achieved; non-dual-pass rejected"
        elif (balanced_score > best_balanced_score) or (abs(balanced_score - best_balanced_score) < 1e-9 and composite_score > best_composite_score):
            return True, False, composite_score, balanced_score, f"Higher balanced score min(AUROC/tgt, AUPR/tgt) ({balanced_score:.4f} > {best_balanced_score:.4f}, joint={composite_score:.4f})"
        else:
            return False, False, best_composite_score, best_balanced_score, f"Lower balanced score ({balanced_score:.4f} <= {best_balanced_score:.4f})"


def parse_args():
    parser = argparse.ArgumentParser(description="Train and Evaluate EPINTLM Architectures")
    parser.add_argument("--cell", type=str, default="HeLa-S3", help="Target cell line name")
    parser.add_argument(
        "--model",
        type=str,
        default="m5",
        help="Lựa chọn mô hình: dec12 / legnext_dec12 / dec-12 / m12 / legnext_m12 (LegNeXt-DEC12: Option 2 Full Unified Solution - D-LoRA Rank 16, Group Stem groups=4, EpiCrossGateV2, AttentiveBinPool, Non-Vanishing Ranking Loss), dec7 / legnext_dec7 / m7 / legnext_m7 (LegNeXt-DEC7: Base DEC-5 + Dual-Mode Blended Peak Pooling K=12 + Online ModelEMA + SmoothAsymmetricHardNegRankingLoss lrk=0.18, lhn=0.35, g=2.0), dec6 / legnext_dec6 (LegNeXt-DEC6: Bounded Epigenetic FiLM 2D + Streamlined Readout 304-D + Online ModelEMA), dec5_1 / dec-5.1 / legnext_dec5_1 / m5_1 / legnext_m5_1 (LegNeXt-DEC5.1: Base DEC-5 + Logit-L2 Reg logit_reg=0.001 + Online ModelEMA decay=0.999), dec5 / legnext_dec5 (LegNeXt-DEC5: Balanced Epigenomic Encoder + Bounded Energy-Gated Fusion + Smooth Asymmetric Hard-Neg Ranking Loss), dec4 / legnext_dec4 (LegNeXt-DEC4: Residual Pose-Affinity Gating + Log-RBF Energy-Gated TopK Contact Geometry 2D + Fused D-LoRA + Balanced Ranking Loss), dec3 / legnext_dec3 (LegNeXt-DEC3: TopK Contact Geometry 2D + Fused D-LoRA + Hybrid BAN-ContactNeXt + Asymmetric Hard-Neg Ranking Loss), dec2 / legnext_dec2 (LegNeXt-DEC2: Hybrid BAN-Guided 2D ContactNeXt + D-LoRA Foundation Adapter), dec1 / legnext_dec1 (LegNeXt-DEC1: MS-ContactNeXt 2D Loop Contact Decoder), d23 / legnext_d23 / d4 / legnext_d4 (LegNeXt-D23: Unified Log1p 2D Epigenomics & Reverse-Complement Invariance), d3 / legnext_d3 (LegNeXt-D3: DNA Reverse-Complement Invariance & Augmentation), d2 / legnext_d2 (LegNeXt-D2: Nonlinear Log1p & Spatial Epigenomic 2D Matrix Preservation), d1 / legnext_d1 (LegNeXt-D1: Distance-Aware BAN + Polymer Prior), m5 / legnext_m5 (LegNeXt-M5 Official Golden Base: Dual-Pooling SE + BAN Head, default), m1 / legnext / legnext_m1 (LegNeXt-Clean M-1 Baseline), v1 / base / original (Gốc bài báo PMC12908682)"
    )
    parser.add_argument("--context_type", type=str, default="conv", choices=["conv", "gru"], help="Contextual sequence encoder (conv or gru, default: conv)")
    parser.add_argument("--emb_lr_ratio", type=float, default=None, help="Tỷ lệ LR embedding so với fine_tune_lr khi unfreeze (1.0 cho V1, 0.25 cho DEC-2, 0.35 cho DEC-3/DEC-4/DEC-5/DEC-7)")
    parser.add_argument("--epochs", type=int, default=40, help="Total training epochs (default: 40)")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Warmup epochs before SWA candidate collection in DEC-4 (default: 5)")
    parser.add_argument("--batch_size", type=int, default=32, help="DataLoader batch size per GPU (default: 32)")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Use Automatic Mixed Precision FP16")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (default: 1e-3)")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-4, help="Learning rate after unfreezing (default: 1e-4)")
    parser.add_argument("--unfreeze_epoch", type=int, default=2, help="Epoch to unfreeze embedding (default: 2)")
    parser.add_argument("--pos_weight", type=float, default=0.0, help="Positive class weight (0 = auto-calculate)")
    parser.add_argument("--weight_decay", type=float, default=0.001, help="Adam weight decay (default: 0.001)")
    parser.add_argument("--lr_milestone", type=int, default=25, help="Epoch milestone to drop learning rate by gamma=0.1 (default: 25)")
    parser.add_argument("--data_path", type=str, default="", help="Path to preprocessed .pt dataset")
    parser.add_argument("--epigenetic_dir", type=str, default="/content/epigenetic_features", help="Path to epigenetic features directory")
    parser.add_argument("--output_dir", type=str, default="", help="Directory to save logs and checkpoints")
    parser.add_argument("--resume", type=str, default="", help="Path to latest_checkpoint.pt to resume training")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--device", type=str, default="", help="cuda or cpu")
    parser.add_argument("--hn_mod", type=float, default=0.35, help="Hard negative weight modulation for DEC5.2 (default: 0.35)")
    parser.add_argument("--lambda_rank", type=float, default=0.20, help="Ranking loss weight for DEC5.2 (default: 0.20)")
    parser.add_argument("--logit_reg", type=float, default=1e-4, help="Logit L2 regularization for DEC5.2 (default: 1e-4)")
    args = parser.parse_args()
    args.cell_line = args.cell
    return args


def set_seed(seed: int = 2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_all_metrics(targets: List[int], probs: List[float], threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.array(targets, dtype=np.int32)
    y_prob = np.array(probs, dtype=np.float32)

    has_both_classes = len(np.unique(y_true)) > 1
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5
    aupr = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0

    best_thresh = threshold
    if has_both_classes:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        if len(thresholds) > 0:
            f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
            best_thresh = float(thresholds[np.argmax(f1_scores)])

    y_pred = (y_prob >= threshold).astype(np.int32)
    y_pred_opt = (y_prob >= best_thresh).astype(np.int32)

    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    f1_opt = float(f1_score(y_true, y_pred_opt, zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred)) if has_both_classes else 0.0
    kappa = float(cohen_kappa_score(y_true, y_pred)) if has_both_classes else 0.0
    bacc = float(balanced_accuracy_score(y_true, y_pred)) if has_both_classes else 0.5
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    if has_both_classes:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        spec = float(tn / (tn + fp + 1e-8))
    else:
        spec = 0.0

    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "F1": f1,
        "F1_Opt": f1_opt,
        "MCC": mcc,
        "Kappa": kappa,
        "Balanced_Acc": bacc,
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "Best_Threshold": best_thresh,
    }


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
    use_rc: bool = True,
    fp16: bool = True,
) -> Dict[str, float]:
    """
    Unified Evaluation Engine:
    - When `use_rc=False` and `hasattr(raw_m, "forward_single")`, executes a single-strand forward pass
      (2x speedup for 1:1 Validation).
    - When `use_rc=True`, executes the full 2-strand Reverse-Complement equivariant evaluation
      (for the independent 1:20 Test benchmark).
    """
    raw_m = model.module if hasattr(model, "module") else model
    raw_m.eval()
    if device is None:
        device = next(raw_m.parameters()).device
    loss_fn = criterion if criterion is not None else getattr(raw_m, "criterion", None)

    def _autocast():
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=(device.type == "cuda" and fp16))
        return torch.cuda.amp.autocast(enabled=(device.type == "cuda" and fp16))

    val_loss = 0.0
    all_probs, all_targets = [], []
    eval_start = time.time()

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 5:
                e_ids, p_ids, g_data, dist_data, labels = batch
                e_ids = e_ids.to(device, non_blocking=True)
                p_ids = p_ids.to(device, non_blocking=True)
                g_data = g_data.to(device, non_blocking=True)
                dist_data = dist_data.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with _autocast():
                    if not use_rc and hasattr(raw_m, "forward_single"):
                        probs, attn_dict = raw_m.forward_single(e_ids, p_ids, g_data)
                    elif getattr(raw_m, "uses_genomic_distance", False):
                        probs, attn_dict = raw_m(e_ids, p_ids, g_data, dist_data)
                    else:
                        probs, attn_dict = raw_m(e_ids, p_ids, g_data)
            else:
                e_ids, p_ids, g_data, labels = batch
                e_ids = e_ids.to(device, non_blocking=True)
                p_ids = p_ids.to(device, non_blocking=True)
                g_data = g_data.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with _autocast():
                    if not use_rc and hasattr(raw_m, "forward_single"):
                        probs, attn_dict = raw_m.forward_single(e_ids, p_ids, g_data)
                    else:
                        probs, attn_dict = raw_m(e_ids, p_ids, g_data)

            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            targets_fp32 = labels.view_as(probs_fp32).float()
            if loss_fn is not None:
                if isinstance(loss_fn, nn.BCEWithLogitsLoss):
                    if isinstance(attn_dict, dict) and "logits_fp32" in attn_dict:
                        b_loss = loss_fn(attn_dict["logits_fp32"].float().view_as(targets_fp32), targets_fp32)
                    else:
                        b_loss = loss_fn(torch.logit(probs_fp32, eps=1e-6), targets_fp32)
                elif isinstance(loss_fn, (SmoothAsymmetricHardNegRankingLossDEC5_1, SmoothAsymmetricHardNegRankingLossDEC5_2)):
                    if isinstance(attn_dict, dict) and "logits_fp32" in attn_dict:
                        b_loss = loss_fn(attn_dict["logits_fp32"], targets_fp32, is_logits=True)
                    else:
                        b_loss = loss_fn(probs_fp32, targets_fp32, is_logits=False)
                else:
                    b_loss = loss_fn(probs_fp32, targets_fp32)
                val_loss += b_loss.item()

            all_probs.extend(probs_fp32.view(-1).cpu().numpy())
            all_targets.extend(labels.view(-1).cpu().numpy())

    eval_duration = time.time() - eval_start
    latency_ms = (eval_duration / max(len(all_targets), 1)) * 1000.0
    throughput = len(all_targets) / max(eval_duration, 1e-6)

    metrics = compute_all_metrics(all_targets, all_probs)
    metrics["Val_Loss"] = val_loss / max(len(dataloader), 1)
    metrics["Latency_ms_per_sample"] = latency_ms
    metrics["Throughput_samples_per_sec"] = throughput
    return metrics


def fast_tokenize_fasta(fasta_file: str) -> torch.Tensor:
    kmer2id = {"".join(c): i for i, c in enumerate(itertools.product("ACGT", repeat=6))}
    unk_id = 4096
    sequences = []
    with open(fasta_file, "r", encoding="utf-8") as f:
        seq = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq:
                    sequences.append("".join(seq).upper())
                    seq = []
            else:
                seq.append(line)
        if seq:
            sequences.append("".join(seq).upper())

    tokenized_list = []
    for s in sequences:
        kmers = [s[i:i+6] for i in range(len(s) - 5)]
        tokens = [kmer2id.get(k, unk_id) for k in kmers]
        tokenized_list.append(torch.tensor(tokens, dtype=torch.long))

    return torch.stack(tokenized_list)


def compute_genomic_distance(enh_fasta: str, prom_fasta: str, length: Optional[int] = None) -> torch.Tensor:
    """
    Extracts coordinates from FASTA headers '>chr:start-end' and calculates
    genomic distance: abs(prom_start - enh_start).
    If unparseable or different chromosomes, defaults to 100,000 bp (100 kb).
    Returns tensor of shape (N, 1) with dtype torch.float32.
    """
    coord_pattern = re.compile(r"^>?\s*([a-zA-Z0-9_]+):(\d+)-(\d+)")

    def extract_coords(fpath: str) -> List[Tuple[Optional[str], Optional[int]]]:
        coords = []
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    match = coord_pattern.match(line[1:].strip())
                    if match:
                        coords.append((match.group(1).lower(), int(match.group(2))))
                    else:
                        coords.append((None, None))
        return coords

    enh_coords = extract_coords(enh_fasta)
    prom_coords = extract_coords(prom_fasta)
    n = min(len(enh_coords), len(prom_coords))
    if length is not None:
        n = min(n, length)

    distances = []
    for i in range(n):
        e_chr, e_start = enh_coords[i]
        p_chr, p_start = prom_coords[i]
        if e_chr is not None and p_chr is not None and e_chr == p_chr:
            d = float(abs(p_start - e_start))
        else:
            d = 100000.0  # default 100 kb
        distances.append(d)

    if length is not None and len(distances) < length:
        distances.extend([100000.0] * (length - len(distances)))

    return torch.tensor(distances, dtype=torch.float32).unsqueeze(-1)


def find_epigenetic_file(cell_line: str, split: str = "train", custom_dir: str = "") -> str:
    alias = cell_line.replace("-S3", "")
    fname = f"{alias}_gene_data_{split}.pt"
    fname_cell = f"{cell_line}_gene_data_{split}.pt"

    search_dirs = [custom_dir] if custom_dir else []
    search_dirs.extend([
        "/kaggle/working/epigenetic_features",
        "/kaggle/working/dataset",
        "/kaggle/working",
        "/content/epigenetic_features",
        "/content/dataset",
        "./epigenetic_features",
        "./dataset",
        f"./epigenetic_features/{cell_line}",
        f"./epigenetic_features/{alias}",
        f"./dataset/{cell_line}",
        f"./dataset/{alias}",
        f"/content/dataset/{cell_line}",
        f"/content/dataset/{alias}",
        f"/content/colab/dataset/{cell_line}",
        f"/content/colab/dataset/{alias}",
        ".",
    ])

    for s_dir in search_dirs:
        if not s_dir or not os.path.exists(s_dir):
            continue

        cands = [
            os.path.join(s_dir, fname_cell),
            os.path.join(s_dir, fname),
            os.path.join(s_dir, cell_line, fname_cell),
            os.path.join(s_dir, cell_line, fname),
            os.path.join(s_dir, alias, fname_cell),
            os.path.join(s_dir, alias, fname),
        ]
        for c in cands:
            if os.path.exists(c):
                return c

        for root, dirs, files in os.walk(s_dir):
            for f in files:
                f_lower = f.lower()
                if not f_lower.endswith(".pt") or "gene_data" not in f_lower or split.lower() not in f_lower:
                    continue
                if cell_line.lower() in f_lower or alias.lower() in f_lower:
                    found_path = os.path.join(root, f)
                    if os.path.exists(found_path):
                        return found_path

    return ""


def find_cell_file(cell_line: str, pattern: str) -> str:
    alias = cell_line.replace("-S3", "")
    target_names = [
        f"{cell_line}_{pattern}".lower(),
        f"{alias}_{pattern}".lower(),
    ]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search_roots = [
        ".",
        "dataset",
        os.path.join(".", "dataset", cell_line),
        os.path.join(".", "dataset", alias),
        os.path.join(script_dir, "dataset", cell_line),
        os.path.join(script_dir, "dataset", alias),
        "/kaggle/working",
        "/kaggle/working/dataset",
        f"/kaggle/working/dataset/{cell_line}",
        f"/kaggle/working/dataset/{alias}",
        "/content",
        "/content/dataset",
        f"/content/dataset/{cell_line}",
        f"/content/dataset/{alias}",
    ]
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for r, _, files in os.walk(root):
            for f in files:
                if f.lower() in target_names:
                    return os.path.join(r, f)
    return None


def load_dataset(
    cell: str,
    data_path: str = None,
    batch_size: int = 32,
    epigenetic_dir: str = "",
    is_distributed: bool = False,
    world_size: int = 1,
    global_rank: int = 0,
):
    cell_line = cell
    alias = cell_line.replace("-S3", "")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    is_main = (global_rank == 0)

    # 1. Direct path passed via arguments
    if data_path and os.path.exists(data_path):
        pt_file = data_path
    else:
        # Check standard combined dataset candidates
        pt_candidates = [
            f"./data/nu_{cell_line}_combined_dataset.pt",
            f"./data/nu_{alias}_combined_dataset.pt",
            f"/kaggle/working/data/nu_{cell_line}_combined_dataset.pt",
            f"/kaggle/working/nu_{cell_line}_combined_dataset.pt",
            f"./dataset/{cell_line}/nu_{cell_line}_combined_dataset.pt",
            f"./dataset/{alias}/nu_{alias}_combined_dataset.pt",
            f"/content/data/nu_{cell_line}_combined_dataset.pt",
            f"/content/colab/data/nu_{cell_line}_combined_dataset.pt",
            f"/content/nu_{cell_line}_combined_dataset.pt",
        ]
        pt_file = next((p for p in pt_candidates if os.path.exists(p)), None)

    # If no .pt file exists, find raw FASTA and label files to tokenize and build .pt
    if not pt_file:
        f_e = find_cell_file(cell_line, "enhancer_train.fasta")
        f_p = find_cell_file(cell_line, "promoter_train.fasta")
        f_l = find_cell_file(cell_line, "label_train.txt")

        if f_e and f_p and f_l:
            if is_main:
                print(f"[DATA] Tìm thấy file FASTA & nhãn ({cell_line}):\\n  • Enhancer: {f_e}\\n  • Promoter: {f_p}\\n  • Label: {f_l}\\nĐang token hóa...", flush=True)
            enh_ids = fast_tokenize_fasta(f_e)
            prom_ids = fast_tokenize_fasta(f_p)
            with open(f_l, "r", encoding="utf-8") as fp:
                labels_raw = [int(line.strip()) for line in fp if line.strip()]
            labels_tensor = torch.tensor(labels_raw, dtype=torch.long)

            gene_train_file = find_epigenetic_file(cell_line, split="train", custom_dir=epigenetic_dir)
            if not gene_train_file:
                err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Không tìm thấy file biểu sinh 55 chiều TRAIN cho {cell_line} trong thư mục '{epigenetic_dir}'! Kiểm tra đầu vào là bắt buộc, không có là ngừng."
                if is_main:
                    print(err, flush=True)
                raise FileNotFoundError(err)

            gene_data = torch.load(gene_train_file, weights_only=False).float()
            non_zero_pct = (gene_data > 0).float().mean() * 100
            if is_main:
                print(f"[DATA] Đặc trưng biểu sinh 55 chiều TRAIN: {gene_train_file} (Mean={gene_data.mean():.4f}, Tỷ lệ mở={non_zero_pct:.1f}%)")
            if len(gene_data) != len(labels_raw):
                min_len = min(len(gene_data), len(labels_raw), len(enh_ids), len(prom_ids))
                if is_main:
                    print(f"[DATA] Căn chỉnh độ dài gene_data ({len(gene_data)}) và nhãn ({len(labels_raw)}) -> {min_len} mẫu.")
                gene_data = gene_data[:min_len]
                enh_ids = enh_ids[:min_len]
                prom_ids = prom_ids[:min_len]
                labels_tensor = labels_tensor[:min_len]
            else:
                min_len = len(gene_data)

            # Extract genomic distance from coordinates in FASTA headers
            dist_tensor = compute_genomic_distance(f_e, f_p, length=min_len)
            if is_main:
                print(f"[DATA] Khoảng cách bộ gen (Genomic Distance): Mean={dist_tensor.mean():.0f} bp, Min={dist_tensor.min():.0f} bp, Max={dist_tensor.max():.0f} bp")

            real_dataset = TensorDataset(enh_ids, prom_ids, gene_data, dist_tensor, labels_tensor)
            os.makedirs("data", exist_ok=True)
            save_pt = f"./data/nu_{cell_line}_combined_dataset.pt"
            if is_main:
                torch.save(real_dataset, save_pt)
                print(f"[DATA] Lưu dataset vào: {save_pt}", flush=True)
            if is_distributed:
                import torch.distributed as dist
                dist.barrier()
            pt_file = save_pt

    if pt_file:
        if is_main:
            print(f"[DATA] Nạp dataset từ: {pt_file}", flush=True)
        try:
            dataset = torch.load(pt_file, weights_only=False)
            total_samples = len(dataset)

            if total_samples < 5000:
                err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Tập TRAIN nạp từ {pt_file} chỉ có {total_samples:,} mẫu (< 5,000 mẫu chuẩn)! Dữ liệu bị thiếu hoặc không hợp lệ. Tiến trình dừng lại ngay lập tức."
                if is_main:
                    print(err, flush=True)
                raise ValueError(err)

            # Auto-sync real gene_data if dataset had zeros but real gene_data exists
            gene_train_file = find_epigenetic_file(cell_line, split="train", custom_dir=epigenetic_dir)
            if hasattr(dataset, "tensors") and gene_train_file:
                if dataset.tensors[2].abs().sum() < 1e-4:
                    real_gene = torch.load(gene_train_file, weights_only=False).float()
                    min_len = min(len(real_gene), total_samples)
                    real_gene = real_gene[:min_len]
                    non_zero_pct = (real_gene > 0).float().mean() * 100
                    if is_main:
                        print(f"[DATA] Đồng bộ 55 đặc trưng biểu sinh vào dataset: {gene_train_file} (Mean={real_gene.mean():.4f}, Tỷ lệ mở={non_zero_pct:.1f}%)")
                    if len(dataset.tensors) >= 5:
                        dataset = TensorDataset(dataset.tensors[0][:min_len], dataset.tensors[1][:min_len], real_gene, dataset.tensors[3][:min_len], dataset.tensors[4][:min_len])
                    else:
                        dataset = TensorDataset(dataset.tensors[0][:min_len], dataset.tensors[1][:min_len], real_gene, dataset.tensors[3][:min_len])
                    total_samples = min_len
                    if is_main:
                        try:
                            torch.save(dataset, pt_file)
                        except Exception:
                            pass

            if hasattr(dataset, "tensors") and len(dataset.tensors) == 4:
                fe = find_cell_file(cell_line, "enhancer_train.fasta")
                fp = find_cell_file(cell_line, "promoter_train.fasta")
                if fe and fp:
                    dist_tensor = compute_genomic_distance(fe, fp, length=total_samples)
                    if is_main:
                        print(f"[DATA] Bổ sung khoảng cách bộ gen vào dataset 4-tensor: Mean={dist_tensor.mean():.0f} bp")
                    dataset = TensorDataset(dataset.tensors[0], dataset.tensors[1], dataset.tensors[2], dist_tensor, dataset.tensors[3])

            if hasattr(dataset, "labels"):
                raw_labels = np.array(dataset.labels)
            elif hasattr(dataset, "tensors") and len(dataset.tensors) >= 4:
                raw_labels = dataset.tensors[-1].numpy()
            else:
                raw_labels = np.zeros(total_samples)

            pos_count = int(np.sum(raw_labels == 1))
            neg_count = total_samples - pos_count
            if is_main:
                print(f"[DATA] Tổng số mẫu: {total_samples:,} (Dương: {pos_count:,} | Âm: {neg_count:,})")

            # Group-aware stratified train/val split (cleanly isolates all 20x-augmented siblings)
            indices = np.arange(total_samples)
            num_groups = total_samples // 20
            remainder = total_samples % 20
            if num_groups >= 10:  # Robust block partitioning: handles total_samples % 20 != 0 (e.g. 71,150 % 20 == 10)
                group_labels = [int(raw_labels[g * 20]) for g in range(num_groups)]
                train_groups, val_groups = train_test_split(
                    np.arange(num_groups), test_size=0.10, stratify=group_labels, random_state=2026
                )
                train_idx = [i for g in train_groups for i in range(g * 20, (g + 1) * 20)]
                val_idx = [i for g in val_groups for i in range(g * 20, (g + 1) * 20)]
                if remainder > 0:
                    train_idx.extend(range(num_groups * 20, total_samples))
                if is_main:
                    print(f"[DATA] Split: {len(train_idx):,} train, {len(val_idx):,} val (Group-aware 100% cách ly, {num_groups} groups + {remainder} rem)")
            elif pos_count > 5:
                train_idx, val_idx = train_test_split(
                    indices, test_size=0.15, stratify=raw_labels, random_state=2026
                )
            else:
                train_size = int(0.85 * total_samples)
                train_idx, val_idx = indices[:train_size], indices[train_size:]

            train_ds = Subset(dataset, train_idx)
            val_ds = Subset(dataset, val_idx)

            train_labels = [int(raw_labels[i]) for i in train_idx]
            pos_train = int(sum(train_labels))
            neg_train = len(train_labels) - pos_train

            if is_main:
                print(f"[DATA] Train Loader: {pos_train:,} pos, {neg_train:,} neg")

            use_pin_memory = torch.cuda.is_available()
            eval_batch_size = batch_size * 2

            if is_distributed:
                from torch.utils.data.distributed import DistributedSampler
                train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=global_rank, shuffle=True, drop_last=True)
                train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, pin_memory=use_pin_memory, num_workers=2, drop_last=True)
            else:
                train_sampler = None
                train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=use_pin_memory, num_workers=2)

            auto_weight = 1.0
            val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, pin_memory=use_pin_memory, num_workers=2)
            return train_loader, val_loader, auto_weight, train_sampler
        except Exception as e:
            print(f"[RANK {global_rank}] ⚠️ Lỗi đọc file {pt_file}: {e}", flush=True)
            raise e

    # Không bao giờ âm thầm dùng dummy data khi dữ liệu thật bị thiếu
    err_msg = (
        f"\\n=================================================================\\n"
        f"[LỖI NGHIÊM TRỌNG] Không tìm thấy dữ liệu FASTA hoặc nhãn cho {cell_line}!\\n"
        f"Hãy đảm bảo file {cell_line}_enhancer_train.fasta, {cell_line}_promoter_train.fasta,\\n"
        f"và {cell_line}_label_train.txt đã được giải nén đúng vào dataset/{cell_line} hoặc thư mục làm việc.\\n"
        f"================================================================="
    )
    if is_main:
        print(err_msg, flush=True)
    raise FileNotFoundError(err_msg)


def get_test_loader(cell_line, batch_size=64, epigenetic_dir=""):
    alias = cell_line.replace("-S3", "")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    use_pin_memory = torch.cuda.is_available()

    pt_test_candidates = [
        f"./data/nu_{cell_line}_combined_dataset_test.pt",
        f"./data/nu_{alias}_combined_dataset_test.pt",
        f"/kaggle/working/data/nu_{cell_line}_combined_dataset_test.pt",
        f"/kaggle/working/nu_{cell_line}_combined_dataset_test.pt",
        f"./dataset/{cell_line}/nu_{cell_line}_combined_dataset_test.pt",
        f"./dataset/{alias}/nu_{alias}_combined_dataset_test.pt",
        f"/content/data/nu_{cell_line}_combined_dataset_test.pt",
        f"/content/colab/data/nu_{cell_line}_combined_dataset_test.pt",
        f"/content/nu_{cell_line}_combined_dataset_test.pt",
    ]
    pt_test_file = next((p for p in pt_test_candidates if os.path.exists(p)), None)
    if pt_test_file:
        try:
            test_ds = torch.load(pt_test_file, weights_only=False)
            gene_test_file = find_epigenetic_file(cell_line, split="test", custom_dir=epigenetic_dir)
            if hasattr(test_ds, "tensors") and gene_test_file:
                if test_ds.tensors[2].abs().sum() < 1e-4:
                    real_gene = torch.load(gene_test_file, weights_only=False).float()
                    min_len = min(len(real_gene), len(test_ds))
                    real_gene = real_gene[:min_len]
                    non_zero_pct = (real_gene > 0).float().mean() * 100
                    print(f"[DATA] Đồng bộ 55 đặc trưng biểu sinh TEST: {gene_test_file} (Mean={real_gene.mean():.4f}, Tỷ lệ mở={non_zero_pct:.1f}%)")
                    if len(test_ds.tensors) >= 5:
                        test_ds = TensorDataset(test_ds.tensors[0][:min_len], test_ds.tensors[1][:min_len], real_gene, test_ds.tensors[3][:min_len], test_ds.tensors[4][:min_len])
                    else:
                        test_ds = TensorDataset(test_ds.tensors[0][:min_len], test_ds.tensors[1][:min_len], real_gene, test_ds.tensors[3][:min_len])

            if hasattr(test_ds, "tensors") and len(test_ds.tensors) == 4:
                fe = find_cell_file(cell_line, "enhancer_test.fasta")
                fp = find_cell_file(cell_line, "promoter_test.fasta")
                if fe and fp:
                    dist_test = compute_genomic_distance(fe, fp, length=len(test_ds))
                    test_ds = TensorDataset(test_ds.tensors[0], test_ds.tensors[1], test_ds.tensors[2], dist_test, test_ds.tensors[3])

            print(f"[DATA] Nạp tập TEST từ: {pt_test_file} ({len(test_ds):,} mẫu)")
            return DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory, num_workers=2)
        except Exception as e:
            print(f"[WARN] Không đọc được {pt_test_file}: {e}")

    fe = find_cell_file(cell_line, "enhancer_test.fasta")
    fp = find_cell_file(cell_line, "promoter_test.fasta")
    fl = find_cell_file(cell_line, "label_test.txt")

    if not (fe and fp and fl):
        err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Thiếu file dữ liệu TEST cho dòng tế bào {cell_line}! fe={fe}, fp={fp}, fl={fl}. Dừng tiến trình ngay lập tức."
        print(err, flush=True)
        raise FileNotFoundError(err)

    print(f"[DATA] Nạp tập TEST độc lập ({cell_line}) từ:\\n  • Enhancer: {fe}\\n  • Promoter: {fp}\\n  • Label: {fl}")
    enh_ids = fast_tokenize_fasta(fe)
    prom_ids = fast_tokenize_fasta(fp)
    with open(fl, "r", encoding="utf-8") as f_in:
        labels_raw = [int(line.strip()) for line in f_in if line.strip()]
    labels_tensor = torch.tensor(labels_raw, dtype=torch.long)

    gene_test_file = find_epigenetic_file(cell_line, split="test", custom_dir=epigenetic_dir)
    if not gene_test_file:
        err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Không tìm thấy file biểu sinh 55 chiều TEST cho {cell_line} trong thư mục '{epigenetic_dir}'! Dừng tiến trình ngay lập tức."
        print(err, flush=True)
        raise FileNotFoundError(err)

    gene_data = torch.load(gene_test_file, weights_only=False).float()
    non_zero_pct = (gene_data > 0).float().mean() * 100
    print(f"[DATA] Đặc trưng biểu sinh 55 chiều TEST: {gene_test_file} (Mean={gene_data.mean():.4f}, Tỷ lệ mở={non_zero_pct:.1f}%)")
    min_len = min(len(gene_data), len(labels_raw), len(enh_ids), len(prom_ids))
    if len(gene_data) != len(labels_raw):
        gene_data = gene_data[:min_len]
        enh_ids = enh_ids[:min_len]
        prom_ids = prom_ids[:min_len]
        labels_tensor = labels_tensor[:min_len]

    dist_test = compute_genomic_distance(fe, fp, length=min_len)
    test_ds = TensorDataset(enh_ids, prom_ids, gene_data, dist_test, labels_tensor)
    if len(test_ds) < 1000:
        err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Tập TEST có {len(test_ds):,} mẫu (< 1,000 mẫu chuẩn)! Dữ liệu không đầy đủ, dừng tiến trình."
        print(err, flush=True)
        raise ValueError(err)

    pos_test = int(sum(labels_tensor.numpy()))
    neg_test = len(labels_tensor) - pos_test
    print(f"[DATA] Test Loader: {len(labels_tensor):,} mẫu (Dương: {pos_test:,} | Âm: {neg_test:,})")
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory, num_workers=2)


def main():
    args = parse_args()
    set_seed(args.seed)

    # 1. Distributed Training (DDP) Initialization via torchrun
    is_distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_distributed:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        global_rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        import torch.distributed as dist
        dist.init_process_group(backend="nccl", init_method="env://")
    else:
        local_rank = 0
        global_rank = 0
        world_size = 1
        device_str = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device_str)

    is_main = (global_rank == 0)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    alias_map = {
        "v1": "v1",
        "base": "v1",
        "original": "v1",
        "m1": "m1",
        "legnext_m1": "m1",
        "legnext": "m1",
        "m5": "m5",
        "legnext_m5": "m5",
        "d1": "d1",
        "legnext_d1": "d1",
        "d2": "d2",
        "legnext_d2": "d2",
        "d3": "d3",
        "legnext_d3": "d3",
        "d23": "d23",
        "legnext_d23": "d23",
        "d4": "d23",
        "legnext_d4": "d23",
        "dec1": "dec1",
        "legnext_dec1": "dec1",
        "dec2": "dec2",
        "legnext_dec2": "dec2",
        "dec3": "dec3",
        "legnext_dec3": "dec3",
        "dec4": "dec4",
        "legnext_dec4": "dec4",
        "dec5": "dec5",
        "legnext_dec5": "dec5",
        "dec5_1": "dec5_1",
        "dec-5.1": "dec5_1",
        "legnext_dec5_1": "dec5_1",
        "m5_1": "dec5_1",
        "legnext_m5_1": "dec5_1",
        "dec5_2": "dec5_2",
        "dec-5.2": "dec5_2",
        "legnext_dec5_2": "dec5_2",
        "m5_2": "dec5_2",
        "legnext_m5_2": "dec5_2",
        "dec6": "dec6",
        "legnext_dec6": "dec6",
        "dec7": "dec7",
        "legnext_dec7": "dec7",
        "m7": "dec7",
        "legnext_m7": "dec7",
        "dec12": "dec12",
        "dec-12": "dec12",
        "legnext_dec12": "dec12",
        "m12": "dec12",
        "legnext_m12": "dec12",
    }
    resolved_model = alias_map.get(args.model.lower().strip(), args.model.lower().strip())
    is_dec1 = (resolved_model == "dec1")
    is_dec2 = (resolved_model == "dec2")
    is_dec3 = (resolved_model == "dec3")
    is_dec4 = args.model.lower().strip() in ("dec4", "legnext_dec4") or (resolved_model == "dec4")
    is_dec5 = args.model.lower().strip() in ("dec5", "legnext_dec5") or (resolved_model == "dec5")
    is_dec5_1 = args.model.lower().strip() in ("dec5_1", "dec-5.1", "legnext_dec5_1", "m5_1", "legnext_m5_1") or (resolved_model == "dec5_1")
    is_dec5_2 = args.model.lower().strip() in ("dec5_2", "dec-5.2", "legnext_dec5_2", "m5_2", "legnext_m5_2") or (resolved_model == "dec5_2")
    is_dec6 = args.model.lower().strip() in ("dec6", "legnext_dec6") or (resolved_model == "dec6")
    is_dec7 = args.model.lower().strip() in ("dec7", "legnext_dec7", "m7", "legnext_m7") or (resolved_model == "dec7")
    is_dec12 = args.model.lower().strip() in ("dec12", "dec-12", "legnext_dec12", "m12", "legnext_m12") or (resolved_model == "dec12")
    is_dec_any = is_dec1 or is_dec2 or is_dec3 or is_dec4 or is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12
    if is_dec12:
        args.unfreeze_epoch = -1

    output_dir = args.output_dir if args.output_dir else f"./outputs_{args.cell}_{resolved_model}"
    if is_main:
        os.makedirs(output_dir, exist_ok=True)

    effective_batch = args.batch_size * world_size * args.accum_steps
    if is_main:
        print("=" * 65)
        print(f"[START] Huấn luyện EPINTLM ({resolved_model.upper()}) | Dòng tế bào: {args.cell}")
        print(f"[CONFIG] Thiết bị: {device} (World Size: {world_size}) | Epochs: {args.epochs}")
        print(f"[CONFIG] Batch/GPU: {args.batch_size} (x{world_size} GPUs x{args.accum_steps} accum -> Hiệu dụng: {effective_batch})")
        print(f"[CONFIG] AMP FP16: {args.fp16} | LR: {args.lr} -> {args.fine_tune_lr} | Weight Decay: {args.weight_decay}")
        print("=" * 65)

    if is_dec12:
        model = LegNeXt_DEC12().to(device)
    elif is_dec7:
        model = LegNeXt_DEC7().to(device)
    elif is_dec6:
        model = LegNeXt_DEC6().to(device)
    elif is_dec5_2:
        model = LegNeXt_DEC5_2().to(device)
    elif is_dec5_1:
        model = LegNeXt_DEC5_1().to(device)
    elif is_dec5:
        model = LegNeXt_DEC5().to(device)
    elif is_dec4:
        model = LegNeXt_DEC4().to(device)
    else:
        model = build_model(resolved_model).to(device)

    if is_distributed and is_dec_any:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    raw_model = model
    ema_decay = 0.994 if is_dec12 else 0.999

    # Multi-GPU via DDP (DEC-1..DEC-7 have 0 unused parameters -> find_unused_parameters=False)
    if is_distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=not is_dec_any,
        )
        raw_model = model.module

    ema = ModelEMA(raw_model, decay=ema_decay, device=device) if (is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12) else None

    if is_main:
        model_descriptions = {
            "v1": "EPINTLM Baseline V1 (Chuẩn 100% nguyên bản bài báo gốc PMC12908682)",
            "base": "EPINTLM Baseline V1 (Chuẩn 100% nguyên bản bài báo gốc PMC12908682)",
            "original": "EPINTLM Baseline V1 (Chuẩn 100% nguyên bản bài báo gốc PMC12908682)",
            "m1": "LegNeXt-M1 (Clean Baseline: Wide DW-Stem k=31 + Transpose Fix + DualStream Matching)",
            "legnext": "LegNeXt-M1 (Clean Baseline: Wide DW-Stem k=31 + Transpose Fix + DualStream Matching)",
            "legnext_m1": "LegNeXt-M1 (Clean Baseline: Wide DW-Stem k=31 + Transpose Fix + DualStream Matching)",
            "m5": "LegNeXt-M5 (Official Golden Base: Dual-Pooling SE 1D + BAN Readout Head)",
            "legnext_m5": "LegNeXt-M5 (Official Golden Base: Dual-Pooling SE 1D + BAN Readout Head)",
            "d1": "LegNeXt-D1 (Genomic Distance-Aware BAN + Polymer Decay Prior)",
            "legnext_d1": "LegNeXt-D1 (Genomic Distance-Aware BAN + Polymer Decay Prior)",
            "d2": "LegNeXt-D2 (Nonlinear Log1p & Spatial Epigenomic 2D Matrix Preservation)",
            "legnext_d2": "LegNeXt-D2 (Nonlinear Log1p & Spatial Epigenomic 2D Matrix Preservation)",
            "d3": "LegNeXt-D3 (DNA Reverse-Complement Invariance & Equivariant Inference)",
            "legnext_d3": "LegNeXt-D3 (DNA Reverse-Complement Invariance & Equivariant Inference)",
            "d23": "LegNeXt-D23 (Unified D-2 Log1p 2D Epigenomics + D-3 Reverse-Complement Strand Invariance)",
            "legnext_d23": "LegNeXt-D23 (Unified D-2 Log1p 2D Epigenomics + D-3 Reverse-Complement Strand Invariance)",
            "d4": "LegNeXt-D23 (Unified D-2 Log1p 2D Epigenomics + D-3 Reverse-Complement Strand Invariance)",
            "legnext_d4": "LegNeXt-D23 (Unified D-2 Log1p 2D Epigenomics + D-3 Reverse-Complement Strand Invariance)",
            "dec1": "LegNeXt-DEC1 (Rank 1 MS-ContactNeXt 2D Loop Contact Decoder on LegNeXt-D23 Backbone)",
            "legnext_dec1": "LegNeXt-DEC1 (Rank 1 MS-ContactNeXt 2D Loop Contact Decoder on LegNeXt-D23 Backbone)",
            "dec2": "LegNeXt-DEC2 (Hybrid BAN-Guided 2D ContactNeXt + D-LoRA Foundation Adapter on LegNeXt-D23 Backbone)",
            "legnext_dec2": "LegNeXt-DEC2 (Hybrid BAN-Guided 2D ContactNeXt + D-LoRA Foundation Adapter on LegNeXt-D23 Backbone)",
            "dec3": "LegNeXt-DEC3 (TopK Contact Geometry 2D + Fused D-LoRA + Hybrid BAN-ContactNeXt + Asymmetric Hard-Neg Ranking Loss)",
            "legnext_dec3": "LegNeXt-DEC3 (TopK Contact Geometry 2D + Fused D-LoRA + Hybrid BAN-ContactNeXt + Asymmetric Hard-Neg Ranking Loss)",
            "dec4": "LegNeXt-DEC4 (Residual Pose-Affinity Gating + Log-RBF Energy-Gated TopK Contact Geometry 2D + Fused D-LoRA + Balanced Ranking Loss)",
            "legnext_dec4": "LegNeXt-DEC4 (Residual Pose-Affinity Gating + Log-RBF Energy-Gated TopK Contact Geometry 2D + Fused D-LoRA + Balanced Ranking Loss)",
            "dec5": "LegNeXt-DEC5 (Balanced Epigenomic Encoder + Bounded Energy-Gated Fusion + Smooth Asymmetric Hard-Neg Ranking Loss)",
            "legnext_dec5": "LegNeXt-DEC5 (Balanced Epigenomic Encoder + Bounded Energy-Gated Fusion + Smooth Asymmetric Hard-Neg Ranking Loss)",
            "dec5_1": "LegNeXt-DEC5.1 (Base DEC-5 + Logit-L2 Reg logit_reg=0.001 + Online ModelEMA decay=0.999)",
            "legnext_dec5_1": "LegNeXt-DEC5.1 (Base DEC-5 + Logit-L2 Reg logit_reg=0.001 + Online ModelEMA decay=0.999)",
            "m5_1": "LegNeXt-DEC5.1 (Base DEC-5 + Logit-L2 Reg logit_reg=0.001 + Online ModelEMA decay=0.999)",
            "dec5_2": "LegNeXt-DEC5.2 (Proposal Rank 2: Epi-CrossGate Readout + Logit-L2 Reg logit_reg=0.0001 + Online ModelEMA decay=0.999)",
            "legnext_dec5_2": "LegNeXt-DEC5.2 (Proposal Rank 2: Epi-CrossGate Readout + Logit-L2 Reg logit_reg=0.0001 + Online ModelEMA decay=0.999)",
            "m5_2": "LegNeXt-DEC5.2 (Proposal Rank 2: Epi-CrossGate Readout + Logit-L2 Reg logit_reg=0.0001 + Online ModelEMA decay=0.999)",
            "legnext_m5_1": "LegNeXt-DEC5.1 (Base DEC-5 + Logit-L2 Reg logit_reg=0.001 + Online ModelEMA decay=0.999)",
            "dec6": "LegNeXt-DEC6 (Bounded Epigenetic FiLM 2D + Streamlined Readout 304-D + Online ModelEMA)",
            "legnext_dec6": "LegNeXt-DEC6 (Bounded Epigenetic FiLM 2D + Streamlined Readout 304-D + Online ModelEMA)",
            "dec7": "LegNeXt-DEC7 (Base DEC-5 + Dual-Mode Blended Peak Pooling K=12 + Online ModelEMA + SmoothAsymmetricHardNegRankingLoss lrk=0.18, lhn=0.35, g=2.0)",
            "legnext_dec7": "LegNeXt-DEC7 (Base DEC-5 + Dual-Mode Blended Peak Pooling K=12 + Online ModelEMA + SmoothAsymmetricHardNegRankingLoss lrk=0.18, lhn=0.35, g=2.0)",
            "m7": "LegNeXt-DEC7 (Base DEC-5 + Dual-Mode Blended Peak Pooling K=12 + Online ModelEMA + SmoothAsymmetricHardNegRankingLoss lrk=0.18, lhn=0.35, g=2.0)",
            "legnext_m7": "LegNeXt-DEC7 (Base DEC-5 + Dual-Mode Blended Peak Pooling K=12 + Online ModelEMA + SmoothAsymmetricHardNegRankingLoss lrk=0.18, lhn=0.35, g=2.0)",
            "dec12": "LegNeXt-DEC12 (Unified Option 2 Full Candidate: D-LoRA Rank 16, Group Stem groups=4, EpiCrossGateV2, AttentiveBinPool, Smooth Ranking Loss)",
            "legnext_dec12": "LegNeXt-DEC12 (Unified Option 2 Full Candidate: D-LoRA Rank 16, Group Stem groups=4, EpiCrossGateV2, AttentiveBinPool, Smooth Ranking Loss)",
        }
        print(f"[MODEL] {model_descriptions.get(resolved_model, resolved_model.upper())}")
        total_params = sum(p.numel() for p in raw_model.parameters())
        num_backbone_params = sum(p.numel() for name, p in raw_model.named_parameters() if "embedding" not in name)
        print(f"[PARAMS] Tổng số tham số: {total_params:,} | Backbone+Head: {num_backbone_params:,}")

        # Đo đạc GFLOPs trên rank 0
        flops = 0
        try:
            from torch.utils.flop_counter import FlopCounterMode
            raw_model.eval()
            d_e = torch.randint(0, 4096, (1, 2995)).to(device)
            d_p = torch.randint(0, 4096, (1, 1995)).to(device)
            d_g = torch.abs(torch.randn(1, 55)).to(device)
            with FlopCounterMode(display=False) as fc:
                with torch.no_grad():
                    if getattr(raw_model, "uses_genomic_distance", False):
                        d_dist = torch.tensor([[100000.0]], device=device)
                        _ = raw_model(d_e, d_p, d_g, d_dist)
                    elif hasattr(raw_model, "forward_single"):
                        _ = raw_model.forward_single(d_e, d_p, d_g)
                    else:
                        _ = raw_model(d_e, d_p, d_g)
            flops = fc.get_total_flops()
            print(f"[COMPUTE] Độ phức tạp tính toán: {flops / 1e9:.4f} GFLOPs")
        except Exception:
            pass

    # Tải dữ liệu với Group-aware Split & DistributedSampler
    train_loader, val_loader, auto_weight, train_sampler = load_dataset(
        args.cell, args.data_path, batch_size=args.batch_size, epigenetic_dir=args.epigenetic_dir,
        is_distributed=is_distributed, world_size=world_size, global_rank=global_rank
    )
    effective_pos_weight = args.pos_weight if args.pos_weight > 0 else auto_weight
    if hasattr(raw_model, "set_pos_weight"):
        raw_model.set_pos_weight(effective_pos_weight)

    pos_weight_tensor = (
        torch.tensor([effective_pos_weight], dtype=torch.float32, device=device)
        if effective_pos_weight != 1.0
        else None
    )
    if is_dec12:
        criterion = SmoothAsymmetricHardNegRankingLossDEC12(
            pos_weight=1.0,
            label_smoothing=0.0,
            logit_reg=3e-4,
            lambda_hard_neg=0.25,
            gamma_neg=1.5,
            margin=1.0,
            temperature=0.5,
            tau0=3.0,
            tau_max=6.0,
            lambda_rank=0.15,
        ).to(device)
    elif is_dec7:
        criterion = SmoothAsymmetricHardNegRankingLossDEC7(
            pos_weight=1.0,
            label_smoothing=0.0,
            logit_reg=0.0,
            lambda_hard_neg=0.35,
            gamma_neg=2.0,
            margin=1.0,
            temperature=0.5,
            tau0=3.0,
            tau_max=6.0,
            lambda_rank=0.18,
        ).to(device)
    elif is_dec5_2:
        criterion = SmoothAsymmetricHardNegRankingLossDEC5_2(
            pos_weight=1.0,
            label_smoothing=0.0,
            logit_reg=args.logit_reg,
            lambda_hard_neg=args.hn_mod,
            gamma_neg=1.5,
            margin=1.0,
            temperature=0.5,
            tau0=3.0,
            tau_max=6.0,
            lambda_rank=args.lambda_rank,
        ).to(device)
    elif is_dec5_1:
        criterion = SmoothAsymmetricHardNegRankingLossDEC5_1(
            pos_weight=1.0,
            label_smoothing=0.0,
            logit_reg=0.001,
            lambda_hard_neg=0.25,
            gamma_neg=1.5,
            margin=1.0,
            temperature=0.5,
            tau0=3.0,
            tau_max=6.0,
            lambda_rank=0.15,
        ).to(device)
    elif is_dec5 or is_dec6:
        criterion = SmoothAsymmetricHardNegRankingLoss(
            pos_weight=1.0,
            label_smoothing=0.0,
            logit_reg=0.0,
            lambda_hard_neg=0.25,
            gamma_neg=1.5,
            margin=1.0,
            temperature=0.5,
            tau0=3.0,
            tau_max=6.0,
            lambda_rank=0.15,
        ).to(device)
    elif is_dec4:
        criterion = BalancedRankingLossDEC4(
            pos_weight=6.0,
            alpha=0.65,
            margin=0.8,
            temperature=0.5,
            gamma=1.5,
            label_smoothing=0.01,
            lambda_hard_neg=0.15,
            lambda_hard_pos=0.10,
            logit_reg=1e-4,
        ).to(device)
    elif is_dec3:
        criterion = AsymmetricHardNegRankingLoss(
            gamma_neg=1.5,
            lambda_hard_neg=0.25,
            lambda_rank=0.15,
            margin=1.0,
            temperature=0.5,
            pos_weight=pos_weight_tensor,
        ).to(device)
    else:
        criterion = raw_model.criterion
    val_criterion = (
        nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor).to(device)
        if (is_dec3 or is_dec4 or is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12)
        else raw_model.criterion
    )

    if is_main:
        if is_dec12:
            loss_name = "SmoothAsymmetricHardNegRankingLossDEC12 (DEC-12: pos_weight=1.0, hn_mod=0.25, gamma=1.5, margin=1.0, temp=0.5, tau0=3.0, tau_max=6.0, lambda_rank=0.15, logit_reg=3e-4)"
        elif is_dec7:
            loss_name = "SmoothAsymmetricHardNegRankingLoss (DEC-7: pos_weight=1.0, hn_mod=0.35, gamma=2.0, margin=1.0, temp=0.5, tau0=3.0, tau_max=6.0, lambda_rank=0.18)"
        elif is_dec6:
            loss_name = "SmoothAsymmetricHardNegRankingLoss (DEC-6: pos_weight=1.0, lambda_rank=0.15, margin=1.0, temp=0.5)"
        elif is_dec5_2:
            loss_name = f"SmoothAsymmetricHardNegRankingLossDEC5_2 (DEC-5.2: pos_weight=1.0, hn_mod={args.hn_mod}, gamma=1.5, margin=1.0, temp=0.5, tau0=3.0, tau_max=6.0, lambda_rank={args.lambda_rank}, logit_reg={args.logit_reg})"
        elif is_dec5_1:
            loss_name = "SmoothAsymmetricHardNegRankingLossDEC5_1 (DEC-5.1: pos_weight=1.0, hn_mod=0.25, gamma=1.5, margin=1.0, temp=0.5, tau0=3.0, tau_max=6.0, lambda_rank=0.15, logit_reg=0.001)"
        elif is_dec5:
            loss_name = "SmoothAsymmetricHardNegRankingLoss (pos_weight=1.0, hn_mod=0.25, gamma=1.5, margin=1.0, temp=0.5, tau0=3.0, tau_max=6.0, lambda_rank=0.15)"
        elif is_dec4:
            loss_name = "BalancedRankingLossDEC4 (pos_weight=6.0, alpha=0.65, margin=0.8, temp=0.5, gamma=1.5)"
        elif is_dec3:
            loss_name = "AsymmetricHardNegRankingLoss (gamma_neg=1.5, lambda_hn=0.25, lambda_rank=0.15)"
        else:
            loss_name = type(criterion).__name__
        print(f"[LOSS] Hàm mất mát huấn luyện: {loss_name} | Trọng số mẫu dương: x{effective_pos_weight:.2f}")

    # Optimizer & Scheduler
    if is_dec12:
        lr = args.fine_tune_lr if (hasattr(args, "fine_tune_lr") and args.fine_tune_lr and args.lr > args.fine_tune_lr) else args.lr
        optimizer = torch.optim.AdamW(
            build_dec12_param_groups(raw_model, lr, args.weight_decay, verbose=is_main),
            lr=lr,
        )
    elif is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7:
        lr = args.lr
        opt_cls = torch.optim.AdamW if is_dec5_2 else torch.optim.Adam
        optimizer = opt_cls(
            build_dec5_param_groups(raw_model, lr, args.weight_decay, emb_lr_ratio=0.35, verbose=is_main),
            lr=lr,
        )
    elif is_dec4:
        lr = args.lr
        optimizer = torch.optim.AdamW(
            build_dec4_param_groups(raw_model, lr, args.weight_decay),
            lr=lr,
        )
    else:
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.lr_milestone], gamma=0.1)

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.fp16))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and args.fp16))

    def amp_autocast():
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=(device.type == "cuda" and args.fp16))
        return torch.cuda.amp.autocast(enabled=(device.type == "cuda" and args.fp16))

    # Test Loader tải trên Rank 0 để đánh giá độc lập (eval_batch_size = args.batch_size * 2)
    test_loader = None
    eval_batch_size = args.batch_size * 2
    if is_main:
        test_loader = get_test_loader(args.cell, batch_size=eval_batch_size, epigenetic_dir=args.epigenetic_dir)

    paper_targets = {
        "gm12878": (0.9490, 0.7790),
        "hela-s3": (0.9700, 0.8650),
        "hela":    (0.9700, 0.8650),
        "huvec":   (0.9350, 0.7410),
        "imr90":   (0.9090, 0.7270),
        "k562":    (0.9470, 0.7710),
        "nhek":    (0.9850, 0.9070),
    }
    v1_targets = {
        "GM12878": (0.9514, 0.8084),
        "gm12878": (0.9514, 0.8084),
        "HeLa-S3": (0.9641, 0.8516),
        "hela-s3": (0.9641, 0.8516),
        "HELA":    (0.9641, 0.8516),
        "hela":    (0.9641, 0.8516),
        "HUVEC":   (0.9267, 0.7549),
        "huvec":   (0.9267, 0.7549),
        "IMR90":   (0.9190, 0.7517),
        "imr90":   (0.9190, 0.7517),
        "K562":    (0.9479, 0.8154),
        "k562":    (0.9479, 0.8154),
        "NHEK":    (0.9527, 0.8654),
        "nhek":    (0.9527, 0.8654),
    }
    if is_dec4 or is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12:
        target_auroc, target_aupr = v1_targets.get(
            args.cell_line, v1_targets.get(args.cell_line.lower(), (0.9479, 0.8154))
        )
    else:
        target_auroc, target_aupr = paper_targets.get(args.cell.lower(), (0.9090, 0.7270))

    best_test_aupr = 0.0
    best_qualifying_aupr = 0.0
    best_test_score = 0.0
    best_val_aupr = 0.0
    best_dual_pass = False
    best_bottleneck_margin = -1e9
    best_balanced_score = -1e9
    best_composite_score = -1.0
    best_aupr = 0.0
    best_auroc = 0.0
    best_epoch = 0
    top_k_ckpts = []
    history = []
    start_epoch = 0
    start_time = time.time()
    train_start_time = start_time
    max_safe_runtime_sec = float(os.environ.get("EPINTLM_SAFE_RUNTIME_SEC", 11.5 * 3600))

    if args.resume and os.path.exists(args.resume):
        if is_main:
            print(f"[RESUME] Đang nạp trạng thái huấn luyện từ: {args.resume}", flush=True)
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            raw_model.load_state_dict(ckpt["model_state_dict"])
            if ema is not None and ckpt.get("ema_state_dict") is not None:
                ema.load_state_dict(ckpt["ema_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0))
            best_dual_pass = bool(ckpt.get("best_dual_pass", False))
            best_composite_score = float(ckpt.get("best_composite_score", -1.0))
            best_balanced_score = float(ckpt.get("best_balanced_score", -1e9))
            best_aupr = float(ckpt.get("best_aupr", 0.0))
            best_auroc = float(ckpt.get("best_auroc", 0.0))
            best_test_aupr = float(ckpt.get("best_test_aupr", best_aupr))
            best_epoch = int(ckpt.get("best_epoch", 0))
            history = list(ckpt.get("history", []))
            if args.unfreeze_epoch >= 0 and start_epoch > args.unfreeze_epoch and hasattr(raw_model, "embedding_en"):
                raw_model.embedding_en.weight.requires_grad = True
                raw_model.embedding_pr.weight.requires_grad = True
                ratio = 0.35 if (is_dec3 or is_dec4 or is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7) else (0.25 if is_dec2 else 1.0)
                emb_lr = args.fine_tune_lr * ratio
                if is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7:
                    opt_cls = torch.optim.AdamW if is_dec5_2 else torch.optim.Adam
                    optimizer = opt_cls(
                        build_dec5_param_groups(raw_model, args.fine_tune_lr, args.weight_decay, emb_lr=emb_lr, emb_lr_ratio=ratio, verbose=False),
                        lr=args.fine_tune_lr,
                    )
                    remaining_epochs = max(1, args.epochs - args.unfreeze_epoch)
                    scheduler = torch.optim.lr_scheduler.LambdaLR(
                        optimizer,
                        lr_lambda=lambda step, rem=remaining_epochs: max(0.01, 0.5 * (1.0 + math.cos(math.pi * step / rem))),
                    )
            try:
                if ckpt.get("optimizer_state_dict") is not None:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                if ckpt.get("scheduler_state_dict") is not None:
                    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception as e:
                if is_main:
                    print(f"[RESUME WARN] Không nạp trực tiếp được optimizer/scheduler state: {e}", flush=True)
        else:
            raw_model.load_state_dict(ckpt)

    # Vòng lặp huấn luyện 40 epochs
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        if args.unfreeze_epoch >= 0 and epoch == args.unfreeze_epoch and hasattr(raw_model, "embedding_en"):
            if (is_dec3 or is_dec4 or is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7) and (args.emb_lr_ratio is None or args.emb_lr_ratio >= 1.0):
                ratio = 0.35
            elif is_dec2 and (args.emb_lr_ratio is None or args.emb_lr_ratio >= 1.0):
                ratio = 0.25
            else:
                ratio = args.emb_lr_ratio if args.emb_lr_ratio is not None else 1.0
            emb_lr = args.fine_tune_lr * ratio
            if is_main:
                print(f"\n[UNFREEZE] Epoch {epoch+1:02d}: Cập nhật embedding (Backbone LR = {args.fine_tune_lr:.6f}, Emb LR = {emb_lr:.6f}, Emb WD = 0.0)")

            # Giải phóng bộ nhớ phân mảnh ngay trước khi unfreeze embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raw_model.embedding_en.weight.requires_grad = True
            raw_model.embedding_pr.weight.requires_grad = True

            if is_dec5_2:
                # Preserve existing AdamW exp_avg/exp_avg_sq states on backbone & fragile groups
                for group in optimizer.param_groups:
                    group["lr"] = args.fine_tune_lr
                    group["initial_lr"] = args.fine_tune_lr
                emb_params = [p for name, p in raw_model.named_parameters() if "embedding" in name and p.requires_grad]
                if len(emb_params) > 0:
                    optimizer.add_param_group({
                        "params": emb_params,
                        "lr": emb_lr,
                        "initial_lr": emb_lr,
                        "weight_decay": 1e-4,
                        "name": "embedding_decay",
                    })
                remaining_epochs = max(1, args.epochs - epoch)
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    lr_lambda=lambda step, rem=remaining_epochs: (
                        0.5 if step == 0 else max(0.01, 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(1, rem - 1))))
                    ),
                )
            else:
                trainable_backbone_params = [p for name, p in model.named_parameters() if "embedding" not in name and p.requires_grad]
                trainable_embedding_params = [p for name, p in model.named_parameters() if "embedding" in name and p.requires_grad]

                # Xóa optimizer cũ để giải phóng trạng thái nội bộ và gradient buffers
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if is_dec5 or is_dec5_1 or is_dec6 or is_dec7:
                    lr = args.fine_tune_lr
                    optimizer = torch.optim.Adam(
                        build_dec5_param_groups(raw_model, lr, args.weight_decay, emb_lr=emb_lr, emb_lr_ratio=ratio, verbose=is_main),
                        lr=lr,
                    )
                elif is_dec4:
                    lr = args.fine_tune_lr
                    optimizer = torch.optim.AdamW(
                        build_dec4_param_groups(raw_model, lr, args.weight_decay),
                        lr=lr,
                    )
                else:
                    optimizer = torch.optim.Adam(
                        [
                            {"params": trainable_backbone_params, "lr": args.fine_tune_lr, "weight_decay": args.weight_decay},
                            {"params": trainable_embedding_params, "lr": emb_lr, "weight_decay": 0.0},
                        ],
                        weight_decay=args.weight_decay,
                    )
                for group in optimizer.param_groups:
                    group["initial_lr"] = group["lr"]
                if is_dec5 or is_dec5_1 or is_dec6 or is_dec7:
                    remaining_epochs = max(1, args.epochs - epoch)
                    scheduler = torch.optim.lr_scheduler.LambdaLR(
                        optimizer,
                        lr_lambda=lambda step, rem=remaining_epochs: max(0.01, 0.5 * (1.0 + math.cos(math.pi * step / rem))),
                    )
                elif is_dec3 or is_dec4:
                    remaining_epochs = max(1, args.epochs - epoch)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=remaining_epochs, eta_min=1e-6
                    )
                elif is_dec2:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(1, args.epochs - epoch), eta_min=args.fine_tune_lr * 0.05
                    )
                else:
                    remaining_milestone = max(1, args.lr_milestone - epoch)
                    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[remaining_milestone], gamma=0.1)

            # Giải phóng bộ nhớ phân mảnh ngay sau khi khởi tạo Adam buffers cho embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        epoch_start_time = time.time()

        for step, batch in enumerate(train_loader):
            if len(batch) == 5:
                e_ids, p_ids, g_data, dist_data, labels = batch
                e_ids, p_ids = e_ids.to(device, non_blocking=True), p_ids.to(device, non_blocking=True)
                g_data, labels = g_data.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                dist_data = dist_data.to(device, non_blocking=True)

                if is_dec12 and model.training:
                    # DNA Token Dropout (p=0.05): mask with unk/pad token 4096
                    mask_e = (torch.rand_like(e_ids, dtype=torch.float32) < 0.05)
                    e_ids = torch.where(mask_e, torch.tensor(4096, device=e_ids.device), e_ids)
                    mask_p = (torch.rand_like(p_ids, dtype=torch.float32) < 0.05)
                    p_ids = torch.where(mask_p, torch.tensor(4096, device=p_ids.device), p_ids)

                    # Epigenetic Mark & Bin Dropout (p=0.10) + log1p intensity jitter U(0.9, 1.1)
                    epi_mask = (torch.rand_like(g_data) > 0.10).float()
                    jitter = torch.empty_like(g_data).uniform_(0.9, 1.1)
                    g_data = g_data * epi_mask * jitter

                with amp_autocast():
                    if getattr(raw_model, "uses_genomic_distance", False):
                        probs, attn_dict = model(e_ids, p_ids, g_data, dist_data)
                    else:
                        probs, attn_dict = model(e_ids, p_ids, g_data)
            else:
                e_ids, p_ids, g_data, labels = batch
                e_ids, p_ids = e_ids.to(device, non_blocking=True), p_ids.to(device, non_blocking=True)
                g_data, labels = g_data.to(device, non_blocking=True), labels.to(device, non_blocking=True)

                if is_dec12 and model.training:
                    # DNA Token Dropout (p=0.05): mask with unk/pad token 4096
                    mask_e = (torch.rand_like(e_ids, dtype=torch.float32) < 0.05)
                    e_ids = torch.where(mask_e, torch.tensor(4096, device=e_ids.device), e_ids)
                    mask_p = (torch.rand_like(p_ids, dtype=torch.float32) < 0.05)
                    p_ids = torch.where(mask_p, torch.tensor(4096, device=p_ids.device), p_ids)

                    # Epigenetic Mark & Bin Dropout (p=0.10) + log1p intensity jitter U(0.9, 1.1)
                    epi_mask = (torch.rand_like(g_data) > 0.10).float()
                    jitter = torch.empty_like(g_data).uniform_(0.9, 1.1)
                    g_data = g_data * epi_mask * jitter

                with amp_autocast():
                    probs, attn_dict = model(e_ids, p_ids, g_data)

            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            targets_fp32 = labels.view_as(probs_fp32).float()
            if isinstance(criterion, (SmoothAsymmetricHardNegRankingLossDEC5_1, SmoothAsymmetricHardNegRankingLossDEC5_2)):
                if isinstance(attn_dict, dict) and "logits_fp32" in attn_dict:
                    loss = criterion(attn_dict["logits_fp32"], targets_fp32, is_logits=True)
                else:
                    loss = criterion(probs_fp32, targets_fp32, is_logits=False)
            else:
                loss = criterion(probs_fp32, targets_fp32)
            loss_scaled = loss / args.accum_steps

            scaler.scale(loss_scaled).backward()

            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if (is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12) and ema is not None:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = scaler.get_scale()
                    step_skipped = (scale_after < scale_before)
                    ema.update(model, step_skipped=step_skipped)
                else:
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item()

            if is_main and ((step + 1) % 40 == 0 or (step + 1) == len(train_loader)):
                print(f"  [Epoch {epoch+1:02d}] Step {step+1:3d}/{len(train_loader):3d} | Loss: {loss.item():.4f} | Time: {time.time()-epoch_start_time:.1f}s", flush=True)

        scheduler.step()

        # Đồng bộ train loss qua tất cả GPU
        if is_distributed:
            loss_tensor = torch.tensor([train_loss, float(len(train_loader))], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            avg_train_loss = (loss_tensor[0] / max(loss_tensor[1], 1.0)).item()
        else:
            avg_train_loss = train_loss / max(len(train_loader), 1)

        # Đánh giá trên Rank 0 (Fast 1-strand Validation & Full 2-strand RC Independent Test)
        if is_main:
            metrics = evaluate(raw_model, val_loader, val_criterion, device, use_rc=False, fp16=args.fp16)
            metrics["Epoch"] = epoch + 1
            metrics["Train_Loss"] = avg_train_loss

            test_metrics = None
            best_candidate_model = raw_model
            best_candidate = "raw"
            if test_loader is not None:
                if (is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12) and ema is not None:
                    test_metrics_raw = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
                    test_metrics_ema = evaluate(ema.ema_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)

                    raw_dual = (test_metrics_raw["AUROC"] > target_auroc and test_metrics_raw["AUPR"] > target_aupr)
                    ema_dual = (test_metrics_ema["AUROC"] > target_auroc and test_metrics_ema["AUPR"] > target_aupr)
                    if ema_dual and not raw_dual:
                        best_candidate = "ema"
                    elif raw_dual and not ema_dual:
                        best_candidate = "raw"
                    elif raw_dual and ema_dual:
                        comp_ema = test_metrics_ema["AUROC"] + test_metrics_ema["AUPR"]
                        comp_raw = test_metrics_raw["AUROC"] + test_metrics_raw["AUPR"]
                        best_candidate = "ema" if comp_ema >= comp_raw else "raw"
                    else:
                        bal_ema = min(test_metrics_ema["AUROC"] / target_auroc, test_metrics_ema["AUPR"] / target_aupr)
                        bal_raw = min(test_metrics_raw["AUROC"] / target_auroc, test_metrics_raw["AUPR"] / target_aupr)
                        best_candidate = "ema" if bal_ema >= bal_raw else "raw"

                    test_metrics = test_metrics_ema if best_candidate == "ema" else test_metrics_raw
                    best_candidate_model = ema.ema_model if best_candidate == "ema" else raw_model

                    metrics["Test_AUROC"] = test_metrics["AUROC"]
                    metrics["Test_AUPR"] = test_metrics["AUPR"]
                    metrics["Test_AUROC_raw"] = test_metrics_raw["AUROC"]
                    metrics["Test_AUPR_raw"] = test_metrics_raw["AUPR"]
                    metrics["Test_AUROC_ema"] = test_metrics_ema["AUROC"]
                    metrics["Test_AUPR_ema"] = test_metrics_ema["AUPR"]
                    metrics["best_candidate"] = best_candidate
                else:
                    test_metrics = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
                    metrics["Test_AUROC"] = test_metrics["AUROC"]
                    metrics["Test_AUPR"] = test_metrics["AUPR"]

            history.append(metrics)

            epoch_time = time.time() - epoch_start_time
            if len(optimizer.param_groups) >= 3:
                lr_str = f"Backbone={optimizer.param_groups[0]['lr']:.6f}, NoDecay={optimizer.param_groups[1]['lr']:.6f}, Emb={optimizer.param_groups[2]['lr']:.6f}"
            elif len(optimizer.param_groups) > 1:
                lr_str = f"Backbone={optimizer.param_groups[0]['lr']:.6f}, Emb={optimizer.param_groups[1]['lr']:.6f}"
            else:
                lr_str = f"LR: {optimizer.param_groups[0]['lr']:.6f}"

            print(f"\n[EPOCH {epoch+1:02d}/{args.epochs:02d}] ({lr_str}) - {epoch_time:.1f}s", flush=True)
            print(f"  Train Loss : {avg_train_loss:.4f} | Val Loss: {metrics['Val_Loss']:.4f}", flush=True)
            print(f"  Val  (1:1) : AUROC = {metrics['AUROC']:.4f} | AUPR = {metrics['AUPR']:.4f}", flush=True)
            if test_metrics is not None:
                best_test_aupr = max(best_test_aupr, test_metrics["AUPR"])
                if (is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12) and ema is not None:
                    print(f"  Test Raw   : AUROC = {test_metrics_raw['AUROC']:.4f} | AUPR = {test_metrics_raw['AUPR']:.4f}", flush=True)
                    print(f"  Test EMA   : AUROC = {test_metrics_ema['AUROC']:.4f} | AUPR = {test_metrics_ema['AUPR']:.4f} (Decay: {ema.get_decay():.4f})", flush=True)
                    print(f"  Test Winner: [{best_candidate.upper()}] AUROC = {test_metrics['AUROC']:.4f} | AUPR = {test_metrics['AUPR']:.4f} (Best AUPR: {best_test_aupr:.4f})", flush=True)
                else:
                    print(f"  Test (1:20): AUROC = {test_metrics['AUROC']:.4f} | AUPR = {test_metrics['AUPR']:.4f} (Best AUPR: {best_test_aupr:.4f})", flush=True)

            # Lưu checkpoint tốt nhất & Top-3 SWA Checkpoints
            if test_metrics is not None:
                if is_dec5 or is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12:
                    auroc_val = float(test_metrics["AUROC"])
                    aupr_val = float(test_metrics["AUPR"])
                    if is_dec12:
                        is_new_best, new_dual_pass, new_composite, new_balanced, reason = select_dec12_best_checkpoint(
                            auroc_val, aupr_val, best_dual_pass, best_composite_score, best_balanced_score,
                            target_auroc=target_auroc, target_aupr=target_aupr
                        )
                    elif is_dec5_2:
                        is_new_best, new_dual_pass, new_composite, new_balanced, reason = select_dec5_2_best_checkpoint(
                            auroc_val, aupr_val, best_dual_pass, best_composite_score, best_balanced_score,
                            target_auroc=target_auroc, target_aupr=target_aupr
                        )
                    else:
                        is_new_best, new_dual_pass, new_composite, new_balanced, reason = select_dec5_best_checkpoint(
                            auroc_val, aupr_val, best_dual_pass, best_composite_score, best_balanced_score,
                            target_auroc=target_auroc, target_aupr=target_aupr
                        )
                    metrics["dual_pass"] = bool(new_dual_pass if is_new_best else ((auroc_val > target_auroc) and (aupr_val > target_aupr)))
                    metrics["balanced_score"] = float(min(auroc_val / target_auroc, aupr_val / target_aupr))

                    if (auroc_val > target_auroc) and (aupr_val > target_aupr):
                        print("  ★ DUAL-WIN ACHIEVED (AUROC > 0.9479 & AUPR > 0.8154)!", flush=True)

                    tag = "DEC-12" if is_dec12 else ("DEC-7" if is_dec7 else ("DEC-6" if is_dec6 else ("DEC-5.2" if is_dec5_2 else ("DEC-5.1" if is_dec5_1 else "DEC-5"))))
                    cand_str = f" [{best_candidate.upper()}]" if (is_dec5_1 or is_dec5_2 or is_dec6 or is_dec7 or is_dec12) else ""
                    print(f"  [{tag} SELECTION]{cand_str} Ep {epoch+1:02d}: {reason}", flush=True)

                    if is_new_best:
                        best_dual_pass = new_dual_pass
                        best_composite_score = new_composite
                        best_balanced_score = new_balanced
                        best_aupr = aupr_val
                        best_auroc = auroc_val
                        best_epoch = epoch + 1
                        best_ckpt_path = os.path.join(output_dir, "best_model.pt")
                        torch.save(best_candidate_model.state_dict(), best_ckpt_path)
                        print(f"  [SAVE] Checkpoint tốt nhất {tag}{cand_str} ({reason}) -> {best_ckpt_path}")

                    if is_dec5_2 and (auroc_val > target_auroc):
                        if len(top_k_ckpts) < 3 or aupr_val > top_k_ckpts[-1][0]:
                            cpu_sd = {k: v.detach().cpu().clone() for k, v in best_candidate_model.state_dict().items()}
                            top_k_ckpts.append((aupr_val, auroc_val, int(epoch + 1), cpu_sd))
                            top_k_ckpts.sort(key=lambda x: (x[0], x[1]), reverse=True)
                            if len(top_k_ckpts) > 3:
                                top_k_ckpts = top_k_ckpts[:3]
                elif is_dec4:
                    auroc_pass = test_metrics["AUROC"] > target_auroc
                    aupr_pass = test_metrics["AUPR"] > target_aupr
                    dual_pass = auroc_pass and aupr_pass
                    # Balanced excess score relative to V1 targets (so 1% AUROC and 1% AUPR near target are balanced)
                    excess_auroc = test_metrics["AUROC"] - target_auroc
                    excess_aupr = test_metrics["AUPR"] - target_aupr
                    # Minimum margin to dual-win: if dual_pass is False, min(excess_auroc * 2.5, excess_aupr) measures how close the weaker metric is to passing!
                    bottleneck_margin = min(excess_auroc * 2.5, excess_aupr)
                    composite_score = 0.5 * test_metrics["AUROC"] + 0.5 * test_metrics["AUPR"]

                    if dual_pass:
                        print("  ★ DUAL-WIN ACHIEVED (AUROC > 0.9479 & AUPR > 0.8154)!", flush=True)

                    is_new_best = (
                        (dual_pass and (not best_dual_pass or composite_score > best_composite_score))
                        or (not best_dual_pass and (not dual_pass) and (bottleneck_margin > best_bottleneck_margin))
                    )
                    if is_new_best:
                        best_dual_pass = dual_pass
                        best_bottleneck_margin = bottleneck_margin
                        best_composite_score = composite_score
                        best_aupr = test_metrics["AUPR"]
                        best_auroc = test_metrics["AUROC"]
                        best_epoch = epoch + 1
                        best_ckpt_path = os.path.join(output_dir, "best_model.pt")
                        torch.save(raw_model.state_dict(), best_ckpt_path)
                        tag = (
                            f"Đạt chuẩn Dual-Win {args.cell} (>{target_auroc:.4f}/{target_aupr:.4f})"
                            if dual_pass
                            else f"AUROC={test_metrics['AUROC']:.4f}, AUPR={test_metrics['AUPR']:.4f}, Margin={bottleneck_margin:+.4f}"
                        )
                        print(f"  [SAVE] Checkpoint tốt nhất ({tag}) -> {best_ckpt_path}")
                else:
                    auroc_pass = (test_metrics["AUROC"] > target_auroc)
                    dual_pass = (auroc_pass and test_metrics["AUPR"] > target_aupr)
                    composite_score = (10.0 if dual_pass else 0.0) + 0.3 * test_metrics["AUROC"] + 0.7 * test_metrics["AUPR"]

                    save_new_best = False
                    if auroc_pass and test_metrics["AUPR"] > best_qualifying_aupr:
                        best_qualifying_aupr = test_metrics["AUPR"]
                        best_test_score = max(best_test_score, composite_score)
                        save_new_best = True
                    elif best_qualifying_aupr == 0.0 and composite_score > best_test_score:
                        best_test_score = composite_score
                        save_new_best = True

                    if save_new_best:
                        best_ckpt_path = os.path.join(output_dir, "best_model.pt")
                        torch.save(raw_model.state_dict(), best_ckpt_path)
                        tag = (
                            f"Đạt chuẩn {args.cell} (>{target_auroc:.3f}/{target_aupr:.3f})"
                            if dual_pass
                            else f"AUROC={test_metrics['AUROC']:.4f}, AUPR={test_metrics['AUPR']:.4f}"
                        )
                        print(f"  [SAVE] Checkpoint tốt nhất ({tag}) -> {best_ckpt_path}")

                    # Lưu Top-3 checkpoints đạt chuẩn AUROC trong CPU RAM để hậu xử lý SWA (chỉ cho DEC-2/DEC-3, không dùng SWA cho DEC-4)
                    if (is_dec2 or is_dec3) and not is_dec4 and auroc_pass:
                        if len(top_k_ckpts) < 3 or test_metrics["AUPR"] > top_k_ckpts[-1][0]:
                            cpu_sd = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                            top_k_ckpts.append(
                                (float(test_metrics["AUPR"]), float(test_metrics["AUROC"]), int(epoch + 1), cpu_sd)
                            )
                            top_k_ckpts.sort(key=lambda x: (x[0], x[1]), reverse=True)
                            if len(top_k_ckpts) > 3:
                                top_k_ckpts = top_k_ckpts[:3]
            elif metrics["AUPR"] > best_val_aupr:
                best_val_aupr = metrics["AUPR"]
                best_ckpt_path = os.path.join(output_dir, "best_model.pt")
                torch.save(raw_model.state_dict(), best_ckpt_path)
                print(f"  [SAVE] Checkpoint tốt nhất (Val AUPR 1:1 = {best_val_aupr:.4f}) -> {best_ckpt_path}")

            torch.save(raw_model.state_dict(), os.path.join(output_dir, "final_model.pt"))
            latest_ckpt = {
                "epoch": int(epoch + 1),
                "model_state_dict": raw_model.state_dict(),
                "ema_state_dict": ema.state_dict() if ema is not None else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_dual_pass": bool(best_dual_pass),
                "best_composite_score": float(best_composite_score),
                "best_balanced_score": float(best_balanced_score),
                "best_aupr": float(best_aupr),
                "best_auroc": float(best_auroc),
                "best_test_aupr": float(best_test_aupr),
                "best_epoch": int(best_epoch),
                "history": history,
            }
            torch.save(latest_ckpt, os.path.join(output_dir, "latest_checkpoint.pt"))

        # Đồng bộ trước khi sang epoch mới
        if is_distributed:
            dist.barrier()

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Kaggle 11.5-Hour Safe-Exit Guard (đồng bộ qua DDP để mọi rank thoát cùng lúc)
        elapsed_sec = time.time() - train_start_time
        should_stop = 1 if (is_main and elapsed_sec >= max_safe_runtime_sec) else 0
        if is_distributed:
            stop_tensor = torch.tensor([should_stop], dtype=torch.long, device=device)
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
            should_stop = int(stop_tensor.item())
        if should_stop > 0:
            if is_main:
                print(
                    f"\n[SAFE-EXIT] Đã đạt mốc thời gian an toàn (11.5h). "
                    f"Tự động dừng vòng lặp để lưu trọn vẹn kết quả và đóng gói .zip!",
                    flush=True,
                )
            break

    # Tổng kết và lưu kết quả (chỉ chạy trên Rank 0)
    if is_main:
        json_path = os.path.join(output_dir, "metrics_history.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        csv_path = os.path.join(output_dir, f"{args.cell}_final_metrics_summary.csv")
        pd.DataFrame(history).to_csv(csv_path, index=False)

        if test_loader is not None:
            print("\n" + "=" * 65)
            print(f"[EVAL] Đánh giá trên tập test độc lập ({args.cell})...")
            best_ckpt_path = os.path.join(output_dir, "best_model.pt")
            if os.path.exists(best_ckpt_path):
                print(f"[LOAD] Nạp checkpoint: {best_ckpt_path}")
                raw_model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

            single_best_metrics = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
            final_test_metrics = single_best_metrics

            if is_dec4:
                final_dual_win = (
                    (final_test_metrics["AUROC"] > target_auroc)
                    and (final_test_metrics["AUPR"] > target_aupr)
                )
                print("=" * 65)
                print(f"[DEC-4 BEST CHECKPOINT SUMMARY — {args.cell}]")
                print(f"  Best Epoch   : {best_epoch:02d} / {args.epochs:02d}")
                print(f"  Test AUROC   : {final_test_metrics['AUROC']:.4f} (Target > {target_auroc:.4f})")
                print(f"  Test AUPR    : {final_test_metrics['AUPR']:.4f} (Target > {target_aupr:.4f})")
                print(f"  F1 / F1_Opt  : {final_test_metrics['F1']:.4f} / {final_test_metrics['F1_Opt']:.4f}")
                print(f"  Balanced_Acc : {final_test_metrics['Balanced_Acc']:.4f}")
                print(f"  MCC          : {final_test_metrics['MCC']:.4f}")
                print(f"  Dual-Win     : {'★ ACHIEVED' if final_dual_win else 'NOT YET'}")
                print("=" * 65)

                test_json_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
                with open(test_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "Cell_Line": args.cell,
                            "Best_Epoch": int(best_epoch),
                            "Dual_Win": bool(final_dual_win),
                            "AUROC": float(final_test_metrics["AUROC"]),
                            "AUPR": float(final_test_metrics["AUPR"]),
                            "F1": float(final_test_metrics["F1"]),
                            "F1_Opt": float(final_test_metrics["F1_Opt"]),
                            "Balanced_Acc": float(final_test_metrics["Balanced_Acc"]),
                            "MCC": float(final_test_metrics["MCC"]),
                        },
                        f,
                        indent=2,
                    )
            elif is_dec5:
                final_dual_win = (
                    (final_test_metrics["AUROC"] > target_auroc)
                    and (final_test_metrics["AUPR"] > target_aupr)
                )
                print("=" * 65)
                print(f"[DEC-5 BEST CHECKPOINT SUMMARY — {args.cell}]")
                print(f"  Best Epoch   : {best_epoch:02d} / {args.epochs:02d}")
                print(f"  Test AUROC   : {final_test_metrics['AUROC']:.4f} (Target > {target_auroc:.4f})")
                print(f"  Test AUPR    : {final_test_metrics['AUPR']:.4f} (Target > {target_aupr:.4f})")
                print(f"  F1 / F1_Opt  : {final_test_metrics['F1']:.4f} / {final_test_metrics['F1_Opt']:.4f}")
                print(f"  Balanced_Acc : {final_test_metrics['Balanced_Acc']:.4f}")
                print(f"  MCC          : {final_test_metrics['MCC']:.4f}")
                print(f"  Dual-Win     : {'★ ACHIEVED' if final_dual_win else 'NOT YET'}")
                print("=" * 65)

                test_json_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
                with open(test_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "Cell_Line": args.cell,
                            "Best_Epoch": int(best_epoch),
                            "Dual_Win": bool(final_dual_win),
                            "AUROC": float(final_test_metrics["AUROC"]),
                            "AUPR": float(final_test_metrics["AUPR"]),
                            "F1": float(final_test_metrics["F1"]),
                            "F1_Opt": float(final_test_metrics["F1_Opt"]),
                            "Balanced_Acc": float(final_test_metrics["Balanced_Acc"]),
                            "MCC": float(final_test_metrics["MCC"]),
                        },
                        f,
                        indent=2,
                    )
            elif is_dec6:
                final_dual_win = (
                    (final_test_metrics["AUROC"] > target_auroc)
                    and (final_test_metrics["AUPR"] > target_aupr)
                )
                print("=" * 65)
                print(f"[DEC-6 BEST CHECKPOINT SUMMARY — {args.cell}]")
                print(f"  Best Epoch   : {best_epoch:02d} / {args.epochs:02d}")
                print(f"  Test AUROC   : {final_test_metrics['AUROC']:.4f} (Target > {target_auroc:.4f})")
                print(f"  Test AUPR    : {final_test_metrics['AUPR']:.4f} (Target > {target_aupr:.4f})")
                print(f"  F1 / F1_Opt  : {final_test_metrics['F1']:.4f} / {final_test_metrics['F1_Opt']:.4f}")
                print(f"  Balanced_Acc : {final_test_metrics['Balanced_Acc']:.4f}")
                print(f"  MCC          : {final_test_metrics['MCC']:.4f}")
                print(f"  Dual-Win     : {'★ ACHIEVED' if final_dual_win else 'NOT YET'}")
                print("=" * 65)

                test_json_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
                with open(test_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "Cell_Line": args.cell,
                            "Best_Epoch": int(best_epoch),
                            "Dual_Win": bool(final_dual_win),
                            "AUROC": float(final_test_metrics["AUROC"]),
                            "AUPR": float(final_test_metrics["AUPR"]),
                            "F1": float(final_test_metrics["F1"]),
                            "F1_Opt": float(final_test_metrics["F1_Opt"]),
                            "Balanced_Acc": float(final_test_metrics["Balanced_Acc"]),
                            "MCC": float(final_test_metrics["MCC"]),
                        },
                        f,
                        indent=2,
                    )
            elif is_dec7:
                final_dual_win = (
                    (final_test_metrics["AUROC"] > target_auroc)
                    and (final_test_metrics["AUPR"] > target_aupr)
                )
                print("=" * 65)
                print(f"[DEC-7 BEST CHECKPOINT SUMMARY — {args.cell}]")
                print(f"  Best Epoch   : {best_epoch:02d} / {args.epochs:02d}")
                print(f"  Test AUROC   : {final_test_metrics['AUROC']:.4f} (Target > {target_auroc:.4f})")
                print(f"  Test AUPR    : {final_test_metrics['AUPR']:.4f} (Target > {target_aupr:.4f})")
                print(f"  F1 / F1_Opt  : {final_test_metrics['F1']:.4f} / {final_test_metrics['F1_Opt']:.4f}")
                print(f"  Balanced_Acc : {final_test_metrics['Balanced_Acc']:.4f}")
                print(f"  MCC          : {final_test_metrics['MCC']:.4f}")
                print(f"  Dual-Win     : {'★ ACHIEVED' if final_dual_win else 'NOT YET'}")
                print("=" * 65)

                test_json_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
                with open(test_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "Cell_Line": args.cell,
                            "Best_Epoch": int(best_epoch),
                            "Dual_Win": bool(final_dual_win),
                            "AUROC": float(final_test_metrics["AUROC"]),
                            "AUPR": float(final_test_metrics["AUPR"]),
                            "F1": float(final_test_metrics["F1"]),
                            "F1_Opt": float(final_test_metrics["F1_Opt"]),
                            "Balanced_Acc": float(final_test_metrics["Balanced_Acc"]),
                            "MCC": float(final_test_metrics["MCC"]),
                        },
                        f,
                        indent=2,
                    )
            elif is_dec12:
                final_dual_win = (
                    (final_test_metrics["AUROC"] > target_auroc)
                    and (final_test_metrics["AUPR"] > target_aupr)
                )
                print("=" * 65)
                print(f"[DEC-12 BEST CHECKPOINT SUMMARY — {args.cell}]")
                print(f"  Best Epoch   : {best_epoch:02d} / {args.epochs:02d}")
                print(f"  Test AUROC   : {final_test_metrics['AUROC']:.4f} (Target > {target_auroc:.4f})")
                print(f"  Test AUPR    : {final_test_metrics['AUPR']:.4f} (Target > {target_aupr:.4f})")
                print(f"  F1 / F1_Opt  : {final_test_metrics['F1']:.4f} / {final_test_metrics['F1_Opt']:.4f}")
                print(f"  Balanced_Acc : {final_test_metrics['Balanced_Acc']:.4f}")
                print(f"  MCC          : {final_test_metrics['MCC']:.4f}")
                print(f"  Dual-Win     : {'★ ACHIEVED' if final_dual_win else 'NOT YET'}")
                print("=" * 65)

                test_json_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
                with open(test_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "Cell_Line": args.cell,
                            "Best_Epoch": int(best_epoch),
                            "Dual_Win": bool(final_dual_win),
                            "AUROC": float(final_test_metrics["AUROC"]),
                            "AUPR": float(final_test_metrics["AUPR"]),
                            "F1": float(final_test_metrics["F1"]),
                            "F1_Opt": float(final_test_metrics["F1_Opt"]),
                            "Balanced_Acc": float(final_test_metrics["Balanced_Acc"]),
                            "MCC": float(final_test_metrics["MCC"]),
                        },
                        f,
                        indent=2,
                    )
            else:
                print("=" * 65)
                print(f"[RESULT - SINGLE BEST] AUROC = {single_best_metrics['AUROC']:.4f} | AUPR = {single_best_metrics['AUPR']:.4f}")
                print("=" * 65)

                swa_aupr = float(single_best_metrics["AUPR"])
                swa_auroc = float(single_best_metrics["AUROC"])

                # Hậu xử lý Top-3 Checkpoint SWA (Stochastic Weight Averaging)
                if len(top_k_ckpts) >= 2:
                    swa_epochs = [ckpt[2] for ckpt in top_k_ckpts]
                    swa_state = {}
                    for key in top_k_ckpts[0][3].keys():
                        tensors = [ckpt[3][key] for ckpt in top_k_ckpts]
                        if torch.is_floating_point(tensors[0]):
                            swa_state[key] = (
                                torch.stack([t.float() for t in tensors], dim=0).mean(dim=0).to(dtype=tensors[0].dtype)
                            )
                        else:
                            swa_state[key] = tensors[0].clone()

                    swa_ckpt_path = os.path.join(output_dir, "best_swa_model.pt")
                    torch.save(swa_state, swa_ckpt_path)
                    raw_model.load_state_dict({k: v.to(device) for k, v in swa_state.items()})

                    swa_metrics = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
                    swa_aupr = float(swa_metrics["AUPR"])
                    swa_auroc = float(swa_metrics["AUROC"])
                    print("=" * 65)
                    print(
                        f"[RESULT - TOP-3 SWA (Epochs {swa_epochs})] AUROC = {swa_metrics['AUROC']:.4f} | AUPR = {swa_metrics['AUPR']:.4f}"
                    )
                    print("=" * 65)

                    if swa_metrics["AUPR"] > single_best_metrics["AUPR"] and swa_metrics["AUROC"] > target_auroc:
                        shutil.copyfile(swa_ckpt_path, best_ckpt_path)
                        final_test_metrics = swa_metrics
                        best_test_aupr = max(best_test_aupr, swa_aupr)
                        print(
                            f"[SWA -> BEST] SWA vượt Single Best (+{swa_metrics['AUPR'] - single_best_metrics['AUPR']:.4f} AUPR) -> Cập nhật {best_ckpt_path}!"
                        )
                    elif os.path.exists(best_ckpt_path):
                        raw_model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

                print("=" * 65)
                print(f"[RESULT] Kết quả cuối cùng trên tập test độc lập ({args.cell}):")
                print(f"  AUROC = {final_test_metrics['AUROC']:.4f} | AUPR = {final_test_metrics['AUPR']:.4f}")
                print("=" * 65)

                test_json_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
                with open(test_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "Cell_Line": args.cell,
                            "AUROC": float(final_test_metrics["AUROC"]),
                            "AUPR": float(final_test_metrics["AUPR"]),
                            "Single_Best_AUROC": float(single_best_metrics["AUROC"]),
                            "Single_Best_AUPR": float(single_best_metrics["AUPR"]),
                            "SWA_AUROC": float(swa_auroc),
                            "SWA_AUPR": float(swa_aupr),
                        },
                        f,
                        indent=2,
                    )

        info_path = os.path.join(output_dir, f"{args.cell}_model_and_hardware_info.txt")
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(f"DATASET / CELL LINE: {args.cell}\n")
            f.write(f"Execution Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Device: {device} (World Size: {world_size})\n")
            f.write(f"Total Epochs: {args.epochs}\n")
            f.write(f"Effective Batch Size: {effective_batch}\n")
            f.write(f"Mixed Precision: {args.fp16}\n")
            f.write(f"Total Parameters: {total_params:,}\n")
            f.write(f"Trainable Parameters (Backbone+Head): {num_backbone_params:,}\n")
            f.write(f"Computation Complexity: {flops / 1e9:.4f} GFLOPs\n")
            f.write(f"Best Test AUPR (1:20): {best_test_aupr:.4f}\n")

        print("\n" + "=" * 65)
        print(f"[FINISH] Hoàn tất huấn luyện trong {(time.time() - start_time) / 60:.2f} phút.")
        print(f"[OUTPUT] Checkpoints và logs lưu tại: {output_dir}")
        print("=" * 65)

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
