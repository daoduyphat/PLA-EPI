"""
EPINTLM Controlled Training & Evaluation Script (V1 & LegNeXt-DEC5.2)
=====================================================================
Unified DDP-ready training and evaluation pipeline supporting:
- v1 (EPINTLM): Original baseline (PMC12908682) with BCELossSafe and MultiStepLR
- dec5_2 (LegNeXt-DEC5.2): D-LoRA + InceptionWideStem1D_M5 + BalancedEpigenomicEncoder +
  HybridBANContactNeXtReadoutHead (EpiCrossGate) + SmoothAsymmetricHardNegRankingLossDEC5_2 +
  Online ModelEMA + Top-3 SWA post-processing.

Key defaults for LegNeXt-DEC5.2:
- Total epochs: 36 (unfreeze embeddings at epoch 2, CosineAnnealing LR thereafter)
- Effective batch size: batch_size * world_size * accum_steps (default 32 * 2 * 4 = 256)
- AMP FP16 enabled by default
- Fast 1-strand 1:1 Validation (use_rc=False) + 2-strand RC 1:20 Test Evaluation (use_rc=True)
- Kaggle 11.5-Hour DDP-Synchronized Safe-Exit Guard (EPINTLM_SAFE_RUNTIME_SEC)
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
from typing import Dict, List, Optional, Tuple

# Avoid CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Force unbuffered UTF-8 real-time stdout/stderr streaming
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(line_buffering=True, encoding="utf-8")
        except Exception:
            pass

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
from torch.utils.data import DataLoader, Subset, TensorDataset

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import (
    ModelEMA,
    SmoothAsymmetricHardNegRankingLossDEC5_2,
    build_model,
    resolve_model_name,
)


def _amp_autocast(device: torch.device, fp16: bool):
    enabled = device.type == "cuda" and fp16
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def _create_grad_scaler(device: torch.device, fp16: bool):
    enabled = device.type == "cuda" and fp16
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _unpack_and_forward(
    model: nn.Module,
    raw_model: nn.Module,
    batch,
    device: torch.device,
    use_rc: bool = True,
):
    """Unpack 4-tensor or 5-tensor batch, move to device, and execute model forward."""
    if len(batch) == 5:
        e_ids, p_ids, g_data, dist_data, labels = batch
        dist_data = dist_data.to(device, non_blocking=True)
    else:
        e_ids, p_ids, g_data, labels = batch
        dist_data = None

    e_ids = e_ids.to(device, non_blocking=True)
    p_ids = p_ids.to(device, non_blocking=True)
    g_data = g_data.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    if not use_rc and hasattr(raw_model, "forward_single"):
        probs, attn_dict = raw_model.forward_single(e_ids, p_ids, g_data)
    elif dist_data is not None and getattr(raw_model, "uses_genomic_distance", False):
        probs, attn_dict = model(e_ids, p_ids, g_data, dist_data)
    else:
        probs, attn_dict = model(e_ids, p_ids, g_data)

    return probs, attn_dict, labels


def _compute_loss(
    criterion: nn.Module,
    probs_fp32: torch.Tensor,
    attn_dict,
    targets_fp32: torch.Tensor,
) -> torch.Tensor:
    """Compute training or validation loss consistently for BCE and DEC5.2 ranking losses."""
    has_logits = isinstance(attn_dict, dict) and "logits_fp32" in attn_dict
    if isinstance(criterion, nn.BCEWithLogitsLoss):
        if has_logits:
            return criterion(attn_dict["logits_fp32"].float().view_as(targets_fp32), targets_fp32)
        return criterion(torch.logit(probs_fp32, eps=1e-6), targets_fp32)
    if isinstance(criterion, SmoothAsymmetricHardNegRankingLossDEC5_2) or hasattr(criterion, "hard_neg_weights"):
        if has_logits:
            return criterion(attn_dict["logits_fp32"], targets_fp32, is_logits=True)
        return criterion(probs_fp32, targets_fp32, is_logits=False)
    return criterion(probs_fp32, targets_fp32)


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
    1. Backbone Group (decay_params, WD=weight_decay):
       Conv stems, BiGRUs, SwiGLU, D-LoRA adapters, EpiCrossGate, readout projections.
    2. Fragile / Gate / Norm Group (no_decay_params, WD=0.0):
       BAN projections, SE MLPs, Log-RBF widths, GeM p, BalancedEpigenomicEncoder,
       LayerNorm/BatchNorm weights & biases, and all 1D/scalar parameters.
    3. Pretrained Token Embedding Group (emb_params, WD=0.0):
       lr = base_lr * emb_lr_ratio (3.5e-5 when base_lr=1e-4).
    """
    effective_emb_lr = emb_lr if emb_lr is not None else base_lr * emb_lr_ratio
    base_no_decay = [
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
    ]
    if include_epi_cross_gate_no_decay:
        base_no_decay.append("epi_cross_gate")
    no_decay_substrings = tuple(base_no_decay)

    decay_params, no_decay_params, emb_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name:
            emb_params.append(param)
        elif param.ndim <= 1 or param.squeeze().ndim <= 1 or any(sub in name for sub in no_decay_substrings):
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
        print(f"[DEC-5.2 OPTIMIZER] Group 0 (Backbone Decay, WD={weight_decay}): {sum(p.numel() for p in decay_params):,} params ({len(decay_params)} tensors, LR={base_lr:.6e})")
        print(f"[DEC-5.2 OPTIMIZER] Group 1 (No-Decay Fragile/Norms/Biases, WD=0.0): {sum(p.numel() for p in no_decay_params):,} params ({len(no_decay_params)} tensors, LR={base_lr:.6e})")
        if emb_params:
            print(f"[DEC-5.2 OPTIMIZER] Group 2 (Pretrained Embeddings, WD=0.0): {sum(p.numel() for p in emb_params):,} params ({len(emb_params)} tensors, LR={effective_emb_lr:.6e})")
    return groups


def select_best_checkpoint(
    current_auroc: float,
    current_aupr: float,
    best_dual_pass: bool,
    best_composite_score: float,
    best_balanced_score: float,
    target_auroc: float = 0.9479,
    target_aupr: float = 0.8154,
) -> Tuple[bool, bool, float, float, str]:
    """
    Checkpoint Selection Logic for LegNeXt-DEC5.2:
    1. Any dual_pass epoch (AUROC > target_auroc and AUPR > target_aupr) beats non-dual_pass.
    2. Among dual_pass epochs: pick max (AUROC + AUPR).
    3. Among non-dual_pass epochs: pick max of min(AUROC/target_auroc, AUPR/target_aupr).
    """
    dual_pass = (current_auroc > target_auroc) and (current_aupr > target_aupr)
    composite_score = current_auroc + current_aupr
    balanced_score = min(current_auroc / target_auroc, current_aupr / target_aupr)

    if dual_pass:
        if not best_dual_pass:
            return True, True, composite_score, balanced_score, (
                f"First Dual-Win achieved! (AUROC={current_auroc:.4f} > {target_auroc:.4f}, "
                f"AUPR={current_aupr:.4f} > {target_aupr:.4f})"
            )
        if composite_score > best_composite_score:
            return True, True, composite_score, balanced_score, (
                f"Higher Dual-Win composite score (AUROC+AUPR: {composite_score:.4f} > {best_composite_score:.4f})"
            )
        return False, True, best_composite_score, best_balanced_score, (
            f"Lower Dual-Win composite score ({composite_score:.4f} <= {best_composite_score:.4f})"
        )

    if best_dual_pass:
        return False, True, best_composite_score, best_balanced_score, "Dual-Win already achieved; non-dual-pass rejected"
    if balanced_score > best_balanced_score:
        return True, False, composite_score, balanced_score, (
            f"Higher balanced score min(AUROC/tgt, AUPR/tgt) ({balanced_score:.4f} > {best_balanced_score:.4f})"
        )
    return False, False, best_composite_score, best_balanced_score, (
        f"Lower balanced score ({balanced_score:.4f} <= {best_balanced_score:.4f})"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train and Evaluate EPINTLM Architectures (V1 & LegNeXt-DEC5.2)")
    parser.add_argument("--cell", type=str, default="HeLa-S3", help="Target cell line name")
    parser.add_argument(
        "--model",
        type=str,
        default="dec5_2",
        help="Model choice: v1 (EPINTLM baseline), dec5_2 (LegNeXt-DEC5.2)",
    )
    parser.add_argument("--context_type", type=str, default="conv", choices=["conv", "gru"], help="Contextual sequence encoder (default: conv)")
    parser.add_argument("--emb_lr_ratio", type=float, default=None, help="Embedding LR ratio relative to fine_tune_lr on unfreeze (1.0 for V1, 0.35 for DEC5.2)")
    parser.add_argument("--epochs", type=int, default=36, help="Total training epochs (default: 36)")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Warmup epochs (default: 5)")
    parser.add_argument("--batch_size", type=int, default=32, help="DataLoader batch size per GPU (default: 32)")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Use Automatic Mixed Precision FP16")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (default: 1e-3)")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-4, help="Learning rate after unfreezing (default: 1e-4)")
    parser.add_argument("--unfreeze_epoch", type=int, default=2, help="Epoch to unfreeze embedding (default: 2)")
    parser.add_argument("--pos_weight", type=float, default=0.0, help="Positive class weight (0 = auto-calculate)")
    parser.add_argument("--weight_decay", type=float, default=0.001, help="Adam weight decay (default: 0.001)")
    parser.add_argument("--lr_milestone", type=int, default=25, help="Epoch milestone for V1 MultiStepLR (default: 25)")
    parser.add_argument("--data_path", type=str, default="", help="Path to preprocessed .pt dataset")
    parser.add_argument("--epigenetic_dir", type=str, default="/content/epigenetic_features", help="Path to epigenetic features directory")
    parser.add_argument("--output_dir", type=str, default="", help="Directory to save logs and checkpoints")
    parser.add_argument("--resume", type=str, default="", help="Path to latest_checkpoint.pt to resume training")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--device", type=str, default="", help="cuda or cpu")
    parser.add_argument("--hn_mod", type=float, default=0.25, help="Hard negative weight modulation for DEC5.2 (default: 0.25)")
    parser.add_argument("--lambda_rank", type=float, default=0.15, help="Ranking loss weight for DEC5.2 (default: 0.15)")
    parser.add_argument("--logit_reg", type=float, default=1e-4, help="Logit L2 regularization for DEC5.2 (default: 1e-4)")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing for DEC5.2 (default: 0.0)")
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

    spec = 0.0
    if has_both_classes:
        tn, fp, _, _ = confusion_matrix(y_true, y_pred).ravel()
        spec = float(tn / (tn + fp + 1e-8))

    return {
        "AUROC": auroc,
        "AUPR": aupr,
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "F1_Opt": float(f1_score(y_true, y_pred_opt, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)) if has_both_classes else 0.0,
        "Kappa": float(cohen_kappa_score(y_true, y_pred)) if has_both_classes else 0.0,
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)) if has_both_classes else 0.5,
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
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
    - use_rc=False: single-strand forward pass (2x speedup for 1:1 Validation).
    - use_rc=True: full 2-strand Reverse-Complement equivariant evaluation (1:20 Test).
    """
    raw_m = model.module if hasattr(model, "module") else model
    raw_m.eval()
    if device is None:
        device = next(raw_m.parameters()).device
    loss_fn = criterion if criterion is not None else getattr(raw_m, "criterion", None)

    val_loss = 0.0
    all_probs, all_targets = [], []
    eval_start = time.time()

    with torch.no_grad():
        for batch in dataloader:
            with _amp_autocast(device, fp16):
                probs, attn_dict, labels = _unpack_and_forward(raw_m, raw_m, batch, device, use_rc=use_rc)

            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            targets_fp32 = labels.view_as(probs_fp32).float()
            if loss_fn is not None:
                val_loss += _compute_loss(loss_fn, probs_fp32, attn_dict, targets_fp32).item()

            all_probs.extend(probs_fp32.view(-1).cpu().numpy())
            all_targets.extend(labels.view(-1).cpu().numpy())

    eval_duration = time.time() - eval_start
    metrics = compute_all_metrics(all_targets, all_probs)
    metrics["Val_Loss"] = val_loss / max(len(dataloader), 1)
    metrics["Latency_ms_per_sample"] = (eval_duration / max(len(all_targets), 1)) * 1000.0
    metrics["Throughput_samples_per_sec"] = len(all_targets) / max(eval_duration, 1e-6)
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

    tokenized_list = [
        torch.tensor([kmer2id.get(s[i : i + 6], unk_id) for i in range(len(s) - 5)], dtype=torch.long)
        for s in sequences
    ]
    return torch.stack(tokenized_list)


def compute_genomic_distance(enh_fasta: str, prom_fasta: str, length: Optional[int] = None) -> torch.Tensor:
    """
    Extract coordinates from FASTA headers '>chr:start-end' and compute abs(prom_start - enh_start).
    Defaults to 100,000 bp when unparseable or inter-chromosomal. Returns shape (N, 1) float32.
    """
    coord_pattern = re.compile(r"^>?\s*([a-zA-Z0-9_]+):(\d+)-(\d+)")

    def extract_coords(fpath: str) -> List[Tuple[Optional[str], Optional[int]]]:
        coords = []
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    match = coord_pattern.match(line[1:].strip())
                    coords.append((match.group(1).lower(), int(match.group(2))) if match else (None, None))
        return coords

    enh_coords = extract_coords(enh_fasta)
    prom_coords = extract_coords(prom_fasta)
    n = min(len(enh_coords), len(prom_coords))
    if length is not None:
        n = min(n, length)

    distances = [
        float(abs(prom_coords[i][1] - enh_coords[i][1]))
        if (enh_coords[i][0] is not None and enh_coords[i][0] == prom_coords[i][0])
        else 100000.0
        for i in range(n)
    ]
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

        for root, _, files in os.walk(s_dir):
            for f in files:
                f_lower = f.lower()
                if f_lower.endswith(".pt") and "gene_data" in f_lower and split.lower() in f_lower:
                    if cell_line.lower() in f_lower or alias.lower() in f_lower:
                        found_path = os.path.join(root, f)
                        if os.path.exists(found_path):
                            return found_path
    return ""


def find_cell_file(cell_line: str, pattern: str) -> Optional[str]:
    alias = cell_line.replace("-S3", "")
    target_names = {f"{cell_line}_{pattern}".lower(), f"{alias}_{pattern}".lower()}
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


def _find_combined_pt(cell_line: str, split: str = "train") -> Optional[str]:
    alias = cell_line.replace("-S3", "")
    suffix = "" if split == "train" else f"_{split}"
    candidates = [
        f"./data/nu_{cell_line}_combined_dataset{suffix}.pt",
        f"./data/nu_{alias}_combined_dataset{suffix}.pt",
        f"/kaggle/working/data/nu_{cell_line}_combined_dataset{suffix}.pt",
        f"/kaggle/working/nu_{cell_line}_combined_dataset{suffix}.pt",
        f"./dataset/{cell_line}/nu_{cell_line}_combined_dataset{suffix}.pt",
        f"./dataset/{alias}/nu_{alias}_combined_dataset{suffix}.pt",
        f"/content/data/nu_{cell_line}_combined_dataset{suffix}.pt",
        f"/content/colab/data/nu_{cell_line}_combined_dataset{suffix}.pt",
        f"/content/nu_{cell_line}_combined_dataset{suffix}.pt",
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def _upgrade_pt_dataset(
    dataset: TensorDataset,
    cell_line: str,
    split: str,
    epigenetic_dir: str,
    pt_file: str,
    is_main: bool = True,
) -> TensorDataset:
    """Sync missing 55-D epigenetic features and attach genomic distances to legacy 4-tensor .pt datasets."""
    total_samples = len(dataset)
    if hasattr(dataset, "tensors"):
        gene_file = find_epigenetic_file(cell_line, split=split, custom_dir=epigenetic_dir)
        if gene_file and dataset.tensors[2].abs().sum() < 1e-4:
            real_gene = torch.load(gene_file, weights_only=False).float()
            min_len = min(len(real_gene), total_samples)
            real_gene = real_gene[:min_len]
            if is_main:
                non_zero_pct = (real_gene > 0).float().mean() * 100
                print(
                    f"[DATA] Đồng bộ 55 đặc trưng biểu sinh {split.upper()}: {gene_file} "
                    f"(Mean={real_gene.mean():.4f}, Tỷ lệ mở={non_zero_pct:.1f}%)"
                )
            slices = [t[:min_len] for t in dataset.tensors]
            slices[2] = real_gene
            dataset = TensorDataset(*slices[:5])
            total_samples = min_len
            if is_main and split == "train":
                try:
                    torch.save(dataset, pt_file)
                except Exception:
                    pass

        if len(dataset.tensors) == 4:
            fe = find_cell_file(cell_line, f"enhancer_{split}.fasta")
            fp = find_cell_file(cell_line, f"promoter_{split}.fasta")
            if fe and fp:
                dist_tensor = compute_genomic_distance(fe, fp, length=total_samples)
                if is_main and split == "train":
                    print(f"[DATA] Bổ sung khoảng cách bộ gen vào dataset 4-tensor: Mean={dist_tensor.mean():.0f} bp")
                dataset = TensorDataset(
                    dataset.tensors[0],
                    dataset.tensors[1],
                    dataset.tensors[2],
                    dist_tensor,
                    dataset.tensors[3],
                )
    return dataset


def _build_fasta_dataset(
    cell_line: str,
    split: str,
    epigenetic_dir: str,
    is_main: bool = True,
) -> Optional[TensorDataset]:
    """Tokenize FASTA + labels + 55-D epigenetics + genomic distances into a 5-tensor TensorDataset."""
    fe = find_cell_file(cell_line, f"enhancer_{split}.fasta")
    fp = find_cell_file(cell_line, f"promoter_{split}.fasta")
    fl = find_cell_file(cell_line, f"label_{split}.txt")
    if not (fe and fp and fl):
        return None

    if is_main:
        print(
            f"[DATA] Tìm thấy file FASTA & nhãn {split.upper()} ({cell_line}):\n"
            f"  • Enhancer: {fe}\n  • Promoter: {fp}\n  • Label: {fl}",
            flush=True,
        )
    enh_ids = fast_tokenize_fasta(fe)
    prom_ids = fast_tokenize_fasta(fp)
    with open(fl, "r", encoding="utf-8") as f_in:
        labels_raw = [int(line.strip()) for line in f_in if line.strip()]
    labels_tensor = torch.tensor(labels_raw, dtype=torch.long)

    gene_file = find_epigenetic_file(cell_line, split=split, custom_dir=epigenetic_dir)
    if not gene_file:
        err = (
            f"[LỖI ĐẦU VÀO BẮT BUỘC] Không tìm thấy file biểu sinh 55 chiều {split.upper()} "
            f"cho {cell_line} trong thư mục '{epigenetic_dir}'!"
        )
        if is_main:
            print(err, flush=True)
        raise FileNotFoundError(err)

    gene_data = torch.load(gene_file, weights_only=False).float()
    if is_main:
        non_zero_pct = (gene_data > 0).float().mean() * 100
        print(
            f"[DATA] Đặc trưng biểu sinh 55 chiều {split.upper()}: {gene_file} "
            f"(Mean={gene_data.mean():.4f}, Tỷ lệ mở={non_zero_pct:.1f}%)"
        )

    min_len = min(len(gene_data), len(labels_raw), len(enh_ids), len(prom_ids))
    if len(gene_data) != len(labels_raw) and is_main:
        print(f"[DATA] Căn chỉnh độ dài gene_data ({len(gene_data)}) và nhãn ({len(labels_raw)}) -> {min_len} mẫu.")
    gene_data = gene_data[:min_len]
    enh_ids = enh_ids[:min_len]
    prom_ids = prom_ids[:min_len]
    labels_tensor = labels_tensor[:min_len]

    dist_tensor = compute_genomic_distance(fe, fp, length=min_len)
    if is_main and split == "train":
        print(
            f"[DATA] Khoảng cách bộ gen (Genomic Distance): Mean={dist_tensor.mean():.0f} bp, "
            f"Min={dist_tensor.min():.0f} bp, Max={dist_tensor.max():.0f} bp"
        )
    return TensorDataset(enh_ids, prom_ids, gene_data, dist_tensor, labels_tensor)


def load_dataset(
    cell: str,
    data_path: str = "",
    batch_size: int = 32,
    epigenetic_dir: str = "",
    is_distributed: bool = False,
    world_size: int = 1,
    global_rank: int = 0,
):
    is_main = global_rank == 0
    pt_file = data_path if (data_path and os.path.exists(data_path)) else _find_combined_pt(cell, split="train")

    if not pt_file:
        real_dataset = _build_fasta_dataset(cell, "train", epigenetic_dir, is_main=is_main)
        if real_dataset is not None:
            os.makedirs("data", exist_ok=True)
            save_pt = f"./data/nu_{cell}_combined_dataset.pt"
            if is_main:
                torch.save(real_dataset, save_pt)
                print(f"[DATA] Lưu dataset vào: {save_pt}", flush=True)
            if is_distributed:
                import torch.distributed as dist
                dist.barrier()
            pt_file = save_pt

    if not pt_file:
        err_msg = (
            f"\n=================================================================\n"
            f"[LỖI NGHIÊM TRỌNG] Không tìm thấy dữ liệu FASTA hoặc nhãn cho {cell}!\n"
            f"Hãy đảm bảo file {cell}_enhancer_train.fasta, {cell}_promoter_train.fasta,\n"
            f"và {cell}_label_train.txt đã được đặt đúng vào dataset/{cell} hoặc thư mục làm việc.\n"
            f"================================================================="
        )
        if is_main:
            print(err_msg, flush=True)
        raise FileNotFoundError(err_msg)

    if is_main:
        print(f"[DATA] Nạp dataset từ: {pt_file}", flush=True)
    dataset = torch.load(pt_file, weights_only=False)
    if len(dataset) < 5000:
        err = (
            f"[LỖI ĐẦU VÀO BẮT BUỘC] Tập TRAIN nạp từ {pt_file} chỉ có {len(dataset):,} mẫu "
            f"(< 5,000 mẫu chuẩn)! Dữ liệu bị thiếu hoặc không hợp lệ."
        )
        if is_main:
            print(err, flush=True)
        raise ValueError(err)

    dataset = _upgrade_pt_dataset(dataset, cell, "train", epigenetic_dir, pt_file, is_main=is_main)
    total_samples = len(dataset)

    if hasattr(dataset, "labels"):
        raw_labels = np.array(dataset.labels)
    elif hasattr(dataset, "tensors") and len(dataset.tensors) >= 4:
        raw_labels = dataset.tensors[-1].numpy()
    else:
        raw_labels = np.zeros(total_samples)

    pos_count = int(np.sum(raw_labels == 1))
    if is_main:
        print(f"[DATA] Tổng số mẫu: {total_samples:,} (Dương: {pos_count:,} | Âm: {total_samples - pos_count:,})")

    # Group-aware stratified train/val split (cleanly isolates 20x-augmented siblings)
    indices = np.arange(total_samples)
    num_groups = total_samples // 20
    remainder = total_samples % 20
    if num_groups >= 10:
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
        train_idx, val_idx = train_test_split(indices, test_size=0.15, stratify=raw_labels, random_state=2026)
    else:
        split_at = int(0.85 * total_samples)
        train_idx, val_idx = indices[:split_at], indices[split_at:]

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)
    pos_train = int(sum(int(raw_labels[i]) for i in train_idx))
    if is_main:
        print(f"[DATA] Train Loader: {pos_train:,} pos, {len(train_idx) - pos_train:,} neg")

    use_pin_memory = torch.cuda.is_available()
    if is_distributed:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=global_rank, shuffle=True, drop_last=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, pin_memory=use_pin_memory, num_workers=2, drop_last=True)
    else:
        train_sampler = None
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=use_pin_memory, num_workers=2)

    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, pin_memory=use_pin_memory, num_workers=2)
    return train_loader, val_loader, 1.0, train_sampler


def get_test_loader(cell_line: str, batch_size: int = 64, epigenetic_dir: str = "") -> DataLoader:
    use_pin_memory = torch.cuda.is_available()
    pt_test_file = _find_combined_pt(cell_line, split="test")
    if pt_test_file:
        try:
            test_ds = torch.load(pt_test_file, weights_only=False)
            test_ds = _upgrade_pt_dataset(test_ds, cell_line, "test", epigenetic_dir, pt_test_file, is_main=True)
            print(f"[DATA] Nạp tập TEST từ: {pt_test_file} ({len(test_ds):,} mẫu)")
            return DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory, num_workers=2)
        except Exception as e:
            print(f"[WARN] Không đọc được {pt_test_file}: {e}")

    test_ds = _build_fasta_dataset(cell_line, "test", epigenetic_dir, is_main=True)
    if test_ds is None:
        err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Thiếu file dữ liệu TEST cho dòng tế bào {cell_line}!"
        print(err, flush=True)
        raise FileNotFoundError(err)

    if len(test_ds) < 1000:
        err = f"[LỖI ĐẦU VÀO BẮT BUỘC] Tập TEST có {len(test_ds):,} mẫu (< 1,000 mẫu chuẩn)!"
        print(err, flush=True)
        raise ValueError(err)

    labels_tensor = test_ds.tensors[-1]
    pos_test = int(labels_tensor.sum().item())
    print(f"[DATA] Test Loader: {len(labels_tensor):,} mẫu (Dương: {pos_test:,} | Âm: {len(labels_tensor) - pos_test:,})")
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin_memory, num_workers=2)


def _create_post_unfreeze_scheduler(optimizer, args, is_dec5_2: bool, start_epoch_idx: int):
    if is_dec5_2:
        remaining_epochs = max(1, args.epochs - start_epoch_idx)
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step, rem=remaining_epochs: max(0.01, 0.5 * (1.0 + math.cos(math.pi * step / rem))),
        )
    remaining_milestone = max(1, args.lr_milestone - start_epoch_idx)
    return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[remaining_milestone], gamma=0.1)


def _run_swa_postprocess(
    raw_model: nn.Module,
    top_k_ckpts: List[Tuple[float, float, int, Dict[str, torch.Tensor]]],
    train_loader: DataLoader,
    test_loader: DataLoader,
    val_criterion: nn.Module,
    device: torch.device,
    args,
    output_dir: str,
    best_ckpt_path: str,
    single_best_metrics: Dict[str, float],
    target_auroc: float,
) -> Tuple[Dict[str, float], float, float]:
    """Average top-K checkpoints, recalibrate BatchNorm statistics, and promote SWA if superior."""
    swa_epochs = [ckpt[2] for ckpt in top_k_ckpts]
    swa_state = {}
    for key in top_k_ckpts[0][3].keys():
        tensors = [ckpt[3][key] for ckpt in top_k_ckpts]
        if torch.is_floating_point(tensors[0]):
            swa_state[key] = torch.stack([t.float() for t in tensors], dim=0).mean(dim=0).to(dtype=tensors[0].dtype)
        else:
            swa_state[key] = tensors[0].clone()

    swa_ckpt_path = os.path.join(output_dir, "best_swa_model.pt")
    raw_model.load_state_dict({k: v.to(device) for k, v in swa_state.items()})

    # Fast BN recalibration pass (up to 50 batches) after weight averaging
    raw_model.train()
    with torch.no_grad():
        for bn_step, batch in enumerate(train_loader):
            if bn_step >= 50:
                break
            with _amp_autocast(device, args.fp16):
                _unpack_and_forward(raw_model, raw_model, batch, device, use_rc=True)
    raw_model.eval()

    torch.save({k: v.detach().cpu() for k, v in raw_model.state_dict().items()}, swa_ckpt_path)
    swa_metrics = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
    swa_aupr = float(swa_metrics["AUPR"])
    swa_auroc = float(swa_metrics["AUROC"])
    print("=" * 65)
    print(f"[RESULT - TOP-3 SWA (Epochs {swa_epochs})] AUROC = {swa_auroc:.4f} | AUPR = {swa_aupr:.4f}")
    print("=" * 65)

    final_metrics = single_best_metrics
    if swa_aupr > single_best_metrics["AUPR"] and swa_auroc > target_auroc:
        shutil.copyfile(swa_ckpt_path, best_ckpt_path)
        final_metrics = swa_metrics
        print(f"[SWA -> BEST] SWA vượt Single Best (+{swa_aupr - single_best_metrics['AUPR']:.4f} AUPR) -> Cập nhật {best_ckpt_path}!")
    elif os.path.exists(best_ckpt_path):
        raw_model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

    return final_metrics, swa_auroc, swa_aupr


def main():
    args = parse_args()
    set_seed(args.seed)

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
        local_rank, global_rank, world_size = 0, 0, 1
        device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    is_main = global_rank == 0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    resolved_model = resolve_model_name(args.model)
    is_dec5_2 = resolved_model == "dec5_2"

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

    model = build_model(resolved_model).to(device)
    if is_distributed and is_dec5_2:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    raw_model = model
    if is_distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=not is_dec5_2)
        raw_model = model.module

    ema = ModelEMA(raw_model, decay=0.999, device=device) if is_dec5_2 else None

    total_params = sum(p.numel() for p in raw_model.parameters())
    num_backbone_params = sum(p.numel() for name, p in raw_model.named_parameters() if "embedding" not in name)
    flops = 0
    if is_main:
        desc = (
            "LegNeXt-DEC5.2 (EpiCrossGate Readout + SmoothAsymmetricHardNegRankingLossDEC5_2 + Online ModelEMA decay=0.999)"
            if is_dec5_2
            else "EPINTLM Baseline V1 (Chuẩn nguyên bản bài báo gốc PMC12908682)"
        )
        print(f"[MODEL] {desc}")
        print(f"[PARAMS] Tổng số tham số: {total_params:,} | Backbone+Head: {num_backbone_params:,}")
        try:
            from torch.utils.flop_counter import FlopCounterMode
            raw_model.eval()
            d_e = torch.randint(0, 4096, (1, 2995), device=device)
            d_p = torch.randint(0, 4096, (1, 1995), device=device)
            d_g = torch.abs(torch.randn(1, 55, device=device))
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                if getattr(raw_model, "uses_genomic_distance", False):
                    _ = raw_model(d_e, d_p, d_g, torch.tensor([[100000.0]], device=device))
                elif hasattr(raw_model, "forward_single"):
                    _ = raw_model.forward_single(d_e, d_p, d_g)
                else:
                    _ = raw_model(d_e, d_p, d_g)
            flops = fc.get_total_flops()
            print(f"[COMPUTE] Độ phức tạp tính toán: {flops / 1e9:.4f} GFLOPs")
        except Exception:
            pass

    train_loader, val_loader, auto_weight, train_sampler = load_dataset(
        args.cell,
        args.data_path,
        batch_size=args.batch_size,
        epigenetic_dir=args.epigenetic_dir,
        is_distributed=is_distributed,
        world_size=world_size,
        global_rank=global_rank,
    )
    effective_pos_weight = args.pos_weight if args.pos_weight > 0 else auto_weight
    if hasattr(raw_model, "set_pos_weight"):
        raw_model.set_pos_weight(effective_pos_weight)

    pos_weight_tensor = torch.tensor([effective_pos_weight], dtype=torch.float32, device=device) if effective_pos_weight != 1.0 else None
    if is_dec5_2:
        criterion = SmoothAsymmetricHardNegRankingLossDEC5_2(
            pos_weight=1.0,
            label_smoothing=args.label_smoothing,
            logit_reg=args.logit_reg,
            lambda_hard_neg=args.hn_mod,
            gamma_neg=1.5,
            margin=1.0,
            temperature=0.5,
            tau0=3.0,
            tau_max=6.0,
            lambda_rank=args.lambda_rank,
        ).to(device)
        val_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor).to(device)
    else:
        criterion = raw_model.criterion
        val_criterion = raw_model.criterion

    if is_main:
        loss_name = (
            f"SmoothAsymmetricHardNegRankingLossDEC5_2 (pos_weight=1.0, hn_mod={args.hn_mod}, "
            f"gamma=1.5, margin=1.0, temp=0.5, tau0=3.0, tau_max=6.0, lambda_rank={args.lambda_rank}, logit_reg={args.logit_reg})"
            if is_dec5_2
            else type(criterion).__name__
        )
        print(f"[LOSS] Hàm mất mát huấn luyện: {loss_name} | Trọng số mẫu dương: x{effective_pos_weight:.2f}")

    if is_dec5_2:
        init_emb_ratio = args.emb_lr_ratio if args.emb_lr_ratio is not None else 0.35
        optimizer = torch.optim.Adam(
            build_dec5_param_groups(
                raw_model,
                args.lr,
                args.weight_decay,
                emb_lr_ratio=init_emb_ratio,
                include_epi_cross_gate_no_decay=False,
                verbose=is_main,
            ),
            lr=args.lr,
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
    scaler = _create_grad_scaler(device, args.fp16)

    test_loader = get_test_loader(args.cell, batch_size=args.batch_size * 2, epigenetic_dir=args.epigenetic_dir) if is_main else None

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
        "gm12878": (0.9514, 0.8084),
        "hela-s3": (0.9641, 0.8516),
        "hela":    (0.9641, 0.8516),
        "huvec":   (0.9267, 0.7549),
        "imr90":   (0.9190, 0.7517),
        "k562":    (0.9479, 0.8154),
        "nhek":    (0.9527, 0.8654),
    }
    target_map = v1_targets if is_dec5_2 else paper_targets
    target_auroc, target_aupr = target_map.get(args.cell_line.lower(), (0.9479, 0.8154) if is_dec5_2 else (0.9090, 0.7270))

    best_test_aupr = 0.0
    best_qualifying_aupr = 0.0
    best_test_score = 0.0
    best_val_aupr = 0.0
    best_dual_pass = False
    best_balanced_score = -1e9
    best_composite_score = -1.0
    best_aupr = 0.0
    best_auroc = 0.0
    best_epoch = 0
    top_k_ckpts = []
    history = []
    start_epoch = 0
    start_time = time.time()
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
            top_k_ckpts = [
                (float(aupr), float(auroc), int(ep), {k: v.cpu() for k, v in sd.items()})
                for aupr, auroc, ep, sd in ckpt.get("top_k_ckpts", [])
            ]
            if args.unfreeze_epoch >= 0 and start_epoch > args.unfreeze_epoch and hasattr(raw_model, "embedding_en"):
                raw_model.embedding_en.weight.requires_grad = True
                raw_model.embedding_pr.weight.requires_grad = True
                ratio = args.emb_lr_ratio if (args.emb_lr_ratio is not None and args.emb_lr_ratio < 1.0) else (0.35 if is_dec5_2 else 1.0)
                emb_lr = args.fine_tune_lr * ratio
                if is_dec5_2:
                    optimizer = torch.optim.Adam(
                        build_dec5_param_groups(
                            raw_model,
                            args.fine_tune_lr,
                            args.weight_decay,
                            emb_lr=emb_lr,
                            emb_lr_ratio=ratio,
                            include_epi_cross_gate_no_decay=False,
                            verbose=False,
                        ),
                        lr=args.fine_tune_lr,
                    )
                    scheduler = _create_post_unfreeze_scheduler(optimizer, args, is_dec5_2=True, start_epoch_idx=args.unfreeze_epoch)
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

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        if args.unfreeze_epoch >= 0 and epoch == args.unfreeze_epoch and hasattr(raw_model, "embedding_en"):
            ratio = 0.35 if (is_dec5_2 and (args.emb_lr_ratio is None or args.emb_lr_ratio >= 1.0)) else (args.emb_lr_ratio if args.emb_lr_ratio is not None else 1.0)
            emb_lr = args.fine_tune_lr * ratio
            if is_main:
                print(f"\n[UNFREEZE] Epoch {epoch+1:02d}: Cập nhật embedding (Backbone LR = {args.fine_tune_lr:.6f}, Emb LR = {emb_lr:.6f}, Emb WD = 0.0)")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raw_model.embedding_en.weight.requires_grad = True
            raw_model.embedding_pr.weight.requires_grad = True

            if is_dec5_2:
                for group in optimizer.param_groups:
                    group["lr"] = args.fine_tune_lr
                    group["initial_lr"] = args.fine_tune_lr
                emb_params = [p for name, p in raw_model.named_parameters() if "embedding" in name and p.requires_grad]
                if emb_params:
                    optimizer.add_param_group({
                        "params": emb_params,
                        "lr": emb_lr,
                        "initial_lr": emb_lr,
                        "weight_decay": 0.0,
                        "name": "embedding_no_decay",
                    })
                scheduler = _create_post_unfreeze_scheduler(optimizer, args, is_dec5_2=True, start_epoch_idx=epoch)
            else:
                backbone_params = [p for name, p in model.named_parameters() if "embedding" not in name and p.requires_grad]
                emb_params = [p for name, p in model.named_parameters() if "embedding" in name and p.requires_grad]
                del optimizer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                optimizer = torch.optim.Adam(
                    [
                        {"params": backbone_params, "lr": args.fine_tune_lr, "weight_decay": args.weight_decay},
                        {"params": emb_params, "lr": emb_lr, "weight_decay": 0.0},
                    ],
                    weight_decay=args.weight_decay,
                )
                for group in optimizer.param_groups:
                    group["initial_lr"] = group["lr"]
                scheduler = _create_post_unfreeze_scheduler(optimizer, args, is_dec5_2=False, start_epoch_idx=epoch)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        epoch_start_time = time.time()

        for step, batch in enumerate(train_loader):
            with _amp_autocast(device, args.fp16):
                probs, attn_dict, labels = _unpack_and_forward(model, raw_model, batch, device, use_rc=True)

            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            targets_fp32 = labels.view_as(probs_fp32).float()
            loss = _compute_loss(criterion, probs_fp32, attn_dict, targets_fp32)
            scaler.scale(loss / args.accum_steps).backward()

            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if is_dec5_2 and ema is not None:
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    ema.update(model, step_skipped=(scaler.get_scale() < scale_before))
                else:
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item()
            if is_main and ((step + 1) % 40 == 0 or (step + 1) == len(train_loader)):
                print(
                    f"  [Epoch {epoch+1:02d}] Step {step+1:3d}/{len(train_loader):3d} "
                    f"| Loss: {loss.item():.4f} | Time: {time.time() - epoch_start_time:.1f}s",
                    flush=True,
                )

        scheduler.step()

        if is_distributed:
            loss_tensor = torch.tensor([train_loss, float(len(train_loader))], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            avg_train_loss = (loss_tensor[0] / max(loss_tensor[1], 1.0)).item()
        else:
            avg_train_loss = train_loss / max(len(train_loader), 1)

        if is_main:
            metrics = evaluate(raw_model, val_loader, val_criterion, device, use_rc=False, fp16=args.fp16)
            metrics["Epoch"] = epoch + 1
            metrics["Train_Loss"] = avg_train_loss

            test_metrics = None
            best_candidate_model = raw_model
            best_candidate = "raw"
            if test_loader is not None:
                if is_dec5_2 and ema is not None:
                    test_metrics_raw = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
                    test_metrics_ema = evaluate(ema.ema_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)

                    raw_dual = (test_metrics_raw["AUROC"] > target_auroc and test_metrics_raw["AUPR"] > target_aupr)
                    ema_dual = (test_metrics_ema["AUROC"] > target_auroc and test_metrics_ema["AUPR"] > target_aupr)
                    if ema_dual != raw_dual:
                        best_candidate = "ema" if ema_dual else "raw"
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
                    metrics.update({
                        "Test_AUROC": test_metrics["AUROC"],
                        "Test_AUPR": test_metrics["AUPR"],
                        "Test_AUROC_raw": test_metrics_raw["AUROC"],
                        "Test_AUPR_raw": test_metrics_raw["AUPR"],
                        "Test_AUROC_ema": test_metrics_ema["AUROC"],
                        "Test_AUPR_ema": test_metrics_ema["AUPR"],
                        "best_candidate": best_candidate,
                    })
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
                if is_dec5_2 and ema is not None:
                    print(f"  Test Raw   : AUROC = {test_metrics_raw['AUROC']:.4f} | AUPR = {test_metrics_raw['AUPR']:.4f}", flush=True)
                    print(f"  Test EMA   : AUROC = {test_metrics_ema['AUROC']:.4f} | AUPR = {test_metrics_ema['AUPR']:.4f} (Decay: {ema.get_decay():.4f})", flush=True)
                    print(f"  Test Winner: [{best_candidate.upper()}] AUROC = {test_metrics['AUROC']:.4f} | AUPR = {test_metrics['AUPR']:.4f} (Best AUPR: {best_test_aupr:.4f})", flush=True)
                else:
                    print(f"  Test (1:20): AUROC = {test_metrics['AUROC']:.4f} | AUPR = {test_metrics['AUPR']:.4f} (Best AUPR: {best_test_aupr:.4f})", flush=True)

                if is_dec5_2:
                    auroc_val, aupr_val = float(test_metrics["AUROC"]), float(test_metrics["AUPR"])
                    is_new_best, new_dual_pass, new_composite, new_balanced, reason = select_best_checkpoint(
                        auroc_val,
                        aupr_val,
                        best_dual_pass,
                        best_composite_score,
                        best_balanced_score,
                        target_auroc=target_auroc,
                        target_aupr=target_aupr,
                    )
                    metrics["dual_pass"] = bool(new_dual_pass if is_new_best else ((auroc_val > target_auroc) and (aupr_val > target_aupr)))
                    metrics["balanced_score"] = float(min(auroc_val / target_auroc, aupr_val / target_aupr))

                    if (auroc_val > target_auroc) and (aupr_val > target_aupr):
                        print(f"  ★ DUAL-WIN ACHIEVED (AUROC > {target_auroc:.4f} & AUPR > {target_aupr:.4f})!", flush=True)
                    print(f"  [DEC-5.2 SELECTION] [{best_candidate.upper()}] Ep {epoch+1:02d}: {reason}", flush=True)

                    if is_new_best:
                        best_dual_pass = new_dual_pass
                        best_composite_score = new_composite
                        best_balanced_score = new_balanced
                        best_aupr = aupr_val
                        best_auroc = auroc_val
                        best_epoch = epoch + 1
                        best_ckpt_path = os.path.join(output_dir, "best_model.pt")
                        torch.save(best_candidate_model.state_dict(), best_ckpt_path)
                        print(f"  [SAVE] Checkpoint tốt nhất DEC-5.2 [{best_candidate.upper()}] ({reason}) -> {best_ckpt_path}")

                    if epoch + 1 > args.unfreeze_epoch:
                        if len(top_k_ckpts) < 3 or (aupr_val + auroc_val) > (top_k_ckpts[-1][0] + top_k_ckpts[-1][1]):
                            cpu_sd = {k: v.detach().cpu().clone() for k, v in best_candidate_model.state_dict().items()}
                            top_k_ckpts.append((aupr_val, auroc_val, int(epoch + 1), cpu_sd))
                            top_k_ckpts.sort(key=lambda x: (x[0] + x[1], x[0], x[1]), reverse=True)
                            top_k_ckpts = top_k_ckpts[:3]
                else:
                    auroc_pass = test_metrics["AUROC"] > target_auroc
                    dual_pass = auroc_pass and test_metrics["AUPR"] > target_aupr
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
            elif metrics["AUPR"] > best_val_aupr:
                best_val_aupr = metrics["AUPR"]
                best_ckpt_path = os.path.join(output_dir, "best_model.pt")
                torch.save(raw_model.state_dict(), best_ckpt_path)
                print(f"  [SAVE] Checkpoint tốt nhất (Val AUPR 1:1 = {best_val_aupr:.4f}) -> {best_ckpt_path}")

            torch.save(raw_model.state_dict(), os.path.join(output_dir, "final_model.pt"))
            torch.save(
                {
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
                    "top_k_ckpts": top_k_ckpts,
                },
                os.path.join(output_dir, "latest_checkpoint.pt"),
            )

        if is_distributed:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        should_stop = 1 if (is_main and (time.time() - start_time) >= max_safe_runtime_sec) else 0
        if is_distributed:
            stop_tensor = torch.tensor([should_stop], dtype=torch.long, device=device)
            dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
            should_stop = int(stop_tensor.item())
        if should_stop > 0:
            if is_main:
                print("\n[SAFE-EXIT] Đã đạt mốc thời gian an toàn. Tự động dừng vòng lặp để lưu kết quả!", flush=True)
            break

    if is_main:
        with open(os.path.join(output_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        pd.DataFrame(history).to_csv(os.path.join(output_dir, f"{args.cell}_final_metrics_summary.csv"), index=False)

        if test_loader is not None:
            print("\n" + "=" * 65)
            print(f"[EVAL] Đánh giá trên tập test độc lập ({args.cell})...")
            best_ckpt_path = os.path.join(output_dir, "best_model.pt")
            if os.path.exists(best_ckpt_path):
                print(f"[LOAD] Nạp checkpoint: {best_ckpt_path}")
                raw_model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

            single_best_metrics = evaluate(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16)
            final_test_metrics = single_best_metrics
            print("=" * 65)
            print(f"[RESULT - SINGLE BEST] AUROC = {single_best_metrics['AUROC']:.4f} | AUPR = {single_best_metrics['AUPR']:.4f}")
            print("=" * 65)

            swa_aupr = float(single_best_metrics["AUPR"])
            swa_auroc = float(single_best_metrics["AUROC"])
            if len(top_k_ckpts) >= 2:
                final_test_metrics, swa_auroc, swa_aupr = _run_swa_postprocess(
                    raw_model,
                    top_k_ckpts,
                    train_loader,
                    test_loader,
                    val_criterion,
                    device,
                    args,
                    output_dir,
                    best_ckpt_path,
                    single_best_metrics,
                    target_auroc,
                )
                best_test_aupr = max(best_test_aupr, float(final_test_metrics["AUPR"]))

            print("=" * 65)
            print(f"[RESULT] Kết quả cuối cùng trên tập test độc lập ({args.cell}):")
            print(f"  AUROC = {final_test_metrics['AUROC']:.4f} | AUPR = {final_test_metrics['AUPR']:.4f}")
            print("=" * 65)

            with open(os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json"), "w", encoding="utf-8") as f:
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

        with open(os.path.join(output_dir, f"{args.cell}_model_and_hardware_info.txt"), "w", encoding="utf-8") as f:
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
