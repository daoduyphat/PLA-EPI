"""
PLA-EPI Paper Extras & Statistical Significance Evaluation Script
=================================================================
Ready-to-run script (no retraining required) using saved `best_model.pt` checkpoints
and 1:20 independent test `.pt` datasets to compute:
  1. DeLong AUROC p-value & 95% CI (PLA-EPI vs. EPINTLM-fixed) on 6/6 cell lines
  2. Paired Bootstrap (N=1000) AUPR & AUROC p-values + 95% CIs on 6/6 cell lines
  3. GPU Inference Latency (ms/sample) & Peak VRAM (MB) for EPINTLM vs. PLA-EPI
  4. Fig. S1: 6-Cell ROC & PR Curves (300 DPI PNG)

Example usage (on Kaggle or local GPU with datasets mounted):
  python eval_paper_extras.py \
    --data-dir /kaggle/input/epintlm-datasets \
    --locus67-dir /kaggle/input/pla-epi-clean-locus67 \
    --pla-ckpt-root /kaggle/input/pla-epi-checkpoints \
    --base-ckpt-root /kaggle/input/epintlm-fixed-checkpoints \
    --out-dir ./paper_extras_outputs
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model import EPINTLM, PLAEPI
from model.epintlm import require_embedding_file
from train import _amp_autocast, _pt_candidates, _sync_dataset_tensors, get_test_loader
from train_pla_epi import _forward_pla_epi, _load_locus67, _unpack_withincell_batch

CELLS: List[str] = ["GM12878", "HeLa-S3", "HUVEC", "IMR90", "K562", "NHEK"]


# ---------------------------------------------------------------------------
# Fast DeLong Test (Sun & Xu, IEEE SPL 2014) for Correlated ROC Curves
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n, dtype=float)
    out[j] = t
    return out


def _fast_delong(preds_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    pos = preds_sorted_transposed[:, :m]
    neg = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Tuple[float, float, float]:
    """Returns (auc_a, auc_b, two_sided_p_value)."""
    from math import erfc, sqrt

    y_true = np.asarray(y_true).ravel()
    pred_a = np.asarray(pred_a).ravel()
    pred_b = np.asarray(pred_b).ravel()
    order = np.argsort(-y_true)
    label_1_count = int(y_true.sum())
    preds = np.vstack([pred_a, pred_b])[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    diff = aucs[1] - aucs[0]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var <= 1e-15:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = abs(diff) / sqrt(var)
    p = erfc(z / sqrt(2.0))
    return float(aucs[0]), float(aucs[1]), float(p)


def paired_bootstrap_test(
    y_true: np.ndarray, pred_base: np.ndarray, pred_new: np.ndarray, n_boot: int = 1000, seed: int = 2026
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    d_auroc, d_aupr = [], []
    for _ in range(n_boot):
        # Stratified bootstrap preserves 1:20 prevalence
        p_samp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_samp = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_samp, n_samp])
        yt = y_true[idx]
        d_auroc.append(roc_auc_score(yt, pred_new[idx]) - roc_auc_score(yt, pred_base[idx]))
        d_aupr.append(average_precision_score(yt, pred_new[idx]) - average_precision_score(yt, pred_base[idx]))

    d_auroc = np.array(d_auroc)
    d_aupr = np.array(d_aupr)
    p_auroc = float(2.0 * min(np.mean(d_auroc <= 0), np.mean(d_auroc >= 0)))
    p_aupr = float(2.0 * min(np.mean(d_aupr <= 0), np.mean(d_aupr >= 0)))
    return {
        "delta_auroc_mean": float(d_auroc.mean()),
        "delta_auroc_ci95": [float(np.percentile(d_auroc, 2.5)), float(np.percentile(d_auroc, 97.5))],
        "bootstrap_p_auroc": max(p_auroc, 1.0 / n_boot),
        "delta_aupr_mean": float(d_aupr.mean()),
        "delta_aupr_ci95": [float(np.percentile(d_aupr, 2.5)), float(np.percentile(d_aupr, 97.5))],
        "bootstrap_p_aupr": max(p_aupr, 1.0 / n_boot),
    }


def _find_ckpt(root: str, cell: str, patterns: List[str]) -> str:
    for pat in patterns:
        cand = os.path.join(root, pat.format(cell=cell))
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"Checkpoint not found for {cell} in {root} (tried {patterns})")


@torch.no_grad()
def _predict_epintlm(ckpt_path: str, test_loader: DataLoader, device: torch.device, emb_path: str) -> Tuple[np.ndarray, np.ndarray]:
    model = EPINTLM().to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    probs, labels = [], []
    for batch in test_loader:
        enh, prom, epi = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        y = batch[-1]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(enh, prom, epi)
            p = out[0] if isinstance(out, tuple) else out
        probs.append(p.squeeze(-1).float().cpu().numpy())
        labels.append(y.reshape(-1).cpu().numpy())
    return np.concatenate(labels).ravel(), np.concatenate(probs).ravel()


@torch.no_grad()
def _predict_pla_epi(ckpt_path: str, test_loader: DataLoader, device: torch.device, emb_path: str) -> Tuple[np.ndarray, np.ndarray]:
    model = PLAEPI(rc_inference=True).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    probs, labels = [], []
    for batch in test_loader:
        enh, prom, epi, locus, y = [b.to(device) for b in batch]
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(enh, prom, epi, locus_feats=locus)
            p = out[0] if isinstance(out, tuple) else out
        probs.append(p.squeeze(-1).float().cpu().numpy())
        labels.append(y.reshape(-1).cpu().numpy())
    return np.concatenate(labels).ravel(), np.concatenate(probs).ravel()


@torch.no_grad()
def benchmark_latency_vram(device: torch.device, emb_path: str, batch_size: int = 1, n_warmup: int = 20, n_runs: int = 100) -> Dict:
    results = {}
    enh = torch.randint(0, 4096, (batch_size, 2995), device=device)
    prom = torch.randint(0, 4096, (batch_size, 1995), device=device)
    epi = torch.randn(batch_size, 55, device=device)
    locus = torch.randn(batch_size, 67, device=device)

    for name, use_pla in [("EPINTLM", False), ("PLA-EPI (single)", True), ("PLA-EPI (2x RC)", True)]:
        model = (PLAEPI(rc_inference=(name == "PLA-EPI (2x RC)")) if use_pla else EPINTLM()).to(device).eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        for _ in range(n_warmup):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if name == "PLA-EPI (2x RC)":
                    _ = model(enh, prom, epi, locus_feats=locus)
                elif name == "PLA-EPI (single)":
                    _ = model.forward_single(enh, prom, epi, locus_feats=locus)
                else:
                    _ = model(enh, prom, epi)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if name == "PLA-EPI (2x RC)":
                    _ = model(enh, prom, epi, locus_feats=locus)
                elif name == "PLA-EPI (single)":
                    _ = model.forward_single(enh, prom, epi, locus_feats=locus)
                else:
                    _ = model(enh, prom, epi)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        results[name] = {
            "batch_size": batch_size,
            "latency_ms_per_batch": round(dt_ms, 3),
            "latency_ms_per_sample": round(dt_ms / batch_size, 3),
            "peak_vram_mb": round(peak_mb, 2),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def plot_fig_s1(curves: Dict, out_png: str) -> None:
    fig, axes = plt.subplots(2, 6, figsize=(18.0, 5.8), dpi=300)
    for col, cell in enumerate(CELLS):
        c = curves[cell]
        # Top row: ROC
        ax_r = axes[0, col]
        ax_r.plot(c["fpr_b"], c["tpr_b"], color="#64748B", lw=1.4, ls="--", label=f"EPINTLM-f ({c['auc_b']:.3f})")
        ax_r.plot(c["fpr_p"], c["tpr_p"], color="#6D28D9", lw=1.8, label=f"PLA-EPI ({c['auc_p']:.3f})")
        ax_r.plot([0, 1], [0, 1], color="#CBD5E1", lw=0.8, ls=":")
        ax_r.set_title(cell, fontsize=10, fontweight="bold")
        if col == 0:
            ax_r.set_ylabel("True Positive Rate", fontsize=9, fontweight="bold")
        ax_r.legend(loc="lower right", fontsize=7.2, frameon=True)
        ax_r.grid(alpha=0.25)

        # Bottom row: PR
        ax_p = axes[1, col]
        ax_p.plot(c["rec_b"], c["prec_b"], color="#64748B", lw=1.4, ls="--", label=f"EPINTLM-f ({c['ap_b']:.3f})")
        ax_p.plot(c["rec_p"], c["prec_p"], color="#EA580C", lw=1.8, label=f"PLA-EPI ({c['ap_p']:.3f})")
        if col == 0:
            ax_p.set_ylabel("Precision", fontsize=9, fontweight="bold")
        ax_p.set_xlabel("Recall", fontsize=8.5)
        ax_p.legend(loc="lower left", fontsize=7.2, frameon=True)
        ax_p.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--locus67-dir", required=True)
    parser.add_argument("--pla-ckpt-root", required=True)
    parser.add_argument("--base-ckpt-root", required=True)
    parser.add_argument("--out-dir", default="./paper_extras_outputs")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_path = require_embedding_file()

    summary = {"cells": {}, "latency_vram": {}}
    curves = {}

    for cell in CELLS:
        base_ckpt = _find_ckpt(args.base_ckpt_root, cell, [
            "{cell}_V1_Outputs/best_model.pt",
            "{cell}/best_model.pt",
        ])
        pla_ckpt = _find_ckpt(args.pla_ckpt_root, cell, [
            "{cell}_WithinCell_CleanLocus500bp_Outputs/best_model.pt",
            "{cell}/best_model.pt",
        ])

        base_loader = get_test_loader(cell_line=cell, batch_size=64, epigenetic_dir=args.data_dir)
        enh_t, prom_t, epi_t = base_loader.dataset.tensors[0], base_loader.dataset.tensors[1], base_loader.dataset.tensors[2]
        y_t = base_loader.dataset.tensors[-1]
        locus_test = _load_locus67(args.locus67_dir, cell, "test", len(y_t), True)
        pla_loader = DataLoader(TensorDataset(enh_t, prom_t, epi_t, locus_test, y_t), batch_size=64, shuffle=False)

        y_b, p_b = _predict_epintlm(base_ckpt, base_loader, device, emb_path)
        y_p, p_p = _predict_pla_epi(pla_ckpt, pla_loader, device, emb_path)
        assert np.array_equal(y_b, y_p), f"Label mismatch on {cell}"

        auc_b, auc_p, p_delong = delong_roc_test(y_b, p_b, p_p)
        boot = paired_bootstrap_test(y_b, p_b, p_p, n_boot=args.n_boot)
        ap_b = float(average_precision_score(y_b, p_b))
        ap_p = float(average_precision_score(y_p, p_p))

        summary["cells"][cell] = {
            "epintlm_fixed": {"auroc": auc_b, "aupr": ap_b},
            "pla_epi": {"auroc": auc_p, "aupr": ap_p},
            "delong_p_auroc": p_delong,
            **boot,
        }
        fpr_b, tpr_b, _ = roc_curve(y_b, p_b)
        fpr_p, tpr_p, _ = roc_curve(y_p, p_p)
        prec_b, rec_b, _ = precision_recall_curve(y_b, p_b)
        prec_p, rec_p, _ = precision_recall_curve(y_p, p_p)
        curves[cell] = {
            "fpr_b": fpr_b, "tpr_b": tpr_b, "auc_b": auc_b,
            "fpr_p": fpr_p, "tpr_p": tpr_p, "auc_p": auc_p,
            "prec_b": prec_b, "rec_b": rec_b, "ap_b": ap_b,
            "prec_p": prec_p, "rec_p": rec_p, "ap_p": ap_p,
        }
        print(f"[{cell}] EPINTLM={auc_b:.4f}/{ap_b:.4f} | PLA-EPI={auc_p:.4f}/{ap_p:.4f} | DeLong p={p_delong:.2e} | Boot AUPR p={boot['bootstrap_p_aupr']:.2e}")

    summary["latency_vram"]["bs1"] = benchmark_latency_vram(device, emb_path, batch_size=1)
    summary["latency_vram"]["bs64"] = benchmark_latency_vram(device, emb_path, batch_size=64)

    with open(os.path.join(args.out_dir, "paper_extras_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_fig_s1(curves, os.path.join(args.out_dir, "PLA_EPI_ROC_PR_6Cells.png"))
    print("Saved paper_extras_summary.json and PLA_EPI_ROC_PR_6Cells.png to", args.out_dir)


if __name__ == "__main__":
    main()
