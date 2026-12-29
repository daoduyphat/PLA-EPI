"""
PLA-EPI Tier-1 Zero-Retrain Ablation & Post-Hoc Feature Attribution Script
========================================================================
Evaluates trained PLA-EPI checkpoints (`best_model.pt`) across cell lines under:
  1. `full_rc`            : Full PLA-EPI (use_rc=True)
  2. `no_rc`              : w/o Reverse-Complement (use_rc=False)
  3. `no_path_CTCF`       : zero-mask CTCF's 12 intervening path dims (4 stats + 8 spatial bins)
  4. `no_path_DNase`      : zero-mask DNase's 12 intervening path dims
  5. `no_path_H3K27ac`    : zero-mask H3K27ac's 12 intervening path dims
  6. `no_path_H3K4me1`    : zero-mask H3K4me1's 12 intervening path dims
  7. `no_path_H3K4me3`    : zero-mask H3K4me3's 12 intervening path dims
  8. `no_locus7_posthoc`  : zero-mask 7-D locus/coordinate features [0:7]
  9. `no_path60_posthoc`  : zero-mask 60-D intervening chromatin path [7:67]

Also extracts the best-epoch Raw vs. EMA comparison (`w/o EMA`) from `metrics_history.json`
in each checkpoint directory, saves structured JSON, and prints a Markdown summary table.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model import PLAEPI
from model.epintlm import require_embedding_file
from train import (
    _amp_autocast,
    _build_dataset_from_raw,
    _pt_candidates,
    _sync_dataset_tensors,
    compute_all_metrics,
    get_test_loader,
)
from train_pla_epi import _forward_pla_epi, _load_locus67, _unpack_withincell_batch

DEFAULT_CELLS: List[str] = ["GM12878", "HeLa-S3", "HUVEC", "IMR90", "NHEK", "K562"]
MARKS: List[str] = ["CTCF", "DNase", "H3K27ac", "H3K4me1", "H3K4me3"]

# Exact column indices verified against feature_extraction/extract_pla_epi_features.py:
#   - [0:7]   : 7-D coordinate / locus competition features
#   - [7:27]  : 20-D intervening summary stats (base_20 = 7 + m_idx * 4, 4 stats per mark)
#   - [27:67] : 40-D 8-bin spatial profile (27 + b * 5 + m_idx for b in 0..7)
MARK_PATH_INDICES: Dict[str, List[int]] = {
    mark: list(range(7 + m_idx * 4, 7 + (m_idx + 1) * 4))
    + [27 + b * 5 + m_idx for b in range(8)]
    for m_idx, mark in enumerate(MARKS)
}

# Sanity-check partition of [7..66] across the 5 marks
_all_mark_dims = [idx for cols in MARK_PATH_INDICES.values() for idx in cols]
assert len(_all_mark_dims) == 60 and set(_all_mark_dims) == set(range(7, 67))

EVAL_CONDITIONS: List[Tuple[str, bool, Optional[List[int]]]] = [
    ("full_rc", True, None),
    ("no_rc", False, None),
    ("no_path_CTCF", True, MARK_PATH_INDICES["CTCF"]),
    ("no_path_DNase", True, MARK_PATH_INDICES["DNase"]),
    ("no_path_H3K27ac", True, MARK_PATH_INDICES["H3K27ac"]),
    ("no_path_H3K4me1", True, MARK_PATH_INDICES["H3K4me1"]),
    ("no_path_H3K4me3", True, MARK_PATH_INDICES["H3K4me3"]),
    ("no_locus7_posthoc", True, list(range(0, 7))),
    ("no_path60_posthoc", True, list(range(7, 67))),
]


def _resolve_ckpt_dir(ckpt_root: str, cell: str) -> str:
    candidates = [
        os.path.join(ckpt_root, f"{cell}_PLA_EPI_Outputs"),
        os.path.join(ckpt_root, cell),
        os.path.join(ckpt_root, f"{cell}_WithinCell_CleanLocus500bp_Outputs"),
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, "best_model.pt")):
            return path
    return candidates[0]


def _load_checkpoint_into_model(model: nn.Module, ckpt_path: str, device: torch.device) -> Dict[str, object]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload

    cleaned_state = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }
    incompatible = model.load_state_dict(cleaned_state, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        print(
            f"[WARN] Checkpoint key mismatch in {ckpt_path}: "
            f"missing={len(missing)} ({missing[:5]}), unexpected={len(unexpected)} ({unexpected[:5]})",
            flush=True,
        )
    return {
        "strict_match": (len(missing) == 0 and len(unexpected) == 0),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def _resolve_epigenetic_dir(dataset_root: str, epigenetic_dir: str) -> str:
    if epigenetic_dir:
        return epigenetic_dir
    for cand in (
        os.path.join(dataset_root, "epigenetic_features"),
        os.path.join(dataset_root, "epigenetic_data"),
        "./epigenetic_features",
    ):
        if os.path.isdir(cand):
            return cand
    return ""


def _build_test_loader_for_cell(
    cell: str,
    dataset_root: str,
    epigenetic_dir: str,
    locus_feat_dir: str,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    eff_epi_dir = _resolve_epigenetic_dir(dataset_root, epigenetic_dir)
    alias = cell.replace("-S3", "")

    pt_candidates = [
        os.path.join(dataset_root, cell, f"nu_{cell}_combined_dataset_test.pt"),
        os.path.join(dataset_root, alias, f"nu_{alias}_combined_dataset_test.pt"),
        os.path.join(dataset_root, f"nu_{cell}_combined_dataset_test.pt"),
        *_pt_candidates(cell, suffix="_test"),
    ]
    pt_test_file = next((p for p in pt_candidates if os.path.isfile(p)), None)

    test_ds_5: Optional[TensorDataset] = None
    if pt_test_file is not None:
        ds = torch.load(pt_test_file, weights_only=False)
        ds, _ = _sync_dataset_tensors(ds, cell, "test", eff_epi_dir, is_main=True)
        test_ds_5 = ds
        print(f"[DATA] Loaded test set from {pt_test_file} ({len(test_ds_5):,} samples)", flush=True)
    else:
        cell_dir = os.path.join(dataset_root, cell)
        fe = os.path.join(cell_dir, f"{cell}_enhancer_test.fasta")
        fp = os.path.join(cell_dir, f"{cell}_promoter_test.fasta")
        fl = os.path.join(cell_dir, f"{cell}_label_test.txt")
        if os.path.isfile(fe) and os.path.isfile(fp) and os.path.isfile(fl):
            test_ds_5, _ = _build_dataset_from_raw(cell, "test", eff_epi_dir, fe, fp, fl, is_main=True)
        else:
            base_loader = get_test_loader(cell, batch_size=batch_size, epigenetic_dir=eff_epi_dir)
            test_ds_5 = base_loader.dataset

    te_ids, tp_ids, tg_data, tdist_data, tlabels = test_ds_5.tensors
    test_locus = _load_locus67(locus_feat_dir, cell, "test", len(te_ids), is_main=True)
    test_ds_6 = TensorDataset(te_ids, tp_ids, tg_data, tdist_data, test_locus, tlabels)

    return DataLoader(
        test_ds_6,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
    )


def evaluate_condition(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_rc: bool = True,
    mask_locus_cols: Optional[Sequence[int]] = None,
    fp16: bool = True,
) -> Dict[str, float]:
    model.eval()
    all_probs: List[float] = []
    all_targets: List[int] = []
    mask_idx = list(mask_locus_cols) if mask_locus_cols else None
    t0 = time.time()

    with torch.no_grad():
        for batch in dataloader:
            e_ids, p_ids, g_data, dist_data, locus_feats, labels = _unpack_withincell_batch(batch, device)
            if mask_idx is not None:
                locus_feats = locus_feats.clone()
                locus_feats[:, mask_idx] = 0.0
            with _amp_autocast(device, fp16):
                probs, _ = _forward_pla_epi(
                    model, model, e_ids, p_ids, g_data, dist_data, locus_feats, use_rc=use_rc
                )
            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            all_probs.extend(probs_fp32.view(-1).cpu().numpy())
            all_targets.extend(labels.view(-1).cpu().numpy())

    elapsed = time.time() - t0
    metrics = compute_all_metrics(all_targets, all_probs)
    return {
        "AUROC": float(metrics["AUROC"]),
        "AUPR": float(metrics["AUPR"]),
        "F1": float(metrics["F1"]),
        "MCC": float(metrics["MCC"]),
        "Eval_Time_Sec": float(elapsed),
    }


def extract_ema_vs_raw_from_history(ckpt_dir: str, cell: str) -> Optional[Dict[str, object]]:
    hist_path = os.path.join(ckpt_dir, "metrics_history.json")
    if not os.path.isfile(hist_path):
        return None
    with open(hist_path, "r", encoding="utf-8") as f:
        history = json.load(f)
    if not isinstance(history, list) or not history:
        return None

    best_epoch_target: Optional[int] = None
    bench_path = os.path.join(ckpt_dir, f"{cell}_test_benchmark_metrics.json")
    if os.path.isfile(bench_path):
        try:
            with open(bench_path, "r", encoding="utf-8") as f:
                bench = json.load(f)
            if "Best_Epoch" in bench:
                best_epoch_target = int(bench["Best_Epoch"])
        except Exception:
            pass

    best_rec = None
    if best_epoch_target is not None:
        for rec in history:
            if int(rec.get("Epoch", -1)) == best_epoch_target:
                best_rec = rec
                break

    if best_rec is None:
        valid = [r for r in history if "Test_AUROC" in r and "Test_AUPR" in r]
        if not valid:
            return None
        best_rec = max(valid, key=lambda r: float(r["Test_AUROC"]) + float(r["Test_AUPR"]))

    auroc_raw = float(best_rec["Test_AUROC_raw"]) if "Test_AUROC_raw" in best_rec else None
    aupr_raw = float(best_rec["Test_AUPR_raw"]) if "Test_AUPR_raw" in best_rec else None
    auroc_ema = float(best_rec["Test_AUROC_ema"]) if "Test_AUROC_ema" in best_rec else None
    aupr_ema = float(best_rec["Test_AUPR_ema"]) if "Test_AUPR_ema" in best_rec else None

    return {
        "Best_Epoch": int(best_rec.get("Epoch", 0)),
        "Best_Candidate": best_rec.get("best_candidate", "unknown"),
        "Test_AUROC_raw": auroc_raw,
        "Test_AUPR_raw": aupr_raw,
        "Test_AUROC_ema": auroc_ema,
        "Test_AUPR_ema": aupr_ema,
        "Delta_AUROC_ema_minus_raw": (auroc_ema - auroc_raw) if (auroc_ema is not None and auroc_raw is not None) else None,
        "Delta_AUPR_ema_minus_raw": (aupr_ema - aupr_raw) if (aupr_ema is not None and aupr_raw is not None) else None,
    }


def _print_markdown_summary(results: Dict[str, object]) -> None:
    cells_data: Dict[str, Dict[str, object]] = results["cells"]
    cell_names = list(cells_data.keys())
    if not cell_names:
        print("\n[SUMMARY] No cells evaluated.", flush=True)
        return

    print("\n## Tier-1 Zero-Retrain Ablation & Attribution Summary (AUPR / AUROC)\n", flush=True)
    header = "| Condition | " + " | ".join(cell_names) + " | Mean AUROC | Mean AUPR | ΔAUPR vs Full |"
    sep = "|---|" + "|".join(["---:" for _ in cell_names]) + "|---:|---:|---:|"
    print(header, flush=True)
    print(sep, flush=True)

    full_mean_aupr = float(
        np.mean([cells_data[c]["conditions"]["full_rc"]["AUPR"] for c in cell_names])
    )

    for cond_name, _, _ in EVAL_CONDITIONS:
        row_cells = []
        aurocs, auprs = [], []
        for c in cell_names:
            m = cells_data[c]["conditions"][cond_name]
            aurocs.append(m["AUROC"])
            auprs.append(m["AUPR"])
            row_cells.append(f"{m['AUPR']:.4f} ({m['AUROC']:.4f})")
        mean_auroc = float(np.mean(aurocs))
        mean_aupr = float(np.mean(auprs))
        delta_aupr = mean_aupr - full_mean_aupr
        print(
            f"| `{cond_name}` | "
            + " | ".join(row_cells)
            + f" | {mean_auroc:.4f} | {mean_aupr:.4f} | {delta_aupr:+.4f} |",
            flush=True,
        )

    # EMA vs Raw summary from metrics_history.json
    ema_rows = [
        (c, cells_data[c]["ema_vs_raw"])
        for c in cell_names
        if cells_data[c].get("ema_vs_raw") is not None
    ]
    if ema_rows:
        print("\n## Best-Epoch EMA vs. Raw Comparison (from `metrics_history.json`)\n", flush=True)
        print("| Cell | Best Ep | Winner | Raw AUROC | EMA AUROC | ΔAUROC | Raw AUPR | EMA AUPR | ΔAUPR |", flush=True)
        print("|---|---:|:---:|---:|---:|---:|---:|---:|---:|", flush=True)
        for c, info in ema_rows:
            r_auc = info["Test_AUROC_raw"]
            e_auc = info["Test_AUROC_ema"]
            d_auc = info["Delta_AUROC_ema_minus_raw"]
            r_pr = info["Test_AUPR_raw"]
            e_pr = info["Test_AUPR_ema"]
            d_pr = info["Delta_AUPR_ema_minus_raw"]
            print(
                f"| {c} | {info['Best_Epoch']} | {info['Best_Candidate']} | "
                f"{r_auc:.4f} | {e_auc:.4f} | {d_auc:+.4f} | "
                f"{r_pr:.4f} | {e_pr:.4f} | {d_pr:+.4f} |",
                flush=True,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier-1 Zero-Retrain Ablation & Feature Attribution Evaluation for PLA-EPI"
    )
    parser.add_argument(
        "--ckpt_root",
        type=str,
        default="./outputs/pla_epi",
        help="Root directory containing per-cell checkpoints (<Cell>_PLA_EPI_Outputs/best_model.pt or <Cell>/best_model.pt; default: ./outputs/pla_epi)",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="./dataset",
        help="Root directory containing per-cell test datasets / FASTAs (default: ./dataset)",
    )
    parser.add_argument(
        "--epigenetic_dir",
        type=str,
        default="",
        help="Optional directory for 55-D endpoint epigenetic features",
    )
    parser.add_argument(
        "--locus_feat_dir",
        type=str,
        default="./data/pla_epi_features",
        help="Directory containing <Cell>_test_clean_locus67.pt (default: ./data/pla_epi_features)",
    )
    parser.add_argument(
        "--cells",
        nargs="+",
        default=DEFAULT_CELLS,
        help="Cell lines to evaluate (default: all 6 cells)",
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default="./ablation_tier1_attribution.json",
        help="Output JSON path (default: ./ablation_tier1_attribution.json)",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size (default: 64)")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Use AMP FP16 on CUDA")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader num_workers (default: 2)")
    parser.add_argument("--device", type=str, default="", help="Device override (cuda or cpu)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_embedding_file()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72, flush=True)
    print(f"[TIER-1 ATTRIBUTION] Device: {device} | FP16: {args.fp16} | Batch: {args.batch_size}", flush=True)
    print(f"[TIER-1 ATTRIBUTION] ckpt_root     : {args.ckpt_root}", flush=True)
    print(f"[TIER-1 ATTRIBUTION] dataset_root  : {args.dataset_root}", flush=True)
    print(f"[TIER-1 ATTRIBUTION] locus_feat_dir: {args.locus_feat_dir}", flush=True)
    print(f"[TIER-1 ATTRIBUTION] cells         : {args.cells}", flush=True)
    print("=" * 72, flush=True)

    results: Dict[str, object] = {
        "config": {
            "ckpt_root": args.ckpt_root,
            "dataset_root": args.dataset_root,
            "locus_feat_dir": args.locus_feat_dir,
            "device": str(device),
            "fp16": bool(args.fp16),
            "batch_size": int(args.batch_size),
        },
        "mark_path_indices": MARK_PATH_INDICES,
        "cells": {},
    }

    model = PLAEPI().to(device)
    model.eval()

    for cell in args.cells:
        ckpt_dir = _resolve_ckpt_dir(args.ckpt_root, cell)
        ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found for {cell}: {ckpt_path}")

        print(f"\n[{cell}] Loading checkpoint: {ckpt_path}", flush=True)
        load_info = _load_checkpoint_into_model(model, ckpt_path, device)
        test_loader = _build_test_loader_for_cell(
            cell=cell,
            dataset_root=args.dataset_root,
            epigenetic_dir=args.epigenetic_dir,
            locus_feat_dir=args.locus_feat_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        cond_results: Dict[str, Dict[str, float]] = {}
        full_auroc: Optional[float] = None
        full_aupr: Optional[float] = None

        for cond_name, use_rc, mask_cols in EVAL_CONDITIONS:
            m = evaluate_condition(
                model=model,
                dataloader=test_loader,
                device=device,
                use_rc=use_rc,
                mask_locus_cols=mask_cols,
                fp16=args.fp16,
            )
            if cond_name == "full_rc":
                full_auroc = m["AUROC"]
                full_aupr = m["AUPR"]
            m["Delta_AUROC_vs_full"] = float(m["AUROC"] - full_auroc) if full_auroc is not None else 0.0
            m["Delta_AUPR_vs_full"] = float(m["AUPR"] - full_aupr) if full_aupr is not None else 0.0
            cond_results[cond_name] = m
            print(
                f"  [{cell}] {cond_name:<18s} | AUROC={m['AUROC']:.4f} ({m['Delta_AUROC_vs_full']:+.4f}) | "
                f"AUPR={m['AUPR']:.4f} ({m['Delta_AUPR_vs_full']:+.4f}) | F1={m['F1']:.4f} | {m['Eval_Time_Sec']:.1f}s",
                flush=True,
            )

        ema_vs_raw = extract_ema_vs_raw_from_history(ckpt_dir, cell)
        results["cells"][cell] = {
            "checkpoint": ckpt_path,
            "checkpoint_load": load_info,
            "conditions": cond_results,
            "ema_vs_raw": ema_vs_raw,
        }

    # Aggregate means across evaluated cells
    evaluated_cells = list(results["cells"].keys())
    if evaluated_cells:
        summary_means: Dict[str, Dict[str, float]] = {}
        for cond_name, _, _ in EVAL_CONDITIONS:
            summary_means[cond_name] = {
                "Mean_AUROC": float(np.mean([results["cells"][c]["conditions"][cond_name]["AUROC"] for c in evaluated_cells])),
                "Mean_AUPR": float(np.mean([results["cells"][c]["conditions"][cond_name]["AUPR"] for c in evaluated_cells])),
                "Mean_Delta_AUROC_vs_full": float(np.mean([results["cells"][c]["conditions"][cond_name]["Delta_AUROC_vs_full"] for c in evaluated_cells])),
                "Mean_Delta_AUPR_vs_full": float(np.mean([results["cells"][c]["conditions"][cond_name]["Delta_AUPR_vs_full"] for c in evaluated_cells])),
            }
        results["summary_means"] = summary_means

    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)

    _print_markdown_summary(results)


if __name__ == "__main__":
    main()
