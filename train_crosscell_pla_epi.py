#!/usr/bin/env python3
"""
4-to-1-to-1 Cross-Cell Generalization Training & Evaluation for PLA-EPI.

Trains PLA-EPI on 4 source cell lines, validates on 1 unseen cell line (1:20 test set),
and evaluates on 1 held-out target cell line (1:20 test set) with 2x reverse-complement
averaging.
"""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import (
    ABLATION_MODES,
    ModelEMA,
    SmoothAsymmetricHardNegRankingLoss,
    apply_ablation_input_masks,
    build_model,
    build_pla_epi_param_groups,
    get_ablation_model_kwargs,
)
from train import (
    GroupBalancedSampler,
    _amp_autocast,
    _build_dataset_from_raw,
    _build_dec5_2_unfreeze_scheduler,
    _compute_loss,
    _format_lr_str,
    _make_grad_scaler,
    _pt_candidates,
    find_cell_file,
    get_test_loader,
    set_seed,
)
from train_pla_epi import (
    _forward_pla_epi,
    _load_locus67,
    _unpack_withincell_batch,
    evaluate_pla_epi,
)

ALL_CELLS = ["GM12878", "HeLa-S3", "HUVEC", "IMR90", "K562", "NHEK"]

DEFAULT_VAL_CELL: Dict[str, str] = {
    "K562": "NHEK",
    "GM12878": "HeLa-S3",
    "HeLa-S3": "GM12878",
    "HUVEC": "IMR90",
    "IMR90": "HUVEC",
    "NHEK": "K562",
}


def _load_train_cell_tensors(
    cell: str,
    locus_feat_dir: str,
    epigenetic_dir: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load/build train 5-tensor dataset for `cell` and pair with clean 67-D locus features."""
    pt_file = next((p for p in _pt_candidates(cell) if os.path.exists(p)), None)
    if not pt_file:
        f_e = find_cell_file(cell, "enhancer_train.fasta")
        f_p = find_cell_file(cell, "promoter_train.fasta")
        f_l = find_cell_file(cell, "label_train.txt")
        if not (f_e and f_p and f_l):
            raise FileNotFoundError(f"Missing FASTA/label files for {cell} train: {f_e}, {f_p}, {f_l}")
        save_pt = f"./data/nu_{cell}_combined_dataset.pt"
        print(f"[DATA] Building {save_pt} ({cell})...", flush=True)
        real_dataset, _ = _build_dataset_from_raw(cell, "train", epigenetic_dir, f_e, f_p, f_l, is_main=True)
        os.makedirs("data", exist_ok=True)
        torch.save(real_dataset, save_pt)
        pt_file = save_pt

    base_ds = torch.load(pt_file, map_location="cpu", weights_only=False)
    enh, prom, epi, dist, labels = base_ds.tensors[:5]
    locus67 = _load_locus67(locus_feat_dir, cell, "train", len(labels), is_main=True)
    return enh, prom, epi, dist, locus67, labels


def _build_eval_loader(
    cell: str,
    locus_feat_dir: str,
    epigenetic_dir: str,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """Build 6-tensor 1:20 test loader for validation or held-out target evaluation."""
    base_loader = get_test_loader(cell, batch_size=batch_size, epigenetic_dir=epigenetic_dir)
    enh, prom, epi, dist, labels = base_loader.dataset.tensors[:5]
    locus67 = _load_locus67(locus_feat_dir, cell, "test", len(labels), is_main=True)
    ds_6 = TensorDataset(enh, prom, epi, dist, locus67, labels)
    return DataLoader(
        ds_6,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="4-to-1-to-1 Cross-Cell training & evaluation for PLA-EPI.")
    parser.add_argument("--test_cell", type=str, required=True, choices=ALL_CELLS)
    parser.add_argument("--val_cell", type=str, default="", choices=[""] + ALL_CELLS)
    parser.add_argument("--ablation", type=str, default="full", choices=list(ABLATION_MODES))
    parser.add_argument("--locus_feat_dir", type=str, required=True)
    parser.add_argument("--epigenetic_dir", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--k_pos", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--accum_steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--fine_tune_lr", type=float, default=1.0e-3)
    parser.add_argument("--emb_lr_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--unfreeze_epoch", type=int, default=3)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for faster GPU execution")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    val_cell = args.val_cell or DEFAULT_VAL_CELL[args.test_cell]
    if val_cell == args.test_cell:
        raise ValueError(f"val_cell ({val_cell}) cannot equal test_cell ({args.test_cell}).")
    train_cells = [c for c in ALL_CELLS if c not in {args.test_cell, val_cell}]

    if args.output_dir:
        output_dir = args.output_dir
    elif args.ablation != "full":
        output_dir = f"./outputs/CrossCell_PLA_EPI_{args.ablation}_{args.test_cell}"
    else:
        output_dir = f"./outputs/CrossCell_PLA_EPI_{args.test_cell}"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 72, flush=True)
    print(f"[CROSS-CELL 4-to-1-to-1] Train={train_cells} | Val={val_cell} | Test={args.test_cell} | Ablation={args.ablation}", flush=True)
    print(f"[CONFIG] Device={device} | Batch={args.batch_size}x{args.accum_steps} | Epochs={args.epochs} | Seed={args.seed} | Compile={args.compile}", flush=True)
    print("=" * 72, flush=True)

    full_lists = ([], [], [], [], [], [])
    rem_lists = ([], [], [], [], [], [])
    for cell in train_cells:
        tensors = _load_train_cell_tensors(cell, args.locus_feat_dir, args.epigenetic_dir)
        n = len(tensors[5])
        n_full = (n // 20) * 20
        for idx_t, t in enumerate(tensors):
            if n_full > 0:
                full_lists[idx_t].append(t[:n_full])
            if n > n_full:
                rem_lists[idx_t].append(t[n_full:])

    num_groups = sum(len(t) for t in full_lists[5]) // 20
    cat_tensors = [
        torch.cat(full_lists[i] + rem_lists[i], dim=0) for i in range(6)
    ]
    train_ds = TensorDataset(*cat_tensors)
    raw_labels = train_ds.tensors[5].cpu().numpy().astype(int)
    group_labels = [int(raw_labels[g * 20]) for g in range(num_groups)]
    train_groups = np.arange(num_groups)
    train_idx = list(range(len(raw_labels)))

    train_sampler = GroupBalancedSampler(
        train_groups=train_groups,
        group_labels=group_labels,
        raw_labels=raw_labels,
        train_idx=train_idx,
        k_pos=args.k_pos,
        neg_ratio=4,
        seed=args.seed,
        num_replicas=1,
        rank=0,
    )
    print(
        f"[DATA] Cross-cell train: {len(raw_labels):,} samples ({num_groups:,} groups) | "
        f"Sampler: {len(train_sampler.pos_groups):,} pos groups -> {train_sampler.total_samples:,} samples/epoch",
        flush=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        pin_memory=torch.cuda.is_available(),
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    val_loader = _build_eval_loader(val_cell, args.locus_feat_dir, args.epigenetic_dir, args.batch_size * 2, args.num_workers)
    test_loader = _build_eval_loader(args.test_cell, args.locus_feat_dir, args.epigenetic_dir, args.batch_size * 2, args.num_workers)

    if args.ablation == "no_dlora":
        args.unfreeze_epoch = -1

    model_kwargs = get_ablation_model_kwargs(args.ablation)
    raw_model = build_model("pla_epi", **model_kwargs).to(device)
    model = torch.compile(raw_model) if (args.compile and hasattr(torch, "compile")) else raw_model
    ema = ModelEMA(raw_model, decay=args.ema_decay)
    criterion = SmoothAsymmetricHardNegRankingLoss(
        pos_weight=1.0,
        label_smoothing=0.0,
        logit_reg=1e-4,
        lambda_hard_neg=0.25,
        gamma_neg=1.5,
        margin=1.0,
        temperature=0.5,
        tau0=3.0,
        tau_max=6.0,
        lambda_rank=0.15,
    ).to(device)
    val_criterion = nn.BCEWithLogitsLoss().to(device)

    optimizer = torch.optim.Adam(
        build_pla_epi_param_groups(raw_model, args.lr, args.weight_decay, emb_lr_ratio=args.emb_lr_ratio, verbose=True),
        lr=args.lr,
    )
    for g in optimizer.param_groups:
        g["initial_lr"] = g["lr"]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[max(1, args.epochs - 5)], gamma=0.1)
    scaler = _make_grad_scaler(device, args.fp16)

    best_score = -1.0
    best_epoch = 0
    best_ckpt = os.path.join(output_dir, "best_model.pt")
    t0 = time.time()

    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()

        if args.unfreeze_epoch >= 0 and epoch == args.unfreeze_epoch and hasattr(raw_model, "embedding_en"):
            emb_lr = args.fine_tune_lr * args.emb_lr_ratio
            print(f"\n[UNFREEZE] Epoch {epoch + 1:02d}: Backbone LR={args.fine_tune_lr:.6f}, Emb LR={emb_lr:.6f}", flush=True)
            raw_model.embedding_en.weight.requires_grad = True
            raw_model.embedding_pr.weight.requires_grad = True
            for g in optimizer.param_groups:
                g["lr"] = args.fine_tune_lr
                g["initial_lr"] = args.fine_tune_lr
            trainable_emb = [p for n, p in raw_model.named_parameters() if "embedding" in n and p.requires_grad]
            if trainable_emb:
                optimizer.add_param_group({"params": trainable_emb, "lr": emb_lr, "initial_lr": emb_lr, "weight_decay": 0.0})
            scheduler = _build_dec5_2_unfreeze_scheduler(optimizer, args.epochs, epoch)
            if args.compile and hasattr(torch, "compile"):
                torch._dynamo.reset()
                model = torch.compile(raw_model)

        optimizer.zero_grad(set_to_none=True)
        num_steps = len(train_loader)
        ep_t0 = time.time()
        for step, batch in enumerate(train_loader):
            e_ids, p_ids, g_data, dist_data, locus_feats, labels = _unpack_withincell_batch(batch, device)
            g_data, locus_feats = apply_ablation_input_masks(args.ablation, g_data, locus_feats)
            with _amp_autocast(device, args.fp16):
                probs, attn_dict = _forward_pla_epi(model, raw_model, e_ids, p_ids, g_data, dist_data, locus_feats, use_rc=True)
            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            loss = _compute_loss(criterion, probs_fp32, labels.view_as(probs_fp32).float(), attn_dict)
            scaler.scale(loss / args.accum_steps).backward()
            if (step + 1) % args.accum_steps == 0 or (step + 1) == num_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
                scale_before = scaler.get_scale() if args.fp16 else 1.0
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale() if args.fp16 else 1.0
                ema.update(raw_model, step_skipped=(args.fp16 and scale_after < scale_before))
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 50 == 0 or (step + 1) == num_steps:
                print(f"  [EP {epoch + 1:02d}] Step {step + 1}/{num_steps} | {time.time() - ep_t0:.1f}s", flush=True)

        scheduler.step()
        val_res = evaluate_pla_epi(ema.ema_model, val_loader, val_criterion, device, use_rc=True, fp16=args.fp16, ablation=args.ablation)
        cand_name, cand_state = "ema", ema.ema_model.state_dict()
        score = val_res["AUPR"] + 0.5 * val_res["AUROC"]
        print(
            f"[EP {epoch + 1:02d}/{args.epochs:02d}] ({_format_lr_str(optimizer)}) "
            f"Val({val_cell}, {cand_name}): AUROC={val_res['AUROC']:.4f} AUPR={val_res['AUPR']:.4f} "
            f"| {(time.time() - t0)/60:.1f}m",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            safe_state = {k: v.detach().cpu().clone() for k, v in cand_state.items()}
            torch.save({"epoch": best_epoch, "model_state_dict": safe_state, "val_metrics": val_res}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model_state_dict"])
    test_res = evaluate_pla_epi(raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16, ablation=args.ablation)
    summary = {
        "test_cell": args.test_cell,
        "val_cell": val_cell,
        "train_cells": train_cells,
        "ablation": args.ablation,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "auroc": float(test_res["AUROC"]),
        "aupr": float(test_res["AUPR"]),
        "f1": float(test_res["F1"]),
        "mcc": float(test_res["MCC"]),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    out_json = os.path.join(output_dir, f"{args.test_cell}_crosscell_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n" + "=" * 72, flush=True)
    print(f"[DONE] {args.test_cell} (4-to-1-to-1): AUROC={summary['auroc']:.4f} | AUPR={summary['aupr']:.4f} | F1={summary['f1']:.4f} | MCC={summary['mcc']:.4f}", flush=True)
    print(f"[SAVED] {out_json}", flush=True)


if __name__ == "__main__":
    main()
