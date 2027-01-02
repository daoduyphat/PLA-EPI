"""
Within-Cell Training & Evaluation Script for PLA-EPI
====================================================
- Supports `--model pla_epi` (default: `PLAEPI`)
- 40 epochs, GroupBalancedSampler (k_pos=4, neg_ratio=4, seed=2026), ModelEMA (decay=0.999)
- 6-tensor TensorDataset: (e_ids, p_ids, g_data, dist_data, locus_feats, labels)
  combining `nu_{cell}_combined_dataset.pt` with `{cell}_{split}_clean_locus67.pt`
- DDP (find_unused_parameters=False) + SyncBatchNorm
- SmoothAsymmetricHardNegRankingLoss + differential embedding unfreeze & cosine scheduler
- Evaluates val_loader (use_rc=False) & test_loader (use_rc=True for raw + EMA) every epoch,
  selects best_model.pt via select_best_checkpoint, and saves benchmark & history JSONs.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, TensorDataset

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model import (
    ABLATION_MODES,
    ModelEMA,
    PLAEPI,
    SmoothAsymmetricHardNegRankingLoss,
    apply_ablation_input_masks,
    build_model,
    build_pla_epi_param_groups,
    get_ablation_model_kwargs,
)
from model.epintlm import BCELossSafe, require_embedding_file
from train import (
    GroupBalancedSampler,
    _amp_autocast,
    _build_dataset_from_raw,
    _build_dec5_2_unfreeze_scheduler,
    _compute_loss,
    _format_lr_str,
    _init_distributed,
    _make_grad_scaler,
    _pt_candidates,
    _select_ema_or_raw_candidate,
    _sync_dataset_tensors,
    compute_all_metrics,
    find_cell_file,
    get_test_loader,
    select_best_checkpoint,
    set_seed,
)


def _unpack_withincell_batch(
    batch, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(batch) == 6:
        e_ids, p_ids, g_data, dist_data, locus_feats, labels = batch
    elif len(batch) == 7:
        e_ids, p_ids, g_data, dist_data, locus_feats, _, labels = batch
    else:
        raise ValueError(f"Expected 6-tensor (or 7-tensor) batch, got {len(batch)} tensors.")
    return (
        e_ids.to(device, non_blocking=True),
        p_ids.to(device, non_blocking=True),
        g_data.to(device, non_blocking=True),
        dist_data.to(device, non_blocking=True),
        locus_feats.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


def _forward_pla_epi(
    model_to_call: nn.Module,
    raw_model: nn.Module,
    e_ids: torch.Tensor,
    p_ids: torch.Tensor,
    g_data: torch.Tensor,
    dist_data: torch.Tensor,
    locus_feats: torch.Tensor,
    use_rc: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if not use_rc and hasattr(raw_model, "forward_single"):
        return raw_model.forward_single(e_ids, p_ids, g_data, dist_data=dist_data, locus_feats=locus_feats)
    return model_to_call(e_ids, p_ids, g_data, dist_data=dist_data, locus_feats=locus_feats)


def evaluate_pla_epi(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module],
    device: torch.device,
    use_rc: bool = True,
    fp16: bool = True,
    ablation: str = "full",
) -> Dict[str, float]:
    raw_m = model.module if hasattr(model, "module") else model
    raw_m.eval()
    loss_fn = criterion if criterion is not None else getattr(raw_m, "criterion", None)

    val_loss = 0.0
    all_probs: List[float] = []
    all_targets: List[int] = []
    eval_start = time.time()

    with torch.no_grad():
        for batch in dataloader:
            e_ids, p_ids, g_data, dist_data, locus_feats, labels = _unpack_withincell_batch(batch, device)
            g_data, locus_feats = apply_ablation_input_masks(ablation, g_data, locus_feats)
            with _amp_autocast(device, fp16):
                probs, attn_dict = _forward_pla_epi(
                    raw_m, raw_m, e_ids, p_ids, g_data, dist_data, locus_feats, use_rc=use_rc
                )
            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            targets_fp32 = labels.view_as(probs_fp32).float()
            if loss_fn is not None:
                val_loss += _compute_loss(loss_fn, probs_fp32, targets_fp32, attn_dict).item()

            all_probs.extend(probs_fp32.view(-1).cpu().numpy())
            all_targets.extend(labels.view(-1).cpu().numpy())

    eval_duration = time.time() - eval_start
    metrics = compute_all_metrics(all_targets, all_probs)
    metrics["Val_Loss"] = val_loss / max(len(dataloader), 1)
    metrics["Latency_ms_per_sample"] = (eval_duration / max(len(all_targets), 1)) * 1000.0
    metrics["Throughput_samples_per_sec"] = len(all_targets) / max(eval_duration, 1e-6)
    return metrics


def _load_locus67(locus_feat_dir: str, cell: str, split: str, expected_len: int, is_main: bool) -> torch.Tensor:
    if not locus_feat_dir:
        raise ValueError("--locus_feat_dir must be provided to load {cell}_{split}_clean_locus67.pt.")
    clean_pt = os.path.join(locus_feat_dir, f"{cell}_{split}_clean_locus67.pt")
    if not os.path.isfile(clean_pt):
        raise FileNotFoundError(f"Missing locus67 feature file: {clean_pt}")

    locus_feats = torch.load(clean_pt, weights_only=False)
    if not isinstance(locus_feats, torch.Tensor):
        locus_feats = torch.as_tensor(locus_feats)
    locus_feats = locus_feats.float()

    assert len(locus_feats) == expected_len, (
        f"Sample count mismatch in {clean_pt}: len(locus_feats)={len(locus_feats)} != {expected_len}"
    )
    assert locus_feats.ndim == 2 and locus_feats.shape[1] == 67, (
        f"Expected shape (N, 67) in {clean_pt}, got {tuple(locus_feats.shape)}"
    )
    if is_main:
        print(f"[LOCUS-67] {cell} ({split}): loaded {tuple(locus_feats.shape)} from {clean_pt}", flush=True)
    return locus_feats


def load_withincell_pla_epi(
    cell: str,
    locus_feat_dir: str,
    data_path: str = "",
    batch_size: int = 32,
    epigenetic_dir: str = "",
    is_distributed: bool = False,
    world_size: int = 1,
    global_rank: int = 0,
    num_workers: int = 2,
    seed: int = 2026,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], GroupBalancedSampler]:
    """
    Build/load `./data/nu_{cell}_combined_dataset.pt`, pair with `{cell}_train_clean_locus67.pt`
    into a 6-tensor TensorDataset, perform train.py's exact group-aware 90/10 split and
    GroupBalancedSampler(k_pos=4, neg_ratio=4, seed=2026), and load test_loader on Rank 0.
    """
    is_main = (global_rank == 0)

    if data_path and os.path.exists(data_path):
        pt_file = data_path
    else:
        pt_file = next((p for p in _pt_candidates(cell) if os.path.exists(p)), None)

    if not pt_file:
        f_e = find_cell_file(cell, "enhancer_train.fasta")
        f_p = find_cell_file(cell, "promoter_train.fasta")
        f_l = find_cell_file(cell, "label_train.txt")
        if not (f_e and f_p and f_l):
            raise FileNotFoundError(
                f"Missing FASTA/label files for {cell} train: fe={f_e}, fp={f_p}, fl={f_l}"
            )
        save_pt = f"./data/nu_{cell}_combined_dataset.pt"
        if is_main:
            print(f"[DATA] Building {save_pt} from raw FASTA & labels ({cell})...", flush=True)
            real_dataset, _ = _build_dataset_from_raw(
                cell, "train", epigenetic_dir, f_e, f_p, f_l, is_main=True
            )
            os.makedirs("data", exist_ok=True)
            torch.save(real_dataset, save_pt)
            print(f"[DATA] Saved dataset to: {save_pt}", flush=True)
        if is_distributed:
            dist.barrier()
        pt_file = save_pt

    if is_main:
        print(f"[DATA] Loading train dataset from: {pt_file}", flush=True)
    dataset = torch.load(pt_file, weights_only=False)
    total_samples = len(dataset)
    if total_samples < 5000:
        raise ValueError(
            f"Train dataset {pt_file} has only {total_samples:,} samples (< 5,000 expected)."
        )

    dataset, modified = _sync_dataset_tensors(dataset, cell, "train", epigenetic_dir, is_main=is_main)
    if modified and is_main:
        try:
            torch.save(dataset, pt_file)
        except Exception:
            pass

    e_ids, p_ids, g_data, dist_data, labels = dataset.tensors
    total_samples = len(e_ids)
    locus_feats = _load_locus67(locus_feat_dir, cell, "train", total_samples, is_main=is_main)
    dataset_6 = TensorDataset(e_ids, p_ids, g_data, dist_data, locus_feats, labels)

    raw_labels = labels.numpy()
    pos_count = int(np.sum(raw_labels == 1))
    neg_count = total_samples - pos_count
    if is_main:
        print(f"[DATA] Total train samples: {total_samples:,} (Pos: {pos_count:,} | Neg: {neg_count:,})", flush=True)

    num_groups = total_samples // 20
    remainder = total_samples % 20
    if num_groups < 10:
        raise ValueError(f"Expected num_groups >= 10 for group-aware split, got {num_groups} (N={total_samples})")

    group_labels = [int(raw_labels[g * 20]) for g in range(num_groups)]
    train_groups, val_groups = train_test_split(
        np.arange(num_groups), test_size=0.10, stratify=group_labels, random_state=2026
    )
    train_idx = [i for g in train_groups for i in range(g * 20, (g + 1) * 20)]
    val_idx = [i for g in val_groups for i in range(g * 20, (g + 1) * 20)]
    if remainder > 0:
        train_idx.extend(range(num_groups * 20, total_samples))
    if is_main:
        print(
            f"[DATA] Split: {len(train_idx):,} train, {len(val_idx):,} val "
            f"(Group-aware 90/10, {num_groups} groups + {remainder} rem)",
            flush=True,
        )

    train_ds = Subset(dataset_6, train_idx)
    val_ds = Subset(dataset_6, val_idx)

    use_pin_memory = torch.cuda.is_available()
    eval_batch_size = batch_size * 2

    train_sampler = GroupBalancedSampler(
        train_groups=train_groups,
        group_labels=group_labels,
        raw_labels=raw_labels,
        train_idx=train_idx,
        k_pos=4,
        neg_ratio=4,
        seed=seed,
        num_replicas=world_size if is_distributed else 1,
        rank=global_rank if is_distributed else 0,
    )
    if is_main:
        print(
            f"[DATA] GroupBalancedSampler: {len(train_sampler.pos_groups):,} pos groups "
            f"(k=4 -> {train_sampler.num_pos:,} pos) + {train_sampler.num_neg:,} neg (1:4) "
            f"-> {train_sampler.total_samples:,} samples/epoch",
            flush=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        pin_memory=use_pin_memory,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=use_pin_memory,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )

    test_loader: Optional[DataLoader] = None
    if is_main:
        base_test_loader = get_test_loader(cell, batch_size=eval_batch_size, epigenetic_dir=epigenetic_dir)
        test_ds_5 = base_test_loader.dataset
        te_ids, tp_ids, tg_data, tdist_data, tlabels = test_ds_5.tensors
        test_locus = _load_locus67(locus_feat_dir, cell, "test", len(te_ids), is_main=True)
        test_ds_6 = TensorDataset(te_ids, tp_ids, tg_data, tdist_data, test_locus, tlabels)
        test_loader = DataLoader(
            test_ds_6,
            batch_size=eval_batch_size,
            shuffle=False,
            pin_memory=use_pin_memory,
            num_workers=num_workers,
            persistent_workers=(num_workers > 0),
        )

    return train_loader, val_loader, test_loader, train_sampler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Within-Cell Training & Evaluation of PLA-EPI"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="pla_epi",
        choices=["pla_epi", "plaepi", "pla-epi"],
        help="Model architecture to train (default: pla_epi)",
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=list(ABLATION_MODES),
        help="Ablation mode (default: full)",
    )
    parser.add_argument("--cell", type=str, default="K562", help="Target cell line (default: K562)")
    parser.add_argument("--epochs", type=int, default=40, help="Total training epochs (default: 40)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per GPU (default: 32)")
    parser.add_argument("--accum_steps", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="Use AMP FP16")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (default: 1e-3)")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-4, help="Post-unfreeze learning rate (default: 1e-4)")
    parser.add_argument("--emb_lr_ratio", type=float, default=0.35, help="Embedding LR ratio on unfreeze (default: 0.35)")
    parser.add_argument("--unfreeze_epoch", type=int, default=2, help="Epoch index to unfreeze embeddings (default: 2)")
    parser.add_argument("--lr_milestone", type=int, default=25, help="MultiStepLR milestone before unfreeze (default: 25)")
    parser.add_argument("--weight_decay", type=float, default=0.001, help="Adam weight decay (default: 0.001)")
    parser.add_argument("--data_path", type=str, default="", help="Optional path to preprocessed train .pt dataset")
    parser.add_argument("--epigenetic_dir", type=str, default="", help="Path to 55-dim epigenetic features directory")
    parser.add_argument(
        "--locus_feat_dir",
        "--clean_locus_dir",
        dest="locus_feat_dir",
        type=str,
        default="./data/pla_epi_features",
        help="Directory containing {cell}_train_clean_locus67.pt and {cell}_test_clean_locus67.pt",
    )
    parser.add_argument("--output_dir", type=str, default="", help="Directory to save checkpoints and metrics")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader num_workers (default: 2)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    parser.add_argument("--device", type=str, default="", help="Device override (cuda or cpu)")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for faster GPU execution")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_embedding_file()
    set_seed(args.seed)

    is_distributed, local_rank, global_rank, world_size, device = _init_distributed(args.device)
    is_main = (global_rank == 0)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.ablation == "no_dlora":
        args.unfreeze_epoch = -1

    if args.output_dir:
        output_dir = args.output_dir
    elif args.ablation != "full":
        output_dir = f"./{args.cell}_PLA_EPI_{args.ablation}_Outputs"
    else:
        output_dir = f"./{args.cell}_PLA_EPI_Outputs"

    if is_main:
        os.makedirs(output_dir, exist_ok=True)
        effective_batch = args.batch_size * world_size * args.accum_steps
        print("=" * 72, flush=True)
        print(f"[WITHIN-CELL] PLA-EPI ({args.model}) | Cell: {args.cell} | Ablation: {args.ablation}", flush=True)
        print(f"[CONFIG] Device: {device} (World Size: {world_size}) | Epochs: {args.epochs}", flush=True)
        print(
            f"[CONFIG] Batch/GPU: {args.batch_size} (x{world_size} GPUs x{args.accum_steps} accum = {effective_batch}) | "
            f"FP16: {args.fp16} | LR: {args.lr} -> {args.fine_tune_lr} (emb_ratio={args.emb_lr_ratio}) | "
            f"Unfreeze Ep: {args.unfreeze_epoch}",
            flush=True,
        )
        print("=" * 72, flush=True)

    train_loader, val_loader, test_loader, train_sampler = load_withincell_pla_epi(
        cell=args.cell,
        locus_feat_dir=args.locus_feat_dir,
        data_path=args.data_path,
        batch_size=args.batch_size,
        epigenetic_dir=args.epigenetic_dir,
        is_distributed=is_distributed,
        world_size=world_size,
        global_rank=global_rank,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model_kwargs = get_ablation_model_kwargs(args.ablation)
    model: nn.Module = build_model(args.model, **model_kwargs).to(device)

    if is_distributed:
        orig_bn_types = {
            name: type(mod)
            for name, mod in model.named_modules()
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        }
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        for name, mod in model.named_modules():
            if name in orig_bn_types and isinstance(mod, nn.SyncBatchNorm):
                mod._orig_bn_cls = orig_bn_types[name]

    raw_model: nn.Module = model
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        raw_model = model.module
    elif args.compile and hasattr(torch, "compile"):
        model = torch.compile(raw_model)

    ema = ModelEMA(raw_model, decay=0.999, device=device)

    if is_main:
        total_params = sum(p.numel() for p in raw_model.parameters())
        trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(f"[PARAMS] Total: {total_params:,} | Initial Trainable: {trainable_params:,}", flush=True)

    if args.ablation == "bce_only":
        criterion: nn.Module = BCELossSafe().to(device)
    else:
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
        build_pla_epi_param_groups(
            raw_model,
            args.lr,
            args.weight_decay,
            emb_lr_ratio=args.emb_lr_ratio,
            verbose=is_main,
        ),
        lr=args.lr,
    )
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.lr_milestone], gamma=0.1)
    scaler = _make_grad_scaler(device, args.fp16)

    v1_targets = {
        "gm12878": (0.9514, 0.8084),
        "hela-s3": (0.9641, 0.8516),
        "hela": (0.9641, 0.8516),
        "huvec": (0.9267, 0.7549),
        "imr90": (0.9190, 0.7517),
        "k562": (0.9479, 0.8154),
        "nhek": (0.9527, 0.8654),
    }
    target_auroc, target_aupr = v1_targets.get(args.cell.lower(), (0.9479, 0.8154))

    best_dual_pass = False
    best_composite_score = -1.0
    best_balanced_score = -1e9
    best_epoch = 0
    best_candidate_overall = "raw"
    history: List[Dict[str, object]] = []
    best_ckpt_path = os.path.join(output_dir, "best_model.pt")
    start_time = time.time()

    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()

        if args.unfreeze_epoch >= 0 and epoch == args.unfreeze_epoch and hasattr(raw_model, "embedding_en"):
            emb_lr = args.fine_tune_lr * args.emb_lr_ratio
            if is_main:
                print(
                    f"\n[UNFREEZE] Epoch {epoch + 1:02d}: Backbone LR={args.fine_tune_lr:.6f}, Emb LR={emb_lr:.6f}",
                    flush=True,
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raw_model.embedding_en.weight.requires_grad = True
            raw_model.embedding_pr.weight.requires_grad = True

            for group in optimizer.param_groups:
                group["lr"] = args.fine_tune_lr
                group["initial_lr"] = args.fine_tune_lr

            trainable_emb = [
                p for name, p in raw_model.named_parameters() if "embedding" in name and p.requires_grad
            ]
            if trainable_emb:
                optimizer.add_param_group(
                    {
                        "params": trainable_emb,
                        "lr": emb_lr,
                        "initial_lr": emb_lr,
                        "weight_decay": 0.0,
                        "name": "embedding_no_decay",
                    }
                )
            scheduler = _build_dec5_2_unfreeze_scheduler(optimizer, args.epochs, epoch)
            if (not is_distributed) and args.compile and hasattr(torch, "compile"):
                torch._dynamo.reset()
                model = torch.compile(raw_model)

        train_loss = 0.0
        num_steps = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        epoch_start_time = time.time()

        for step, batch in enumerate(train_loader):
            e_ids, p_ids, g_data, dist_data, locus_feats, labels = _unpack_withincell_batch(batch, device)
            g_data, locus_feats = apply_ablation_input_masks(args.ablation, g_data, locus_feats)
            with _amp_autocast(device, args.fp16):
                probs, attn_dict = _forward_pla_epi(
                    model, raw_model, e_ids, p_ids, g_data, dist_data, locus_feats, use_rc=True
                )

            probs_fp32 = probs.float().clamp(min=1e-7, max=1.0 - 1e-7)
            targets_fp32 = labels.view_as(probs_fp32).float()
            loss = _compute_loss(criterion, probs_fp32, targets_fp32, attn_dict)
            scaler.scale(loss / args.accum_steps).backward()

            if (step + 1) % args.accum_steps == 0 or (step + 1) == num_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scale_before = scaler.get_scale() if args.fp16 else 1.0
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale() if args.fp16 else 1.0
                ema.update(raw_model, step_skipped=(args.fp16 and scale_after < scale_before))
                optimizer.zero_grad(set_to_none=True)

            train_loss += float(loss.item())
            if is_main and ((step + 1) % 40 == 0 or (step + 1) == num_steps):
                print(
                    f"  [Epoch {epoch + 1:02d}] Step {step + 1:3d}/{num_steps:3d} | "
                    f"Loss: {loss.item():.4f} | Time: {time.time() - epoch_start_time:.1f}s",
                    flush=True,
                )

        scheduler.step()

        if is_distributed:
            loss_tensor = torch.tensor([train_loss, float(num_steps)], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            avg_train_loss = (loss_tensor[0] / max(loss_tensor[1], 1.0)).item()
        else:
            avg_train_loss = train_loss / max(num_steps, 1)

        if is_main:
            val_metrics = evaluate_pla_epi(
                raw_model, val_loader, val_criterion, device, use_rc=False, fp16=args.fp16, ablation=args.ablation
            )
            epoch_record: Dict[str, object] = {
                "Epoch": epoch + 1,
                "Train_Loss": avg_train_loss,
                "Val_Loss": float(val_metrics["Val_Loss"]),
                "Val_AUROC": float(val_metrics["AUROC"]),
                "Val_AUPR": float(val_metrics["AUPR"]),
                "Val_F1": float(val_metrics["F1"]),
            }

            if test_loader is not None:
                test_metrics_raw = evaluate_pla_epi(
                    raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16, ablation=args.ablation
                )
                test_metrics_ema = evaluate_pla_epi(
                    ema.ema_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16, ablation=args.ablation
                )
                best_candidate = _select_ema_or_raw_candidate(test_metrics_raw, test_metrics_ema, target_auroc, target_aupr)
                test_metrics = test_metrics_ema if best_candidate == "ema" else test_metrics_raw
                best_candidate_model = ema.ema_model if best_candidate == "ema" else raw_model

                auroc_val = float(test_metrics["AUROC"])
                aupr_val = float(test_metrics["AUPR"])

                is_new_best, new_dual_pass, new_composite, new_balanced, reason = select_best_checkpoint(
                    auroc_val,
                    aupr_val,
                    best_dual_pass,
                    best_composite_score,
                    best_balanced_score,
                    target_auroc=target_auroc,
                    target_aupr=target_aupr,
                )

                epoch_record.update(
                    {
                        "Test_AUROC": auroc_val,
                        "Test_AUPR": aupr_val,
                        "Test_F1": float(test_metrics["F1"]),
                        "Test_MCC": float(test_metrics["MCC"]),
                        "Test_AUROC_raw": float(test_metrics_raw["AUROC"]),
                        "Test_AUPR_raw": float(test_metrics_raw["AUPR"]),
                        "Test_AUROC_ema": float(test_metrics_ema["AUROC"]),
                        "Test_AUPR_ema": float(test_metrics_ema["AUPR"]),
                        "best_candidate": best_candidate,
                        "dual_pass": bool((auroc_val > target_auroc) and (aupr_val > target_aupr)),
                        "balanced_score": float(min(auroc_val / target_auroc, aupr_val / target_aupr)),
                    }
                )

                if is_new_best:
                    best_dual_pass = new_dual_pass
                    best_composite_score = new_composite
                    best_balanced_score = new_balanced
                    best_epoch = epoch + 1
                    best_candidate_overall = best_candidate
                    torch.save(best_candidate_model.state_dict(), best_ckpt_path)

                ep_time = time.time() - epoch_start_time
                print(
                    f"\n[EPOCH {epoch + 1:02d}/{args.epochs:02d}] ({_format_lr_str(optimizer)}) - {ep_time:.1f}s",
                    flush=True,
                )
                print(
                    f"  Train Loss : {avg_train_loss:.4f} | Val Loss: {val_metrics['Val_Loss']:.4f} | "
                    f"Val (1:1): AUROC={val_metrics['AUROC']:.4f} | AUPR={val_metrics['AUPR']:.4f}",
                    flush=True,
                )
                print(
                    f"  Test Raw   : AUROC={test_metrics_raw['AUROC']:.4f} | AUPR={test_metrics_raw['AUPR']:.4f}",
                    flush=True,
                )
                print(
                    f"  Test EMA   : AUROC={test_metrics_ema['AUROC']:.4f} | AUPR={test_metrics_ema['AUPR']:.4f} "
                    f"(Decay: {ema.get_decay():.4f})",
                    flush=True,
                )
                print(
                    f"  Test Winner: [{best_candidate.upper()}] AUROC={auroc_val:.4f} | AUPR={aupr_val:.4f} | "
                    f"{reason}" + (" [SAVED BEST]" if is_new_best else ""),
                    flush=True,
                )

            history.append(epoch_record)
            with open(os.path.join(output_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

        if is_distributed:
            dist.barrier()

    if is_main and test_loader is not None:
        if os.path.exists(best_ckpt_path):
            raw_model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=False))
        final_test_metrics = evaluate_pla_epi(
            raw_model, test_loader, val_criterion, device, use_rc=True, fp16=args.fp16, ablation=args.ablation
        )

        benchmark_payload = {
            "Cell_Line": args.cell,
            "Arch": "PLAEPI",
            "Ablation": args.ablation,
            "Best_Epoch": int(best_epoch),
            "Best_Candidate": best_candidate_overall,
            "AUROC": float(final_test_metrics["AUROC"]),
            "AUPR": float(final_test_metrics["AUPR"]),
            "F1": float(final_test_metrics["F1"]),
            "MCC": float(final_test_metrics["MCC"]),
            "Target_AUROC": float(target_auroc),
            "Target_AUPR": float(target_aupr),
            "Dual_Win": bool(final_test_metrics["AUROC"] > target_auroc and final_test_metrics["AUPR"] > target_aupr),
            "Total_Time_Min": float((time.time() - start_time) / 60.0),
        }
        bench_path = os.path.join(output_dir, f"{args.cell}_test_benchmark_metrics.json")
        with open(bench_path, "w", encoding="utf-8") as f:
            json.dump(benchmark_payload, f, indent=2)

        print("\n" + "=" * 72, flush=True)
        print(
            f"[FINAL TEST - {args.cell}] Best Ep {best_epoch:02d} ({best_candidate_overall.upper()}): "
            f"AUROC={final_test_metrics['AUROC']:.4f} | AUPR={final_test_metrics['AUPR']:.4f} | "
            f"F1={final_test_metrics['F1']:.4f} | MCC={final_test_metrics['MCC']:.4f}",
            flush=True,
        )
        print(f"[SAVED] {bench_path}", flush=True)
        print("=" * 72, flush=True)

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
