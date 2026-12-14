"""
Extract Cross-Attention & Gradient-Guided DNA Motifs from Trained PLA-EPI Checkpoints
====================================================================================
Outputs standard MEME v4 `.meme` motif files for TOMTOM (`JASPAR2024_CORE_non-redundant`)
across all 6 TargetFinder cell lines (GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK).
"""

import argparse
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model import PLAEPI
from model.epintlm import require_embedding_file
from train import get_test_loader

DEFAULT_CELLS = ["GM12878", "HeLa-S3", "HUVEC", "IMR90", "K562", "NHEK"]
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = str.maketrans("ACGT", "TGCA")


def revcomp(seq: str) -> str:
    return seq.translate(COMP)[::-1]


def read_fasta_seqs(fasta_path: str) -> List[str]:
    seqs: List[str] = []
    cur: List[str] = []
    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur).upper())
                    cur = []
            else:
                cur.append(line)
        if cur:
            seqs.append("".join(cur).upper())
    return seqs


def load_ckpt_into_pla_epi(ckpt_path: str, device: torch.device) -> PLAEPI:
    model = PLAEPI()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    clean_state = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state.items()
    }
    model.load_state_dict(clean_state, strict=True)
    model.to(device).eval()
    return model


def compute_token_saliency_with_cross_attn(
    model: PLAEPI,
    e_ids: torch.Tensor,
    p_ids: torch.Tensor,
    g_data: torch.Tensor,
    dist_data: torch.Tensor,
    locus_feats: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combines 1-bp Gradient x Embedding saliency on fused DNA embeddings with
    20-bp Cross-Attention bin importance (`w_e_cross`, `w_p_cross`).
    """
    device = e_ids.device
    with torch.no_grad():
        if model.use_dlora and model.lora_en is not None and model.lora_pr is not None:
            emb_en = model.lora_en.forward_fused(e_ids, model.embedding_en.weight).detach()
            emb_pr = model.lora_pr.forward_fused(p_ids, model.embedding_pr.weight).detach()
        else:
            emb_en = model.embedding_en(e_ids).detach()
            emb_pr = model.embedding_pr(p_ids).detach()

    emb_en.requires_grad_(True)
    emb_pr.requires_grad_(True)

    e_emb = emb_en.permute(0, 2, 1)
    p_emb = emb_pr.permute(0, 2, 1)

    gene_token, enh_bins, pro_bins, _ = model.epi_encoder(g_data)

    e_stem = model.enhancer_stem(e_emb).permute(2, 0, 1)
    p_stem = model.promoter_stem(p_emb).permute(2, 0, 1)

    e_gru, _ = model.gru1(e_stem)
    p_gru, _ = model.gru2(p_stem)

    e_self, _ = model.self_attn_en(e_gru, e_gru, e_gru, need_weights=False)
    p_self, _ = model.self_attn_pr(p_gru, p_gru, p_gru, need_weights=False)
    e_cross, w_e_cross = model.cross_attn_en(e_gru, p_gru, p_gru, need_weights=True)
    p_cross, w_p_cross = model.cross_attn_pr(p_gru, e_gru, e_gru, need_weights=True)

    e_rep = model.norm_e_rep(e_gru + e_self + e_cross)
    p_rep = model.norm_p_rep(p_gru + p_self + p_cross)

    stacked = torch.cat([e_rep, p_rep, gene_token], dim=0)
    stacked_norm = model.norm_stacked(stacked)

    resolved_locus = model._resolve_locus_feats(e_ids.size(0), e_ids.device, dist_data, locus_feats)
    z_locus = model.locus_encoder(resolved_locus)
    probs, readout_dict = model.readout_head(
        stacked_norm,
        e_rep,
        p_rep,
        gene_token,
        enh_bins=enh_bins,
        pro_bins=pro_bins,
        z_locus=z_locus,
    )

    logits = readout_dict["logits_fp32"].sum()
    model.zero_grad(set_to_none=True)
    logits.backward()

    # Gradient x Embedding saliency per 6-mer position
    e_sal = (emb_en.grad * emb_en).abs().sum(dim=-1).detach().cpu().numpy()  # (B, 2995)
    p_sal = (emb_pr.grad * emb_pr).abs().sum(dim=-1).detach().cpu().numpy()  # (B, 1995)

    # Upsample 20-bp Cross-Attention weights to token resolution and multiply
    we_bin = w_e_cross.mean(dim=(1, 3)).detach().cpu().numpy()  # (B, 149)
    wp_bin = w_p_cross.mean(dim=(1, 3)).detach().cpu().numpy()  # (B, 99)

    we_up = np.repeat(we_bin, 20, axis=1)
    wp_up = np.repeat(wp_bin, 20, axis=1)
    if we_up.shape[1] < e_sal.shape[1]:
        we_up = np.pad(we_up, ((0, 0), (0, e_sal.shape[1] - we_up.shape[1])), mode="edge")
    if wp_up.shape[1] < p_sal.shape[1]:
        wp_up = np.pad(wp_up, ((0, 0), (0, p_sal.shape[1] - wp_up.shape[1])), mode="edge")

    e_score = e_sal * (we_up[:, : e_sal.shape[1]] + 1e-6)
    p_score = p_sal * (wp_up[:, : p_sal.shape[1]] + 1e-6)
    return probs.detach().cpu().numpy().reshape(-1), e_score, p_score


def build_motifs_from_windows(
    windows: List[Tuple[str, float]], width: int = 10, num_motifs: int = 8
) -> List[Tuple[str, np.ndarray, int]]:
    """
    Sharp seed-and-align clustering over high-importance DNA windows to produce crisp PPMs.
    Prioritizes exact 8-mer core matches (0 mismatches) for high information content (bits).
    """
    if not windows:
        return []

    core_k = 8
    core_scores: Dict[str, float] = defaultdict(float)
    for seq, w in windows:
        if len(seq) < width or any(ch not in BASE_TO_IDX for ch in seq):
            continue
        for off in range(0, len(seq) - core_k + 1):
            sub = seq[off : off + core_k]
            rc = revcomp(sub)
            canon = sub if sub <= rc else rc
            core_scores[canon] += w

    # Filter out trivial homopolymers or dinucleotide repeats (need >= 3 distinct bases or strong GC/AT complexity)
    ranked_seeds = [
        (k, s)
        for k, s in sorted(core_scores.items(), key=lambda x: x[1], reverse=True)
        if len(set(k)) >= 3
    ]

    used_windows = set()
    motifs: List[Tuple[str, np.ndarray, int]] = []

    for seed, _ in ranked_seeds:
        if len(motifs) >= num_motifs:
            break
        if any(sum(a == b for a, b in zip(seed, m_cons)) >= core_k - 1 for m_cons, _, _ in motifs):
            continue

        # First pass: strict exact core match (0 mismatches) for crisp logo
        pfm = np.full((width, 4), 1e-4, dtype=np.float64)
        aligned_cnt = 0
        matched_indices = []

        for idx, (seq, w) in enumerate(windows):
            if idx in used_windows or len(seq) < width or any(ch not in BASE_TO_IDX for ch in seq):
                continue
            best_mm = 99
            best_strand_seq = None
            for cand in (seq, revcomp(seq)):
                for off in range(0, len(cand) - core_k + 1):
                    mm = sum(a != b for a, b in zip(cand[off : off + core_k], seed))
                    if mm < best_mm:
                        best_mm = mm
                        start = max(0, min(len(cand) - width, off - (width - core_k) // 2))
                        best_strand_seq = cand[start : start + width]
            if best_mm == 0 and best_strand_seq is not None and len(best_strand_seq) == width:
                for pos, ch in enumerate(best_strand_seq):
                    pfm[pos, BASE_TO_IDX[ch]] += w
                aligned_cnt += 1
                matched_indices.append(idx)

        # Fallback: allow <= 1 mismatch only if exact matches < 12
        if aligned_cnt < 12:
            for idx, (seq, w) in enumerate(windows):
                if idx in used_windows or idx in matched_indices or len(seq) < width or any(ch not in BASE_TO_IDX for ch in seq):
                    continue
                best_mm = 99
                best_strand_seq = None
                for cand in (seq, revcomp(seq)):
                    for off in range(0, len(cand) - core_k + 1):
                        mm = sum(a != b for a, b in zip(cand[off : off + core_k], seed))
                        if mm < best_mm:
                            best_mm = mm
                            start = max(0, min(len(cand) - width, off - (width - core_k) // 2))
                            best_strand_seq = cand[start : start + width]
                if best_mm <= 1 and best_strand_seq is not None and len(best_strand_seq) == width:
                    for pos, ch in enumerate(best_strand_seq):
                        pfm[pos, BASE_TO_IDX[ch]] += w * 0.5
                    aligned_cnt += 1
                    matched_indices.append(idx)

        if aligned_cnt >= 15:
            for idx in matched_indices:
                used_windows.add(idx)
            ppm = pfm / pfm.sum(axis=1, keepdims=True)
            cons = "".join("ACGT"[int(np.argmax(ppm[p]))] for p in range(width))
            motifs.append((cons, ppm, aligned_cnt))

    return motifs


def write_meme_file(out_path: str, motifs: List[Tuple[str, np.ndarray, int]], prefix: str) -> None:
    lines = [
        "MEME version 4",
        "",
        "ALPHABET= ACGT",
        "",
        "strands: + -",
        "",
        "Background letter frequencies",
        "A 0.25 C 0.25 G 0.25 T 0.25",
        "",
    ]
    for idx, (cons, ppm, nsites) in enumerate(motifs, start=1):
        w = ppm.shape[0]
        lines.append(f"MOTIF {prefix}_M{idx}_{cons}")
        lines.append(f"letter-probability matrix: alength= 4 w= {w} nsites= {nsites} E= 0")
        for r in range(w):
            lines.append(" " + " ".join(f"{ppm[r, c]:.6f}" for c in range(4)))
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PLA-EPI motifs into MEME format for TOMTOM.")
    parser.add_argument("--cells", nargs="+", default=DEFAULT_CELLS)
    parser.add_argument("--ckpt_root", type=str, default=r"E:\EPINTLM\outputs\04_Breakthrough_AntiLeakage")
    parser.add_argument("--dataset_root", type=str, default=r"E:\EPINTLM\dataset")
    parser.add_argument("--epigen_dir", type=str, default=r"E:\EPINTLM\dataset\epigenetic_features")
    parser.add_argument(
        "--locus_feat_dir",
        type=str,
        default=r"C:\Users\ADMIN\.gemini\antigravity\brain\62b54efb-d3d8-4b23-86ca-6f53b594ae3c\scratch\clean_locus_500bp_data",
    )
    parser.add_argument("--out_dir", type=str, default=r"E:\EPINTLM\outputs\motifs_meme")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--num_motifs", type=int, default=8)
    args = parser.parse_args()

    require_embedding_file()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[INIT] device={device} | out_dir={args.out_dir}", flush=True)

    summary_top: List[Tuple[str, np.ndarray, int]] = []

    for cell in args.cells:
        ckpt = os.path.join(args.ckpt_root, f"{cell}_WithinCell_CleanLocus500bp_Outputs", "best_model.pt")
        if not os.path.isfile(ckpt):
            # Also check nested CleanLocus500bp_Outputs if present
            alt = os.path.join(
                args.ckpt_root, f"{cell}_WithinCell_CleanLocus500bp_Outputs", f"{cell}_CleanLocus500bp_Outputs", "best_model.pt"
            )
            ckpt = alt if os.path.isfile(alt) else ckpt
        assert os.path.isfile(ckpt), f"Missing checkpoint for {cell}: {ckpt}"

        print(f"\n[{cell}] Loading checkpoint & positive test samples...", flush=True)
        model = load_ckpt_into_pla_epi(ckpt, device)

        # Load test loader + clean locus67 + FASTA sequences
        base_loader = get_test_loader(cell, batch_size=args.batch_size, epigenetic_dir=args.epigen_dir)
        te_ids, tp_ids, tg_data, tdist_data, tlabels = base_loader.dataset.tensors
        locus_pt = os.path.join(args.locus_feat_dir, f"{cell}_test_clean_locus67.pt")
        tlocus = torch.load(locus_pt, map_location="cpu", weights_only=False).float()

        e_seqs = read_fasta_seqs(os.path.join(args.dataset_root, cell, f"{cell}_enhancer_test.fasta"))
        p_seqs = read_fasta_seqs(os.path.join(args.dataset_root, cell, f"{cell}_promoter_test.fasta"))

        pos_idx = torch.where(tlabels.view(-1) == 1)[0].tolist()
        print(f"[{cell}] Positive test samples: {len(pos_idx)}", flush=True)

        windows: List[Tuple[str, float]] = []
        half_w = args.width // 2

        for start in range(0, len(pos_idx), args.batch_size):
            b_idx = pos_idx[start : start + args.batch_size]
            probs, e_sc, p_sc = compute_token_saliency_with_cross_attn(
                model,
                te_ids[b_idx].to(device),
                tp_ids[b_idx].to(device),
                tg_data[b_idx].to(device),
                tdist_data[b_idx].to(device),
                tlocus[b_idx].to(device),
            )
            for bi, sample_i in enumerate(b_idx):
                if probs[bi] < 0.5:
                    continue
                # Extract top-4 non-overlapping peak 12-mers from Enhancer & Promoter
                for seq_str, sc_arr in ((e_seqs[sample_i], e_sc[bi]), (p_seqs[sample_i], p_sc[bi])):
                    order = np.argsort(sc_arr)[::-1]
                    chosen_pos: List[int] = []
                    for pos in order:
                        if any(abs(pos - c) < args.width for c in chosen_pos):
                            continue
                        center = int(pos) + 3  # center of 6-mer
                        s0 = max(0, center - half_w)
                        s1 = s0 + args.width
                        if s1 <= len(seq_str):
                            windows.append((seq_str[s0:s1], float(sc_arr[pos])))
                            chosen_pos.append(int(pos))
                        if len(chosen_pos) >= 6:
                            break

        motifs = build_motifs_from_windows(windows, width=args.width, num_motifs=args.num_motifs)
        out_meme = os.path.join(args.out_dir, f"{cell}_motifs.meme")
        write_meme_file(out_meme, motifs, prefix=cell)
        print(f"[{cell}] Saved {len(motifs)} motifs -> {out_meme}", flush=True)
        for mi, (cons, _, nsites) in enumerate(motifs, 1):
            print(f"    M{mi}: {cons} (nsites={nsites})", flush=True)
        if motifs:
            summary_top.append((f"{cell}_{motifs[0][0]}", motifs[0][1], motifs[0][2]))

    all_path = os.path.join(args.out_dir, "all_cells_top1.meme")
    write_meme_file(all_path, summary_top, prefix="PLA_EPI")
    print(f"\n[DONE] Combined top-1 motifs -> {all_path}", flush=True)


if __name__ == "__main__":
    main()
