"""
EPI-Path 67-D Leakage-Free Locus Geometry & 500bp Chromatin Feature Extractor
=============================================================================
Extracts (N, 67) float16 tensors per cell line and split (`train`, `test`):
  - 7-D pure coordinate / locus competition features
  - 20-D intervening 500bp chromatin summary (5 marks x 4 stats)
  - 40-D 8-bin spatial chromatin profile (8 bins x 5 marks)
"""

import argparse
import bisect
import os
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

DEFAULT_CELLS = ["GM12878", "HeLa-S3", "HUVEC", "IMR90", "NHEK", "K562"]
MARKS = ["CTCF", "DNase", "H3K27ac", "H3K4me1", "H3K4me3"]
SPLITS = ["train", "test"]


def parse_fasta_coords(fasta_path):
    """Parse >chr:start-end headers from FASTA in exact sample order."""
    coords = []
    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                header = line[1:].strip().split()[0]
                chrom, span = header.split(":")
                start_s, end_s = span.split("-")
                coords.append((chrom, int(start_s), int(end_s)))
    return coords


def load_unique_bed_midpoints(bed_path, fallback_fastas=None):
    """Load unique (chrom, start, end) from BED (or FASTA fallback) and build sorted midpoint lists per chrom."""
    unique_regions = set()
    if os.path.exists(bed_path):
        with open(bed_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("track"):
                    continue
                parts = line.split("\t")
                unique_regions.add((parts[0], int(parts[1]), int(parts[2])))
    elif fallback_fastas:
        for fp in fallback_fastas:
            for item in parse_fasta_coords(fp):
                unique_regions.add(item)

    mids_by_chrom = defaultdict(list)
    for chrom, start, end in unique_regions:
        mids_by_chrom[chrom].append((start + end) * 0.5)

    for chrom in mids_by_chrom:
        mids_by_chrom[chrom].sort()
    return mids_by_chrom


def count_within(sorted_arr, center, radius):
    """Count elements in sorted_arr within [center - radius, center + radius] in O(log N)."""
    if not sorted_arr:
        return 0
    lo = bisect.bisect_left(sorted_arr, center - radius)
    hi = bisect.bisect_right(sorted_arr, center + radius)
    return hi - lo


def count_strictly_between(sorted_arr, a, b):
    """Count elements x in sorted_arr with min(a, b) < x < max(a, b) in O(log N)."""
    if not sorted_arr:
        return 0
    lo_val = a if a < b else b
    hi_val = b if a < b else a
    if lo_val >= hi_val:
        return 0
    lo = bisect.bisect_right(sorted_arr, lo_val)
    hi = bisect.bisect_left(sorted_arr, hi_val)
    return max(0, hi - lo)


def load_chromatin_tracks(epigen_root, cell):
    """Load 5 marks of 500bp.pt and precompute cumsum and nonzero cumsum per chrom."""
    tracks = {}
    for mark in MARKS:
        pt_path = os.path.join(epigen_root, cell, f"{cell}_{mark}.500bp.pt")
        raw = torch.load(pt_path, map_location="cpu", weights_only=False)
        mark_dict = {}
        for chrom, tensor in raw.items():
            arr = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
            csum = np.empty(arr.shape[0] + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(arr, dtype=np.float64, out=csum[1:])

            cnz = np.empty(arr.shape[0] + 1, dtype=np.int64)
            cnz[0] = 0
            np.cumsum(arr > 0.0, dtype=np.int64, out=cnz[1:])

            mark_dict[chrom] = (arr, csum, cnz, arr.shape[0])
        tracks[mark] = mark_dict
    return tracks


def extract_features_for_split(enh_coords, pro_coords, enh_mids_by_chrom, pro_mids_by_chrom, tracks):
    """Compute (N, 67) float16 leakage-free locus + 500bp chromatin features."""
    assert len(enh_coords) == len(pro_coords), f"Length mismatch: {len(enh_coords)} vs {len(pro_coords)}"
    n = len(enh_coords)
    feats = np.zeros((n, 67), dtype=np.float32)

    mark_dicts = [tracks[m] for m in MARKS]
    log1p = np.log1p

    for i in range(n):
        e_chrom, e_start, e_end = enh_coords[i]
        p_chrom, p_start, p_end = pro_coords[i]

        e_mid = (e_start + e_end) * 0.5
        p_mid = (p_start + p_end) * 0.5

        diff = e_mid - p_mid
        abs_dist = abs(diff)
        log_dist = float(log1p(abs_dist))
        sign = 1.0 if diff > 0.0 else (-1.0 if diff < 0.0 else 0.0)
        signed_log_dist = sign * log_dist / 15.0

        e_arr = enh_mids_by_chrom.get(p_chrom, ())
        p_arr_for_e = pro_mids_by_chrom.get(e_chrom, ())

        enh_250k = count_within(e_arr, p_mid, 250_000.0)
        enh_1m = count_within(e_arr, p_mid, 1_000_000.0)
        pro_250k = count_within(p_arr_for_e, e_mid, 250_000.0)
        pro_1m = count_within(p_arr_for_e, e_mid, 1_000_000.0)

        if e_chrom == p_chrom:
            pro_between = count_strictly_between(p_arr_for_e, e_mid, p_mid)
        else:
            pro_between = 0

        feats[i, 0] = log_dist
        feats[i, 1] = signed_log_dist
        feats[i, 2] = log1p(enh_250k)
        feats[i, 3] = log1p(enh_1m)
        feats[i, 4] = log1p(pro_250k)
        feats[i, 5] = log1p(pro_1m)
        feats[i, 6] = log1p(pro_between)

        if e_chrom != p_chrom:
            continue

        raw_left_bin = min(e_end, p_end) // 500
        raw_right_bin = max(e_start, p_start) // 500
        if raw_right_bin <= raw_left_bin:
            raw_right_bin = raw_left_bin + 1

        reverse_bins = e_mid > p_mid

        for m_idx, m_dict in enumerate(mark_dicts):
            entry = m_dict.get(e_chrom)
            if entry is None:
                continue
            arr, csum, cnz, chrom_len = entry
            if chrom_len == 0:
                continue

            left_bin = max(0, min(raw_left_bin, chrom_len - 1))
            right_bin = max(left_bin + 1, min(raw_right_bin, chrom_len))
            span = right_bin - left_bin

            sum_val = max(0.0, float(csum[right_bin] - csum[left_bin]))
            mean_val = sum_val / span
            nz_count = int(cnz[right_bin] - cnz[left_bin])
            frac_nz = nz_count / span

            max_val = max(0.0, float(arr[left_bin:right_bin].max()))

            base_20 = 7 + m_idx * 4
            feats[i, base_20] = log1p(max_val)
            feats[i, base_20 + 1] = log1p(mean_val)
            feats[i, base_20 + 2] = log1p(sum_val / 10.0)
            feats[i, base_20 + 3] = frac_nz

            for b in range(8):
                b_idx = 7 - b if reverse_bins else b
                s = left_bin + (b_idx * span) // 8
                e = left_bin + ((b_idx + 1) * span) // 8
                if e <= s:
                    s = min(s, chrom_len - 1)
                    e = s + 1
                b_max = max(0.0, float(arr[s:e].max()))
                feats[i, 27 + b * 5 + m_idx] = log1p(b_max)

    feats = np.nan_to_num(feats, nan=0.0, posinf=65504.0, neginf=-65504.0)
    feats = np.clip(feats, -65504.0, 65504.0)
    return torch.from_numpy(feats.astype(np.float16))


def run_leakage_audit(dataset_root, out_dir, cell):
    """Compute single-feature AUROC of all 67 features against <CELL>_label_test.txt."""
    feat_path = os.path.join(out_dir, f"{cell}_test_clean_locus67.pt")
    label_path = os.path.join(dataset_root, cell, f"{cell}_label_test.txt")

    x = torch.load(feat_path, map_location="cpu", weights_only=False).float().numpy()
    with open(label_path, "r", encoding="utf-8") as f:
        y = np.array([int(line.strip()) for line in f if line.strip()], dtype=np.int64)

    assert x.shape[0] == y.shape[0], f"{cell} test count mismatch: {x.shape[0]} vs {y.shape[0]}"
    assert x.shape[1] == 67, f"{cell} feature dim mismatch: {x.shape[1]}"

    aucs = []
    for j in range(67):
        col = x[:, j]
        if np.std(col) == 0.0:
            aucs.append(0.5)
        else:
            raw_auc = roc_auc_score(y, col)
            aucs.append(max(raw_auc, 1.0 - raw_auc))

    max_auc = max(aucs)
    max_idx = int(np.argmax(aucs))
    print(f"[AUDIT] {cell} test (N={len(y)}): max single-feature AUROC = {max_auc:.4f} (feat #{max_idx})")
    assert max_auc < 0.72, f"LEAKAGE DETECTED in {cell}: max AUROC {max_auc:.4f} >= 0.72!"
    return max_auc, max_idx


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract 67-D leakage-free locus + 500bp chromatin features for EPI-Path."
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="./dataset",
        help="Root directory containing per-cell FASTA/BED/label subdirectories (default: ./dataset)",
    )
    parser.add_argument(
        "--epigen_root",
        type=str,
        default="",
        help="Root directory containing <CELL>/<CELL>_<MARK>.500bp.pt (default: <dataset_root>/epigenetic_data)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./data/epi_path_features",
        help="Output directory for <CELL>_<split>_clean_locus67.pt (default: ./data/epi_path_features)",
    )
    parser.add_argument(
        "--cells",
        nargs="+",
        default=DEFAULT_CELLS,
        help="Cell lines to process (default: all 6 BENGI/TargetFinder cells)",
    )
    parser.add_argument(
        "--audit_cells",
        nargs="*",
        default=["NHEK", "K562"],
        help="Subset of processed cells to run single-feature AUROC leakage audit on",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = args.dataset_root
    epigen_root = args.epigen_root if args.epigen_root else os.path.join(dataset_root, "epigenetic_data")
    out_dir = args.out_dir

    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    for cell in args.cells:
        tc = time.perf_counter()
        cell_dir = os.path.join(dataset_root, cell)

        enh_bed = os.path.join(cell_dir, "enhancers.bed")
        pro_bed = os.path.join(cell_dir, "promoters.bed")
        enh_fastas = [os.path.join(cell_dir, f"{cell}_enhancer_{s}.fasta") for s in SPLITS]
        pro_fastas = [os.path.join(cell_dir, f"{cell}_promoter_{s}.fasta") for s in SPLITS]

        enh_mids = load_unique_bed_midpoints(enh_bed, enh_fastas)
        pro_mids = load_unique_bed_midpoints(pro_bed, pro_fastas)
        tracks = load_chromatin_tracks(epigen_root, cell)

        for split in SPLITS:
            enh_coords = parse_fasta_coords(os.path.join(cell_dir, f"{cell}_enhancer_{split}.fasta"))
            pro_coords = parse_fasta_coords(os.path.join(cell_dir, f"{cell}_promoter_{split}.fasta"))

            tensor = extract_features_for_split(enh_coords, pro_coords, enh_mids, pro_mids, tracks)
            out_path = os.path.join(out_dir, f"{cell}_{split}_clean_locus67.pt")
            torch.save(tensor, out_path)
            print(f"Saved {out_path} | shape={tuple(tensor.shape)} dtype={tensor.dtype}")

        print(f"Finished {cell} in {time.perf_counter() - tc:.2f}s")

    total_bytes = sum(
        os.path.getsize(os.path.join(out_dir, fn))
        for fn in os.listdir(out_dir)
        if fn.endswith(".pt")
    )
    print(f"\nTotal size in {out_dir}: {total_bytes / (1024.0 * 1024.0):.2f} MB")

    for audit_cell in args.audit_cells:
        if audit_cell in args.cells:
            run_leakage_audit(dataset_root, out_dir, audit_cell)

    print(f"\nALL DONE in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
