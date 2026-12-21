# PLA-EPI: Path- and Locus-Aware Enhancer–Promoter Interaction Network

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4CAF50.svg)](LICENSE)

**PLA-EPI** is a lightweight, leakage-free deep learning framework for **Enhancer–Promoter Interaction (EPI)** prediction across the 6-cell-line TargetFinder benchmark (**GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK**). It integrates **Nucleotide Transformer 6-mer DNA embeddings**, **endpoint epigenomic signals**, and **67-D label-free intervening chromatin & locus geometry** into an efficient multi-scale architecture.

---

## Core Contributions

1. **Audit & Leakage-Free Benchmark (`Group-Aware Split 2026` + Independent `1:20` Test)**
   A systematic audit of the original `langiocn/EPINTLM` codebase ([`langiocn/EPINTLM/trainepintlm.py`](https://github.com/langiocn/EPINTLM/blob/main/trainepintlm.py); if the upstream repository becomes unavailable or modified, a verbatim mirror is archived in [`original_epintlm/`](original_epintlm/)) revealed four methodological issues:
   - *(i)* `prepare_data()` (lines **416–446**) did not load or evaluate the independent `1:20` imbalanced test set (`*_combined_dataset_test.pt`).
   - *(ii)* `validate()` (line **367**) was never invoked inside the training loop; `train_epoch()` returned training-batch metrics under `val_aupr`/`val_auc` to select `best_model.pt` (lines **537–539, 572–584**).
   - *(iii)* Published metrics (e.g., `NHEK` `0.9850 / 0.9070`) originated from the `1:1` balanced split rather than the realistic `1:20` imbalanced setting.
   - *(iv)* `prepare_data()` (lines **420–437**) grouped only by enhancer sequence (`enhancer_to_indices`, `random_state=2025`) without isolating shared promoters/connected components, causing **promoter/locus data leakage** between training and validation sets.

   This repository standardizes evaluation on **Group-Aware Split 2026** (`random_state=2026`, guaranteeing 100% locus/group isolation between train and validation) paired with the independent **`1:20` imbalanced test set**.

2. **Leakage-Free 67-D Intervening Chromatin & Locus Geometry**
   We introduce a 67-dimensional, completely label-free representation of the genomic interval between enhancer and promoter:
   - **7-D Pure Coordinate Geometry**: Relative distance, span, and directional/positional encodings derived strictly from genomic coordinates.
   - **60-D Intervening Chromatin Features**: Chromatin signals extracted at **`500bp` resolution** across 5 key epigenomic marks (**`CTCF`**, **`DNase`**, **`H3K27ac`**, **`H3K4me1`**, **`H3K4me3`**).

3. **Lightweight High-Accuracy Architecture (`PLA-EPI`)**
   - **Model Footprint**: `11,676,378` total parameters (`1,188,058` initial trainable parameters) and **`2.8853` GFLOPs** — a **`91.05%` GFLOPs reduction** (**`11.18×` lighter**) compared to the original `EPINTLM` (`19.21M` parameters / `32.2446` GFLOPs).
   - **Benchmark Dominance**: Achieves **6/6 Dual-Win (100%)** over `EPINTLM-fixed` on **Group-Aware Split 2026** across both AUROC and AUPR.

---

## Model Architecture

| **`PLA-EPI` (`11.68M` Params / `2.8853` GFLOPs — `11.18×` lighter than `EPINTLM`)** |
| :---: |
| ![PLA-EPI Architecture](fig/PLA-EPI.png) |

| `LocusGeometryEncoder` (`67-D → 64-D`) | `LocusGeoReadoutHead` (`416-D Fusion`) |
| :---: | :---: |
| ![LocusGeometryEncoder](fig/LocusGeometryEncoder.png) | ![LocusGeoReadoutHead](fig/LocusGeoReadoutHead.png) |

---

## 6-Cell TargetFinder Benchmark

All Split 2026 results (`EPINTLM-fixed (2026)` and `PLA-EPI (2026)`) are evaluated on the independent **`1:20` imbalanced test set** under strict **Group-Aware Split 2026** (`random_state=2026`). Metrics are reported as **AUROC / AUPR**.

| Cell Line | Model / Protocol | AUROC / AUPR |
| :--- | :--- | :---: |
| **GM12878** | `EPINTLM (Random)` | 0.949 / 0.779 |
| **GM12878** | `EPINTLM-fixed (2026)` | 0.9514 / 0.8084 |
| **GM12878** | **`PLA-EPI (2026)`** | **0.9575 / 0.8301** |
| **HeLa-S3** | `EPINTLM (Random)` | 0.970 / 0.865 |
| **HeLa-S3** | `EPINTLM-fixed (2026)` | 0.9641 / 0.8516 |
| **HeLa-S3** | **`PLA-EPI (2026)`** | **0.9669 / 0.8672** |
| **HUVEC** | `EPINTLM (Random)` | 0.935 / 0.741 |
| **HUVEC** | `EPINTLM-fixed (2026)` | 0.9267 / 0.7549 |
| **HUVEC** | **`PLA-EPI (2026)`** | **0.9453 / 0.7656** |
| **IMR90** | `EPINTLM (Random)` | 0.909 / 0.727 |
| **IMR90** | `EPINTLM-fixed (2026)` | 0.9190 / 0.7517 |
| **IMR90** | **`PLA-EPI (2026)`** | **0.9417 / 0.7797** |
| **K562** | `EPINTLM (Random)` | 0.947 / 0.771 |
| **K562** | `EPINTLM-fixed (2026)` | 0.9479 / 0.8154 |
| **K562** | **`PLA-EPI (2026)`** | **0.9589 / 0.8188** |
| **NHEK** | `EPINTLM (Random)` | 0.985 / 0.907 |
| **NHEK** | `EPINTLM-fixed (2026)` | 0.9527 / 0.8654 |
| **NHEK** | **`PLA-EPI (2026)`** | **0.9679 / 0.8764** |

### Summary & Computational Complexity

| Model | 6-Cell Average (AUROC / AUPR) | Total Parameters | Complexity (GFLOPs) |
| :--- | :---: | :---: | :---: |
| `EPINTLM (Random)` | 0.9492 / 0.7983 | `19.21 M` | `32.2446` |
| `EPINTLM-fixed (2026)` | 0.9436 / 0.8079 | `19.21 M` | `32.2446` |
| **`PLA-EPI (2026)`** | **0.9564 / 0.8230** | **`11.68 M` (`11,676,378`)** | **`2.8853` (`-91.05%`, `11.18×` lighter)** |

### Cross-Cell Generalization (4-to-1-to-1, `1:20` Test)

| Target (Val) | Model (Protocol) | AUROC | AUPR | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `K562` (--) | `EPINTLM-fixed` (5-to-1) | 0.8029 | 0.3204 | 0.2573 | 0.3199 |
| `K562` (`NHEK`) | `PLA-EPI (no 67-D)` (4-to-1-to-1) | 0.7994 | 0.2976 | 0.3307 | 0.2981 |
| `GM12878` (`HeLa-S3`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8038 | 0.2261 | 0.2644 | 0.2417 |
| `HeLa-S3` (`GM12878`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8452 | 0.2223 | 0.2143 | 0.2070 |
| `HUVEC` (`IMR90`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8516 | 0.2882 | 0.3059 | 0.2838 |
| `IMR90` (`HUVEC`) | **`PLA-EPI`** (4-to-1-to-1) | 0.7768 | 0.2031 | 0.1875 | 0.2080 |
| `K562` (`NHEK`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8592 | **0.3754** | 0.3478 | 0.3451 |
| `NHEK` (`K562`) | **`PLA-EPI`** (4-to-1-to-1) | **0.8735** | 0.3663 | **0.3819** | **0.3786** |
| **6-Cell Mean** | **`PLA-EPI`** (4-to-1-to-1) | **0.8350** | **0.2802** | **0.2836** | **0.2774** |

---

## Motif Interpretability (`TOMTOM` / `JASPAR 2024 Vertebrates`)

Cross-attention and gradient-guided DNA motifs extracted from trained `PLA-EPI` checkpoints (`extract_motifs_meme.py`) and matched against `JASPAR2024_CORE_vertebrates_non-redundant_v2`:

| **6-Cell Vertebrate Transcription Factor Motif Alignments (`PLA-EPI`)** |
| :---: |
| ![PLA-EPI 6-Cell Motifs](fig/PLA_EPI_Motifs_6Cells_Figure.png) |

---

## Repository Structure

```text
PLA-EPI/
├── feature_extraction/
│   ├── __init__.py
│   ├── extract_pla_epi_features.py    # 67-D leakage-free locus geometry & 500bp chromatin extractor
│   ├── genomic_features.py            # ChIP-seq / DNase-seq bin feature extraction
│   ├── misc_utils.py                  # Shared preprocessing utilities
│   └── seqgendataset.py               # 6-mer DNA tokenization & SeqGenDataset builder
├── fig/
│   ├── LocusGeoReadoutHead.png                    # LocusGeoReadoutHead (416-D fusion) diagram
│   ├── LocusGeometryEncoder.png                   # LocusGeometryEncoder (67-D -> 64-D) diagram
│   ├── PLA-EPI.png                                # PLA-EPI main architecture diagram
│   ├── PLA_EPI_Intervening_Mark_Importance.png    # Intervening chromatin mark importance ablation
│   ├── PLA_EPI_Motifs_6Cells_Figure.png           # 6-cell TOMTOM/JASPAR2024 motif alignments
│   ├── PLA_EPI_ROC_PR_6Cells.png                  # 6-cell ROC & PR curves (PLA-EPI vs. EPINTLM-fixed)
│   └── PLA_EPI_Tier1_Attribution_Heatmap.png      # Tier-1 zero-retrain ablation & attribution heatmap
├── model/
│   ├── __init__.py                    # Model registry (epintlm, pla_epi, dec5_2) & build_model()
│   ├── ema.py                         # Exponential Moving Average (ModelEMA)
│   ├── epintlm.py                     # Original EPINTLM baseline architecture
│   └── pla_epi.py                     # PLAEPI architecture, LocusGeometryEncoder & ranking loss
├── original_epintlm/                  # Verbatim archive of langiocn/EPINTLM for audit reproducibility
│   ├── trainepintlm.py                # Original training script (4 documented methodological issues)
│   ├── testepintlm.py                 # Original evaluation script
│   ├── model/epintlm.py               # Original model definition
│   ├── feature_extraction/            # Original feature extraction scripts
│   └── data/                          # Original HeLa-S3 test files from langiocn/EPINTLM
├── .gitignore
├── CITATION.cff                                   # Citation metadata (CFF 1.2.0)
├── eval_ablation_attribution.py                   # Tier-1 zero-retrain ablation & feature attribution
├── eval_paper_extras.py                           # DeLong, paired bootstrap, latency/VRAM & ROC/PR plots
├── extract_motifs_meme.py                         # Cross-attention & gradient motif extraction (.meme)
├── LICENSE                                        # MIT License
├── nucleotide_transformer_6_kmer_embedding.npy    # Pretrained 6-mer DNA embedding (4096 x 1280, bundled)
├── README.md
├── requirements.txt                               # Python dependencies
├── train.py                                       # Leakage-free Split 2026 baseline training & 1:20 evaluation
└── train_pla_epi.py                               # PLA-EPI training & 1:20 evaluation pipeline
```

---

## Dataset Preparation & Directory Structure

The pretrained 6-mer DNA embedding (`nucleotide_transformer_6_kmer_embedding.npy`) is bundled directly in this repository. For access to the full 6-cell TargetFinder benchmark archives and pre-computed epigenomic tracks, please contact the author at **daoduyphat066@gmail.com**.

### 1. Dataset Archives & Purpose

| Dataset Archive / File | Required? | What It Contains | Role in the Pipeline |
| :--- | :---: | :--- | :--- |
| **`<Cell>.zip`** (`GM12878`, `HeLa-S3`, `HUVEC`, `IMR90`, `K562`, `NHEK`) | **Required** | Per-cell train/test DNA FASTA (`3,000 bp` enhancer, `2,000 bp` promoter), binary labels, BED coordinates (`enhancers.bed`, `promoters.bed`, `tss.bed`, `<Cell>.csv`), and endpoint epigenomic tensors (`<Cell>_gene_data_{train,test}.pt`). | Primary input for both 67-D feature extraction (`extract_pla_epi_features.py`) and training/evaluation (`train_pla_epi.py`, `train.py`). |
| **`epigenetic_data.zip`** | **Required for `PLA-EPI`** | Whole-genome `500bp`-binned chromatin tracks (`<Cell>_{CTCF,DNase,H3K27ac,H3K4me1,H3K4me3}.500bp.pt`) for all 6 cell lines, endpoint `gene_data` copies, and `raw_peaks/` ENCODE peak files. | Required by `extract_pla_epi_features.py` to compute the 60-D intervening chromatin path features between enhancer and promoter. |
| **`epigenetic_features.zip`** | Optional | Lightweight folder containing only endpoint epigenomic tensors (`<Cell>_gene_data_{train,test}.pt`, shape `(N, 55)`) for all 6 cell lines. | Fast drop-in for `--epigenetic_dir` when running `EPINTLM` baseline (`train.py`) or training `PLA-EPI` on disk-constrained environments (e.g., Kaggle/Colab) once 67-D features are already extracted. |
| **`nucleotide_transformer_6_kmer_embedding.npy`** | **Included in Repo** | Pretrained Nucleotide Transformer 6-mer embedding matrix (`(4096, 1280)` float32, 20 MB; a 4097th zero-padding row is appended automatically at load time). | Already bundled at the repository root (no separate download required). |

### 2. Expected Local Folder Layout

`nucleotide_transformer_6_kmer_embedding.npy` is already included at the repository root. Extract the downloaded archives into `./dataset/` (avoid nested duplicate folders such as `dataset/GM12878/GM12878/`):

```text
PLA-EPI/
├── nucleotide_transformer_6_kmer_embedding.npy    # Pretrained 6-mer DNA embedding (already included in repo)
├── dataset/
│   ├── GM12878/                                   # Extracted from GM12878.zip
│   │   ├── GM12878_enhancer_train.fasta           # 3,000 bp enhancer sequences (train, 1:1 aug)
│   │   ├── GM12878_promoter_train.fasta           # 2,000 bp promoter sequences (train, 1:1 aug)
│   │   ├── GM12878_label_train.txt                # Binary labels (train)
│   │   ├── GM12878_enhancer_train.bed             # Enhancer genomic coordinates (train)
│   │   ├── GM12878_promoter_train.bed             # Promoter genomic coordinates (train)
│   │   ├── GM12878_enhancer_test.fasta            # 3,000 bp enhancer sequences (independent 1:20 test)
│   │   ├── GM12878_promoter_test.fasta            # 2,000 bp promoter sequences (independent 1:20 test)
│   │   ├── GM12878_label_test.txt                 # Binary labels (test)
│   │   ├── GM12878_enhancer_test.bed              # Enhancer genomic coordinates (test)
│   │   ├── GM12878_promoter_test.bed              # Promoter genomic coordinates (test)
│   │   ├── GM12878_gene_data_train.pt             # Endpoint epigenomic tensor (N_train, 55)
│   │   ├── GM12878_gene_data_test.pt              # Endpoint epigenomic tensor (N_test, 55)
│   │   ├── GM12878.csv                            # Raw interaction table (coordinates & 1D distance)
│   │   ├── enhancers.bed                          # All unique enhancer regions in cell line
│   │   ├── promoters.bed                          # All unique promoter regions in cell line
│   │   └── tss.bed                                # Transcription start site (TSS) coordinates
│   ├── HeLa-S3/                                   # Extracted from HeLa-S3.zip
│   ├── HUVEC/                                     # Extracted from HUVEC.zip
│   ├── IMR90/                                     # Extracted from IMR90.zip
│   ├── K562/                                      # Extracted from K562.zip
│   ├── NHEK/                                      # Extracted from NHEK.zip
│   ├── epigenetic_data/                           # Extracted from epigenetic_data.zip
│   │   ├── GM12878/
│   │   │   ├── GM12878_CTCF.500bp.pt              # Whole-genome 500bp CTCF track
│   │   │   ├── GM12878_DNase.500bp.pt             # Whole-genome 500bp DNase track
│   │   │   ├── GM12878_H3K27ac.500bp.pt           # Whole-genome 500bp H3K27ac track
│   │   │   ├── GM12878_H3K4me1.500bp.pt           # Whole-genome 500bp H3K4me1 track
│   │   │   ├── GM12878_H3K4me3.500bp.pt           # Whole-genome 500bp H3K4me3 track
│   │   │   ├── GM12878_gene_data_train.pt
│   │   │   └── GM12878_gene_data_test.pt
│   │   ├── HeLa-S3/ ... NHEK/                     # Same structure for remaining 5 cell lines
│   │   └── raw_peaks/                             # Original ENCODE peak files (optional regeneration)
│   └── epigenetic_features/                       # Extracted from epigenetic_features.zip (optional)
│       ├── GM12878/
│       │   ├── GM12878_gene_data_train.pt
│       │   └── GM12878_gene_data_test.pt
│       └── HeLa-S3/ ... NHEK/
│
├── clean_locus_500bp_data/                        # AUTO-GENERATED by extract_pla_epi_features.py
│   ├── <Cell>_train_clean_locus67.pt              # Leakage-free 67-D float16 features (train)
│   └── <Cell>_test_clean_locus67.pt               # Leakage-free 67-D float16 features (test)
└── data/                                          # AUTO-GENERATED on first training run (cached .pt)
    ├── nu_<Cell>_combined_dataset.pt              # Cached tokenized train TensorDataset
    └── nu_<Cell>_combined_dataset_test.pt         # Cached tokenized 1:20 test TensorDataset
```

### 3. Benchmark Sample Statistics (6 Cell Lines)

| Cell Line | Train Pos (20× Aug) | Train Neg | Total Train (`1:1`) | Test Pos | Test Neg | Total Test (`~1:20`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GM12878** | 38,040 | 37,980 | 76,020 | 211 | 4,220 | 4,431 |
| **HeLa-S3** | 31,320 | 31,320 | 62,640 | 174 | 3,480 | 3,654 |
| **HUVEC** | 27,440 | 27,360 | 54,800 | 152 | 3,040 | 3,192 |
| **IMR90** | 22,580 | 22,500 | 45,080 | 125 | 2,500 | 2,625 |
| **K562** | 35,600 | 35,550 | 71,150 | 197 | 3,950 | 4,147 |
| **NHEK** | 23,240 | 23,040 | 46,280 | 129 | 2,560 | 2,689 |

> **Note:** To run on a single cell line (e.g., `K562`), you only need to download `K562.zip` and `epigenetic_data.zip` (`nucleotide_transformer_6_kmer_embedding.npy` is already bundled in this repository).

---

## Quick Start

### 1. Environment Setup

Python 3.9+ and PyTorch 2.0+ with CUDA are recommended.

```bash
git clone https://github.com/daoduyphat/PLA-EPI.git
cd PLA-EPI
pip install -r requirements.txt
```

### 2. Extract Leakage-Free 67-D Features

Generate the 7-D locus geometry and 60-D `500bp` intervening chromatin features (`CTCF`, `DNase`, `H3K27ac`, `H3K4me1`, `H3K4me3`):

```bash
python feature_extraction/extract_pla_epi_features.py \
    --dataset_root ./dataset \
    --epigen_root ./dataset/epigenetic_data \
    --out_dir ./clean_locus_500bp_data
```

### 3. Train `PLA-EPI`

Train `PLA-EPI` on a TargetFinder cell line (e.g., `K562`) using Group-Aware Split 2026 and evaluate on the independent `1:20` test set (the first run automatically builds and caches `./data/nu_<Cell>_combined_dataset*.pt`):

```bash
python train_pla_epi.py \
    --model pla_epi \
    --cell K562 \
    --locus_feat_dir ./clean_locus_500bp_data \
    --epochs 40 --batch_size 16 --accum_steps 16 --fp16
```

### 4. Re-run `EPINTLM-fixed` Baseline on Split 2026

Reproduce the leakage-free `EPINTLM-fixed` baseline on Group-Aware Split 2026:

```bash
python train.py --cell K562 --model epintlm --epochs 40 --batch_size 16 --accum_steps 16 --fp16
```

### 5. Post-Hoc Evaluation, Statistical Significance & Motif Extraction

Run Tier-1 zero-retrain ablation and feature attribution across trained `PLA-EPI` checkpoints:

```bash
python eval_ablation_attribution.py \
    --ckpt_root ./outputs/pla_epi \
    --dataset_root ./dataset \
    --locus_feat_dir ./clean_locus_500bp_data \
    --out_json ./ablation_tier1_attribution.json
```

Compute DeLong AUROC p-values, paired bootstrap (N=1000) AUPR/AUROC p-values, GPU latency/VRAM, and 6-cell ROC/PR plots (`PLA-EPI` vs. `EPINTLM-fixed`):

```bash
python eval_paper_extras.py \
    --data-dir ./dataset/epigenetic_features \
    --locus67-dir ./clean_locus_500bp_data \
    --pla-ckpt-root ./outputs/pla_epi \
    --base-ckpt-root ./outputs/epintlm_fixed \
    --out-dir ./paper_extras_outputs
```

Extract cross-attention and gradient-guided DNA motifs in `.meme` format for `TOMTOM` / `JASPAR 2024`:

```bash
python extract_motifs_meme.py \
    --ckpt_root ./outputs/pla_epi \
    --dataset_root ./dataset \
    --epigen_dir ./dataset/epigenetic_features \
    --locus_feat_dir ./clean_locus_500bp_data \
    --out_dir ./outputs/motifs_meme
```

---

## License & Citation

This project is licensed under the [MIT License](LICENSE). If you use `PLA-EPI` in your research, please cite this repository via [`CITATION.cff`](CITATION.cff).
