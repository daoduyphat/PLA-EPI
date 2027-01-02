# PLA-EPI: Modeling Intervening Chromatin and Locus Geometry for Enhancer–Promoter Interaction Prediction

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4CAF50.svg)](LICENSE)

**PLA-EPI** (Path- and Locus-Aware Enhancer–Promoter Interaction Network) is a lightweight, leakage-free deep learning framework for **Enhancer–Promoter Interaction (EPI)** prediction across the 6-cell-line TargetFinder benchmark (**GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK**). It integrates **Nucleotide Transformer 6-mer DNA embeddings**, **endpoint epigenomic signals**, and **67-D label-free intervening chromatin & locus geometry** into an efficient multi-scale architecture.

---

## Core Contributions

1. **Leakage-Free 67-D Intervening Chromatin & Locus Geometry**
   We represent the genomic interval separating an enhancer and promoter with 67 strictly label-free features:
   - **7-D Pure Coordinate Geometry**: Relative distance, span, and directional/positional encodings derived solely from genomic coordinates.
   - **60-D Intervening Chromatin Path Features**: Chromatin profiles extracted at **`500 bp` resolution** across 5 key epigenomic marks (**`CTCF`**, **`DNase`**, **`H3K27ac`**, **`H3K4me1`**, **`H3K4me3`**), capturing physical loop-extrusion barriers and enhancer–promoter chromatin context.

2. **Lightweight High-Accuracy Architecture (`11.68M` Params / `2.89 GFLOPs`)**
   - Replacing wide dense 1-D convolutional stems with a factorized depthwise-separable `InceptionWideStem1D`, vocabulary-fused `D-LoRA`, and Gaussian-RBF locus conditioning brings single-pass complexity down to **`2.89 GFLOPs`** (`11.68M` total parameters; `1.19M` initial trainable parameters) — **`11.18×` lighter** (`91.05%` fewer GFLOPs) than `EPINTLM` (`32.24 GFLOPs`) and `6.70×` lighter than `EPIPDLF` (`19.35 GFLOPs`).
   - Achieves **`0.9564` mean AUROC (#1 overall)** and **`0.8230` mean AUPR (#1 among deep learning models)** across the 6 TargetFinder cell lines on independent `1:20` imbalanced test sets.

3. **Group-Aware Split 2026 & Full 6-Cell Cross-Cell Generalization**
   - **Group-Aware Split 2026** (`random_state=2026`) enforces 100% locus/group isolation between training and validation paired with the independent **`1:20` imbalanced test sets**.
   - Under a **4-to-1-to-1 leave-one-cell-out** cross-cell protocol across all 6 cell lines, `PLA-EPI` achieves **`0.8350` mean AUROC** and **`0.2802` mean AUPR** (`5.9×` enrichment over the `~0.048` `1:20` chance baseline), confirming that intervening chromatin and locus geometry transfer across unseen cell types.

4. **Biological Interpretability (CTCF Insulation & JASPAR 2024 Motifs)**
   - **Tier-1 Feature Attribution**: Masking individual intervening chromatin marks ranks **`CTCF`** as the #1 intervening determinant in **6/6 cell lines** (mean `ΔAUPR = -0.0233`), consistent with cohesin-mediated loop extrusion and insulator boundaries.
   - **Sequence Motif Discovery**: Cross-attention and gradient-guided promoter motifs extracted by `extract_motifs_meme.py` align with known vertebrate transcription factors in **`JASPAR 2024 CORE Vertebrates`** (`TOMTOM`, $p < 10^{-3}$ across all 6 cell lines).

---

## Model Architecture

| **`PLA-EPI` (`11.68M` Params / `2.89 GFLOPs` — `11.18×` lighter than `EPINTLM`)** |
| :---: |
| ![PLA-EPI Architecture](fig/PLA-EPI.png) |

| `LocusGeometryEncoder` (`67-D → 64-D`) | `LocusGeoReadoutHead` (`416-D Fusion`) |
| :---: | :---: |
| ![LocusGeometryEncoder](fig/LocusGeometryEncoder.png) | ![LocusGeoReadoutHead](fig/LocusGeoReadoutHead.png) |

---

## 6-Cell TargetFinder Benchmark

Published literature baselines (`EPIANN`, `SIMCNN`, `PEP-WORD`, `SPEID`, `EPIPDLF`, `EPINTLM`) report published TargetFinder metrics; **`PLA-EPI` (Ours)** is evaluated under strict **Group-Aware Split 2026** (`random_state=2026`) on the independent **`1:20` imbalanced test sets**. Metrics are reported as **AUROC / AUPR**.

| Model | GM12878 | HeLa-S3 | HUVEC | IMR90 | K562 | NHEK | **6-Cell Mean (AUROC / AUPR)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EPIANN` | 0.919 / 0.723 | 0.924 / 0.702 | 0.918 / 0.616 | 0.945 / 0.770 | 0.943 / 0.673 | 0.959 / 0.861 | 0.935 / 0.724 |
| `SIMCNN` | 0.941 / 0.706 | 0.949 / 0.737 | 0.933 / 0.640 | 0.951 / 0.737 | 0.943 / 0.679 | 0.962 / 0.882 | 0.947 / 0.730 |
| `PEP-WORD` (GBDT) | 0.842 / 0.807 | 0.843 / 0.803 | 0.845 / 0.760 | 0.898 / 0.868 | 0.883 / 0.836 | 0.917 / 0.880 | 0.871 / 0.826 |
| `SPEID` | 0.916 / 0.773 | 0.923 / 0.797 | 0.904 / 0.523 | 0.915 / 0.732 | 0.922 / 0.771 | 0.950 / 0.852 | 0.922 / 0.741 |
| `EPIPDLF` | 0.939 / 0.788 | 0.964 / 0.849 | 0.935 / 0.730 | 0.936 / 0.779 | 0.943 / 0.755 | 0.993 / 0.925 | 0.952 / 0.804 |
| `EPINTLM` | 0.949 / 0.779 | 0.970 / 0.865 | 0.935 / 0.741 | 0.909 / 0.727 | 0.947 / 0.771 | 0.985 / 0.907 | 0.949 / 0.798 |
| **`PLA-EPI` (Ours)** | **0.9575 / 0.8301** | **0.9669 / 0.8672** | **0.9453 / 0.7656** | **0.9417 / 0.7797** | **0.9589 / 0.8188** | **0.9679 / 0.8764** | **0.9564 / 0.8230** |

> **Highlights:** `PLA-EPI` ranks **#1 overall in 6-Cell Mean AUROC (`0.9564`)** and **#1 among all deep learning models in 6-Cell Mean AUPR (`0.8230`)**, outperforming `EPINTLM` (`0.949 / 0.798`) and `EPIPDLF` (`0.952 / 0.804`) while closely matching the tree-based `PEP-WORD` (`0.871 / 0.826`) in AUPR with `+0.085` higher AUROC.

### Computational Complexity (`batch_size=1`, `3,000 + 2,000 bp`)

| Model | Input | Total Params | Trainable Params | Complexity (GFLOPs) |
| :--- | :--- | :---: | :---: | :---: |
| `PEP-WORD` | GBDT | N/A | N/A | N/A |
| `EPIANN` | One-hot | `5.60 M` | `5.60 M` | `0.19` |
| `SPEID` (small / large) | One-hot | `19.85 M` / `50.44 M` | `19.85 M` / `50.44 M` | `0.35` / `1.71` |
| `SIMCNN` | One-hot | `47.57 M` | `47.57 M` | `41.70` |
| `EPIPDLF` | DNABERT | `12.33 M` | `6.04 M` | `19.35` |
| `EPINTLM` | NT 6-mer | `19.21 M` | `8.73 M` | `32.24` |
| **`PLA-EPI` (1×)** | **NT + 55-D + 67-D** | **`11.68 M`** | **`1.19 M`** | **`2.89` (`11.18×` lighter than `EPINTLM`)** |
| **`PLA-EPI` (2× RC)** | **NT + 55-D + 67-D** | **`11.68 M`** | **`1.19 M`** | **`5.77` (`5.59×` lighter than `EPINTLM`)** |

### Cross-Cell Generalization (4-to-1-to-1, `1:20` Test)

| Target (Val) | Model (Protocol) | AUROC | AUPR | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `K562` (`NHEK`) | `PLA-EPI (no 67-D)` (4-to-1-to-1) | 0.7994 | 0.2976 | 0.3307 | 0.2981 |
| `GM12878` (`HeLa-S3`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8038 | 0.2261 | 0.2644 | 0.2417 |
| `HeLa-S3` (`GM12878`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8452 | 0.2223 | 0.2143 | 0.2070 |
| `HUVEC` (`IMR90`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8516 | 0.2882 | 0.3059 | 0.2838 |
| `IMR90` (`HUVEC`) | **`PLA-EPI`** (4-to-1-to-1) | 0.7768 | 0.2031 | 0.1875 | 0.2080 |
| `K562` (`NHEK`) | **`PLA-EPI`** (4-to-1-to-1) | 0.8592 | **0.3754** | 0.3478 | 0.3451 |
| `NHEK` (`K562`) | **`PLA-EPI`** (4-to-1-to-1) | **0.8735** | 0.3663 | **0.3819** | **0.3786** |
| **6-Cell Mean** | **`PLA-EPI`** (4-to-1-to-1) | **0.8350** | **0.2802** | **0.2836** | **0.2774** |

---

## Biological Interpretability

### Intervening Chromatin Attribution (`CTCF` Ranked #1 in 6/6 Cell Lines)

| **Tier-1 Intervening Chromatin Mark Importance (`ΔAUPR` Across 6 Cell Lines)** |
| :---: |
| ![PLA-EPI Intervening Mark Importance](fig/PLA_EPI_Intervening_Mark_Importance.png) |

### Motif Interpretability (`TOMTOM` / `JASPAR 2024 Vertebrates`)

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
│   └── PLA_EPI_Motifs_6Cells_Figure.png           # 6-cell TOMTOM/JASPAR2024 motif alignments
├── model/
│   ├── __init__.py                    # Model registry & build_model()
│   ├── ema.py                         # Exponential Moving Average (ModelEMA)
│   ├── epintlm.py                     # EPINTLM baseline architecture definition
│   └── pla_epi.py                     # PLAEPI architecture, LocusGeometryEncoder & ranking loss
├── .gitignore
├── CITATION.cff                                   # Citation metadata (CFF 1.2.0)
├── eval_ablation_attribution.py                   # Tier-1 zero-retrain ablation & feature attribution
├── extract_motifs_meme.py                         # Cross-attention & gradient motif extraction (.meme)
├── LICENSE                                        # MIT License
├── nucleotide_transformer_6_kmer_embedding.npy    # Pretrained 6-mer DNA embedding (4096 x 1280, bundled)
├── README.md
├── requirements.txt                               # Python dependencies
├── train.py                                       # Shared dataset, Group-Aware Split 2026 & training utilities
├── train_crosscell_pla_epi.py                     # 4-to-1-to-1 cross-cell PLA-EPI training & evaluation
└── train_pla_epi.py                               # Within-cell PLA-EPI training & 1:20 evaluation pipeline
```

---

## Dataset Preparation & Directory Structure

The pretrained 6-mer DNA embedding (`nucleotide_transformer_6_kmer_embedding.npy`) is bundled directly in this repository. For access to the full 6-cell TargetFinder benchmark archives and pre-computed epigenomic tracks, please contact the author at **daoduyphat066@gmail.com**.

### 1. Dataset Archives & Purpose

| Dataset Archive / File | Required? | What It Contains | Role in the Pipeline |
| :--- | :---: | :--- | :--- |
| **`<Cell>.zip`** (`GM12878`, `HeLa-S3`, `HUVEC`, `IMR90`, `K562`, `NHEK`) | **Required** | Per-cell train/test DNA FASTA (`3,000 bp` enhancer, `2,000 bp` promoter), binary labels, BED coordinates (`enhancers.bed`, `promoters.bed`, `tss.bed`, `<Cell>.csv`), and endpoint epigenomic tensors (`<Cell>_gene_data_{train,test}.pt`). | Primary input for both 67-D feature extraction (`extract_pla_epi_features.py`) and training/evaluation (`train_pla_epi.py`, `train_crosscell_pla_epi.py`). |
| **`epigenetic_data.zip`** | **Required for `PLA-EPI`** | Whole-genome `500bp`-binned chromatin tracks (`<Cell>_{CTCF,DNase,H3K27ac,H3K4me1,H3K4me3}.500bp.pt`) for all 6 cell lines, endpoint `gene_data` copies, and `raw_peaks/` ENCODE peak files. | Required by `extract_pla_epi_features.py` to compute the 60-D intervening chromatin path features between enhancer and promoter. |
| **`epigenetic_features.zip`** | Optional | Lightweight folder containing only endpoint epigenomic tensors (`<Cell>_gene_data_{train,test}.pt`, shape `(N, 55)`) for all 6 cell lines. | Fast drop-in for `--epigenetic_dir` when training or evaluating `PLA-EPI` on disk-constrained environments once 67-D features are already extracted. |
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
└── data/                                          # AUTO-GENERATED on feature extraction / training
    ├── pla_epi_features/                          # AUTO-GENERATED by extract_pla_epi_features.py
    │   ├── <Cell>_train_clean_locus67.pt          # Leakage-free 67-D float16 features (train)
    │   └── <Cell>_test_clean_locus67.pt           # Leakage-free 67-D float16 features (test)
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
    --out_dir ./data/pla_epi_features
```

### 3. Train `PLA-EPI` (Within-Cell, Group-Aware Split 2026)

Train `PLA-EPI` on a TargetFinder cell line (e.g., `K562`) using Group-Aware Split 2026 and evaluate on the independent `1:20` test set (the first run automatically builds and caches `./data/nu_<Cell>_combined_dataset*.pt`):

```bash
python train_pla_epi.py \
    --model pla_epi \
    --cell K562 \
    --locus_feat_dir ./data/pla_epi_features \
    --epochs 40 --batch_size 16 --accum_steps 16 --fp16
```

### 4. Cross-Cell Generalization (4-to-1-to-1 Leave-One-Cell-Out)

Train `PLA-EPI` on 4 source cell lines, validate on 1 unseen cell line, and evaluate on 1 held-out target cell line (e.g., target `K562`, validation `NHEK`):

```bash
python train_crosscell_pla_epi.py \
    --test_cell K562 \
    --val_cell NHEK \
    --locus_feat_dir ./data/pla_epi_features \
    --epochs 15 --batch_size 128 --accum_steps 2 --fp16
```

### 5. Tier-1 Feature Attribution & Motif Extraction

Run Tier-1 zero-retrain ablation and feature attribution across trained `PLA-EPI` checkpoints:

```bash
python eval_ablation_attribution.py \
    --ckpt_root ./outputs/pla_epi \
    --dataset_root ./dataset \
    --locus_feat_dir ./data/pla_epi_features \
    --out_json ./outputs/ablation_tier1_attribution.json
```

Extract cross-attention and gradient-guided DNA motifs in `.meme` format for `TOMTOM` / `JASPAR 2024`:

```bash
python extract_motifs_meme.py \
    --ckpt_root ./outputs/pla_epi \
    --dataset_root ./dataset \
    --epigen_dir ./dataset/epigenetic_features \
    --locus_feat_dir ./data/pla_epi_features \
    --out_dir ./outputs/motifs_meme
```

---

## License & Citation

This project is licensed under the [MIT License](LICENSE). If you use `PLA-EPI` in your research, please cite this repository via [`CITATION.cff`](CITATION.cff).
