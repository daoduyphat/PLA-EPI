# PLA-EPI: Path- and Locus-Aware Enhancer–Promoter Interaction Network

**PLA-EPI** is a lightweight, leakage-free deep learning framework for **Enhancer–Promoter Interaction (EPI)** prediction across the 6-cell-line TargetFinder benchmark (**GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK**). It integrates **Nucleotide Transformer 6-mer DNA embeddings**, **endpoint epigenomic signals**, and **67-D label-free intervening chromatin & locus geometry** into an efficient multi-scale architecture.

---

## Core Contributions

1. **Audit & Leakage-Free Benchmark (`Group-Aware Split 2026` + Independent `1:20` Test)**
   A systematic audit of the original `langiocn/EPINTLM` codebase ([`trainepintlm.py`](https://github.com/langiocn/EPINTLM/blob/main/trainepintlm.py)) revealed four methodological issues:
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

## Architecture Comparison

| Original `EPINTLM` (`19.21M` Params / `32.2446` GFLOPs) |
| :---: |
| ![Original EPINTLM Architecture](fig/EPINTLM-BASE.png) |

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
| **K562** | `EPINTLM-fixed (2026)` | 0.9343 / 0.7963 |
| **K562** | **`PLA-EPI (2026)`** | **0.9589 / 0.8188** |
| **NHEK** | `EPINTLM (Random)` | 0.985 / 0.907 |
| **NHEK** | `EPINTLM-fixed (2026)` | 0.9527 / 0.8654 |
| **NHEK** | **`PLA-EPI (2026)`** | **0.9679 / 0.8764** |

### Summary & Computational Complexity

| Model | 6-Cell Average (AUROC / AUPR) | Total Parameters | Complexity (GFLOPs) |
| :--- | :---: | :---: | :---: |
| `EPINTLM (Random)` | 0.9492 / 0.7983 | `19.21 M` | `32.2446` |
| `EPINTLM-fixed (2026)` | 0.9414 / 0.8047 | `19.21 M` | `32.2446` |
| **`PLA-EPI (2026)`** | **0.9564 / 0.8296** | **`11.68 M` (`11,676,378`)** | **`2.8853` (`-91.05%`, `11.18×` lighter)** |

---

## Repository Structure

```text
Improve-EPINTLM/
├── feature_extraction/
│   ├── __init__.py
│   ├── extract_pla_epi_features.py    # 67-D leakage-free locus geometry & 500bp chromatin extractor
│   ├── genomic_features.py            # ChIP-seq / DNase-seq bin feature extraction
│   ├── misc_utils.py                  # Shared preprocessing utilities
│   └── seqgendataset.py               # 6-mer DNA tokenization & SeqGenDataset builder
├── fig/
│   └── EPINTLM-BASE.png               # Original EPINTLM architecture diagram
├── model/
│   ├── __init__.py                    # Model registry (epintlm, pla_epi, dec5_2) & build_model()
│   ├── ema.py                         # Exponential Moving Average (ModelEMA)
│   ├── epintlm.py                     # Original EPINTLM baseline architecture
│   └── pla_epi.py                     # PLAEPI architecture, LocusGeometryEncoder & ranking loss
├── .gitignore
├── README.md
├── requirements.txt                   # Python dependencies
├── train.py                           # Leakage-free Split 2026 baseline training & 1:20 evaluation
└── train_pla_epi.py                   # PLA-EPI training & 1:20 evaluation pipeline
```

---

## Quick Start

### 1. Environment Setup

Python 3.9+ and PyTorch 2.0+ with CUDA are recommended.

```bash
git clone https://github.com/daoduyphat/Improve-EPINTLM.git
cd Improve-EPINTLM
pip install -r requirements.txt
```

### 2. Extract Leakage-Free 67-D Features

Generate the 7-D locus geometry and 60-D `500bp` intervening chromatin features (`CTCF`, `DNase`, `H3K27ac`, `H3K4me1`, `H3K4me3`):

```bash
python feature_extraction/extract_pla_epi_features.py --dataset_root ./dataset --epigen_root ./dataset/epigenetic_data --out_dir ./clean_locus_500bp_data
```

### 3. Train `PLA-EPI`

Train `PLA-EPI` on a TargetFinder cell line (e.g., `K562`) using Group-Aware Split 2026 and evaluate on the independent `1:20` test set:

```bash
python train_pla_epi.py --model pla_epi --cell K562 --locus_feat_dir ./clean_locus_500bp_data --epochs 40 --batch_size 16 --accum_steps 16 --fp16
```

### 4. Re-run `EPINTLM-fixed` Baseline on Split 2026

Reproduce the leakage-free `EPINTLM-fixed` baseline on Group-Aware Split 2026:

```bash
python train.py --cell K562 --model epintlm --epochs 40 --batch_size 16 --accum_steps 16 --fp16
```
