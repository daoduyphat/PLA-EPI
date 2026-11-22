# EPINTLM: Enhancer–Promoter Interaction Prediction

Deep learning architectures for **Enhancer–Promoter Interaction (EPI)** prediction on the 6-cell-line TargetFinder benchmark (**GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK**), combining **Nucleotide Transformer 6-mer sequence embeddings** with **ChIP-seq / DNase-seq epigenomic signals**.

This repository maintains two clean, reproducible architectures:
- **EPINTLM (`v1`)**: Faithful PyTorch reproduction of the original EPINTLM baseline (`model/epintlm.py`).
- **LegNeXt-DEC5.2 (`dec5_2`)**: Production lightweight architecture (`1,133,028` trainable parameters; `11,621,348` total parameters including frozen/adapter embeddings; `2.8827 GFLOPs`) trained with `SmoothAsymmetricHardNegRankingLossDEC5_2` and online `ModelEMA` (`model/legnext_dec5_2.py`, `model/ema.py`).

---

## 1. Verified 6-Cell Benchmark (1:20 Imbalanced Test Set)

All metrics below are evaluated on the independent **1:20 imbalanced test set** across all 6 TargetFinder cell lines (AUROC / AUPR):

| Cell Line | Paper Target (AUROC / AUPR) | EPINTLM `v1` (AUROC / AUPR) | LegNeXt-DEC5.2 (AUROC / AUPR) | Selected Epoch (Cand.) |
| :--- | :---: | :---: | :---: | :---: |
| **GM12878** | 0.9490 / 0.7790 | 0.9514 / **0.8084** | **0.9562** / 0.8049 | Ep 10 (`raw`) |
| **HeLa-S3** | **0.9700 / 0.8650** | 0.9641 / 0.8516 | 0.9576 / 0.8462 | Ep 12 (`raw`) |
| **HUVEC** | **0.9350** / 0.7410 | 0.9267 / **0.7549** | 0.9272 / 0.7374 | Ep 5 (`raw`) |
| **IMR90** | 0.9090 / 0.7270 | 0.9190 / 0.7517 | **0.9290 / 0.7679** | Ep 12 (`ema`) |
| **K562** | 0.9470 / 0.7710 | 0.9479 / 0.8154 | **0.9486 / 0.8194** | Ep 8 (`ema`) |
| **NHEK** | **0.9850 / 0.9070** | 0.9527 / 0.8654 | 0.9625 / 0.8769 | Ep 16 (`raw`) |
| **6-Cell Mean** | **0.9492** / 0.7983 | 0.9436 / 0.8079 | 0.9468 / **0.8088** | — |

> **Notes:**
> - Selection follows validation-selected checkpoints (`raw` or `ema`) logged during 36-epoch runs with effective batch size `256` and AMP FP16.
> - On **IMR90** and **K562**, `LegNeXt-DEC5.2` outperforms both the original paper targets and `v1` on both AUROC and AUPR.

---

## 2. Repository Structure

```text
EPINTLM/
├── feature_extraction/
│   ├── __init__.py
│   ├── genomic_features.py     # ChIP-seq / DNase-seq bin feature extraction
│   ├── misc_utils.py           # Shared preprocessing utilities
│   └── seqgendataset.py        # 6-mer DNA tokenization & SeqGenDataset builder
├── fig/
│   ├── EPINTLM-BASE.png        # EPINTLM baseline architecture diagram
│   └── legnex.png              # LegNeXt architecture diagram
├── model/
│   ├── __init__.py             # Model registry (v1, dec5_2) & build_model()
│   ├── ema.py                  # Exponential Moving Average (ModelEMA)
│   ├── epintlm.py              # EPINTLM v1 baseline architecture
│   └── legnext_dec5_2.py       # LegNeXt-DEC5.2 & SmoothAsymmetricHardNegRankingLossDEC5_2
├── .gitignore
├── README.md
├── requirements.txt
└── train.py                    # Single-GPU & Multi-GPU DDP training + 1:20 evaluation
```

Key entry points:
- [train.py](train.py): Unified training, validation, checkpointing, and 1:20 test evaluation pipeline.
- [model/__init__.py](model/__init__.py): Clean model registry exposing `v1` and `dec5_2`.
- [model/epintlm.py](model/epintlm.py): `EPINTLM` baseline model.
- [model/legnext_dec5_2.py](model/legnext_dec5_2.py): `LegNeXt_DEC5_2` model and `SmoothAsymmetricHardNegRankingLossDEC5_2`.
- [model/ema.py](model/ema.py): `ModelEMA` wrapper.
- [feature_extraction/seqgendataset.py](feature_extraction/seqgendataset.py): Dataset tokenization and `.pt` serialization.
- [requirements.txt](requirements.txt): Python dependencies.

---

## 3. Environment Setup

Python 3.9+ and PyTorch 2.0+ with CUDA are recommended.

```bash
git clone https://github.com/<your-org>/EPINTLM.git
cd EPINTLM
pip install -r requirements.txt
```

---

## 4. Data Preparation

1. **Nucleotide Transformer 6-mer Embeddings**: Place `nucleotide_transformer_6_kmer_embedding.npy` in the repository root (or inside `dataset/`).
2. **Preprocessed Cell-Line Datasets**: Prepare `.pt` datasets and epigenomic feature folders under `dataset/` (or pass explicit paths via `--data_path` and `--epigenetic_dir`).
   - To generate a `.pt` dataset from raw FASTA, BED, and BigWig/epigenomic tracks, adapt [feature_extraction/seqgendataset.py](feature_extraction/seqgendataset.py) and [feature_extraction/genomic_features.py](feature_extraction/genomic_features.py).

---

## 5. Training & Evaluation

[train.py](train.py) runs 1:1 validation per epoch and evaluates the selected checkpoint on the 1:20 imbalanced test set with reverse-complement (`use_rc=True`) scoring.

### Single-GPU Training

Train **LegNeXt-DEC5.2 (`dec5_2`)**:
```bash
python train.py \
  --cell GM12878 \
  --model dec5_2 \
  --epochs 36 \
  --batch_size 32 \
  --accum_steps 8 \
  --data_path dataset/GM12878/GM12878_dataset.pt \
  --epigenetic_dir dataset/epigenetic_features \
  --output_dir outputs/GM12878_dec5_2
```

Train **EPINTLM Baseline (`v1`)**:
```bash
python train.py \
  --cell GM12878 \
  --model v1 \
  --epochs 40 \
  --batch_size 32 \
  --accum_steps 8 \
  --data_path dataset/GM12878/GM12878_dataset.pt \
  --epigenetic_dir dataset/epigenetic_features \
  --output_dir outputs/GM12878_v1
```

### Multi-GPU DDP Training (`torchrun`)

Example on 2 GPUs (`batch_size=32`, `accum_steps=4` -> effective batch size `256`):
```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --cell IMR90 \
  --model dec5_2 \
  --epochs 36 \
  --batch_size 32 \
  --accum_steps 4 \
  --data_path dataset/IMR90/IMR90_dataset.pt \
  --epigenetic_dir dataset/epigenetic_features \
  --output_dir outputs/IMR90_dec5_2
```

### Resume Training

```bash
python train.py \
  --cell GM12878 \
  --model dec5_2 \
  --resume outputs/GM12878_dec5_2/latest_checkpoint.pt \
  --output_dir outputs/GM12878_dec5_2
```
