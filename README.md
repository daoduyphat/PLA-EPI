# Improve-EPINTLM (`EPINTLM` Audit & Fixes $\rightarrow$ `LegNeXt-DEC5.2`)

Enhancer–Promoter Interaction (EPI) prediction on the 6 TargetFinder human cell lines (`GM12878`, `HeLa-S3`, `HUVEC`, `IMR90`, `K562`, `NHEK`).

This repository maintains two standalone architectures:
1. **`v1` (`EPINTLM` / `EPINTLM-fixed`)**: Original baseline from PMC12908682 with our bug fixes and `1:20` leak-free evaluation.
2. **`dec5_2` (`LegNeXt_DEC5_2`)**: Redesigned lightweight architecture that cuts compute by **91.06%** (`32.2446` $\rightarrow$ `2.8827` GFLOPs) and trainable backbone+head parameters (`1,133,028` trainable / `11,621,348` total vs. `~19.21M` in `v1`).

---

## 1. Original `EPINTLM` Audit: Issues Found, Fixes Applied, and Post-Fix Results

Before redesigning the architecture, we audited the original paper's `EPINTLM` implementation (PMC12908682) and identified the following bugs and design flaws:

### Issues Found in Original `EPINTLM`
1. **`1:1` Test Evaluation vs. True `1:20` Biological Imbalance**: The original paper reported metrics on `1:1` balanced splits rather than the natural `1:20` imbalanced TargetFinder test sets, overstating precision/AUPR under realistic genomic screening ratios.
2. **20x Sliding-Window Sibling Leakage in Validation**: TargetFinder training pairs are augmented 20x via sliding windows; naive random splitting leaks near-identical shifted siblings between train and validation.
3. **Unknown Base (`N`) / `4096` Embedding Index Crash & AMP Instability** (`model/epintlm.py:29-32, 52-63, 72-73, 184-188`): Sequences containing `'N'` map outside the original `4096`-row embedding table (`0..4095`), and standard `BCELoss` under FP16 autocast can underflow/produce `NaN` without FP32 clamping.
4. **Trivial 1-Token Epigenetic Self-Attention** (`model/epintlm.py:93, 103, 136-137, 157`): The 55-D epigenetic vector is projected by `self.linear_layer = nn.Linear(55, 64)` into a single token (`torch.unsqueeze(gene_data, dim=0)`, `L=1`) and passed into `self.self_attn_gen(gene_data, gene_data, gene_data)`, where attention weights collapse trivially to `1.0` with no spatial bin structure.
5. **Massive Compute & Flattened MLP Over-parameterization** (`model/epintlm.py:79-90, 111-116, 159-166`): `enhancer_sequential` / `promoter_sequential` use `Conv1d(1280, 64, kernel_size=40)` (`32.2446` GFLOPs) followed by flattening `245 × 64 = 15,680` into `self.fc` (`Linear(15680, 128)`, `~2.0M` params in one layer), discarding 2D E–P geometry and wasting compute.
6. **Checkpoint Key Mismatch** (`model/epintlm.py:178-183`): Original author checkpoints used `l1GRU.` / `l2GRU.` keys instead of `gru1.` / `gru2.`.

### Fixes Applied (`EPINTLM-fixed`)
- Enforced **true `1:20` independent test evaluation** (`train.py:749`, `get_test_loader`) and **group-aware stratified train/val splitting** (`train.py:711`, `num_groups = total_samples // 20`) to isolate 20x-augmented siblings.
- Added **`4096 -> 4097` zero-padded null k-mer token** (`model/epintlm.py:29-32, 72-73, 184-188`) for `'N'` bases, **`l1GRU/l2GRU` key remapping** (`model/epintlm.py:178-183`), and **`BCELossSafe`** (`model/epintlm.py:52-63`, FP32 clamp `[1e-7, 1 - 1e-7]` with autocast disabled).
- Fixed **55-D epigenetic feature alignment** (`train.py:537`, `_upgrade_pt_dataset`) and **FASTA coordinate genomic-distance extraction** (`train.py:403`, `compute_genomic_distance`).

### Results After Fixing (`EPINTLM (Paper 1:1)` $\rightarrow$ `EPINTLM-fixed (1:20)`)

| Model | Setting | GM12878 | HeLa-S3 | HUVEC | IMR90 | K562 | NHEK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EPINTLM** (Paper) | 1:1 | 0.949 / 0.779 | 0.970 / 0.865 | 0.935 / 0.741 | 0.909 / 0.727 | 0.947 / 0.771 | 0.985 / 0.907 |
| **EPINTLM-fixed** (`v1`) | 1:20 | 0.9514 / 0.8084 | 0.9641 / 0.8516 | 0.9267 / 0.7549 | 0.9190 / 0.7517 | 0.9479 / 0.8154 | 0.9527 / 0.8654 |

Even under the much harder `1:20` imbalanced test setting, `EPINTLM-fixed` improved AUPR over the paper's `1:1` baseline on 4/6 cell lines (`GM12878 +2.94%`, `HUVEC +1.39%`, `IMR90 +2.47%`, `K562 +4.44%`), establishing an honest `1:20` baseline (`32.2446` GFLOPs).

---

## 2. `EPINTLM-fixed (V1)` $\rightarrow$ `LegNeXt-DEC5.2`: Differences & Why

To eliminate the remaining architectural bottlenecks of `v1` (32.24 GFLOPs cost, flattened 15,680-D head, collapsed 1-token epigenetics, and 1:1 vs. 1:20 training mismatch), we built `LegNeXt-DEC5.2`:

| Component | `EPINTLM-fixed (V1)` | `LegNeXt-DEC5.2` | Why We Changed It |
| :--- | :--- | :--- | :--- |
| **Foundation Adaptation** | Direct fine-tuning of static `4097 × 1280` 6-mer embeddings | **D-LoRA Adapters** (`rank=8, alpha=16`) + delayed unfreeze (`epoch=2`, `emb_lr_ratio=0.35`, `WD=0.0`) | Direct full-table updates on `10.49M` embedding weights overfit early on 20x-augmented sequences. Low-rank adapters preserve pretrained NT 6-mer geometry while allowing controlled domain adaptation. |
| **1D Sequence Stem** | Heavy `Conv1d(k=40)` + Attention (`32.24` GFLOPs) | **`InceptionWideStem1D_M5`** (kernels `7, 15, 31`) + `DualPoolingSE1D` + `DropPath1D` + compact 2-layer BiGRU (`64-D`) | Multi-scale depthwise convolutions capture short TF motifs and flanking context at **91.06% fewer FLOPs** (`2.8827` GFLOPs), with Squeeze-Excitation recalibrating informative motif channels. |
| **Epigenomic Encoding** | `Linear(55, 64)` $\rightarrow$ trivial 1-token self-attention | **`BalancedEpigenomicEncoder`** (6 enhancer bins + 5 promoter bins, 5 marks at 500bp resolution) | Fixes the collapsed 1-token `self_attn_gen` bug by preserving spatial `6E + 5P` chromatin bin structure across all 5 epigenetic marks. |
| **E–P Interaction Modeling** | Flattened `245 × 64` MLP (`Linear(15680, 128)`) | **2D Contact Map (`m_2d`)**: `Full-Rank-16 BAN` + `InceptionNeXt2DBlock` + `GeMPool2d` + `TopKContactGeometryEncoder2D` + `BoundedEnergyGatedFusion` | EPI is a pairwise 2D contact problem between enhancer and promoter sub-regions. Explicitly building a 2D contact tensor preserves spatial binding geometry (`Top-K` peaks + Log-RBF distances) instead of flattening 1D vectors. |
| **Epigenetic Readout Fusion** | Late 1-token concat | **`EpiCrossGate` + 352-D `SwiGLU` Highway** | Multi-head cross-attention queries the 2D contact representation against the 11 spatial epigenetic bins (`6E + 5P`), gating out sequence-only contacts that lack chromatin support. |
| **Strand Equivariance** | Single forward pass | **Dual-Pass Reverse-Complement (RC) Consensus** (`ReverseComplementEngine`) | DNA is double-stranded; averaging forward and reverse-complement passes enforces strand equivariance and reduces prediction variance (`~5.7654` GFLOPs at test time). |
| **Loss Function** | `BCELossSafe` | **`SmoothAsymmetricHardNegRankingLossDEC5_2`** (`hn_mod=0.25`, `lambda_rank=0.15`, `logit_reg=1e-4`) | Training uses `1:1` balanced pairs while test sets are **`1:20` imbalanced**, where AUPR is governed by false positives. Asymmetric hard-negative weighting + pairwise ranking directly penalizes high-scoring negatives and prevents logit explosion. |
| **Optimization & Stability** | `Adam` + `MultiStepLR` | **3-Group Parameter Partitioning** (`backbone_decay`, `fragile_no_decay`, `embedding_no_decay`) + `CosineAnnealing` + **`ModelEMA` (`0.999`)** + **Top-3 SWA** | Norms, gates, BAN projections, and embeddings destabilize under weight decay. Partitioning decay groups + EMA smoothing + BN-recalibrated Top-3 SWA stabilizes generalization across imbalanced test sets. |

---

## 3. Model Overview & Full 6-Cell Benchmark

| Model Key | Class | Total Params | Trainable Params | Single-Pass GFLOPs | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v1` (`epintlm`) | `EPINTLM` | ~19.21M | ~19.21M | 32.2446 | Fixed original baseline (`BCELossSafe`). |
| `dec5_2` | `LegNeXt_DEC5_2` | 11,621,348 | 1,133,028 | 2.8827 | Default production architecture (`EpiCrossGate`, `ModelEMA`, `SmoothAsymmetricHardNegRankingLossDEC5_2`). |

Metrics are reported as **AUROC / AUPR** on the independent `1:20` TargetFinder test sets:

| Model | Setting | GM12878 | HeLa-S3 | HUVEC | IMR90 | K562 | NHEK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EPINTLM** (Paper) | 1:1 | 0.949 / 0.779 | 0.970 / 0.865 | 0.935 / 0.741 | 0.909 / 0.727 | 0.947 / 0.771 | 0.985 / 0.907 |
| **EPINTLM-fixed** (`v1`) | 1:20 | 0.9514 / 0.8084 | 0.9641 / 0.8516 | 0.9267 / 0.7549 | 0.9190 / 0.7517 | 0.9479 / 0.8154 | 0.9527 / 0.8654 |
| **LegNeXt-DEC5.2** (`dec5_2`) | 1:20 | 0.9575 / 0.7974 | 0.9576 / 0.8462 | 0.9272 / 0.7374 | **0.9290** / **0.7679** | **0.9486** / **0.8194** | 0.9625 / **0.8769** |

---

## 4. Repository Structure

```text
Improve-EPINTLM/
├── train.py                          # Unified DDP training & evaluation pipeline
├── requirements.txt                  # Python dependencies
├── DEC5_2_SPEC.md                    # LegNeXt-DEC5.2 architecture & budget specification
├── model/
│   ├── __init__.py                   # Model registry (v1, dec5_2)
│   ├── epintlm.py                    # Original EPINTLM V1 baseline
│   ├── legnext_dec5_2.py             # LegNeXt-DEC5.2 standalone architecture & loss
│   └── ema.py                        # Online ModelEMA helper
└── feature_extraction/
    ├── __init__.py
    ├── genomic_features.py           # Epigenetic bin feature extraction
    ├── misc_utils.py                 # Sequence & dataset utilities
    └── seqgendataset.py              # TargetFinder dataset loader
```

---

## 5. Installation & Training

```bash
pip install -r requirements.txt
```

> **Note**: Datasets (`dataset/`, `data/`, `epigenetic_features/`) and pretrained 6-mer embeddings (`nucleotide_transformer_6_kmer_embedding.npy`) are excluded from this repository and must be placed locally in the project root (or passed via `--data_path` / `--epigenetic_dir`) before training.

Run distributed multi-GPU training with `torchrun` for `<CELL>` in `{GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK}` (replace `torchrun --nproc_per_node=2` with `python -u` for single-GPU training):

### LegNeXt-DEC5.2 (`dec5_2`, Default)

```bash
torchrun --nproc_per_node=2 train.py \
  --cell <CELL> \
  --model dec5_2 \
  --epochs 36 \
  --batch_size 32 \
  --accum_steps 4 \
  --fp16 \
  --lr 1e-3 \
  --fine_tune_lr 1e-4 \
  --unfreeze_epoch 2 \
  --weight_decay 1e-3 \
  --hn_mod 0.25 \
  --lambda_rank 0.15 \
  --logit_reg 1e-4 \
  --epigenetic_dir ./epigenetic_features \
  --output_dir ./outputs/<CELL>_DEC5_2_Outputs
```

### Original Baseline (`v1`)

```bash
python -u train.py \
  --cell <CELL> \
  --model v1 \
  --epochs 40 \
  --batch_size 32 \
  --accum_steps 4 \
  --fp16 \
  --lr 1e-3 \
  --fine_tune_lr 1e-4 \
  --unfreeze_epoch 2 \
  --weight_decay 1e-3 \
  --epigenetic_dir ./epigenetic_features \
  --output_dir ./outputs/<CELL>_V1_Outputs
```
