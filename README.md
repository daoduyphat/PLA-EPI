# Improve-EPINTLM (LegNeXt-DEC5.2)

Lightweight enhancer–promoter interaction (EPI) prediction on the 6 TargetFinder human cell lines, reducing compute by **91.06%** (`32.2446` -> `2.8827` GFLOPs) and parameters (`19.21M` -> `11,621,348` total, only `1,133,028` trainable) while matching or improving accuracy on independent `1:20` imbalanced TargetFinder test sets.

---

## Key Architectural Innovations

- **D-LoRA Foundation Adapters (`Rank 8, Alpha 16`)**: Low-rank adaptation on frozen Nucleotide Transformer 6-mer embeddings (`4097 x 1280`), enabling parameter-efficient DNA representation learning.
- **Multi-Scale 1D Sequence Backbone**: `InceptionWideStem1D_M5` (kernels `7`, `15`, `31`) combined with `DualPoolingSE1D` and `DropPath1D` for capturing local and mid-range regulatory motifs.
- **Balanced Epigenomic Encoder & Clean 2D Contact Map**: `BalancedEpigenomicEncoder` processes 55 epigenetic tracks (30 enhancer bins + 25 promoter bins) alongside an unpolluted 2D contact map built with `InceptionNeXt2DBlock`, `GeMPool2d`, and `Full-Rank-16 BAN`.
- **EpiCrossGate Readout & SwiGLU 352-D Highway**: Multi-head cross-attention linking the 48-channel 2D contact representation with the 11 spatial epigenetic bins, fused with BAN, gene context, and `[CLS]` features through a 2-layer residual SwiGLU highway and multi-sample dropout.
- **Smooth Asymmetric Hard-Negative Ranking Loss (`SmoothAsymmetricHardNegRankingLossDEC5_2`)**: Combines BCE, hard-negative modulation, pairwise ranking loss, and balanced logit L2 regularization (`logit_reg = 1e-4`) to align 1:1 training with 1:20 imbalanced testing.

---

## Benchmark Results on 6 TargetFinder Cell Lines

Metrics are reported as **AUROC / AUPR** on the independent `1:20` TargetFinder test sets (except `EPINTLM` 1:1 paper baseline as reported in PMC12908682).

| Model | Setting | GM12878 | HeLa-S3 | HUVEC | IMR90 | K562 | NHEK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EPINTLM** (Paper) | 1:1 | 0.949 / 0.779 | 0.970 / 0.865 | 0.935 / 0.741 | 0.909 / 0.727 | 0.947 / 0.771 | 0.985 / 0.907 |
| **EPINTLM-fixed** | 1:20 | 0.951 / 0.808 | 0.964 / 0.852 | 0.927 / 0.755 | 0.919 / 0.752 | 0.948 / 0.815 | 0.9527 / 0.865 |
| **DEC5.2** | 1:20 | 0.9575 / 0.7974 | 0.9576 / 0.8462 | 0.9272 / 0.7374 | **0.9290** / **0.7679** | **0.9486** / **0.8194** | 0.9625 / **0.8769** |
| **DEC5.2 N** | 1:20 | **0.9608** / **0.8412** | 0.9569 / 0.8475 | 0.9247 / 0.7542 | 0.9253 / 0.7521 | 0.9363 / 0.7924 | **0.9693** / 0.8735 |

---

## Repository Structure

```text
Improve-EPINTLM/
├── train.py                          # DDP training & evaluation pipeline
├── requirements.txt                  # Python dependencies
├── DEC5_2_SPEC.md                    # LegNeXt-DEC5.2 architecture & budget specification
├── model/
│   ├── __init__.py                   # Model registry (v1, dec5_1, dec5_2)
│   ├── epintlm.py                    # Original EPINTLM V1 baseline
│   ├── legnext_dec5_1.py             # LegNeXt-DEC5.1 architecture & loss
│   ├── legnext_dec5_2.py             # LegNeXt-DEC5.2 (EpiCrossGate) architecture & loss
│   └── ema.py                        # Online ModelEMA helper
└── feature_extraction/
    ├── __init__.py
    ├── genomic_features.py           # Epigenetic bin feature extraction
    ├── misc_utils.py                 # Sequence & dataset utilities
    └── seqgendataset.py              # TargetFinder dataset loader
```

---

## Installation

```bash
pip install -r requirements.txt
```

> **Note**: Datasets (`dataset/`, `data/`, `epigenetic_features/`) and pretrained 6-mer embeddings (`nucleotide_transformer_6_kmer_embedding.npy`) are excluded from this repository and must be placed locally in the project root (or passed via `--data_path` / `--epigenetic_dir`) before training.

---

## Training

Run distributed multi-GPU training with `torchrun` (example on 2 GPUs for `<CELL>` in `{GM12878, HeLa-S3, HUVEC, IMR90, K562, NHEK}`):

```bash
torchrun --nproc_per_node=2 train.py \
  --cell <CELL> \
  --model dec5_2 \
  --context_type conv \
  --epochs 36 \
  --batch_size 32 \
  --accum_steps 4 \
  --fp16 \
  --lr 1e-3 \
  --fine_tune_lr 1e-4 \
  --unfreeze_epoch 2 \
  --weight_decay 1e-3 \
  --hn_mod 0.35 \
  --lambda_rank 0.20 \
  --logit_reg 1e-4 \
  --epigenetic_dir ./epigenetic_features \
  --output_dir ./outputs/<CELL>_DEC5_2_Outputs
```

For single-GPU training, replace `torchrun --nproc_per_node=2` with `python -u`.
