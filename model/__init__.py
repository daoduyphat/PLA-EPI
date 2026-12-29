"""
EPINTLM & PLA-EPI Model Registry
================================
Maintained Architectures:
- epintlm / v1 / baseline: Original Paper Baseline (PMC12908682)
- pla_epi / plaepi / pla-epi: PLA-EPI (Path- and Locus-Aware Enhancer-Promoter Interaction Network)
- dec5_2 / dec-5.2: PLA-EPI Sequence-Epigenomic Backbone (no 67-D locus branch)
"""

from .ema import ModelEMA
from .epintlm import EPINTLM
from .pla_epi import (
    ABLATION_MODES,
    PLAEPI,
    LegNeXt_DEC5_2,
    SmoothAsymmetricHardNegRankingLoss,
    SmoothAsymmetricHardNegRankingLossDEC5_2,
    apply_ablation_input_masks,
    build_dec5_param_groups,
    build_pla_epi,
    build_pla_epi_param_groups,
    get_ablation_model_kwargs,
)

MODEL_REGISTRY = {
    "epintlm": EPINTLM,
    "v1": EPINTLM,
    "baseline": EPINTLM,
    "pla_epi": PLAEPI,
    "plaepi": PLAEPI,
    "pla-epi": PLAEPI,
    "dec5_2": LegNeXt_DEC5_2,
    "dec-5.2": LegNeXt_DEC5_2,
}


def build_model(model_name: str = "pla_epi", **kwargs):
    key = model_name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[key](**kwargs)


__all__ = [
    "ABLATION_MODES",
    "EPINTLM",
    "PLAEPI",
    "LegNeXt_DEC5_2",
    "SmoothAsymmetricHardNegRankingLoss",
    "SmoothAsymmetricHardNegRankingLossDEC5_2",
    "apply_ablation_input_masks",
    "build_pla_epi",
    "build_pla_epi_param_groups",
    "build_dec5_param_groups",
    "get_ablation_model_kwargs",
    "ModelEMA",
    "MODEL_REGISTRY",
    "build_model",
]
