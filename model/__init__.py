"""
EPINTLM Model Registry
======================
Maintained Architectures:
- epintlm / v1 / baseline: Original Paper Baseline (PMC12908682)
- dec5_2 / dec-5.2 / legnext_dec5_2 / m5_2 / legnext_m5_2: Phase DEC-5.2 LegNeXt-DEC5.2 (Production)
"""

from .ema import ModelEMA
from .epintlm import EPINTLM
from .legnext_dec5_2 import (
    LegNeXt_DEC5_2,
    SmoothAsymmetricHardNegRankingLossDEC5_2,
    build_dec5_param_groups,
)

MODEL_REGISTRY = {
    "epintlm": EPINTLM,
    "v1": EPINTLM,
    "baseline": EPINTLM,
    "dec5_2": LegNeXt_DEC5_2,
    "dec-5.2": LegNeXt_DEC5_2,
    "legnext_dec5_2": LegNeXt_DEC5_2,
    "m5_2": LegNeXt_DEC5_2,
    "legnext_m5_2": LegNeXt_DEC5_2,
}


def build_model(model_name: str = "dec5_2", **kwargs):
    key = model_name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[key](**kwargs)


__all__ = [
    "EPINTLM",
    "LegNeXt_DEC5_2",
    "SmoothAsymmetricHardNegRankingLossDEC5_2",
    "build_dec5_param_groups",
    "ModelEMA",
    "MODEL_REGISTRY",
    "build_model",
]
