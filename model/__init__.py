"""
EPINTLM Model Registry
======================
Maintained Architectures:
- v1 / base / original / epintlm: Original Paper Baseline (PMC12908682)
- dec5_1 / dec-5.1 / legnext_dec5_1 / m5_1 / legnext_m5_1: Phase DEC-5.1 LegNeXt-DEC5.1
- dec5_2 / dec-5.2 / legnext_dec5_2 / m5_2 / legnext_m5_2: Phase DEC-5.2 LegNeXt-DEC5.2 (Production)
- dec5_2_2 / dec-5.2.2 / legnext_dec5_2_2 / m5_2_2 / legnext_m5_2_2: Phase DEC-5.2.2 LegNeXt-DEC5.2.2 (Gold)
"""
from .epintlm import EPINTLM, ImprovedAttention, BCELossSafe
from .legnext_dec5_1 import LegNeXt_DEC5_1, SmoothAsymmetricHardNegRankingLossDEC5_1, build_legnext_dec5_1
from .legnext_dec5_2 import LegNeXt_DEC5_2, SmoothAsymmetricHardNegRankingLossDEC5_2, build_legnext_dec5_2
from .legnext_dec5_2_2 import LegNeXt_DEC5_2_2, SmoothAsymmetricHardNegRankingLossDEC5_2_2, build_legnext_dec5_2_2
from .ema import ModelEMA

MODEL_REGISTRY = {
    "v1": EPINTLM,
    "base": EPINTLM,
    "original": EPINTLM,
    "epintlm": EPINTLM,
    "dec5_1": LegNeXt_DEC5_1,
    "dec-5.1": LegNeXt_DEC5_1,
    "legnext_dec5_1": LegNeXt_DEC5_1,
    "m5_1": LegNeXt_DEC5_1,
    "legnext_m5_1": LegNeXt_DEC5_1,
    "dec5_2": LegNeXt_DEC5_2,
    "dec-5.2": LegNeXt_DEC5_2,
    "legnext_dec5_2": LegNeXt_DEC5_2,
    "m5_2": LegNeXt_DEC5_2,
    "legnext_m5_2": LegNeXt_DEC5_2,
    "dec5_2_2": LegNeXt_DEC5_2_2,
    "dec-5.2.2": LegNeXt_DEC5_2_2,
    "legnext_dec5_2_2": LegNeXt_DEC5_2_2,
    "m5_2_2": LegNeXt_DEC5_2_2,
    "legnext_m5_2_2": LegNeXt_DEC5_2_2,
}


def build_model(model_name: str = "dec5_2", **kwargs):
    key = model_name.lower().strip()
    alias_map = {
        "v1": "v1",
        "base": "v1",
        "original": "v1",
        "epintlm": "v1",
        "dec5_1": "dec5_1",
        "dec-5.1": "dec5_1",
        "legnext_dec5_1": "dec5_1",
        "m5_1": "dec5_1",
        "legnext_m5_1": "dec5_1",
        "dec5_2": "dec5_2",
        "dec-5.2": "dec5_2",
        "legnext_dec5_2": "dec5_2",
        "m5_2": "dec5_2",
        "legnext_m5_2": "dec5_2",
        "dec5_2_2": "dec5_2_2",
        "dec-5.2.2": "dec5_2_2",
        "legnext_dec5_2_2": "dec5_2_2",
        "m5_2_2": "dec5_2_2",
        "legnext_m5_2_2": "dec5_2_2",
    }
    resolved = alias_map.get(key, key)
    if resolved not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[resolved](**kwargs)


__all__ = [
    "EPINTLM",
    "ImprovedAttention",
    "BCELossSafe",
    "LegNeXt_DEC5_1",
    "build_legnext_dec5_1",
    "SmoothAsymmetricHardNegRankingLossDEC5_1",
    "LegNeXt_DEC5_2",
    "build_legnext_dec5_2",
    "SmoothAsymmetricHardNegRankingLossDEC5_2",
    "LegNeXt_DEC5_2_2",
    "build_legnext_dec5_2_2",
    "SmoothAsymmetricHardNegRankingLossDEC5_2_2",
    "ModelEMA",
    "MODEL_REGISTRY",
    "build_model",
]
