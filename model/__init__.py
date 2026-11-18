"""
EPINTLM Model Registry
======================
Maintained Architectures:
- v1 / base / original / epintlm: Original Paper Baseline (PMC12908682)
- dec5_2 / dec-5.2 / legnext_dec5_2 / m5_2 / legnext_m5_2: LegNeXt-DEC5.2 (EpiCrossGate)
"""

from .epintlm import EPINTLM, ImprovedAttention, BCELossSafe
from .legnext_dec5_2 import (
    LegNeXt_DEC5_2,
    SmoothAsymmetricHardNegRankingLossDEC5_2,
    build_legnext_dec5_2,
)
from .ema import ModelEMA

MODEL_REGISTRY = {
    "v1": EPINTLM,
    "dec5_2": LegNeXt_DEC5_2,
}

ALIAS_MAP = {
    "v1": "v1",
    "base": "v1",
    "original": "v1",
    "epintlm": "v1",
    "dec5_2": "dec5_2",
    "dec-5.2": "dec5_2",
    "legnext_dec5_2": "dec5_2",
    "m5_2": "dec5_2",
    "legnext_m5_2": "dec5_2",
}


def resolve_model_name(model_name: str = "dec5_2") -> str:
    """Resolve CLI/user model alias to canonical registry key ('v1' or 'dec5_2')."""
    key = model_name.lower().strip()
    return ALIAS_MAP.get(key, key)


def build_model(model_name: str = "dec5_2", **kwargs):
    """Instantiate a registered model by name or alias."""
    resolved = resolve_model_name(model_name)
    if resolved not in MODEL_REGISTRY:
        raise ValueError(
            f"Model '{model_name}' not found. Available: {list(ALIAS_MAP.keys())}"
        )
    return MODEL_REGISTRY[resolved](**kwargs)


__all__ = [
    "EPINTLM",
    "ImprovedAttention",
    "BCELossSafe",
    "LegNeXt_DEC5_2",
    "build_legnext_dec5_2",
    "SmoothAsymmetricHardNegRankingLossDEC5_2",
    "ModelEMA",
    "MODEL_REGISTRY",
    "ALIAS_MAP",
    "resolve_model_name",
    "build_model",
]
