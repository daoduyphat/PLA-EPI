"""
EPINTLM & EPI-Path Model Registry
=================================
Maintained Architectures:
- epintlm / v1 / baseline: Original Paper Baseline (PMC12908682)
- epi_path / epipath / epi-path: EPI-Path (Backbone + LocusGeometryEncoder + LocusGeoReadoutHead)
- dec5_2 / dec-5.2: LegNeXt-DEC5.2 Backbone
"""

from .ema import ModelEMA
from .epintlm import EPINTLM
from .epi_path import (
    EPIPath,
    LegNeXt_DEC5_2,
    SmoothAsymmetricHardNegRankingLoss,
    SmoothAsymmetricHardNegRankingLossDEC5_2,
    build_dec5_param_groups,
    build_epi_path_param_groups,
)

MODEL_REGISTRY = {
    "epintlm": EPINTLM,
    "v1": EPINTLM,
    "baseline": EPINTLM,
    "epi_path": EPIPath,
    "epipath": EPIPath,
    "epi-path": EPIPath,
    "dec5_2": LegNeXt_DEC5_2,
    "dec-5.2": LegNeXt_DEC5_2,
}


def build_model(model_name: str = "epi_path", **kwargs):
    key = model_name.lower().strip()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_name}' not found. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[key](**kwargs)


__all__ = [
    "EPINTLM",
    "EPIPath",
    "LegNeXt_DEC5_2",
    "SmoothAsymmetricHardNegRankingLoss",
    "SmoothAsymmetricHardNegRankingLossDEC5_2",
    "build_epi_path_param_groups",
    "build_dec5_param_groups",
    "ModelEMA",
    "MODEL_REGISTRY",
    "build_model",
]
