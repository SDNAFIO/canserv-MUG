"""Public API for `lib.features`.

This package provides:
- `FeatureDataset` for loading HDF5 slide feature bags
- `FeatureTransformPipeline` + `Normalize` + `PCAProjection` for preprocessing
- Feature extraction utilities and model registry
"""

from .dataset import FeatureDataset
from .transforms import FeatureTransformPipeline, Normalize, PCAProjection
from .models import get_model, MODEL_REGISTRY
from .extraction import feature_extraction_pipeline, compute_features, serialize_features

__all__ = [
    "FeatureDataset",
    "FeatureTransformPipeline",
    "Normalize",
    "PCAProjection",
    "get_model",
    "MODEL_REGISTRY",
    "feature_extraction_pipeline",
    "compute_features",
    "serialize_features",
]
