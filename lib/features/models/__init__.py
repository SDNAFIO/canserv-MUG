# Feature extraction models
from .base_feature_extractor import BaseFeatureExtractor
from .virchow2 import Virchow2Model
from .uni2 import Uni2Model
from .gigapath import GigapathModel

MODEL_REGISTRY = {
    'virchow2': Virchow2Model,
    'uni2': Uni2Model,
    'gigapath': GigapathModel,
}


def get_model(model_name: str) -> BaseFeatureExtractor:
    """
    Get a feature extraction model by name.
    
    Args:
        model_name: Name of the model (virchow2, uni2, gigapath)
        
    Returns:
        Instantiated feature extraction model
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name]()


__all__ = [
    'BaseFeatureExtractor',
    'Virchow2Model',
    'Uni2Model',
    'GigapathModel',
    'get_model',
    'MODEL_REGISTRY',
]
