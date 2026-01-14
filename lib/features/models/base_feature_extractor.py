"""
Base class for feature extraction models.
"""

import abc
import torch
import torch.nn as nn
from typing import Union, Callable
from tensordict import TensorDict
from torchvision import transforms


class BaseFeatureExtractor(nn.Module, abc.ABC):
    """
    Abstract base class for feature extraction models.
    
    Subclasses must implement:
    - _init_model(): Initialize the model
    - forward(): Compute features from input images
    - transform property: Return the image transform for this model
    """
    
    def __init__(self):
        super().__init__()
        self._init_model()
        self.eval()
        # Default to CUDA when available, otherwise stay on CPU.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
    
    @abc.abstractmethod
    def _init_model(self) -> None:
        """Initialize the model architecture and load weights."""
        pass
    
    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> TensorDict:
        """
        Compute feature embeddings for input images.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            TensorDict containing the computed features
        """
        pass
    
    @property
    @abc.abstractmethod
    def transform(self) -> Callable:
        """Return the image transform for this model."""
        pass
    
    def __str__(self) -> str:
        return self.__class__.__name__
