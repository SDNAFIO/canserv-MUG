"""
Virchow2 feature extractor model.
"""

import torch
import numpy as np
import timm
from tensordict import TensorDict
from torchvision import transforms
from PIL import Image

from .base_feature_extractor import BaseFeatureExtractor


class Virchow2Model(BaseFeatureExtractor):
    """
    Virchow2 feature extractor from Paige AI.
    
    - Model: ViT-H/14 (632M parameters)
    - Output dimension: 2560 (1280 class token + 1280 mean patch tokens)
    - Input: 224x224 RGB images
    """
    
    def _init_model(self) -> None:
        self.model = timm.create_model(
            "hf-hub:paige-ai/Virchow2",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=torch.nn.SiLU
        )
        
    def forward(self, x: torch.Tensor) -> TensorDict:
        """
        Extract features using Virchow2.
        
        Args:
            x: Input tensor of shape (B, C, H, W), ImageNet normalized
            
        Returns:
            TensorDict with 'feats' key containing concatenated CLS and mean patch tokens
        """
        output = self.model(x)
        class_token = output[:, 0]
        patch_tokens = output[:, 5:]  # Skip register tokens
        embeddings = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
        
        return TensorDict({'feats': embeddings}, batch_size=[x.shape[0]])
    
    @property
    def transform(self):
        """
        Transform for Virchow2: PIL Image -> normalized tensor.
        Uses ImageNet normalization.
        """
        return transforms.Compose([
            transforms.ToTensor(),  # PIL -> [0, 1] tensor
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    
    def __str__(self) -> str:
        return "Virchow2Model"
