"""
UNI2 feature extractor model.
"""

import torch
from tensordict import TensorDict
from torchvision import transforms

from .base_feature_extractor import BaseFeatureExtractor


class Uni2Model(BaseFeatureExtractor):
    """
    UNI2 feature extractor from Mahmood Lab.
    
    - Model: ViT-H/14 (632M parameters)
    - Output dimension: 1536
    - Input: 224x224 RGB images
    
    Note: Requires HuggingFace authentication for model access.
    """
    
    def _init_model(self) -> None:
        import timm
        
        self.model = timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True
        )
        
    def forward(self, x: torch.Tensor) -> TensorDict:
        """
        Extract features using UNI2.
        
        Args:
            x: Input tensor of shape (B, C, H, W), ImageNet normalized
            
        Returns:
            TensorDict with 'feats' key containing CLS token embeddings
        """
        output = self.model(x)
        
        return TensorDict({'feats': output}, batch_size=[x.shape[0]])
    
    @property
    def transform(self):
        """
        Transform for UNI2: PIL Image -> normalized tensor.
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
        return "Uni2Model"
