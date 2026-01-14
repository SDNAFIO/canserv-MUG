"""
Image utility functions for the feature extraction pipeline.
"""

import numpy as np
from PIL import Image


def pil_to_np(patch_PIL: Image.Image) -> np.ndarray:
    """
    Convert a PIL Image to a normalized numpy array.
    
    Args:
        patch_PIL: PIL Image to convert
        
    Returns:
        Normalized numpy array with shape (C, H, W) and values in range [-1, 1]
    """
    patch_PIL = patch_PIL.convert('RGB')
    patch_np = np.array(patch_PIL).astype(np.float32) / 127.5 - 1
    patch_np = np.transpose(patch_np, [2, 0, 1])
    return patch_np


def get_dims_for_square_resize(W: int, H: int, X: int) -> tuple:
    """
    Calculate new dimensions for resizing while maintaining aspect ratio.
    
    Args:
        W: Original width
        H: Original height
        X: Target size for the larger dimension
        
    Returns:
        Tuple of (new_width, new_height)
    """
    if W > H:
        new_height = int(X * (H / W))
        new_width = X
    else:
        new_width = int(X * (W / H))
        new_height = X

    return new_width, new_height
