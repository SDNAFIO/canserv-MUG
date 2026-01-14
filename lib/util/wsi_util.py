"""
WSI utility functions for the feature extraction pipeline.
"""

import numpy as np
import cv2
from typing import Optional, List

from .image_util import get_dims_for_square_resize


def get_level_downsamples(wsi) -> list:
    """
    Get the downsample factors for each level of a WSI.
    
    Args:
        wsi: OpenSlide WSI object
        
    Returns:
        List of (x_downsample, y_downsample) tuples for each level
    """
    level_downsamples = []
    dim_0 = wsi.level_dimensions[0]

    for downsample, dim in zip(wsi.level_downsamples, wsi.level_dimensions):
        estimated_downsample = (dim_0[0] / float(dim[0]), dim_0[1] / float(dim[1]))
        level_downsamples.append(estimated_downsample)

    return level_downsamples


def get_mpp_from_openslide_properties(properties: dict) -> float:
    """
    Extract microns per pixel (MPP) from openslide properties.
    
    Args:
        properties: Dictionary containing openslide properties

    Returns:
        Microns per pixel (MPP) value
        
    Raises:
        ValueError: If no MPP found in slide properties
    """
    if 'tiff.XResolution' in properties:
        x_res = float(properties['tiff.XResolution'])
        assert properties['tiff.ResolutionUnit'].lower() == 'centimeter'
        return (1 / x_res) * 1e4
    elif 'openslide.mpp-x' in properties:
        return float(properties['openslide.mpp-x'])
    elif 'tiffslide.mpp-x' in properties:
        return float(properties['tiffslide.mpp-x'])
    else:
        raise ValueError('No mpp found in slide properties')


def get_thumbnail(wsi, thumbnail_size: int, overlay_tissue_mask: bool = False,
                 tissue_overlay_alpha: int = 128) -> np.ndarray:
    """
    Generate a thumbnail image of the WSI at a specified size.
    
    Args:
        wsi: The WSI object
        thumbnail_size: Target size for the thumbnail
        overlay_tissue_mask: Whether to overlay tissue mask on the thumbnail
        tissue_overlay_alpha: Transparency level for tissue mask overlay (0-255)
        
    Returns:
        Thumbnail image as numpy array
    """
    # Calculate downsample based on whole slide dimensions
    thumbnail_downsample = np.max(wsi.level_dim[0]) / thumbnail_size
    target_level = wsi.wsi.get_best_level_for_downsample(thumbnail_downsample)
    
    # Read entire slide at target level
    size = wsi.level_dim[target_level]
    
    # Read the region
    thumb_img = wsi.wsi.read_region((0, 0), target_level, size)
    thumb_img = np.array(thumb_img)[:, :, :3]  # Remove alpha channel
    
    new_w, new_h = get_dims_for_square_resize(thumb_img.shape[1], thumb_img.shape[0], thumbnail_size)
    thumb_img = cv2.resize(thumb_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Apply tissue overlay
    if overlay_tissue_mask and hasattr(wsi, 'tissue_mask') and wsi.tissue_mask is not None:
        tissue_mask_rgb = wsi.tissue_mask.rasterize_mask(
            size=(new_w, new_h), 
            downsample=thumbnail_downsample,
            to_rgb=True
        )
        
        if np.any(tissue_mask_rgb):
            alpha_mask = np.any(tissue_mask_rgb > 0, axis=2).astype(np.float32)
            alpha_mask = np.stack([alpha_mask] * 3, axis=2) * (tissue_overlay_alpha / 255.0)
            thumb_img = thumb_img * (1 - alpha_mask) + tissue_mask_rgb * alpha_mask
            thumb_img = thumb_img.astype(np.uint8)

    return thumb_img


def get_true_mpp(patch_size_at_level: tuple, patch_size_orig_resolution: float,
                 img_size: int, wsi_mpp: float) -> float:
    """
    Calculate the actual microns-per-pixel (MPP) value for a patch after transformations.
    
    Args:
        patch_size_at_level: Size of the patch at the level it was read from
        patch_size_orig_resolution: Size of the patch in WSI coordinates
        img_size: Final output image size after resizing
        wsi_mpp: Base microns-per-pixel value of the WSI
        
    Returns:
        The true MPP value for the patch after all transformations
    """
    true_downsample_factor = (patch_size_orig_resolution / patch_size_at_level[0]) * (
            patch_size_at_level[0] / img_size)
    return wsi_mpp * true_downsample_factor
