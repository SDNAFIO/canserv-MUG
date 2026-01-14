"""
Feature extraction pipeline for Whole Slide Images.

This module provides a complete pipeline for extracting tile-level features from WSIs:
1. Load WSI with tissue masking
2. Generate patch grid on tissue regions
3. Extract features using foundation models
4. Save features to HDF5 format

Usage:
    python -m lib.features.extraction.extract_features \\
        --wsi_path /path/to/slide.svs \\
        --output_dir /path/to/output \\
        --model virchow2

"""

import os
import argparse
import torch
import h5py
import logging
import numpy as np

from pathlib import Path
from tqdm import tqdm
from tensordict import TensorDict

from ..models import get_model
from ...data.wsi import WSI
from ...data.masking.simple_tissue_mask import SimpleTissueMask
from ...data.patch_sampler.patch_grid import PatchGrid
from ...util.console_logger import data_logger, TqdmToLogger, COLORS

log = logging.getLogger(__name__)


@torch.no_grad()
def compute_features(wsi: WSI, model, batch_size: int = 256, num_workers: int = 12) -> TensorDict:
    """
    Compute feature embeddings for a whole slide image.
    
    Args:
        wsi: A loaded WSI object with patch sampler
        model: The feature extractor model
        batch_size: Batch size for feature extraction
        num_workers: Number of dataloader workers
        
    Returns:
        TensorDict containing the computed features
    """
    assert wsi.is_loaded, 'WSI must be loaded before computing features'
    
    # Set the model's transform on the patch sampler
    wsi.patch_sampler.output_transform = model.transform
    
    dataloader = torch.utils.data.DataLoader(
        wsi,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    model.eval()
    device = getattr(model, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    all_results = []
    for batch in tqdm(dataloader, file=TqdmToLogger(data_logger), desc='Computing features'):
        imgs = batch["img"]
        if isinstance(imgs, torch.Tensor):
            imgs = imgs.to(device=device, non_blocking=True)
        result_dict = model(imgs)
        all_results.append(result_dict.cpu())
    
    # Concatenate TensorDicts along batch dimension
    return torch.cat(all_results, dim=0)


def serialize_features(
    features_dict: TensorDict,
    wsi_id: str,
    patch_grid: PatchGrid,
    output_path: str,
    model_name: str
):
    """
    Save features and metadata to an HDF5 file.
    
    Args:
        features_dict: Dictionary of features (TensorDict)
        wsi_id: WSI id used to compute the features
        patch_grid: PatchGrid object used to compute the features
        output_path: Path where the H5 file will be saved
        model_name: Name of the feature extractor model
    """
    assert features_dict.batch_size[0] == len(patch_grid.patch_coords), \
        f"Number of features ({features_dict.batch_size[0]}) does not match number of patches ({len(patch_grid.patch_coords)})"

    with h5py.File(output_path, 'w') as f:
        # Feature metadata
        f.attrs['wsi_id'] = wsi_id
        f.attrs['feature_extractor'] = model_name

        # Patch Grid
        patch_grid.serialize(f, 'patch_grid')
        
        # Features
        data_group = f.create_group('data')
        
        for key, value in features_dict.items():
            if value.shape[0] >= 512:
                chunks = (512, value.shape[1])
            else:
                chunks = (value.shape[0], value.shape[1])
                
            data_group.create_dataset(key, data=value.cpu().numpy(), chunks=chunks)
            
            # Store statistics
            data_group.attrs[f'{key}_mean'] = value.mean(0).cpu().numpy()
            data_group.attrs[f'{key}_std'] = value.std(0).cpu().numpy()

    data_logger.info(f'Saved features to {COLORS["bold_black"]}{output_path}{COLORS["reset"]}')


def feature_extraction_pipeline(
    wsi_path: str,
    wsi_id: str,
    output_dir: str,
    model_name: str = 'virchow2',
    patch_size: int = 224,
    patch_mpp: float = 0.5,
    overlap_ratio: float = 0.0,
    batch_size: int = 256,
    num_workers: int = 12
) -> str:
    """
    End-to-end pipeline for computing and saving features from a WSI.
    
    Args:
        wsi_path: Path to the WSI file
        wsi_id: Unique identifier for the slide
        output_dir: Directory to save the output H5 file
        model_name: Name of the feature extractor model (virchow2, uni2, gigapath)
        patch_size: Size of patches in pixels
        patch_mpp: Target microns-per-pixel for patches
        overlap_ratio: Overlap ratio between patches
        batch_size: Batch size for feature extraction
        num_workers: Number of dataloader workers
        
    Returns:
        Path to the output H5 file
    """
    data_logger.info('Loading feature extraction model...')
    model = get_model(model_name)
    
    data_logger.info(f'Loading WSI: {wsi_path}')
    wsi = WSI(
        path=wsi_path,
        id=wsi_id,
        tissue_mask_class=SimpleTissueMask,
        patch_sampler_class=PatchGrid,
        patch_sampler_kwargs={
            'patch_size': patch_size,
            'patch_mpp': patch_mpp,
            'overlap_ratio': overlap_ratio,
            'mask_filter_predicate': 'intersects'
        }
    )
    
    result = wsi.load()
    if isinstance(result, Exception):
        raise result
    
    # Create output directory structure
    output_subdir = os.path.join(
        output_dir,
        str(model),
        str(wsi.patch_sampler)
    )
    os.makedirs(output_subdir, exist_ok=True)
    
    h5_path = os.path.join(output_subdir, f'{wsi_id}.h5')
    
    # Log summary
    data_logger.info(f"""
Feature Extraction Summary:
  WSI ID: {wsi_id}
  Path: {wsi_path}
  WSI MPP: {wsi.mpp:.4f}
  Model: {model_name}
  Patch Size: {patch_size}
  Patch MPP: {patch_mpp}
  Num Patches: {len(wsi)}
  Output: {h5_path}
""")
    
    # Compute features
    data_logger.info('Computing features...')
    features_dict = compute_features(wsi, model, batch_size, num_workers)
    
    # Save features
    data_logger.info('Saving features to H5 file...')
    serialize_features(features_dict, wsi_id, wsi.patch_sampler, h5_path, model_name)
    
    # Cleanup
    wsi.unload()
    
    return h5_path


def main():
    parser = argparse.ArgumentParser(
        description='Extract features from a Whole Slide Image',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract features from a single slide
  python -m lib.features.extraction.extract_features \\
      --wsi_path /path/to/slide.svs \\
      --wsi_id TCGA-XX-XXXX \\
      --output_dir /path/to/features

  # Use a different model
  python -m lib.features.extraction.extract_features \\
      --wsi_path /path/to/slide.svs \\
      --wsi_id TCGA-XX-XXXX \\
      --output_dir /path/to/features \\
      --model uni2

  # Adjust patch parameters
  python -m lib.features.extraction.extract_features \\
      --wsi_path /path/to/slide.svs \\
      --wsi_id TCGA-XX-XXXX \\
      --output_dir /path/to/features \\
      --patch_size 256 \\
      --patch_mpp 1.0
"""
    )
    
    parser.add_argument('--wsi_path', type=str, required=True,
                        help='Path to the WSI file')
    parser.add_argument('--wsi_id', type=str, required=True,
                        help='Unique identifier for the slide')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save the output H5 file')
    parser.add_argument('--model', type=str, default='virchow2',
                        choices=['virchow2', 'uni2', 'gigapath'],
                        help='Feature extractor model (default: virchow2)')
    parser.add_argument('--patch_size', type=int, default=224,
                        help='Patch size in pixels (default: 224)')
    parser.add_argument('--patch_mpp', type=float, default=0.5,
                        help='Target microns-per-pixel (default: 0.5)')
    parser.add_argument('--overlap_ratio', type=float, default=0.0,
                        help='Overlap ratio between patches (default: 0.0)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for feature extraction (default: 256)')
    parser.add_argument('--num_workers', type=int, default=12,
                        help='Number of dataloader workers (default: 12)')
    
    args = parser.parse_args()
    
    feature_extraction_pipeline(
        wsi_path=args.wsi_path,
        wsi_id=args.wsi_id,
        output_dir=args.output_dir,
        model_name=args.model,
        patch_size=args.patch_size,
        patch_mpp=args.patch_mpp,
        overlap_ratio=args.overlap_ratio,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )


if __name__ == '__main__':
    main()
