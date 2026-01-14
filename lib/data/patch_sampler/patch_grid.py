"""
PatchGrid: Fixed grid patch sampler for WSIs.
"""

import numpy as np
import shapely
import torch
import h5py
import logging

from shapely.strtree import STRtree
from shapely import make_valid
from PIL import Image
from typing import List, Dict, Tuple, Union, Literal, Optional, Any, Callable
from geopandas import GeoDataFrame

from ..masking.base_mask import BaseMask
from ...util.image_util import pil_to_np
from ...util.wsi_util import get_true_mpp

log = logging.getLogger(__name__)


class PatchGrid:
    """
    Sample patches from a WSI on a fixed grid with fixed mpp.

    Args:
        wsi: A WSI object
        patch_size: Side length (in pixels) of each patch at target patch_mpp
        patch_mpp: Desired microns-per-pixel for patches
        output_transform: Function to transform PIL images of patches
        mask: Mask type - None, "tissue", or a BaseMask object
        overlap_ratio: Spatial overlap between adjacent patches [0.0, 1.0)
        mask_filter_predicate: Spatial relationship for mask filtering
    """
    def __init__(
        self,
        wsi,
        patch_size: int,
        patch_mpp: float,
        output_transform: Callable[[Image.Image], Union[np.ndarray, torch.Tensor]] = pil_to_np,
        mask: Optional[Union[Literal["tissue"], BaseMask]] = None,
        overlap_ratio: float = 0.0,
        mask_filter_predicate: Literal['intersects', 'contains'] = 'intersects',
    ) -> None:
        self.wsi = wsi
        self.patch_size = patch_size
        self.patch_mpp = patch_mpp
        self.output_transform = output_transform
        self.mask = mask
        self.overlap_ratio = overlap_ratio
        self.mask_filter_predicate = mask_filter_predicate
        
        if not (0.0 <= overlap_ratio < 1.0):
            raise ValueError("overlap_ratio must be in [0.0, 1.0).")

        # Process mask parameter
        self.mask_obj = self._process_mask_parameter(mask)

        # Calculate scale factor
        self.scale_factor = self.patch_mpp / self.wsi.mpp
        self.patch_size_wsi = self.patch_size * self.scale_factor

        if self.scale_factor < 1.0:
            min_scale = 1.0 / 1.2
            if self.scale_factor < min_scale:
                raise ValueError(
                    f"Upsampling >20% is not allowed: requested scale_factor={self.scale_factor:.4f}"
                )

        # Generate grid of patch geometries
        self.patch_geometries = self._get_patch_geometries()

        # Apply mask filtering
        if self.mask_obj is not None:
            self._apply_mask_filter()

    def _process_mask_parameter(self, mask):
        """Process the mask parameter and return the mask object."""
        if mask == "tissue":
            if self.wsi.tissue_mask is None:
                raise ValueError("Tissue mask requested but not available")
            return self.wsi.tissue_mask
        elif isinstance(mask, BaseMask):
            return mask
        return None

    def _get_patch_geometries(self) -> List[shapely.Geometry]:
        """Generate a grid of rectangular patch geometries covering the WSI."""
        wsi_width, wsi_height = self.wsi.level_dim[0]
        
        step_size = self.patch_size_wsi * (1.0 - self.overlap_ratio)
        
        n_patches_x = max(1, int((wsi_width - self.patch_size_wsi) / step_size) + 1)
        n_patches_y = max(1, int((wsi_height - self.patch_size_wsi) / step_size) + 1)
        
        x_positions = np.array([step_size * i for i in range(n_patches_x)])
        y_positions = np.array([step_size * i for i in range(n_patches_y)])
        
        x_valid = x_positions[x_positions + self.patch_size_wsi <= wsi_width]
        y_valid = y_positions[y_positions + self.patch_size_wsi <= wsi_height]
        
        if len(x_valid) == 0 or len(y_valid) == 0:
            raise ValueError("No valid patch positions found")
            
        X, Y = np.meshgrid(x_valid, y_valid)
        x_starts = X.ravel()
        y_starts = Y.ravel()
        
        num_patches = len(x_starts)
        patch_size = self.patch_size_wsi
        
        coords = np.zeros((num_patches, 5, 2))
        coords[:, 0] = np.column_stack([x_starts, y_starts])
        coords[:, 1] = np.column_stack([x_starts + patch_size, y_starts])
        coords[:, 2] = np.column_stack([x_starts + patch_size, y_starts + patch_size])
        coords[:, 3] = np.column_stack([x_starts, y_starts + patch_size])
        coords[:, 4] = coords[:, 0]
        
        patch_geometries = shapely.polygons(coords)
        
        return patch_geometries

    def _apply_mask_filter(self) -> None:
        """Filter patches by mask."""
        if self.mask_obj.mask_geometry is None:
            self.mask_obj.load()
            
        mask_geometry = self.mask_obj.mask_geometry
        if mask_geometry is None:
            return
            
        tree = STRtree(self.patch_geometries)
        geometries = mask_geometry['geometry'].tolist()
        combined_geometry = shapely.unary_union(make_valid(geometries))
        
        result_idx = tree.query(combined_geometry, predicate=self.mask_filter_predicate)
        result_idx = sorted(result_idx)
        
        if len(result_idx) == 0:
            raise ValueError("No patches found within the mask")
            
        self.patch_geometries = [self.patch_geometries[i] for i in result_idx]

    def __len__(self):
        return len(self.patch_geometries)

    @property
    def patch_coords(self) -> List[Tuple[int, int]]:
        """Get the top-left corner coordinates of all patches."""
        if not hasattr(self, '_cached_patch_coords'):
            self._cached_patch_coords = [
                self.patch_geometries[i].bounds[:2] 
                for i in range(len(self.patch_geometries))
            ]
        return self._cached_patch_coords

    @property
    def grid_positions(self) -> np.ndarray:
        """Return integer (row, col) indices for every patch in the grid."""
        if not hasattr(self, '_grid_idx_xy'):
            step_wsi = self.patch_size_wsi * (1.0 - self.overlap_ratio)
            patch_xy = np.asarray(self.patch_coords)
            eps = 1e-6 * step_wsi
            idx_xy = np.floor((patch_xy + eps) / step_wsi).astype(int)
            self._grid_idx_xy = idx_xy[:, ::-1].copy()
        return self._grid_idx_xy

    def load_patch(self, idx: int) -> Dict[str, Union[Any, float]]:
        """Load the patch at index `idx` from the WSI."""
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Patch index {idx} out of range")

        minx, miny, _, _ = self.patch_geometries[idx].bounds
        coords = (int(round(minx)), int(round(miny)))

        return self._load_patch_from_wsi(coords)

    def _load_patch_from_wsi(self, coords: Tuple[int, int]) -> Dict[str, Union[Any, float]]:
        """Load a patch from the WSI at the specified coordinates."""
        patch_level = self.wsi.wsi.get_best_level_for_downsample(self.scale_factor)
        level_downsample = self.wsi.wsi.level_downsamples[patch_level]

        patch_size_at_level = (
            round(self.patch_size_wsi / level_downsample),
            round(self.patch_size_wsi / level_downsample)
        )
        
        if patch_size_at_level[0] < 1 or patch_size_at_level[1] < 1:
            patch_size_at_level = (max(1, patch_size_at_level[0]), max(1, patch_size_at_level[1]))
            
        patch_PIL = self.wsi.wsi.read_region(coords, patch_level, patch_size_at_level).convert("RGB")

        if patch_PIL.size[0] != self.patch_size:
            patch_PIL = patch_PIL.resize((self.patch_size, self.patch_size), Image.Resampling.BICUBIC)

        patch_mpp = get_true_mpp(patch_size_at_level, self.patch_size_wsi, self.patch_size, self.wsi.mpp)

        return {
            'img': self.output_transform(patch_PIL),
            'mpp': patch_mpp,
            'wsi_id': self.wsi.id,
            'patch_coords': torch.tensor(coords)
        }

    def __getitem__(self, idx: int) -> Dict[str, Union[Any, float]]:
        return self.load_patch(idx)

    def serialize(self, h5_file: h5py.File, group_name: str = 'patch_grid'):
        """Serialize the PatchGrid object to an HDF5 file."""
        group = h5_file.create_group(group_name)
        
        group.attrs['patch_size'] = self.patch_size
        group.attrs['patch_mpp'] = self.patch_mpp
        group.attrs['overlap_ratio'] = self.overlap_ratio
        group.attrs['mask_filter_predicate'] = self.mask_filter_predicate
        group.attrs['scale_factor'] = self.scale_factor
        group.attrs['patch_size_wsi'] = self.patch_size_wsi
        
        if self.mask is None:
            group.attrs['mask_type'] = 'none'
        else:
            group.attrs['mask_type'] = str(self.mask)
            
        patch_coords = self.patch_coords
        group.create_dataset('patch_coords', data=np.array(patch_coords, dtype=np.float64))

    def __str__(self):
        mask_str = ""
        if self.mask is not None:
            if self.mask == "tissue":
                mask_str = f"_m-SimpleTissueMask_mp-{self.mask_filter_predicate}"
            else:
                mask_str = f"_m-{self.mask}_mp-{self.mask_filter_predicate}"
        return f"PG_mpp-{self.patch_mpp}_ovr-{self.overlap_ratio}_p-{self.patch_size}{mask_str}".replace(".", "_")
