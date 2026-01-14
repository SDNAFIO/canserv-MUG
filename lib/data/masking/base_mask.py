"""
Base mask class for WSI region masking.
"""

import abc
import numpy as np
import cv2
import logging
from typing import List, Tuple, Optional, Dict, Any
from geopandas import GeoDataFrame

log = logging.getLogger(__name__)


class BaseMask(abc.ABC):
    """
    Base class for creating and managing masks for Whole Slide Images (WSIs).
    
    A mask defines regions of interest within a WSI, such as tissue areas.
    Masks are represented as geometric shapes that can be used for filtering
    and processing specific areas of the slide.
    """
    COLOR_PALETTE = {}
    VALUE_MAP = {}
    COORDINATE_SPACE = 'wsi_level_0'
    
    def __init__(self, wsi: 'WSI'):
        """
        Initialize the mask.
        
        Args:
            wsi: The WSI object this mask is attached to.
        """
        self.wsi = wsi
        self.mask_geometry: Optional[GeoDataFrame] = None

    @abc.abstractmethod
    def compute_mask(self) -> GeoDataFrame:
        """
        Compute the mask geometry.
        
        Returns:
            GeoDataFrame containing mask geometries with columns:
            - 'class': Class label for the mask
            - 'geometry': Geometric representation of the mask
            - 'color': Color for visualization
            - 'value': Integer value to use in rasterized masks
        """
        pass
    
    def load(self) -> GeoDataFrame:
        """
        Load the mask either from disk or through computation.
        
        Returns:
            The mask geometry GeoDataFrame (or None)
        """
        self.mask_geometry = self.compute_mask()
        
        if self.mask_geometry is not None:
            for col in ['class', 'color', 'value']:
                if col not in self.mask_geometry.columns:
                    raise ValueError(f"The '{col}' column is required in the mask_geometry GeoDataFrame")
        else:
            log.warning(f"No mask geometry computed for {self.wsi.id}")
            
        return self.mask_geometry

    def rasterize_mask(self, size: Tuple[int, int], downsample: float,
                       to_rgb: bool = False) -> np.ndarray:
        """
        Convert mask geometry to a raster mask using OpenCV.
        
        Args:
            size: Size (width, height) of the rasterized output
            downsample: Downsample factor to apply to contours
            to_rgb: If True, outputs an RGB mask with colors from the color column.
            
        Returns:
            Mask as a numpy array
        """
        if self.mask_geometry is None:
            raise ValueError("Mask geometry is None. Call load() before rasterizing.")
        
        width, height = size
        
        if to_rgb:
            mask = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            mask = np.zeros((height, width), dtype=np.uint8)
        
        for _, row in self.mask_geometry.iterrows():
            geometry = row['geometry']
            
            if to_rgb:
                color = row['color']
                if isinstance(color, str) and color.startswith('#'):
                    # Convert hex to RGB
                    color = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
            else:
                color = int(row['value'])
            
            # Handle MultiPolygon and Polygon
            if geometry.geom_type == 'MultiPolygon':
                polygons = list(geometry.geoms)
            else:
                polygons = [geometry]
            
            for polygon in polygons:
                # Get exterior coordinates
                exterior_coords = np.array(polygon.exterior.coords)
                exterior_coords = (exterior_coords / downsample).astype(np.int32)
                
                # Get interior (hole) coordinates
                interior_coords = []
                for interior in polygon.interiors:
                    hole_coords = np.array(interior.coords)
                    hole_coords = (hole_coords / downsample).astype(np.int32)
                    interior_coords.append(hole_coords)
                
                # Draw the polygon with holes
                if to_rgb:
                    cv2.fillPoly(mask, [exterior_coords], color)
                    for hole in interior_coords:
                        cv2.fillPoly(mask, [hole], (0, 0, 0))
                else:
                    cv2.fillPoly(mask, [exterior_coords], color)
                    for hole in interior_coords:
                        cv2.fillPoly(mask, [hole], 0)
        
        return mask
    
    def __str__(self):
        return self.__class__.__name__
