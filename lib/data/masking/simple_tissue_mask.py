"""
Simple tissue mask using HSV color space segmentation.
"""

import numpy as np
import cv2
import json
import hashlib
import pickle
import os
import logging
from pathlib import Path
from typing import Dict, Optional
from shapely.geometry import Polygon, MultiPolygon
from geopandas import GeoDataFrame

from .base_mask import BaseMask

log = logging.getLogger(__name__)


class SimpleTissueMask(BaseMask):
    """
    Default implementation of tissue masking using HSV color space segmentation.
    """
    COLOR_PALETTE = {
        'tissue': '#1f77b4',  # Blue
    }
    
    VALUE_MAP = {
        'tissue': 1,
    }
    COORDINATE_SPACE = 'wsi_level_0'
    
    def __init__(self, wsi, seg_params: Optional[Dict] = None, filter_params: Optional[Dict] = None):
        """
        Initialize the tissue mask.
        
        Args:
            wsi: The WSI object this mask is attached to
            seg_params: Dictionary of segmentation parameters
            filter_params: Dictionary of filter parameters
        """
        default_seg_params = {
            'sthresh': 15,
            'sthresh_up': 255,
            'mthresh': 3,
            'close': 9,
            'dilate': 3,
            'vthresh': 220,
            'use_otsu': True,
            'seg_target_res': 5000
        }
        default_filter_params = {'a_t': 10, 'a_h': 64, 'max_n_holes': 20}
        
        self.seg_params = {**default_seg_params, **(seg_params or {})}
        self.filter_params = {**default_filter_params, **(filter_params or {})}
        
        super().__init__(wsi)
    
    def _params_hash(self) -> str:
        """Build a short, deterministic hash from segmentation and filtering params."""
        payload = {
            'seg_params': self.seg_params,
            'filter_params': self.filter_params,
            'algo': 'hsv_s_med_bin_v_incl_v1'
        }
        s = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return hashlib.sha1(s.encode('utf-8')).hexdigest()[:12]
    
    def _get_cache_path(self) -> Path:
        """Get the cache path for this mask."""
        cache_dir = Path(self.wsi.path).parent / f'.{self.__class__.__name__}' / self._params_hash()
        return cache_dir / f"{self.wsi.id}.pkl"
    
    def compute_mask(self) -> GeoDataFrame:
        """
        Compute the tissue mask using HSV segmentation.
        Implements caching to avoid recomputation.
        
        Returns:
            GeoDataFrame containing tissue mask geometry
        """
        cache_path = self._get_cache_path()
        
        # Try to load from cache
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    return pickle.load(f)
            except (pickle.PickleError, EOFError) as e:
                log.warning(f"Failed to load cache for {self.wsi.id}: {e}. Recomputing...")
        
        # Compute the mask
        log.info(f"Computing tissue mask for {self.wsi.id}...")
        tissue_geometry, holes_tissue = self.segment_tissue(
            self.wsi,
            seg_params=self.seg_params,
            filter_params=self.filter_params,
            level_downsamples=self.wsi.level_downsamples
        )

        if len(tissue_geometry) == 0:
            return None

        polygons = [
            Polygon(x.reshape(-1, 2), holes=[h.reshape(-1, 2) for h in y]) 
            for x, y in zip(tissue_geometry, holes_tissue)
        ]
        multipolygon = MultiPolygon(polygons)

        gdf = GeoDataFrame(
            {
                'class': ['tissue'], 
                'geometry': [multipolygon], 
                'color': [self.COLOR_PALETTE['tissue']], 
                'value': [self.VALUE_MAP['tissue']]
            }
        )

        # Save to cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(gdf, f)
            log.info(f"Cached tissue mask for {self.wsi.id} at {cache_path}")
        except Exception as e:
            log.warning(f"Failed to save cache for {self.wsi.id}: {e}")

        return gdf
    
    def segment_tissue(self, wsi, seg_params: Dict, filter_params: Optional[Dict] = None,
                       ref_patch_size: int = 512, level_downsamples=None):
        """
        Segment the tissue via HSV -> Median thresholding -> Binary threshold.
        
        Args:
            wsi: The WSI object to process
            seg_params: Dictionary of segmentation parameters
            filter_params: Parameters for filtering contours
            ref_patch_size: Reference patch size
            level_downsamples: Downsampling factors per level
            
        Returns:
            Tuple containing:
            - List of contour polygons
            - List of holes for each contour
        """
        def _filter_contours(contours, hierarchy, filter_params):
            """Filter contours by area."""
            filtered = []
            hierarchy_1 = np.flatnonzero(hierarchy[:, 1] == -1)
            all_holes = []

            for cont_idx in hierarchy_1:
                cont = contours[cont_idx]
                holes = np.flatnonzero(hierarchy[:, 1] == cont_idx)
                a = cv2.contourArea(cont)
                hole_areas = [cv2.contourArea(contours[hole_idx]) for hole_idx in holes]
                a = a - np.array(hole_areas).sum()
                if a == 0:
                    continue
                if tuple((filter_params['a_t'],)) < tuple((a,)):
                    filtered.append(cont_idx)
                    all_holes.append(holes)

            foreground_contours = [contours[cont_idx] for cont_idx in filtered]
            hole_contours = []

            for hole_ids in all_holes:
                unfiltered_holes = [contours[idx] for idx in hole_ids]
                unfiltered_holes = sorted(unfiltered_holes, key=cv2.contourArea, reverse=True)
                unfiltered_holes = unfiltered_holes[:filter_params['max_n_holes']]
                filtered_holes = []

                for hole in unfiltered_holes:
                    if cv2.contourArea(hole) > filter_params['a_h']:
                        filtered_holes.append(hole)

                hole_contours.append(filtered_holes)

            return foreground_contours, hole_contours

        # Calculate the segmentation level from the target resolution
        seg_level = min(
            range(len(wsi.level_dim)),
            key=lambda i: (
                (wsi.level_dim[i][0] - seg_params['seg_target_res']) ** 2 +
                (wsi.level_dim[i][1] - seg_params['seg_target_res']) ** 2
            )
        )
        
        # Load the image at the calculated level
        img = np.array(wsi.wsi.read_region((0, 0), seg_level, wsi.level_dim[seg_level]))

        # Get parameters
        sthresh = seg_params.get('sthresh', 20)
        sthresh_up = seg_params.get('sthresh_up', 255)
        mthresh = seg_params.get('mthresh', 7)
        close = seg_params.get('close', 0)
        dilate = seg_params.get('dilate', 0)
        vthresh = seg_params.get('vthresh', 220)
        use_otsu = seg_params.get('use_otsu', False)
        
        if filter_params is None:
            filter_params = {'a_t': 100, 'a_h': 16, 'max_n_holes': 8}

        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        img_med = cv2.medianBlur(img_hsv[:, :, 1], mthresh)

        # Thresholding
        if use_otsu:
            _, img_otsu = cv2.threshold(img_med, 0, sthresh_up, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
        else:
            _, img_otsu = cv2.threshold(img_med, sthresh, sthresh_up, cv2.THRESH_BINARY)

        # Include darker-than-background regions from V channel
        v_channel = img_hsv[:, :, 2]
        _, img_vmask = cv2.threshold(v_channel, vthresh, 255, cv2.THRESH_BINARY_INV)
        img_otsu = cv2.bitwise_or(img_otsu, img_vmask)

        # Morphological closing
        if close > 0:
            kernel = np.ones((close, close), np.uint8)
            img_otsu = cv2.morphologyEx(img_otsu, cv2.MORPH_CLOSE, kernel)

        # Dilation
        if dilate > 0:
            kernel_d = np.ones((dilate, dilate), np.uint8)
            img_otsu = cv2.dilate(img_otsu, kernel_d, iterations=1)

        scale = level_downsamples[seg_level]
        scaled_ref_patch_area = int(ref_patch_size ** 2 / (scale[0] * scale[1]))
        filter_params = filter_params.copy()
        filter_params['a_t'] = filter_params['a_t'] * scaled_ref_patch_area
        filter_params['a_h'] = filter_params['a_h'] * scaled_ref_patch_area

        # Find and filter contours
        contours, hierarchy = cv2.findContours(img_otsu, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        
        if hierarchy is None or len(contours) == 0:
            return [], []
            
        hierarchy = np.squeeze(hierarchy, axis=(0,))[:, 2:]

        if filter_params:
            foreground_contours, hole_contours = _filter_contours(contours, hierarchy, filter_params)
        else:
            foreground_contours = contours
            hole_contours = [[] for _ in contours]

        if len(foreground_contours) == 0:
            return [], []

        tissue_geometry = [np.array(cont * scale, dtype='int32') for cont in foreground_contours]
        holes_tissue = [[np.array(hole * scale, dtype='int32') for hole in holes] for holes in hole_contours]

        return tissue_geometry, holes_tissue
