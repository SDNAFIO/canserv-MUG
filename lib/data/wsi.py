"""
WSI (Whole Slide Image) wrapper class for handling slide loading and patch sampling.
"""

import openslide
import traceback
import numpy as np
import logging

from typing import Optional, Type, Dict, Any, Union
from torch.utils.data import Dataset

from ..util.wsi_util import get_level_downsamples, get_mpp_from_openslide_properties, get_thumbnail as get_wsi_thumbnail

log = logging.getLogger(__name__)


class WSI(Dataset):
    """
    Wrapper class for Whole Slide Images (WSIs), handling:

    - Loading image data via OpenSlide
    - Tissue masking
    - Patch sampling
    - Integration with PyTorch's Dataset interface
    """
    def __init__(
        self,
        path: str,
        id: str,
        tissue_mask_class: Optional[Type] = None,
        patch_sampler_class: Optional[Type] = None,
        patch_sampler_kwargs: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a WSI object.

        Args:
            path: Path to the whole slide image file.
            id: Unique identifier for the slide.
            tissue_mask_class: Optional class for tissue detection and masking.
            patch_sampler_class: Optional class for patch sampling (e.g., PatchGrid).
            patch_sampler_kwargs: Optional keyword arguments for the patch sampler.
        """
        self.path = path
        self.id = id

        self.tissue_mask_class = tissue_mask_class
        self.tissue_mask = None

        self.patch_sampler_class = patch_sampler_class
        self.patch_sampler_kwargs = patch_sampler_kwargs or {}
        self.patch_sampler = None

        self.is_loaded = False

    def load(self) -> Union['WSI', Exception]:
        """
        Load the WSI and initialize tissue mask and patch sampler.

        Returns:
            Self if loading was successful, Exception otherwise.
        """
        try:
            # Open the slide using openslide
            self.wsi = openslide.open_slide(self.path)
            cache = openslide.OpenSlideCache(capacity=0)
            self.wsi.set_cache(cache)

            # Extract metadata
            self.level_downsamples = get_level_downsamples(self.wsi)
            self.level_dim = self.wsi.level_dimensions
            self.mpp = get_mpp_from_openslide_properties(dict(self.wsi.properties))

            # Verify the slide is readable
            self.check_readable()

            # Load the tissue mask if specified
            if self.tissue_mask_class:
                self.tissue_mask = self.tissue_mask_class(self)
                self.tissue_mask.load()

            # Create a patch sampler if specified
            if self.patch_sampler_class:
                self.patch_sampler = self.patch_sampler_class(
                    wsi=self,
                    mask="tissue" if self.tissue_mask else None,
                    **self.patch_sampler_kwargs
                )

            self.is_loaded = True
        except Exception as e:
            log.warning(f'Exception when loading slide {self.id} at {self.path}')
            log.warning(traceback.format_exc())
            return e

        return self

    def unload(self):
        """Unload the slide to free memory."""
        try:
            del self.wsi
        except Exception as e:
            log.warning(e)
        self.is_loaded = False

    def check_readable(self):
        """
        Check if the slide is readable at all levels.
        
        Raises:
            OpenSlideError: If the slide is not readable at any level.
        """
        unreadable_levels = []
        exceptions = []

        for level in range(0, len(self.level_dim)):
            try:
                self.wsi.read_region((0, 0), level, (1, 1))
            except Exception as e:
                unreadable_levels.append(level)
                exceptions.append(e)

        if len(unreadable_levels) > 0:
            log.warning(f"Slide {self.id} at {self.path} is not readable at levels {unreadable_levels}")
            raise exceptions[-1]

    def get_thumbnail(self, **kwargs) -> np.ndarray:
        """Get a thumbnail of the slide."""
        return get_wsi_thumbnail(self, **kwargs)

    def __len__(self):
        """Return the number of patches in the WSI."""
        if self.patch_sampler is None:
            return 0
        return len(self.patch_sampler)

    def __getitem__(self, idx):
        """Sample a patch at the specified index."""
        patch_sampler_sample = self.patch_sampler[idx]
        patch_sampler_sample["wsi_id"] = self.id
        return patch_sampler_sample

    def __getstate__(self):
        """Exclude the openslide WSI object for pickling."""
        state = self.__dict__.copy()
        if 'wsi' in state:
            del state['wsi']
        return state

    def __setstate__(self, state):
        """Restore state from the unpickled state values."""
        self.__dict__.update(state)
        if self.is_loaded:
            self.wsi = openslide.open_slide(self.path)

    def __str__(self):
        return f"{self.id}"
