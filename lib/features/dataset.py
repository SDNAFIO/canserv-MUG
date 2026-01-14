"""
Feature dataset for loading pre-computed WSI features from HDF5 files.

This is a minimal, self-contained implementation for MIL-based training.
"""

import os
import logging
import concurrent.futures
import time
from typing import Optional, Dict, Any, List

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .transforms import FeatureTransformPipeline, Normalize, PCAProjection

log = logging.getLogger(__name__)


class WSIFeatures:
    """
    Lightweight wrapper for loading pre-computed features from an HDF5 file.
    """

    def __init__(
        self,
        path: str,
        f_key: str = 'feats',
        cache_mb: int = 64,
        in_memory: bool = False,
        slide_labeler=None,
    ):
        self.path = path
        self.f_key = f_key
        self.in_memory = in_memory
        self._transform_pipeline = None
        self._slide_labeler = slide_labeler

        self._h5_kwargs = dict(
            rdcc_nbytes=cache_mb * 1024 * 1024,
            rdcc_nslots=0,
            rdcc_w0=1.0,
            locking=True,
        )

        self._load_from_hdf5()

    def _load_from_hdf5(self) -> None:
        with h5py.File(self.path, 'r', **self._h5_kwargs) as f:
            self.wsi_id = f.attrs['wsi_id']
            self.feature_extractor = f.attrs.get('feature_extractor', 'unknown')

            self.feat_keys = list(f['data'].keys())
            assert self.f_key in self.feat_keys, f"{self.f_key} not found in {self.path}"

            dset = f['data'][self.f_key]
            self.n_feats, self.feat_dim = dset.shape
            self.mean = f['data'].attrs.get(f'{self.f_key}_mean', np.zeros(self.feat_dim))
            self.std = f['data'].attrs.get(f'{self.f_key}_std', np.ones(self.feat_dim))

            if self.in_memory:
                dst = np.empty(dset.shape, dtype=dset.dtype)
                dset.read_direct(dst)
                self._data = torch.from_numpy(dst)
                self._data.share_memory_()

        # Create a simple object to hold the slide label
        self.wsi = _SlideInfo(self.wsi_id, self._slide_labeler)

    def set_transform_pipeline(self, pipeline: FeatureTransformPipeline):
        """Attach a transform pipeline."""
        if not self.in_memory:
            self._transform_pipeline = pipeline
            self.feat_dim = pipeline.output_dim(self.feat_dim)
            return

        if hasattr(self, "_data") and pipeline is not None and not pipeline.is_empty():
            with torch.no_grad():
                self._data = pipeline(self._data)
                self.feat_dim = int(self._data.shape[-1])
            self._transform_pipeline = None

    def _read_rows(self, rows: np.ndarray) -> torch.Tensor:
        with h5py.File(self.path, "r", libver="latest", **self._h5_kwargs) as f:
            dset = f['data'][self.f_key]
            arr = dset[rows]
        return torch.from_numpy(arr)

    @property
    def features(self) -> torch.Tensor:
        """Get all features, applying transforms if needed."""
        if self.in_memory:
            feats = self._data
        else:
            feats = self._read_rows(np.arange(self.n_feats))

        if self._transform_pipeline is not None:
            feats = self._transform_pipeline(feats)

        return feats

    def __len__(self) -> int:
        return self.n_feats


class _SlideInfo:
    """Simple container for slide metadata and label."""

    def __init__(self, wsi_id: str, slide_labeler=None):
        self.id = wsi_id
        self._slide_labeler = slide_labeler
        self._label = None

    @property
    def slide_label(self):
        if self._label is None and self._slide_labeler is not None:
            self._label = self._slide_labeler.get_label_from_id(self.id)
        return self._label


class MILFeatureSampler:
    """Samples a bag of features for MIL training."""

    def __init__(self, wsi_features: WSIFeatures, n_features: int, replacement: bool = False):
        self.wsi_features = wsi_features
        self.n_features = n_features
        self.replacement = replacement

    def sample_features_with_metadata(self) -> Dict[str, Any]:
        """Sample a bag of features with metadata."""
        n_available = len(self.wsi_features)
        
        if self.replacement or n_available < self.n_features:
            indices = np.random.choice(n_available, size=self.n_features, replace=True)
        else:
            indices = np.random.choice(n_available, size=self.n_features, replace=False)

        feats = self.wsi_features.features[indices]

        slide_label = self.wsi_features.wsi.slide_label
        if isinstance(slide_label, (float, np.floating)):
            label = torch.tensor(slide_label, dtype=torch.float)
        else:
            label = torch.tensor(slide_label, dtype=torch.long)

        return {
            'features': feats,
            'label': label,
            'wsi_id': str(self.wsi_features.wsi_id),
        }


class FeatureDataset(Dataset):
    """
    Dataset for loading pre-computed WSI features for MIL training.
    """

    def __init__(
        self,
        feature_dir: str,
        split_dir: str,
        splits: List[str],
        in_memory: bool = False,
        cache_mb: int = 64,
        mean_centering: bool = False,
        variance_scaling: bool = False,
        pca_project: bool = False,
        pca_project_kwargs: dict = None,
        mil_sampler_args: Optional[dict] = None,
        bag_whole_slide: bool = False,
        world_size: int = 1,
        rank: int = 0,
        feature_kwargs: dict = None,
    ):
        super().__init__()

        pca_project_kwargs = pca_project_kwargs or {}
        feature_kwargs = feature_kwargs or {}

        log.info(f'Initializing feature dataset from {feature_dir}')
        assert os.path.exists(feature_dir), f'Feature directory {feature_dir} does not exist'

        if pca_project:
            assert pca_project_kwargs, "PCA project kwargs required when pca_project=True"

        self.pca_project = pca_project
        self.pca_project_kwargs = pca_project_kwargs
        self.pca_stats = None
        self.pca_components = None

        self.split_dir = split_dir
        self.feature_dir = feature_dir
        self.splits = splits
        self.in_memory = in_memory
        self.mean_centering = mean_centering
        self.variance_scaling = variance_scaling

        assert not variance_scaling or mean_centering, "variance_scaling requires mean_centering=True"

        self.cache_mb = cache_mb
        self.mil_sampler_args = mil_sampler_args
        self.bag_whole_slide = bag_whole_slide
        self.feature_kwargs = feature_kwargs
        self.world_size = world_size
        self.rank = rank

        self.is_mil_features = mil_sampler_args is not None

        # Load feature paths
        self.slide_ids, self.feature_paths = self._get_feature_paths()
        self.features = self._load_features()
        if len(self.features) == 0:
            raise FileNotFoundError(
                f"No usable feature files were found under feature_dir={self.feature_dir}. "
                f"Check that features were extracted to this exact folder and that the split CSV ids match the .h5 filenames."
            )

        # Compute stats and set up transforms
        if mean_centering or variance_scaling:
            self.mean, self.std = self._compute_dataset_stats()

        pipeline = FeatureTransformPipeline()
        normalization_transform = None

        if self.mean_centering:
            mean_t = torch.as_tensor(self.mean)
            std_t = torch.as_tensor(self.std) if self.variance_scaling else None
            normalization_transform = Normalize(mean=mean_t, std=std_t)
            pipeline.add(normalization_transform)

            for feat in tqdm(self.features, desc='Attaching normalization'):
                feat.set_transform_pipeline(pipeline)

        if pca_project:
            assert mean_centering, "Mean centering required for PCA"
            self.pca_stats = self._prepare_pca()
            components = self.pca_stats["components"]
            self.pca_components = components
            component_std = self.pca_stats.get("component_std", None)

            whiten = bool(pca_project_kwargs.get("whiten", False))
            whiten_eps = float(pca_project_kwargs.get("whiten_eps", 1e-6))

            if self.in_memory and normalization_transform is not None:
                pipeline.remove(normalization_transform)

            pipeline.add(PCAProjection(
                components=components,
                component_std=component_std,
                whiten=whiten,
                eps=whiten_eps,
            ))

            for feat in tqdm(self.features, desc='Attaching PCA pipeline'):
                feat.set_transform_pipeline(pipeline)

        self.slide_labeler = self.feature_kwargs.get('slide_labeler', None)

        # Set up sampling strategy
        if self.is_mil_features:
            self._mil_samplers = [
                MILFeatureSampler(wsi_features=feat, **mil_sampler_args)
                for feat in self.features
            ]
        
        log.info(f'Initialized feature dataset with {len(self.features)} slides')

    def _get_feature_paths(self):
        """Load slide IDs from split CSVs and find corresponding feature files."""
        split_paths = [os.path.join(self.split_dir, f'{split}.csv') for split in self.splits]
        for path in split_paths:
            assert os.path.exists(path), f"Split file {path} does not exist"

        slide_ids = []
        for split_path in split_paths:
            df = pd.read_csv(split_path, header=0)
            slide_ids.extend(df['id'].tolist())

        all_feature_paths = [os.path.join(self.feature_dir, f'{sid}.h5') for sid in slide_ids]

        # Shard across workers if distributed
        if self.world_size > 1:
            rng = np.random.RandomState(seed=42)
            indices = rng.permutation(len(all_feature_paths))
            chunks = np.array_split(indices, self.world_size)
            rank_indices = chunks[self.rank]
            all_feature_paths = [all_feature_paths[i] for i in rank_indices]
            slide_ids = [slide_ids[i] for i in rank_indices]

        # Filter to existing files
        existing = [(sid, path) for sid, path in zip(slide_ids, all_feature_paths) if os.path.exists(path)]
        if not existing:
            return [], []

        existing_ids, existing_paths = zip(*existing)
        
        missing = len(slide_ids) - len(existing_ids)
        if missing > 0:
            log.warning(f"{missing}/{len(slide_ids)} feature files not found")

        return list(existing_ids), list(existing_paths)

    def _load_features(self) -> List[WSIFeatures]:
        """Load WSIFeatures objects in parallel."""
        features = []
        slide_labeler = self.feature_kwargs.get('slide_labeler', None)

        def load_single(path):
            try:
                return WSIFeatures(
                    path=path,
                    cache_mb=self.cache_mb,
                    in_memory=self.in_memory,
                    slide_labeler=slide_labeler,
                )
            except Exception as e:
                log.warning(f"Failed to load {path}: {e}")
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(48, os.cpu_count())) as executor:
            futures = {executor.submit(load_single, p): p for p in self.feature_paths}
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(self.feature_paths), desc='Loading features'):
                result = future.result()
                if result is not None:
                    # Check if slide has a valid label
                    if slide_labeler is not None:
                        label = result.wsi.slide_label
                        if label is None:
                            continue
                    features.append(result)

        # Sort to match original order
        order = {sid: i for i, sid in enumerate(self.slide_ids)}
        features.sort(key=lambda f: order.get(f.wsi_id, len(order)))

        return features

    def _compute_dataset_stats(self):
        """Compute weighted mean and std across all features."""
        n_features_per_wsi = np.array([f.n_feats for f in self.features])
        means_per_wsi = np.array([f.mean for f in self.features])
        stds_per_wsi = np.array([f.std for f in self.features])

        total_features = np.sum(n_features_per_wsi)
        weights = n_features_per_wsi / total_features
        mean = np.sum(weights[:, None] * means_per_wsi, axis=0, dtype=np.float32)

        variance_components = stds_per_wsi**2 + (means_per_wsi - mean[None, :])**2
        std = np.sqrt(np.sum(weights[:, None] * variance_components, axis=0, dtype=np.float32))

        return mean, std

    def _prepare_pca(self) -> Dict[str, torch.Tensor]:
        """Load or compute PCA components."""
        whiten = bool(self.pca_project_kwargs.get("whiten", False))
        pca_path = os.path.join(
            self.feature_dir,
            f'pca_components_{self.pca_project_kwargs["n_components"]}'
            f'_pca_sample_rate_{self.pca_project_kwargs["pca_sample_rate"]}'
            f'_mean_centering_{str(self.mean_centering).lower()}'
            f'_variance_scaling_{str(self.variance_scaling).lower()}'
            f'_whiten_{str(whiten).lower()}'
            f'_{"_".join(self.splits)}.pt'
        )

        if os.path.exists(pca_path):
            log.info(f"Loading PCA components from {pca_path}")
            return torch.load(pca_path, weights_only=False)

        # Distributed training: let rank 0 compute PCA once and save it; other ranks wait for the file.
        if self.world_size > 1 and int(self.rank) != 0:
            timeout_s = float(self.pca_project_kwargs.get("pca_wait_timeout_s", 1800.0))
            poll_s = float(self.pca_project_kwargs.get("pca_wait_poll_s", 2.0))
            start = time.time()
            while not os.path.exists(pca_path):
                if (time.time() - start) > timeout_s:
                    raise RuntimeError(
                        f"Timed out waiting for PCA components to be created at {pca_path}. "
                        f"Either run a single-rank job once to generate PCA, or disable PCA projection."
                    )
                time.sleep(poll_s)
            log.info(f"Loading PCA components from {pca_path}")
            return torch.load(pca_path, weights_only=False)

        log.info("Computing PCA components...")

        def feature_iter():
            for feat in self.features:
                yield feat.features

        pca_stats = PCAProjection.compute_pca_stats(feature_iter(), self.pca_project_kwargs, cuda=True)
        torch.save(pca_stats, pca_path)
        log.info(f"Saved PCA components to {pca_path}")

        return pca_stats

    def __len__(self) -> int:
        if self.is_mil_features or self.bag_whole_slide:
            return len(self.features)
        return sum(len(f) for f in self.features)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.is_mil_features:
            # Random MIL sampling
            feature_idx = np.random.randint(0, len(self.features))
            return self._mil_samplers[feature_idx].sample_features_with_metadata()
        
        if self.bag_whole_slide:
            # Return all features for a slide
            feat = self.features[idx]
            slide_label = feat.wsi.slide_label
            if isinstance(slide_label, (float, np.floating)):
                label = torch.tensor(slide_label, dtype=torch.float)
            else:
                label = torch.tensor(slide_label, dtype=torch.long)
            
            return {
                'features': feat.features,
                'label': label,
                'wsi_id': str(feat.wsi_id),
            }

        # Sequential feature access
        cumsum = np.cumsum([0] + [len(f) for f in self.features])
        feat_idx = np.searchsorted(cumsum[1:], idx, side='right')
        local_idx = idx - cumsum[feat_idx]
        return self.features[feat_idx][local_idx]
