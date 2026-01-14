"""Feature transformation utilities for normalization and PCA projection."""

from __future__ import annotations

from typing import List, Optional, Dict
import logging

import torch
from tqdm import tqdm

log = logging.getLogger(__name__)


class FeatureTransformPipeline:
    """Sequential pipeline for feature transforms."""

    def __init__(self, transforms: List[object] | None = None):
        self.transforms: List[object] = transforms or []

    def add(self, transform: object) -> None:
        self.transforms.append(transform)

    def is_empty(self) -> bool:
        return len(self.transforms) == 0

    def remove(self, transform: object) -> None:
        """Remove the first transform that matches by identity."""
        try:
            idx = next(i for i, t in enumerate(self.transforms) if t is transform)
        except StopIteration:
            return
        del self.transforms[idx]

    def _apply_transforms(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for t in self.transforms:
            out = t(out)
        return out

    def output_dim(self, in_dim: int) -> int:
        """Return the last transform's output_dim if available; else fallback to in_dim."""
        if not self.transforms:
            return in_dim
        od = getattr(self.transforms[-1], 'output_dim', None)
        return int(od) if isinstance(od, int) and od > 0 else in_dim

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply pipeline to input tensor (1D or 2D vectors)."""
        if x.ndim in (1, 2):
            return self._apply_transforms(x)
        raise ValueError("FeatureTransformPipeline expects 1D or 2D tensors")

    def __len__(self) -> int:
        return len(self.transforms)


class Normalize:
    """
    Normalization transform supporting mean-centering and optional variance scaling.
    """

    def __init__(self, mean: torch.Tensor, std: Optional[torch.Tensor] = None):
        self.mean = mean
        self.std = std
        self.output_dim = int(mean.numel())

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(dtype=x.dtype, device=x.device)
        if self.std is not None:
            std = self.std.to(dtype=x.dtype, device=x.device)
            std = torch.clamp(std, min=1e-6)
            return (x - mean) / std
        return x - mean


class PCAProjection:
    """
    Linear PCA projection transform for vector features.
    
    Expects components of shape (K, D), applies x @ components.T
    """

    def __init__(
        self,
        components: torch.Tensor,
        component_std: Optional[torch.Tensor] = None,
        *,
        whiten: bool = False,
        eps: float = 1e-6,
    ):
        self.components = components
        self.whiten = bool(whiten)
        self.eps = float(eps)

        if self.whiten:
            if component_std is None:
                raise ValueError("component_std must be provided when whitening is enabled")
            self.component_std = component_std.clamp_min(self.eps)
        else:
            self.component_std = component_std

        self.output_dim = int(self.components.shape[0])

    def __str__(self) -> str:
        suffix = ", whiten=True" if self.whiten else ""
        return f"PCAProjection(n_components={self.output_dim}{suffix})"

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        components = self.components.to(dtype=x.dtype, device=x.device)
        proj = x @ components.T
        if self.whiten:
            std = self.component_std.to(dtype=proj.dtype, device=proj.device)
            proj = proj / std
        return proj

    @staticmethod
    @torch.no_grad()
    def compute_pca_stats(feature_iter, pca_project_kwargs: dict, cuda: bool = False) -> Dict[str, torch.Tensor]:
        """
        Compute PCA for tall-skinny matrices (N >> D) via eigen-decomposition of X^T X.
        Streams over an iterator of feature tensors to avoid materializing a single stacked matrix.
        """
        K = int(pca_project_kwargs['n_components'])
        rate = int(pca_project_kwargs['pca_sample_rate'])
        chunk_rows = int(pca_project_kwargs.get('chunk_rows', 20_000))

        use_cuda = bool(cuda and torch.cuda.is_available())
        device = torch.device('cuda') if use_cuda else torch.device('cpu')
        dtype = torch.float32

        G = None
        total_rows = 0

        try:
            torch.set_float32_matmul_precision('high')
        except Exception:
            pass

        for X in tqdm(feature_iter, desc='Computing PCA (X^T X)'):
            if X is None or X.ndim != 2 or X.shape[0] == 0:
                continue

            if G is None:
                D = int(X.shape[1])
                G = torch.zeros((D, D), dtype=dtype, device=device)

            step = max(1, rate)
            src_device = X.device
            n_rows = int(X.shape[0])

            for start in range(0, n_rows, step * chunk_rows):
                end = min(n_rows, start + step * chunk_rows)
                idx = torch.arange(start, end, step=step, device=src_device)
                if idx.numel() == 0:
                    continue

                Xchunk = X.index_select(0, idx).to(device=device, dtype=dtype, non_blocking=True)
                if Xchunk.numel() == 0:
                    continue

                finite = torch.isfinite(Xchunk).all(dim=1)
                if not finite.all():
                    Xchunk = Xchunk[finite]
                    if Xchunk.numel() == 0:
                        continue

                G.add_(Xchunk.transpose(0, 1).matmul(Xchunk))
                total_rows += int(Xchunk.shape[0])

        if G is None or total_rows == 0:
            raise ValueError("compute_pca_stats received no valid feature blocks")

        evals, evecs = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]

        components = evecs[:, :K].transpose(0, 1).contiguous().to('cpu')
        top_evals = evals[:K].to('cpu')

        variance = (top_evals / float(total_rows)).clamp_min(1e-12)
        component_std = torch.sqrt(variance)

        return {
            "components": components,
            "eigenvalues": top_evals,
            "component_std": component_std,
            "num_samples": torch.tensor(total_rows, dtype=torch.long),
        }
