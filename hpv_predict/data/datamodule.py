import hydra
import pytorch_lightning as pl

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from patho_ml_lib.features.transforms import FeatureTransformPipeline, Normalize, PCAProjection


class HPVDataModule(pl.LightningDataModule):
    def __init__(self, cfg: DictConfig, world_size: int = 1, rank: int = 0):
        super().__init__()
        self.cfg = cfg
        self.ds_train = None
        self.ds_val = None
        self.dl_cfg = None
        self.world_size = world_size
        self.rank = rank
        self.is_regression: bool | None = None
        self.label_names: list[str] | None = None

    def setup(self, stage: str | None = None):
        data_node = self.cfg.data
        dataset_node = data_node.dataset

        # Cache dataloader config
        self.dl_cfg = data_node.dataloader

        if self.world_size > 1:
            self.dl_cfg.train.batch_size = max(1, self.dl_cfg.train.batch_size // self.world_size)
            self.dl_cfg.val.batch_size = max(1, self.dl_cfg.val.batch_size // self.world_size)

        if stage is None or stage == "fit":
            if self.ds_train is None:
                train_cfg = OmegaConf.to_container(dataset_node.train, resolve=True)
                # Inject world_size and rank into dataset factory kwargs
                if isinstance(train_cfg, dict):
                    train_cfg["world_size"] = self.world_size
                    train_cfg["rank"] = self.rank
                self.ds_train = hydra.utils.instantiate(train_cfg)
            if self.ds_val is None:
                # Instantiate val dataset without its own normalization/PCA; we'll attach train's pipeline
                val_cfg = OmegaConf.to_container(dataset_node.val, resolve=True)
                if isinstance(val_cfg, dict):
                    val_cfg["world_size"] = self.world_size
                    # Disable independent normalization/PCA for validation dataset
                    val_cfg["mean_centering"] = False
                    val_cfg["variance_scaling"] = False
                    val_cfg["pca_project"] = False
                self.ds_val = hydra.utils.instantiate(val_cfg)

                # Attach train normalization/PCA pipeline to validation features so both use identical transforms
                if getattr(self.ds_train, "mean_centering", False):
                    pipeline = FeatureTransformPipeline()
                    mean_t = torch.as_tensor(self.ds_train.mean)
                    std_t = torch.as_tensor(self.ds_train.std) if getattr(self.ds_train, "variance_scaling", False) else None
                    pipeline.add(Normalize(mean=mean_t, std=std_t))
                    if getattr(self.ds_train, "pca_project", False):
                        components = torch.as_tensor(self.ds_train.pca_components)
                        pipeline.add(PCAProjection(components=components))
                    for feat in self.ds_val.features:
                        feat.set_transform_pipeline(pipeline)
            self.is_regression = bool(self.ds_train.features[0].wsi._slide_labeler.is_regression)

        elif stage in ("validate", "test", "predict"):
            if self.ds_val is None:
                val_cfg = OmegaConf.to_container(dataset_node.val, resolve=True)
                self.ds_val = hydra.utils.instantiate(val_cfg)
            self.is_regression = bool(self.ds_val.features[0].wsi._slide_labeler.is_regression)

        # Prepare human-readable label names for classification modes
        if not self.is_regression:
            num_classes = int(self.cfg.model.num_classes)
            labeler = self.ds_train.features[0].wsi._slide_labeler
            self.label_names = [labeler.int_label_to_string(i) for i in range(num_classes)]

    def train_dataloader(self):
        return DataLoader(self.ds_train, **self.dl_cfg.train)

    def val_dataloader(self):
        return DataLoader(self.ds_val, **self.dl_cfg.val)

    


__all__ = ["HPVDataModule"]

