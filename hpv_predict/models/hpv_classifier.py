from __future__ import annotations

from typing import Tuple, Optional

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassPrecision, MulticlassRecall, MulticlassF1Score
from torchmetrics.regression import (
    MeanAbsoluteError,
    MeanSquaredError,
    R2Score,
    ExplainedVariance,
    MeanAbsolutePercentageError,
)

import patho_ml_lib.util.comet_logger as comet_logger


class GatedAttentionPooling(nn.Module):
    """Gated multi-head attention pooling for Multiple Instance Learning."""

    def __init__(self, input_dim: int, attn_dim: int, dropout: float = 0.0, num_heads: int = 1):
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be >= 1")

        self.input_dim = input_dim
        self.attn_dim = attn_dim
        self.num_heads = num_heads

        self.att_v = nn.Linear(input_dim, attn_dim * num_heads, bias=False)
        self.att_u = nn.Linear(input_dim, attn_dim * num_heads, bias=False)
        self.att_weights = nn.Parameter(torch.empty(num_heads, attn_dim))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.att_v.weight)
        nn.init.xavier_uniform_(self.att_u.weight)
        nn.init.xavier_uniform_(self.att_weights)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate instance embeddings using gated attention.

        Args:
            x: Instance embeddings with shape (batch, num_instances, embed_dim).

        Returns:
            pooled: Bag-level embeddings with shape (batch, num_heads * embed_dim).
            attn_scores: Attention weights per head with shape (batch, num_heads, num_instances).
        """

        batch_size, num_instances, _ = x.shape

        v = torch.tanh(self.att_v(x))
        u = torch.sigmoid(self.att_u(x))
        gated = self.dropout(v * u)

        gated = gated.view(batch_size, num_instances, self.num_heads, self.attn_dim)
        logits = torch.einsum("bnhd,hd->bnh", gated, self.att_weights)
        attn_scores = torch.softmax(logits, dim=1).permute(0, 2, 1)  # (batch, num_heads, num_instances)

        pooled = torch.ops.aten.bmm(attn_scores, x)
        pooled = pooled.reshape(batch_size, self.num_heads * self.input_dim)
        return pooled, attn_scores


class HPVClassifier(pl.LightningModule):
    def __init__(self, cfg, is_regression: bool, label_names: Optional[list[str]] = None):
        super().__init__()
        self.cfg = cfg
        model_cfg = getattr(cfg, "model", cfg)

        in_features = int(model_cfg.in_features)
        embed_dim = int(model_cfg.embed_dim)
        attn_dim = int(model_cfg.attn_dim)
        # is_regression controls head/metrics
        self.is_regression = bool(is_regression)
        dropout = float(model_cfg.dropout)
        num_heads = int(getattr(model_cfg, "num_heads", 1))

        self.instance_encoder = nn.Sequential(
            nn.Linear(in_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        self.pooling = GatedAttentionPooling(embed_dim, attn_dim, dropout=dropout, num_heads=num_heads)
        pooled_dim = embed_dim * num_heads

        # Classification head by default; regression uses single output
        # Build only the required prediction head
        if self.is_regression:
            self.pred_head = nn.Sequential(
                nn.Linear(pooled_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, 1),
            )
            self._head_type = "regression"
        else:
            # Require num_classes only for classification
            num_classes = int(model_cfg.num_classes)
            self.pred_head = nn.Sequential(
                nn.Linear(pooled_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, num_classes),
            )
            self._head_type = "classification"
            self._num_classes = num_classes

        # Provided label names for classification confusion matrix logging
        self.label_names: Optional[list[str]] = None
        if label_names is not None:
            self.label_names = [str(x) for x in label_names]

        self.save_hyperparameters(ignore=["cfg"])

        # Metrics (build only what's needed if known)
        self.train_cls_metrics = None
        self.val_cls_metrics = None
        self.train_reg_metrics = None
        self.val_reg_metrics = None
        self.train_reg_metrics_raw = None
        self.val_reg_metrics_raw = None

        if self._head_type == "classification":
            num_classes = int(model_cfg.num_classes)
            metric_kwargs = dict(num_classes=num_classes, average="macro")
            self.train_cls_metrics = MetricCollection({
                "precision": MulticlassPrecision(**metric_kwargs),
                "recall": MulticlassRecall(**metric_kwargs),
                "f1": MulticlassF1Score(**metric_kwargs),
            })
            self.val_cls_metrics = MetricCollection({
                "precision": MulticlassPrecision(**metric_kwargs),
                "recall": MulticlassRecall(**metric_kwargs),
                "f1": MulticlassF1Score(**metric_kwargs),
            })
        elif self._head_type == "regression":
            self.train_reg_metrics = MetricCollection({
                "mae": MeanAbsoluteError(),
                "rmse": MeanSquaredError(squared=False),
                "r2": R2Score(),
                "explained_var": ExplainedVariance(),
                "mape": MeanAbsolutePercentageError(),
            })
            self.val_reg_metrics = MetricCollection({
                "mae": MeanAbsoluteError(),
                "rmse": MeanSquaredError(squared=False),
                "r2": R2Score(),
                "explained_var": ExplainedVariance(),
                "mape": MeanAbsolutePercentageError(),
            })
            # Parallel metrics on original (expm1) scale
            self.train_reg_metrics_raw = MetricCollection({
                "mae": MeanAbsoluteError(),
                "rmse": MeanSquaredError(squared=False),
                "r2": R2Score(),
                "explained_var": ExplainedVariance(),
                "mape": MeanAbsolutePercentageError(),
            })
            self.val_reg_metrics_raw = MetricCollection({
                "mae": MeanAbsoluteError(),
                "rmse": MeanSquaredError(squared=False),
                "r2": R2Score(),
                "explained_var": ExplainedVariance(),
                "mape": MeanAbsolutePercentageError(),
            })

        # Buffers to collect validation predictions (argmax) and targets per-batch during an epoch
        self._val_preds_batches: list[torch.Tensor] = []
        self._val_targets_batches: list[torch.Tensor] = []
        # Expose concatenated tensors for the last completed validation epoch
        self.last_val_preds: Optional[torch.Tensor] = None
        self.last_val_targets: Optional[torch.Tensor] = None

    def _compute_logits_and_attn(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"Expected input of shape (batch, instances, features), got {x.shape}")

        batch_size, num_instances, feature_dim = x.shape
        x = x.view(batch_size * num_instances, feature_dim)
        instance_embeddings = self.instance_encoder(x).view(batch_size, num_instances, -1)
        bag_embeddings, attn_scores = self.pooling(instance_embeddings)
        logits = self.pred_head(bag_embeddings)
        return logits, attn_scores

    def _compute_regression_and_attn(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"Expected input of shape (batch, instances, features), got {x.shape}")

        batch_size, num_instances, feature_dim = x.shape
        x = x.view(batch_size * num_instances, feature_dim)
        instance_embeddings = self.instance_encoder(x).view(batch_size, num_instances, -1)
        bag_embeddings, attn_scores = self.pooling(instance_embeddings)
        value = self.pred_head(bag_embeddings)
        return value.squeeze(-1), attn_scores

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._head_type == "regression":
            values, _ = self._compute_regression_and_attn(x)
            return values
        logits, _ = self._compute_logits_and_attn(x)
        return logits

    def _shared_step(self, batch, stage: str):
        inputs, targets = batch["features"], batch["label"]
        if self.is_regression:
            preds, attn_scores = self._compute_regression_and_attn(inputs)
            loss = F.mse_loss(preds, targets.float())
        else:
            logits, attn_scores = self._compute_logits_and_attn(inputs)
            # Classification loss with optional label smoothing
            label_smoothing = float(getattr(self.cfg.model, "label_smoothing", 0.0))
            loss = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)

        # Attention entropy regularization (encourage distributed attention over instances)
        attn_entropy_weight = float(getattr(self.cfg.model, "attn_entropy_weight", 0.0))
        if attn_entropy_weight > 0.0:
            probs = attn_scores.clamp_min(1e-8)
            entropy_loss = (probs * probs.log()).sum(dim=2).mean()  # equals -H averaged over heads and batch
            loss = loss + attn_entropy_weight * entropy_loss
        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=True, on_epoch=True)

        if self.is_regression:
            # Log-space metrics (targets already log1p-transformed by labeler)
            if self.train_reg_metrics is not None and stage == "train":
                self.train_reg_metrics.update(preds, targets.float())
            elif self.val_reg_metrics is not None and stage == "val":
                self.val_reg_metrics.update(preds, targets.float())

            # Raw-scale metrics using inverse transform
            preds_raw = torch.expm1(preds)
            targets_raw = torch.expm1(targets.float())
            # Clamp to avoid tiny negatives due to numerical issues
            preds_raw = torch.clamp(preds_raw, min=0.0)
            targets_raw = torch.clamp(targets_raw, min=0.0)

            if self.train_reg_metrics_raw is not None and stage == "train":
                self.train_reg_metrics_raw.update(preds_raw, targets_raw)
            elif self.val_reg_metrics_raw is not None and stage == "val":
                self.val_reg_metrics_raw.update(preds_raw, targets_raw)
        else:
            preds = torch.argmax(logits, dim=1)
            acc = (preds == targets).float().mean()
            self.log(f"{stage}_acc", acc, prog_bar=True, on_step=True, on_epoch=True)
            if self.train_cls_metrics is not None and stage == "train":
                self.train_cls_metrics.update(logits, targets)
            elif self.val_cls_metrics is not None and stage == "val":
                self.val_cls_metrics.update(logits, targets)
                # Collect predictions/targets for analysis after the epoch
                self._val_preds_batches.append(preds.detach().cpu())
                self._val_targets_batches.append(targets.detach().cpu())

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def on_train_epoch_end(self):
        # Log only available metrics
        if self.train_cls_metrics is not None:
            cls_metrics = self.train_cls_metrics.compute()
            for name, value in cls_metrics.items():
                self.log(f"train_{name}", value, prog_bar=True, on_step=False, on_epoch=True)
            self.train_cls_metrics.reset()

        if self.train_reg_metrics is not None:
            reg_metrics = self.train_reg_metrics.compute()
            for name, value in reg_metrics.items():
                self.log(f"train_{name}", value, prog_bar=True, on_step=False, on_epoch=True)
            self.train_reg_metrics.reset()
        if self.train_reg_metrics_raw is not None:
            reg_metrics_raw = self.train_reg_metrics_raw.compute()
            for name, value in reg_metrics_raw.items():
                self.log(f"train_{name}_raw", value, prog_bar=True, on_step=False, on_epoch=True)
            self.train_reg_metrics_raw.reset()

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return

        if self.val_cls_metrics is not None:
            cls_metrics = self.val_cls_metrics.compute()
            for name, value in cls_metrics.items():
                self.log(f"val_{name}", value, prog_bar=True, on_step=False, on_epoch=True)
        if self.val_reg_metrics is not None:
            reg_metrics = self.val_reg_metrics.compute()
            for name, value in reg_metrics.items():
                self.log(f"val_{name}", value, prog_bar=True, on_step=False, on_epoch=True)
        if self.val_reg_metrics_raw is not None:
            reg_metrics_raw = self.val_reg_metrics_raw.compute()
            for name, value in reg_metrics_raw.items():
                self.log(f"val_{name}_raw", value, prog_bar=True, on_step=False, on_epoch=True)

        # Concatenate and expose validation predictions/targets for the just-finished epoch
        if len(self._val_preds_batches) > 0:
            self.last_val_preds = torch.cat(self._val_preds_batches, dim=0)
            self.last_val_targets = torch.cat(self._val_targets_batches, dim=0)
        else:
            self.last_val_preds = torch.empty(0)
            self.last_val_targets = torch.empty(0)
        # Clear batch buffers for the next epoch
        self._val_preds_batches.clear()
        self._val_targets_batches.clear()

        if self.val_cls_metrics is not None:
            self.val_cls_metrics.reset()
        if self.val_reg_metrics is not None:
            self.val_reg_metrics.reset()
        if self.val_reg_metrics_raw is not None:
            self.val_reg_metrics_raw.reset()

        # Log confusion matrix to Comet for classification tasks
        try:
            if self._head_type == "classification" and getattr(self, "last_val_preds", None) is not None and self.last_val_preds.numel() > 0:
                # Access active comet experiment if initialized
                experiment = comet_logger.experiment
                y_true_int = self.last_val_targets.detach().cpu().tolist()
                y_pred_int = self.last_val_preds.detach().cpu().tolist()

                experiment.log_confusion_matrix(
                    y_true=y_true_int,
                    y_predicted=y_pred_int,
                    labels=self.label_names
                )
        except Exception:
            # Never break validation due to logging issues
            pass

    def configure_optimizers(self):
        optimizer_cfg = self.cfg.model.optimizer
        name = str(optimizer_cfg.name).lower()
        lr = float(optimizer_cfg.lr)
        weight_decay = float(optimizer_cfg.weight_decay)
        betas = tuple(optimizer_cfg.adam_betas)

        if name == "adamw":
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
        elif name == "adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=lr, betas=betas)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_cfg.name}")

        if hasattr(self.cfg.model, "lr_scheduler"):
            scheduler_cfg = self.cfg.model.lr_scheduler
            scheduler = hydra.utils.instantiate(scheduler_cfg, optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                },
            }

        return optimizer


__all__ = ["HPVClassifier"]

