# HPV Predict

A deep learning pipeline for predicting **HPV (Human Papillomavirus) status** from whole-slide histopathology images using Multiple Instance Learning (MIL).

---

## Overview

This project trains a gated attention-based MIL model to predict HPV-related labels from cervical cancer whole-slide images. It uses **pre-extracted tile embeddings** from pathology foundation models (e.g., Virchow2, UNI2, GigaPath) and aggregates hundreds of tile-level features into a single slide-level prediction using learned attention weights.

### Key Features

- **Gated Attention Pooling**: Multi-head attention mechanism for interpretable slide-level predictions
- **Multiple Label Modes**: Supports HPV detection, phylogenetic classification, and E6 ratio regression
- **Distributed Training**: Built-in support for multi-GPU training with automatic dataset sharding
- **Experiment Tracking**: Integrated Comet.ml logging with confusion matrix visualization
- **Flexible Configuration**: Hydra-based config system for easy hyperparameter management

---

## Data

### Workflow: Pre-computed Features

> **Important**: This pipeline does **not** process raw WSI files directly. It operates on **pre-extracted tile-level features** stored in HDF5 format. Feature extraction must be performed separately using `patho_ml_lib` before training.

```
┌─────────────────┐      patho_ml_lib       ┌─────────────────┐      hpv_predict       ┌─────────────────┐
│   Raw WSIs      │  ───────────────────►   │  HDF5 Features  │  ───────────────────►  │   MIL Model     │
│   (.svs, etc.)  │   feature extraction    │  (per slide)    │      training          │   Predictions   │
└─────────────────┘                         └─────────────────┘                        └─────────────────┘
```

### Supported Foundation Models

Features can be extracted using any of the following pathology foundation models (via `patho_ml_lib`):

| Model | Class | Description |
|-------|-------|-------------|
| [**Virchow2**](https://huggingface.co/paige-ai/Virchow2) | `Virchow2Model` | Paige's pathology foundation model |
| [**UNI2**](https://huggingface.co/MahmoodLab/UNI2-h) | `Uni2Model` | Mass General/Harvard pathology model |
| [**GigaPath**](https://huggingface.co/prov-gigapath/prov-gigapath) | `GigapathModel` | Microsoft's pathology foundation model |

### Feature Storage Structure

Features are stored as HDF5 files, **one file per slide**:

```
<feature_root>/
├── <slide_id_1>.h5
├── <slide_id_2>.h5
├── ...
└── <slide_id_N>.h5
```

The path convention used in the default config:

```
/data/features/<DatasetName>/<ModelName>/PG_mpp-<mpp>_ovr-<overlap>_p-<patch_size>_<mask_info>/
```

Example:

```
/data/features/TCGADataset/Virchow2Model/PG_mpp-0_5_ovr-0_0_p-224_m-SimpleTissueMask_mp-intersects/
```

#### HDF5 File Structure

Each `.h5` file contains:

| Key | Description |
|-----|-------------|
| `attrs['wsi_id']` | Slide identifier |
| `attrs['feature_extractor']` | Model used for extraction |
| `data/feats` | Feature tensor of shape `(N_tiles, D)` |
| `data/feats_mean` | Per-slide feature mean |
| `data/feats_std` | Per-slide feature std |
| `patch_grid/` | Tile coordinate metadata |
| `mask/` | (Optional) Tissue mask used during extraction |

### Data Preparation

This section describes how to download TCGA slides and compute features using `patho_ml_lib`.

#### 1. Environment Setup

Set the `DATA_DIR` environment variable to your data root directory:

```bash
export DATA_DIR=/path/to/your/data
```

This directory will contain both raw WSIs and computed features.

#### 2. WSI Storage Structure

TCGA slides must be organized by cohort under `$DATA_DIR/TCGA/`:

```
$DATA_DIR/
└── TCGA/
    └── TCGA-CESC/
        ├── TCGA-C5-A1BF-01Z-00-DX1.svs
        ├── TCGA-C5-A1BI-01Z-00-DX1.svs
        └── ...
```

#### 3. Downloading TCGA Slides

TCGA slides can be downloaded using the GDC Data Transfer Tool. First, install `gdc-client`:

```bash
# Download from: https://gdc.cancer.gov/access-data/gdc-data-transfer-tool
# Or via conda:
conda install -c bioconda gdc-client
```

All TCGA-CESC slide IDs are listed in `patho_ml_lib/datasets/tcga/splits/TCGA-CESC_all.csv`. Download all slides with:

```python
import os
import pandas as pd
from patho_ml_lib.datasets.tcga.api.download_tcga_slide import download_tcga_slide
from patho_ml_lib.datasets.tcga.splits import __file__ as splits_path

# Load all TCGA-CESC slide IDs
splits_dir = os.path.dirname(splits_path)
df = pd.read_csv(os.path.join(splits_dir, 'TCGA-CESC_all.csv'))

# Download each slide
save_dir = os.path.join(os.environ['DATA_DIR'], 'TCGA', 'TCGA-CESC')
os.makedirs(save_dir, exist_ok=True)

for slide_id in df['id']:
    # Extract base name (without UUID suffix)
    base_name = slide_id.split('.')[0]
    save_path = os.path.join(save_dir, f'{base_name}.svs')
    
    if not os.path.exists(save_path):
        print(f'Downloading {base_name}...')
        download_tcga_slide(slide_id, save_path)
```

#### 4. Computing Features

Once slides are downloaded, compute features using `patho_ml_lib`:

```bash
# Compute features for a single slide
python -m patho_ml_lib.features.compute.compute_features \
    wsi.id=TCGA-C5-A1BF-01Z-00-DX1

# Use a different model
python -m patho_ml_lib.features.compute.compute_features \
    wsi.id=TCGA-C5-A1BF-01Z-00-DX1 \
    model._target_=patho_ml_lib.features.models.uni2.Uni2Model

# Change patch sampling parameters
python -m patho_ml_lib.features.compute.compute_features \
    wsi.id=TCGA-C5-A1BF-01Z-00-DX1 \
    wsi.patch_sampler_cfg.patch_mpp=0.5 \
    wsi.patch_sampler_cfg.patch_size=224
```

Default feature computation settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model` | `Virchow2Model` | Foundation model for feature extraction |
| `patch_mpp` | 0.5 | Microns per pixel for patch sampling |
| `patch_size` | 224 | Patch size in pixels |
| `overlap_ratio` | 0.0 | Overlap between adjacent patches |
| `batch_size` | 256 | Batch size for inference |

Features are saved to:

```
$DATA_DIR/features/<DatasetName>/<ModelName>/<PatchGridConfig>/<slide_id>.h5
```

### Dataset: TCGA-CESC

The default configuration uses the **TCGA-CESC** (Cervical Squamous Cell Carcinoma and Endocervical Adenocarcinoma) dataset from The Cancer Genome Atlas.

| Property | Value |
|----------|-------|
| **Source** | TCGA-CESC |
| **Train Split** | `TCGA-CESC_train` |
| **Validation Split** | `TCGA-CESC_test` |

### HPV Label Modes

The `HPVConsensusLabeler` supports three labeling strategies via the `HPVLabelMode` enum:

#### 1. `HPVPosNeg` — HPV Presence Detection (Classification)

Binary classification of HPV presence versus absence.

| Class | Label | Description |
|-------|-------|-------------|
| 0 | HPVNeg | Slides labeled as `negative*` (HPV-negative tumors) |
| 1 | HPVPos | Slides labeled with any HPV genotype (`HPV16`, `HPV18`, etc.) |

#### 2. `A9vsA7` — Phylogenetic Clade Classification (Classification)

Stratification of high-risk HPV into two major phylogenetic clades: Alpha-9 (HPV16-like) versus Alpha-7 (HPV18-like).

| Class | Clade | HPV Strains | Clinical Association |
|-------|-------|-------------|---------------------|
| 0 | A9 (Alpha-9) | 16, 31, 33, 35, 52, 58 | Most common in squamous cell carcinomas |
| 1 | A7 (Alpha-7) | 18, 39, 45, 59, 68, 70 | More associated with adenocarcinomas |

> **Note**: Slides with other HPV types or `negative` labels are excluded in this mode.

#### 3. `E6Ratio` — E6 Transcript Ratio (Regression)

Regression task predicting the ratio of unspliced to spliced E6 transcripts.

| Output | Description |
|--------|-------------|
| `log1p(ratio)` | Log-transformed E6 unspliced/spliced ratio |

> **Note**: The model automatically switches to regression loss (MSE) and regression metrics when this mode is selected.

### Configuring Label Mode

Set the label mode in `configs/data/data.yaml`:

```yaml
feature_kwargs:
  slide_labeler:
    _target_: patho_ml_lib.datasets.tcga.metadata.hpv_consensus_labeler.HPVConsensusLabeler
    mode:
      _target_: patho_ml_lib.datasets.tcga.metadata.hpv_consensus_labeler.HPVLabelMode
      _args_: [HPVPosNeg]  # Options: HPVPosNeg, A9vsA7, E6Ratio
```

Or override via command line:

```bash
# Train HPV positive vs negative classifier
python -m hpv_predict.entrypoints.train_classifier \
    'data.dataset.base.feature_kwargs.slide_labeler.mode._args_=[HPVPosNeg]'

# Train E6 ratio regression model
python -m hpv_predict.entrypoints.train_classifier \
    'data.dataset.base.feature_kwargs.slide_labeler.mode._args_=[E6Ratio]'
```

### Runtime Feature Preprocessing

During training, the following transforms are applied to the pre-extracted features:

1. **Mean Centering**: Features are zero-centered using dataset statistics
2. **Variance Scaling**: Normalized to unit variance
3. **PCA Projection**: Reduced to 64 dimensions (configurable via `pca_project_kwargs.n_components`)

---

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd hpv_predict

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- PyTorch Lightning
- Hydra
- patho_ml_lib (internal pathology ML library)
- Comet.ml (for experiment tracking)

---

## Configuration

The project uses [Hydra](https://hydra.cc/) for configuration management. All configs are located in `hpv_predict/configs/`.

### Config Structure

```
configs/
├── default.yaml          # Main config (composes all groups)
├── data/
│   └── data.yaml         # Dataset and dataloader settings
├── model/
│   └── model.yaml        # Model architecture and optimizer
├── trainer/
│   └── trainer.yaml      # PyTorch Lightning trainer settings
└── logger/
    └── logger.yaml       # Logging configuration
```

### Key Configuration Options

#### Model (`configs/model/model.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `in_features` | 64 | Input feature dimension (after PCA) |
| `embed_dim` | 512 | Hidden embedding dimension |
| `attn_dim` | 128 | Attention mechanism dimension |
| `num_heads` | 4 | Number of attention heads |
| `num_classes` | 2 | Number of output classes |
| `dropout` | 0.3 | Dropout rate |
| `label_smoothing` | 0.05 | Label smoothing for cross-entropy |
| `attn_entropy_weight` | 0.1 | Attention entropy regularization |

#### Data (`configs/data/data.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mil_sampler_args.n_features` | 512 | Tiles sampled per slide (training) |
| `bag_whole_slide` | True | Use all tiles for validation |
| `pca_project_kwargs.n_components` | 64 | PCA output dimensions |

#### Trainer (`configs/trainer/trainer.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_epochs` | 100 | Maximum training epochs |
| `devices` | 1 | Number of GPUs |
| `gradient_clip_val` | 1.0 | Gradient clipping threshold |
| `precision` | 32-true | Training precision |

---

## Training

### Basic Training

```bash
python -m hpv_predict.entrypoints.train_classifier
```

### Override Configuration

Use Hydra's override syntax to modify settings:

```bash
# Change learning rate and batch size
python -m hpv_predict.entrypoints.train_classifier \
    model.optimizer.lr=5e-5 \
    data.dataloader.train.batch_size=64

# Train for more epochs with multiple GPUs
python -m hpv_predict.entrypoints.train_classifier \
    trainer.max_epochs=200 \
    trainer.devices=4

# Use a different random seed
python -m hpv_predict.entrypoints.train_classifier seed=123
```

### Multi-GPU Training

The pipeline automatically handles distributed training:

```bash
# Train on 4 GPUs
python -m hpv_predict.entrypoints.train_classifier trainer.devices=4
```

Batch sizes are automatically adjusted per-GPU, and the dataset is sharded across workers.

---

## Model Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    HPVClassifier                        │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Input: (batch, n_tiles, 64)                           │
│              │                                          │
│              ▼                                          │
│  ┌─────────────────────────┐                           │
│  │   Instance Encoder      │  Linear → LayerNorm →     │
│  │   (per-tile MLP)        │  GELU → Dropout → ...     │
│  └─────────────────────────┘                           │
│              │                                          │
│              ▼                                          │
│  (batch, n_tiles, 512)                                 │
│              │                                          │
│              ▼                                          │
│  ┌─────────────────────────┐                           │
│  │  Gated Attention Pool   │  4 attention heads        │
│  │  (MIL aggregation)      │  tanh ⊙ sigmoid gating    │
│  └─────────────────────────┘                           │
│              │                                          │
│              ▼                                          │
│  (batch, 2048)  [4 heads × 512 dim]                    │
│              │                                          │
│              ▼                                          │
│  ┌─────────────────────────┐                           │
│  │   Prediction Head       │  Classification: MLP → C  │
│  │                         │  Regression: MLP → 1      │
│  └─────────────────────────┘                           │
│              │                                          │
│              ▼                                          │
│  Output: (batch, C) class logits                       │
│      or: (batch,) regression values                    │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## Metrics

### Classification Modes (`HPVPosNeg`, `A9vsA7`)

| Metric | Description |
|--------|-------------|
| **Loss** | Cross-entropy with optional label smoothing |
| **Accuracy** | Per-step and per-epoch accuracy |
| **Precision** | Macro-averaged precision |
| **Recall** | Macro-averaged recall |
| **F1** | Macro-averaged F1 score |
| **Confusion Matrix** | Logged to Comet.ml each validation epoch |

### Regression Mode (`E6Ratio`)

| Metric | Description |
|--------|-------------|
| **Loss** | Mean Squared Error (MSE) |
| **MAE** | Mean Absolute Error |
| **RMSE** | Root Mean Squared Error |
| **R²** | Coefficient of determination |
| **Explained Variance** | Explained variance score |
| **MAPE** | Mean Absolute Percentage Error |

> **Note**: Regression metrics are logged in both log-space (as trained) and raw-scale (via `expm1` inverse transform) for interpretability.

---

## Experiment Tracking

Experiments are logged to [Comet.ml](https://www.comet.ml/) for visualization and comparison.

### Setup

To enable Comet.ml tracking, you need to configure your credentials. There are two ways to do this:

#### Option 1: Environment Variables (Recommended)

Set the following environment variables before running training:

```bash
export COMET_API_KEY="your-api-key-here"
export COMET_WORKSPACE="your-workspace"
export COMET_PROJECT_NAME="hpv_predict"  # optional, defaults to hpv_predict
```

You can get your API key from [Comet.ml Settings](https://www.comet.ml/account-settings/apiKeys).

#### Option 2: Configuration File

Edit `configs/logger/logger.yaml` directly:

```yaml
comet:
  workspace: your-workspace
  project_name: hpv_predict
  api_key: your-api-key-here
  disabled: false
  tags: ["hpv", "mil"]
```

### Disabling Tracking

To run without Comet.ml logging:

```bash
python -m hpv_predict.entrypoints.train_classifier comet.disabled=true
```

Or leave `api_key` empty in the configuration.

### What Gets Logged

When enabled, Comet.ml tracks:

- **Hyperparameters**: Full Hydra configuration
- **Metrics**: Training/validation loss, accuracy, precision, recall, F1
- **Confusion Matrices**: Logged each validation epoch (classification modes)
- **Tags**: Configurable experiment tags for filtering

### Model Checkpoints

Checkpoints are saved locally by PyTorch Lightning (independent of Comet.ml):

- Top 3 checkpoints by validation loss
- Last checkpoint (`last.ckpt`)

---

## Project Structure

```
hpv_predict/
├── configs/                  # Hydra configuration files
│   ├── default.yaml
│   ├── data/
│   ├── model/
│   ├── trainer/
│   └── logger/
├── data/
│   ├── __init__.py
│   └── datamodule.py         # PyTorch Lightning DataModule
├── entrypoints/
│   ├── __init__.py
│   └── train_classifier.py   # Main training script
├── models/
│   ├── __init__.py
│   └── hpv_classifier.py     # MIL model definition
└── utils/
    ├── __init__.py
    └── check_annotations.py
```
