# HPV Predict

A deep learning pipeline for predicting **HPV (Human Papillomavirus) status** from whole-slide histopathology images using Multiple Instance Learning (MIL).

---

## Overview

This project trains a gated attention-based MIL model to predict HPV-related labels from cervical cancer whole-slide images. It uses **pre-extracted tile embeddings** from pathology foundation models and aggregates hundreds of tile-level features into a single slide-level prediction using learned attention weights.

### Key Features

- **Gated Attention Pooling**: Multi-head attention mechanism for interpretable slide-level predictions
- **Multiple Label Modes**: Supports HPV detection, phylogenetic classification, and E6 ratio regression
- **Distributed Training**: Built-in support for multi-GPU training with automatic dataset sharding
- **Experiment Tracking**: Integrated Comet.ml logging with confusion matrix visualization
- **Flexible Configuration**: Hydra-based config system for easy hyperparameter management

---

## Quick Start

```bash
# 1. Clone and install
git clone <repository-url>
cd hpv_predict
pip install -r requirements.txt

# 2. Set data path (where your HDF5 features are stored)
export DATA_DIR=/path/to/your/data

# 3. Train (from project root)
python -m hpv_predict.entrypoints.train_classifier
```

> **Prerequisites**: Pre-computed HDF5 feature files for TCGA-CESC slides. See [Data Preparation Workflow](#data-preparation-workflow) for details.

---

## Data

### Dataset: TCGA-CESC

The default configuration uses the **TCGA-CESC** (Cervical Squamous Cell Carcinoma and Endocervical Adenocarcinoma) dataset from The Cancer Genome Atlas.

| Property | Value |
|----------|-------|
| **Source** | TCGA-CESC |
| **Train Split** | [`TCGA-CESC_train.csv`](lib/tcga/splits/TCGA-CESC_train.csv) |
| **Validation Split** | [`TCGA-CESC_test.csv`](lib/tcga/splits/TCGA-CESC_test.csv) |
| **All Slides** | [`TCGA-CESC_all.csv`](lib/tcga/splits/TCGA-CESC_all.csv) |

### Data Preparation Workflow

This project trains on pre-computed tile-level features, not raw whole-slide images. The full workflow consists of three steps:

```
Step 1              Step 2                  Step 3
Download WSIs  ───► Extract Features  ───► Train Model
(.svs files)       (HDF5 files)           (this project)
```

#### Step 1: Download Slides

Download TCGA-CESC whole-slide images from the [GDC Data Portal](https://portal.gdc.cancer.gov/). The complete list of slide IDs is provided in [`TCGA-CESC_all.csv`](lib/tcga/splits/TCGA-CESC_all.csv).

#### Step 2: Extract Features

Extract tile-level features from each slide using a pathology foundation model. The feature extraction pipeline:

1. **Loads the WSI** using OpenSlide
2. **Segments tissue regions** using HSV color space thresholding (SimpleTissueMask)
3. **Generates a patch grid** covering tissue regions at the target resolution
4. **Extracts embeddings** from each tile using a foundation model
5. **Saves features** to HDF5 format with patch coordinates and statistics

**Prerequisites:**
- Install OpenSlide system library: `apt-get install openslide-tools` (Linux) or `brew install openslide` (macOS)
- Authenticate with HuggingFace for model access: `huggingface-cli login`

**Supported Foundation Models:**

| Model | Description |
|-------|-------------|
| [**Virchow2**](https://huggingface.co/paige-ai/Virchow2) | Paige's pathology foundation model (2560-dim) |
| [**UNI2**](https://huggingface.co/MahmoodLab/UNI2-h) | Mass General/Harvard pathology model (1536-dim) |
| [**GigaPath**](https://huggingface.co/prov-gigapath/prov-gigapath) | Microsoft's pathology foundation model (1536-dim, 256×256 input) |

**Extract features for a single slide:**

```bash
python -m lib.features.extraction.extract_features \
    --wsi_path /path/to/TCGA-XX-XXXX.svs \
    --wsi_id TCGA-XX-XXXX \
    --output_dir $DATA_DIR/features \
    --model virchow2
```

**Extract features for multiple slides (batch processing):**

```bash
# Process all .svs files in a directory
for slide in /path/to/slides/*.svs; do
    wsi_id=$(basename "$slide" .svs)
    python -m lib.features.extraction.extract_features \
        --wsi_path "$slide" \
        --wsi_id "$wsi_id" \
        --output_dir $DATA_DIR/features \
        --model virchow2
done
```

**Available options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--wsi_path` | (required) | Path to the WSI file |
| `--wsi_id` | (required) | Unique slide identifier |
| `--output_dir` | (required) | Output directory for features |
| `--model` | `virchow2` | Model to use (`virchow2`, `uni2`, `gigapath`) |
| `--patch_size` | `224` | Patch size in pixels |
| `--patch_mpp` | `0.5` | Target microns per pixel |
| `--overlap_ratio` | `0.0` | Overlap between adjacent patches |
| `--batch_size` | `256` | Batch size for inference |
| `--num_workers` | `12` | Data loading workers |

**Output HDF5 structure:**

| Key | Type | Description |
|-----|------|-------------|
| `attrs['wsi_id']` | Attribute | Slide identifier (string) |
| `data/feats` | Dataset | Feature tensor of shape `(N_tiles, D)` |
| `data.attrs['feats_mean']` | Attribute | Per-slide feature mean |
| `data.attrs['feats_std']` | Attribute | Per-slide feature std |

**File organization:**

The extraction script creates the following directory structure:

```
$DATA_DIR/features/
└── Virchow2Model/
    └── PG_mpp-0_5_ovr-0_0_p-224_m-SimpleTissueMask_mp-intersects/
        ├── TCGA-C5-A1BF-01Z-00-DX1.h5
        ├── TCGA-C5-A1BI-01Z-00-DX1.h5
        └── ...
```

To match the default training config, set your output directory to:
```bash
--output_dir $DATA_DIR/features
```

#### Step 3: Train

Set the data directory and run training:

```bash
export DATA_DIR=/path/to/your/data
python -m hpv_predict.entrypoints.train_classifier
```

> **Note**: Run all commands from the project root directory.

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

| Class | Clade | HPV Strains |
|-------|-------|-------------|
| 0 | A9 (Alpha-9) | 16, 31, 33, 35, 52, 58 |
| 1 | A7 (Alpha-7) | 18, 39, 45, 59, 68, 70 |

> **Note**: Slides with other HPV types or `negative` labels are excluded in this mode.

#### 3. `E6Ratio` — E6 Transcript Ratio (Regression)

Regression task predicting the ratio of unspliced to spliced E6 transcripts.

| Output | Description |
|--------|-------------|
| `log1p(ratio)` | Log-transformed E6 unspliced/spliced ratio |

> **Note**: The model automatically switches to regression loss (MSE) and regression metrics when this mode is selected.

### Configuring Label Mode

Set the label mode in `hpv_predict/configs/data/data.yaml`:

```yaml
feature_kwargs:
  slide_labeler:
    _target_: lib.tcga.HPVConsensusLabeler
    mode:
      _target_: lib.tcga.HPVLabelMode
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

- PyTorch & PyTorch Lightning
- Hydra (configuration management)
- h5py (HDF5 file reading)
- Comet.ml (experiment tracking, optional)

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

#### Model (`hpv_predict/configs/model/model.yaml`)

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

#### Data (`hpv_predict/configs/data/data.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `mil_sampler_args.n_features` | 512 | Tiles sampled per slide (training) |
| `bag_whole_slide` | True | Use all tiles for validation |
| `pca_project_kwargs.n_components` | 64 | PCA output dimensions |

#### Trainer (`hpv_predict/configs/trainer/trainer.yaml`)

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

Edit `hpv_predict/configs/logger/logger.yaml` directly:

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
├── README.md
├── requirements.txt
├── hpv_predict/              # Main package
│   ├── configs/              # Hydra configuration files
│   │   ├── default.yaml
│   │   ├── data/
│   │   ├── model/
│   │   ├── trainer/
│   │   └── logger/
│   ├── data/
│   │   └── datamodule.py     # PyTorch Lightning DataModule
│   ├── entrypoints/
│   │   └── train_classifier.py   # Main training script
│   ├── models/
│   │   └── hpv_classifier.py     # MIL model definition
│   └── utils/
│       └── check_annotations.py
└── lib/                      # Self-contained library modules
    ├── comet/                # Comet.ml logging wrapper
    │   └── logger.py
    ├── data/                 # WSI handling and patch sampling
    │   ├── wsi.py            # WSI wrapper class
    │   ├── masking/          # Tissue segmentation
    │   │   └── simple_tissue_mask.py
    │   └── patch_sampler/    # Patch grid generation
    │       └── patch_grid.py
    ├── features/             # Feature extraction, loading, transforms
    │   ├── dataset.py        # HDF5 feature dataset
    │   ├── transforms.py     # Normalize, PCA transforms
    │   ├── extraction/       # Feature extraction from WSIs
    │   │   └── extract_features.py
    │   └── models/           # Foundation model wrappers
    │       ├── virchow2.py
    │       ├── uni2.py
    │       └── gigapath.py
    ├── tcga/                 # TCGA-CESC specific code
    │   ├── hpv_labeler.py    # HPV consensus labeler
    │   ├── data/
    │   │   └── hpv_consensus.csv
    │   └── splits/           # Train/test split CSVs
    │       ├── TCGA-CESC_train.csv
    │       ├── TCGA-CESC_test.csv
    │       └── TCGA-CESC_all.csv
    └── util/                 # Utility modules
        ├── console_logger.py
        ├── image_util.py
        └── wsi_util.py
```
