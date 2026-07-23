# CSC3109 Aerial Image Classification

This repository contains the implementation for the CSC3109 Machine Learning group project. The project focuses on building a deep learning image-classification system for aerial scene recognition using a dedicated dataset partition provided to the team.

The task is to classify aerial images into four visually similar categories. Each category contains 700 training images and 100 held-out validation images. The held-out set is used only for final evaluation. The project includes data exploration, preprocessing, augmentation, model training, hyperparameter tuning, evaluation, and containerised deployment.

## Project Structure

```text
.
├── data/                     # Dataset directory, not committed to Git
│   ├── set 26/               # Training set
│   └── val 26/               # Held-out evaluation set
├── notebooks/                # Jupyter/Google Colab notebooks
├── pyproject.toml            # Project dependencies and uv configuration
├── README.md
├── requirements-colab.txt    # Exported requirements for Google Colab
└── uv.lock                   # Locked dependency versions
```

## Dataset Setup

The dataset is not included in this repository. Place the downloaded dataset under the `data` folder:

```text
data/
├── set 26/
└── val 26/
```

Each dataset directory should contain one subdirectory per class.

## Local Setup Using uv

This project uses [uv](https://docs.astral.sh/uv/) for Python dependency management.

### 1. Clone the repository

```bash
git clone https://github.com/KShiMin/CSC3109-Aerial-Classification.git
cd CSC3109-Aerial-Classification
```

### 2. Install uv

If `uv` is not installed:

```bash
pip install uv
```

### 3. Choose a PyTorch environment

Select one installation mode. The CPU and CUDA extras are mutually exclusive.

#### Default

```bash
uv sync
```

This uses the platform-appropriate PyTorch package available from PyPI. On the current Windows lock resolution, this selects a CUDA 12.8 build. Use an explicit option below when a specific build is required.

#### CPU only

```bash
uv sync --extra cpu
```

Use this on machines without a supported NVIDIA GPU. It avoids downloading CUDA-enabled PyTorch packages.

#### NVIDIA GPU with CUDA 12.6

```bash
uv sync --extra gpu-cu126
```

#### NVIDIA GPU with CUDA 12.8

```bash
uv sync --extra gpu-cu128
```

The CUDA extras are guarded with `sys_platform != 'darwin'` because CUDA is not available on macOS. macOS users should use the default installation, which allows PyTorch to use Apple's MPS backend where supported, or the CPU extra.

Do not use `uv sync --all-extras`: the CPU, CUDA 12.6, and CUDA 12.8 variants are deliberately configured as conflicting choices.

### 4. Activate the virtual environment

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Activation is optional when commands are run through `uv run`.

### 5. Verify the selected accelerator

```bash
uv run python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('MPS available:', torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False)"
```

For an NVIDIA installation, `torch.cuda.is_available()` should return `True`. If a notebook still uses the CPU after changing extras, restart its kernel and ensure it is using this project's `.venv`.

## Google Colab Setup

The project notebooks are designed to be runnable in Google Colab.

1. Open a notebook from the `notebooks/` directory in Colab.

2. Enable a GPU:

   ```text
   Runtime > Change runtime type > Hardware accelerator > GPU
   ```

3. Verify GPU availability:

   ```python
   import torch

   print(torch.__version__)
   print(torch.cuda.is_available())
   ```

4. Install any missing packages:

   ```python
   !pip install <package-name>
   ```

   PyTorch is normally pre-installed in Colab. Avoid reinstalling `torch` and `torchvision` unless necessary.

5. Upload the dataset manually or mount Google Drive:

   ```python
   from google.colab import drive

   drive.mount("/content/drive")
   ```

   Example dataset path:

   ```python
   PROJECT_DIR = "/content/drive/MyDrive/<path>/CSC3109-Assignment-Group26"
   DATA_DIR = f"{PROJECT_DIR}/data"

   TRAIN_DIR = f"{DATA_DIR}/set 26"
   VAL_DIR = f"{DATA_DIR}/val 26"
   ```

## Dependency Management

Dependencies are managed using `uv`.

Add a dependency:

```bash
uv add <package-name>
```

Remove a dependency:

```bash
uv remove <package-name>
```

Regenerate the lockfile after changing `pyproject.toml`:

```bash
uv lock
```

## Notes

- Do not commit the dataset to GitHub.
- Do not commit large model weights or generated training runs.
- Keep notebooks reproducible and clearly documented.
- Use `pyproject.toml` as the main source of dependency management.
