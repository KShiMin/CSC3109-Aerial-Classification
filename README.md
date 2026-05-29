# CSC3109 Aerial Image Classification

This repository contains the implementation for the CSC3109 Machine Learning group project. The project focuses on building a deep learning image-classification system for aerial scene recognition using a dedicated dataset partition provided to the team.

The task is to classify aerial images into 4 visually similar categories. Each category contains 700 training images and 100 held-out validation images. The validation set is used only for final evaluation. The project includes data exploration, preprocessing, augmentation, model training, hyperparameter tuning, evaluation, and containerised deployment.

## Project Structure

```text
.
├── data/                     # Dataset directory, not committed to Git
│   ├── set-26/               # Training Set
│   └── val-26/               # Validation Set
├── notebooks/                # Google Colab / Jupyter notebooks
├── pyproject.toml            # Project dependencies managed by uv
├── README.md
├── requirements-colab.txt    # Exported requirements for Google Colab
└── uv.lock                   # Locked dependency versions
```

## Dataset Setup
The dataset is not included in this repository.

Place the downloaded dataset under `data` folder as such:

```text
data/
│   ├── set-26/
│   └── val-26/
```

## Local Setup using uv
This project uses [uv](https://docs.astral.sh/uv/) for Python dependency management.

1. Clone the repository
    ```bash
    git clone https://github.com/KShiMin/CSC3109-Aerial-Classification.git

    cd CSC3109-Aerial-Classification
    ```

2. Install uv

    If `uv` is not installed:
    ```bash
    pip install uv
    ```

3. Create and sync the environment
    ```bash
    uv sync
    ```

4. Activate the virtual environment

    On Windows:
    ```bash
    .venv\Scripts\Activate.ps1
    ```
    On macOS/Linux:
    ```bash
    source .venv/bin/activate
    ```
5. Run files:
    ```bash
    uv run python <path_to_file>
    ```

## Google Colab Setup
This project notebooks are designed to be runnable in Google Colab.

1. Open the notebook in Colab

    Upload or open one of the notebooks from the `notebooks/` directory.

2. Enable GPU

    In Google Colab:

    ```text
    Runtime > Change runtime type > Hardware accelerator > GPU
    ```
    Then verify GPU availability:

    ```python
    import torch

    print(torch.__version__)
    print(torch.cuda.is_available())
    ```

3. Install dependencies

    Install the required pacakges manually
    ```python
    !pip install <package-name>
    ```
    Note: PyTorch is usually pre-installed in Google Colab, so avoid reinstalling `torch` and `torchvision` unless necessary.

4. Upload or mount dataset

    Option A: Upload dataset manually to Colab

    Option B: Mount Google Drive
    ```python
    from google.colab import drive
    drive.mount('/content/drive')
    ```
    Example dataset path:
    ```python
    PROJECT_DIR = "/content/drive/MyDrive/<path>/CSC3109-Assignment-Group26"
    DATA_DIR = f"{PROJECT_DIR}/data"

    TRAIN_DIR = f"{DATA_DIR}/set-26"
    VAL_DIR = f"{DATA_DIR}/val-26"
    ```
    replace `path` if there are additional folders between `MyDrive` and `CSC3109-Assignment-Group26`.

5. Run notebooks

## Dependency Management
Dependencies are managed using `uv`.

To add a new dependency:
```bash
uv add <package-name>
```

To remove a dependency:
```bash
uv remove <package-name>
```

## Notes
- Do not commit the dataset to GitHub.
- Do not commit large model weights to GitHub.
- Keep notebooks reproducible and clearly documented.
- Use pyproject.toml as the main source of dependency management.