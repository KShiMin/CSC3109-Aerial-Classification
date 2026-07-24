# Aerial Image Classifier

A containerised Streamlit application that classifies aerial images using the
project's final EfficientNet-B0 model.

The application supports four categories:

- Oil/gas field
- Oil well
- Storage tank
- Transformer station

For each uploaded image, the application displays the predicted category,
confidence, scores for all four classes, inference time, and inference device.

## Final model

| Setting | Value |
|---|---|
| Architecture | EfficientNet-B0 |
| Framework | PyTorch and TorchVision |
| Initialisation | Trained from scratch |
| Input size | 224 x 224 pixels |
| Colour mode | RGB |
| Resize method | Direct square resize |
| Pooling | Adaptive max pooling |
| Output classes | 4 |
| Confidence calculation | Softmax |

The model uses ImageNet channel normalization:

```text
Mean:               [0.485, 0.456, 0.406]
Standard deviation: [0.229, 0.224, 0.225]
```

ImageNet normalization is used, but the model itself was trained from scratch
with `weights=None`.

## Deployment structure

```text
deployment/
|-- .streamlit/
|   `-- config.toml
|-- app/
|   |-- inference/
|   |   |-- __init__.py
|   |   |-- base.py
|   |   |-- factory.py
|   |   `-- torchvision.py
|   |-- __init__.py
|   |-- config.py
|   `-- main.py
|-- models/
|   `-- efficientnet_b0.pt
|-- .dockerignore
|-- .env.example
|-- docker-compose.yml
|-- Dockerfile
|-- pyproject.toml
|-- README.md
`-- uv.lock
```

## Requirements

For Docker deployment:

- Docker Desktop on Windows or macOS
- Docker Engine with the Compose plugin on Linux

For local execution without Docker:

- Python 3.11 or 3.12
- [uv](https://docs.astral.sh/uv/)

Docker must be running before any Docker command is executed.

## Model checkpoint

The final checkpoint must be placed at:

```text
deployment/models/efficientnet_b0.pt
```

The checkpoint is not stored in Git because `.pt` files are ignored.

## Environment configuration

The expected configuration is:

```dotenv
MODEL_BACKEND=torchvision
MODEL_ARCHITECTURE=efficientnet_b0
MODEL_PATH=models/efficientnet_b0.pt
MODEL_DEVICE=auto
MODEL_IMAGE_SIZE=224
MODEL_PREPROCESSING=stretch
MODEL_CLASS_NAMES=oil_gas_field,oil_well,storage_tank,transformer_station
```

Create a local `.env` file from the example.

### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

### macOS and Linux

```bash
cp .env.example .env
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_BACKEND` | `torchvision` | Inference backend |
| `MODEL_ARCHITECTURE` | `efficientnet_b0` | Model architecture |
| `MODEL_PATH` | `models/efficientnet_b0.pt` | Checkpoint path |
| `MODEL_DEVICE` | `auto` | Selects CUDA when available, otherwise CPU |
| `MODEL_IMAGE_SIZE` | `224` | Model input width and height |
| `MODEL_PREPROCESSING` | `stretch` | Direct square resize |
| `MODEL_CLASS_NAMES` | Four project classes | Model-output class order |

Do not change the image size, preprocessing, or class order unless the model is
retrained with different settings.

## Run with Docker Compose

Docker Compose is the recommended cross-platform method.

Navigate to the `deployment` directory before running these commands.

### Windows PowerShell

```powershell
cd C:\path\to\CSC3109-Aerial-Classification\deployment
Test-Path .\models\efficientnet_b0.pt   # checks if model is present
Copy-Item .env.example .env
docker compose up --build -d    # runs in background
```

`Test-Path` should return `True`.

### macOS and Linux

```bash
cd /path/to/CSC3109-Aerial-Classification/deployment
test -f ./models/efficientnet_b0.pt && echo "Model found"   # checks if model is present
cp .env.example .env
docker compose up --build -d    # runs in background
```

Open:

```text
http://localhost:8501
```

Stop and remove the Compose container:

```bash
docker compose down
```

## Run with Docker directly

Navigate to the `deployment` directory and build the image:

```bash
docker build -t csc3109-aerial-classifier:latest .
```

### Windows PowerShell

```powershell
docker run --rm --name csc3109-aerial-classifier -p 8501:8501 --env-file .env --mount "type=bind,source=$PWD\models,target=/app/models,readonly" csc3109-aerial-classifier:latest
```

### macOS and Linux

```bash
docker run --rm --name csc3109-aerial-classifier \
  -p 8501:8501 \
  --env-file .env \
  --mount "type=bind,source=$(pwd)/models,target=/app/models,readonly" \
  csc3109-aerial-classifier:latest
```

Open `http://localhost:8501`. Press `Ctrl+C` to stop the foreground container.


## Using the application

1. Open the Streamlit application.
2. Select **Browse files**.
3. Upload a JPG, JPEG, PNG, or WEBP aerial image.
4. Select **Predict image**.
5. Review the predicted class and confidence scores.

The uploaded image is converted to RGB and passed through the same validation
preprocessing used during EfficientNet training.

## Prediction output

Example:

```text
Predicted class: Storage Tank
Confidence: 97.32%

Oil/Gas Field:        0.61%
Oil Well:             1.28%
Storage Tank:        97.32%
Transformer Station:  0.79%
```

Confidence scores are calculated by applying softmax to the model logits.

## Verify the deployment

After starting the application, confirm that:

- The application loads without an error.
- The sidebar shows `torchvision`.
- The displayed model is `efficientnet_b0.pt`.
- The displayed input size is `224 x 224`.
- A supported image can be uploaded.
- The model returns one predicted category.
- Confidence scores appear for all four categories.
- The scores total approximately 100%.
- A known held-out image produces the expected result.

## Clean deployment test

A clean test verifies that the deployment works without the existing virtual
environment, local `.env`, or untracked application files. Run it after
committing the deployment changes.

### Windows PowerShell

Run from the repository root:

```powershell
$testRoot = Join-Path $env:TEMP "csc3109-deployment-clean"
$testZip = Join-Path $env:TEMP "csc3109-deployment-clean.zip"

if (Test-Path $testRoot) {
    Remove-Item -LiteralPath $testRoot -Recurse -Force
}

if (Test-Path $testZip) {
    Remove-Item -LiteralPath $testZip -Force
}

git archive --format=zip --output=$testZip HEAD:deployment
Expand-Archive -LiteralPath $testZip -DestinationPath $testRoot

New-Item -ItemType Directory -Force -Path "$testRoot\models"
Copy-Item `
  "deployment\models\efficientnet_b0.pt" `
  "$testRoot\models\efficientnet_b0.pt"
Copy-Item "$testRoot\.env.example" "$testRoot\.env"

Set-Location $testRoot

docker build `
  --pull `
  --no-cache `
  -t csc3109-clean-test:latest .

docker run --rm `
  --name csc3109-clean-test `
  -p 8502:8501 `
  --env-file .env `
  --mount "type=bind,source=$testRoot\models,target=/app/models,readonly" `
  csc3109-clean-test:latest
```

Open `http://localhost:8502` and test a known image.

After stopping the container, return to the repository before deleting the
temporary folder:

```powershell
Set-Location C:\path\to\CSC3109-Aerial-Classification

if (Test-Path $testRoot) {
    Remove-Item -LiteralPath $testRoot -Recurse -Force
}

if (Test-Path $testZip) {
    Remove-Item -LiteralPath $testZip -Force
}

docker image rm csc3109-clean-test:latest
```

### macOS and Linux

Run from the repository root:

```bash
TEST_ROOT="${TMPDIR:-/tmp}/csc3109-deployment-clean"
TEST_ZIP="${TMPDIR:-/tmp}/csc3109-deployment-clean.zip"
REPO_ROOT="$(pwd)"

rm -rf "$TEST_ROOT"
rm -f "$TEST_ZIP"

git archive \
  --format=zip \
  --output="$TEST_ZIP" \
  HEAD:deployment

mkdir -p "$TEST_ROOT"
unzip "$TEST_ZIP" -d "$TEST_ROOT"

mkdir -p "$TEST_ROOT/models"
cp \
  deployment/models/efficientnet_b0.pt \
  "$TEST_ROOT/models/efficientnet_b0.pt"
cp "$TEST_ROOT/.env.example" "$TEST_ROOT/.env"

cd "$TEST_ROOT"

docker build \
  --pull \
  --no-cache \
  -t csc3109-clean-test:latest .

docker run --rm \
  --name csc3109-clean-test \
  -p 8502:8501 \
  --env-file .env \
  --mount "type=bind,source=$TEST_ROOT/models,target=/app/models,readonly" \
  csc3109-clean-test:latest
```

Open `http://localhost:8502` and test a known image.

After stopping the container:

```bash
cd "$REPO_ROOT"
rm -rf "$TEST_ROOT"
rm -f "$TEST_ZIP"
docker image rm csc3109-clean-test:latest
```

## Docker logs

For Docker Compose:

```bash
docker compose logs --follow
```

For a directly started container:

```bash
docker logs --follow csc3109-aerial-classifier
```

## Troubleshooting

### Docker is not available

Ensure Docker Desktop or Docker Engine is installed and running:

```bash
docker --version
docker compose version
```

### Model file was not found

Windows PowerShell:

```powershell
Test-Path .\models\efficientnet_b0.pt
```

macOS and Linux:

```bash
test -f ./models/efficientnet_b0.pt && echo "Model found"
```

The expected host path is `deployment/models/efficientnet_b0.pt`, and the
expected container path is `/app/models/efficientnet_b0.pt`.

### Unsupported model backend

Confirm that `.env` contains:

```dotenv
MODEL_BACKEND=torchvision
MODEL_ARCHITECTURE=efficientnet_b0
```

### Checkpoint could not be loaded

The final checkpoint expects:

- EfficientNet-B0
- Four output classes
- Adaptive max pooling
- The original EfficientNet dropout layer
- A four-output linear classifier

Ensure the checkpoint and deployment architecture were produced by the same
training configuration.

### Port 8501 is already in use

Stop the existing Compose deployment:

```bash
docker compose down
```

Alternatively, map another host port:

```text
-p 8502:8501
```

Then open `http://localhost:8502`.

### CUDA is unavailable

Keep:

```dotenv
MODEL_DEVICE=auto
```

The application falls back to CPU when CUDA is unavailable.

### Container exits immediately

Inspect the logs:

```bash
docker compose logs
```

Common causes include a missing checkpoint, incorrect model path, invalid
environment configuration, or architecture/checkpoint mismatch.

## Stop and remove the deployment

Docker Compose:

```bash
docker compose down
```

Direct Docker container:

```bash
docker stop csc3109-aerial-classifier
```

Remove the image only when it is no longer needed:

```bash
docker image rm csc3109-aerial-classifier:latest
```

Avoid `docker system prune` because it may remove unrelated Docker resources.

## Technology stack

- Python
- PyTorch
- TorchVision
- Streamlit
- Pillow
- Docker
- Docker Compose
- uv

## Notes

- Streamlit is the containerised inference interface.
- The smaller image shown in the interface is for display only.
- The original uploaded image is used for inference.
- The model directory is mounted read-only.
- The checkpoint and class order must match the training configuration.
- The checkpoint must be packaged separately because `.pt` files are not
  tracked by Git.
