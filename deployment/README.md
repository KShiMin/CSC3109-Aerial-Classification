# Aerial Image Classifier

A containerised Streamlit application that classifies aerial images using the
project's final Ultralytics image-classification model.

The application supports four categories:

- Oil/gas field
- Oil well
- Storage tank
- Transformer station

For each uploaded image, the application displays the predicted category,
confidence scores for all four classes, inference time, and inference device.

## Final model

| Setting | Value |
|---|---|
| Model type | Ultralytics image classification |
| Framework | PyTorch and Ultralytics |
| Input size | 160 x 160 pixels |
| Colour mode | RGB |
| Output classes | 4 |
| Confidence calculation | Model class probabilities |

Image conversion and inference preprocessing are handled by the Ultralytics
prediction pipeline. The original uploaded image is passed to the model with
`imgsz=160`.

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
|   |   `-- ultralytics.py
|   |-- __init__.py
|   |-- config.py
|   `-- main.py
|-- models/
|   `-- yolov8_efficient_practical_model.pt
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

Place the final checkpoint at:

```text
deployment/models/yolov8_efficient_practical_model.pt
```

The checkpoint is not stored in Git because `.pt` files are ignored.

## Environment configuration

The expected configuration is:

```dotenv
MODEL_BACKEND=ultralytics
MODEL_PATH=models/yolov8_efficient_practical_model.pt
MODEL_DEVICE=auto
MODEL_IMAGE_SIZE=160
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
| `MODEL_BACKEND` | `ultralytics` | Inference backend |
| `MODEL_PATH` | `models/yolov8_efficient_practical_model.pt` | Checkpoint path |
| `MODEL_DEVICE` | `auto` | Selects CUDA when available, otherwise CPU |
| `MODEL_IMAGE_SIZE` | `160` | Image size passed to Ultralytics inference |

Do not change the image size unless the selected model was trained and
validated using a different setting.

## Run with Docker Compose

Docker Compose is the recommended cross-platform method. Navigate to the
`deployment` directory before running these commands.

### Windows PowerShell

```powershell
cd C:\path\to\CSC3109-Aerial-Classification\deployment
Test-Path .\models\yolov8_efficient_practical_model.pt
Copy-Item .env.example .env
docker compose up --build -d
```

`Test-Path` should return `True`.

### macOS and Linux

```bash
cd /path/to/CSC3109-Aerial-Classification/deployment
test -f ./models/yolov8_efficient_practical_model.pt && echo "Model found"
cp .env.example .env
docker compose up --build -d
```

Open `http://localhost:8501`.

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
docker run --rm --name csc3109-aerial-classifier -p 127.0.0.1:8501:8501 --env-file .env --mount "type=bind,source=$PWD\models,target=/app/models,readonly" csc3109-aerial-classifier:latest
```

### macOS and Linux

```bash
docker run --rm \
  --name csc3109-aerial-classifier \
  -p 127.0.0.1:8501:8501 \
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

The uploaded image is converted to RGB and passed to the Ultralytics
classification model for inference.

## Verify the deployment

After starting the application, confirm that:

- The application loads without an error.
- The logs identify the expected model checkpoint.
- The logs show `Inference size: 160`.
- The logs show the expected four model classes.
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
  "deployment\models\yolov8_efficient_practical_model.pt" `
  "$testRoot\models\yolov8_efficient_practical_model.pt"
Copy-Item "$testRoot\.env.example" "$testRoot\.env"

Set-Location $testRoot

docker build `
  --pull `
  --no-cache `
  -t csc3109-clean-test:latest .

docker run --rm `
  --name csc3109-clean-test `
  -p 127.0.0.1:8502:8501 `
  --env-file .env `
  --mount "type=bind,source=$testRoot\models,target=/app/models,readonly" `
  csc3109-clean-test:latest
```

Open `http://localhost:8502` and test a known image.

After stopping the container, return to the repository and remove the
temporary test artifacts:

```powershell
Set-Location C:\path\to\CSC3109-Aerial-Classification
Remove-Item -LiteralPath $testRoot -Recurse -Force
Remove-Item -LiteralPath $testZip -Force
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

git archive --format=zip --output="$TEST_ZIP" HEAD:deployment
mkdir -p "$TEST_ROOT"
unzip "$TEST_ZIP" -d "$TEST_ROOT"

mkdir -p "$TEST_ROOT/models"
cp \
  deployment/models/yolov8_efficient_practical_model.pt \
  "$TEST_ROOT/models/yolov8_efficient_practical_model.pt"
cp "$TEST_ROOT/.env.example" "$TEST_ROOT/.env"

cd "$TEST_ROOT"

docker build --pull --no-cache -t csc3109-clean-test:latest .

docker run --rm \
  --name csc3109-clean-test \
  -p 127.0.0.1:8502:8501 \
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
Test-Path .\models\yolov8_efficient_practical_model.pt
```

macOS and Linux:

```bash
test -f ./models/yolov8_efficient_practical_model.pt && echo "Model found"
```

The expected host path is
`deployment/models/yolov8_efficient_practical_model.pt`, and the expected
container path is `/app/models/yolov8_efficient_practical_model.pt`.

### Unsupported model backend

Confirm that `.env` contains:

```dotenv
MODEL_BACKEND=ultralytics
```

### Model is not a classification checkpoint

The deployment requires an Ultralytics classification checkpoint. Detection,
segmentation, and pose checkpoints do not provide the class-probability output
expected by the application.

Confirm that `MODEL_PATH` points to the final classification checkpoint and
that the model contains the expected four class names.

### Port 8501 is already in use

Stop the existing Compose deployment:

```bash
docker compose down
```

Alternatively, map another host port with `-p 127.0.0.1:8502:8501`, then open
`http://localhost:8502`.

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
environment configuration, or a non-classification checkpoint.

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
- Ultralytics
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
- The checkpoint must contain the expected class names and class order.
- The checkpoint must be packaged separately because `.pt` files are not
  tracked by Git.
