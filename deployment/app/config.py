from dataclasses import dataclass
from pathlib import Path
import os

import torch
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    model_backend: str
    model_path: Path
    model_device: str
    model_image_size: int
    model_architecture: str | None
    model_resize_size: int | None
    model_preprocessing: str
    class_names: list[str]

def _clean(value: str) -> str:
    """Strip inline comments so Docker ``--env-file`` values are safe."""
    return value.split("#")[0].strip()


def resolve_device(configured_device: str) -> str:
    configured_device = configured_device.strip().lower()

    if configured_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if configured_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "MODEL_DEVICE is set to 'cuda', but CUDA is not available."
        )

    if configured_device not in {"cpu", "cuda", "mps"}:
        raise ValueError(
            "MODEL_DEVICE must be 'auto', 'cpu', 'cuda', or 'mps'."
        )

    return configured_device


def load_settings() -> Settings:
    model_path_value = _clean(os.getenv(
        "MODEL_PATH",
        "models/efficientnet_b0.pt",
    ))

    model_path = Path(model_path_value)

    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    image_size = int(_clean(os.getenv("MODEL_IMAGE_SIZE", "224")))

    if image_size <= 0:
        raise ValueError("MODEL_IMAGE_SIZE must be greater than zero.")

    architecture = _clean(os.getenv(
        "MODEL_ARCHITECTURE",
        "efficientnet_b0",
    )).strip().lower()

    preprocessing = _clean(os.getenv(
        "MODEL_PREPROCESSING",
        "stretch",
    )).strip().lower()

    resize_size_value = _clean(os.getenv("MODEL_RESIZE_SIZE", "")).strip()
    resize_size = (
        int(resize_size_value)
        if resize_size_value
        else None
    )

    class_names = [
        name.strip()
        for name in _clean(os.getenv(
            "MODEL_CLASS_NAMES",
            (
                "oil_gas_field,"
                "oil_well,"
                "storage_tank,"
                "transformer_station"
            ),
        )).split(",")
        if name.strip()
    ]

    return Settings(
        model_backend=_clean(os.getenv(
            "MODEL_BACKEND",
            "torchvision",
        )).strip().lower(),
        model_path=model_path,
        model_device=resolve_device(
            _clean(os.getenv("MODEL_DEVICE", "auto"))
        ),
        model_image_size=image_size,
        model_architecture=architecture or None,
        model_resize_size=resize_size,
        model_preprocessing=preprocessing,
        class_names=class_names,
)