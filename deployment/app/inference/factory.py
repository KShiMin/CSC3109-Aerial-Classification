from app.config import Settings
from app.inference.base import BasePredictor
from app.inference.ultralytics import UltralyticsPredictor


def create_predictor(
    settings: Settings,
) -> BasePredictor:
    if settings.model_backend == "ultralytics":
        return UltralyticsPredictor(
            model_path=settings.model_path,
            device=settings.model_device,
            image_size=settings.model_image_size,
        )

    raise ValueError(
        f"Unsupported model backend: "
        f"{settings.model_backend}"
    )