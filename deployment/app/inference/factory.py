from app.config import Settings
from app.inference.base import BasePredictor
from app.inference.torchvision import TorchvisionPredictor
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

    if settings.model_backend == "torchvision":
        if settings.model_architecture is None:
            raise ValueError(
                "MODEL_ARCHITECTURE is required "
                "for the torchvision backend."
            )

        return TorchvisionPredictor(
            model_path=settings.model_path,
            architecture=settings.model_architecture,
            class_names=settings.class_names,
            device=settings.model_device,
            image_size=settings.model_image_size,
            resize_size=settings.model_resize_size,
            preprocessing=settings.model_preprocessing,
        )

    raise ValueError(
        f"Unsupported model backend: "
        f"{settings.model_backend}"
    )