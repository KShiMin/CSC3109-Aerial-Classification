from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from app.inference.base import BasePredictor, PredictionResult


SUPPORTED_ARCHITECTURES = {
    "swin_t",
    "vit_b_16",
    "convnext_tiny",
    "efficientnet_b0",
}


class TorchvisionPredictor(BasePredictor):
    """
    Inference helper for TorchVision classification models.

    Supported architectures:
    - swin_t
    - vit_b_16
    - convnext_tiny
    - efficientnet_b0
    """

    def __init__(
        self,
        model_path: Path,
        architecture: str,
        class_names: list[str],
        device: str = "cpu",
        image_size: int = 224,
        resize_size: int | None = None,
        preprocessing: str = "stretch",
        mean: tuple[float, float, float] = (
            0.485,
            0.456,
            0.406,
        ),
        std: tuple[float, float, float] = (
            0.229,
            0.224,
            0.225,
        ),
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file was not found: {model_path}"
            )

        architecture = architecture.strip().lower()

        if architecture not in SUPPORTED_ARCHITECTURES:
            supported = ", ".join(sorted(SUPPORTED_ARCHITECTURES))
            raise ValueError(
                f"Unsupported architecture '{architecture}'. "
                f"Supported architectures: {supported}"
            )

        if not class_names:
            raise ValueError("class_names cannot be empty.")

        if len(set(class_names)) != len(class_names):
            raise ValueError("class_names must not contain duplicates.")

        self.model_path = model_path
        self.architecture = architecture
        self.class_names = class_names
        self.image_size = image_size
        self.resize_size = resize_size or image_size
        self.device = torch.device(device)

        self.transform = self._create_transform(
            image_size=image_size,
            resize_size=self.resize_size,
            preprocessing=preprocessing,
            mean=mean,
            std=std,
        )

        self.model = self._create_model(
            architecture=architecture,
            num_classes=len(class_names),
        )

        state_dict = self._load_state_dict(model_path)

        try:
            self.model.load_state_dict(
                state_dict,
                strict=True,
            )
        except RuntimeError as error:
            raise RuntimeError(
                "The checkpoint could not be loaded into the selected "
                f"architecture '{architecture}'. This usually means the "
                "architecture, classifier head, class count, or checkpoint "
                f"format does not match training.\n\nOriginal error:\n{error}"
            ) from error

        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _create_transform(
        image_size: int,
        resize_size: int,
        preprocessing: str,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
    ) -> transforms.Compose:
        if preprocessing == "stretch":
            resize_transform = transforms.Resize(
                (image_size, image_size),
                interpolation=InterpolationMode.BILINEAR,
            )
            spatial_transforms = [resize_transform]

        elif preprocessing == "center_crop":
            spatial_transforms = [
                transforms.Resize(
                    resize_size,
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(image_size),
            ]

        else:
            raise ValueError(
                "MODEL_PREPROCESSING must be "
                "'stretch' or 'center_crop'."
            )

        return transforms.Compose(
            [
                *spatial_transforms,
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=mean,
                    std=std,
                ),
            ]
        )
    @staticmethod
    def _create_model(
        architecture: str,
        num_classes: int,
    ) -> nn.Module:
        if architecture == "swin_t":
            model = models.swin_t(weights=None)

            in_features = model.head.in_features
            model.head = nn.Linear(
                in_features,
                num_classes,
            )

            return model

        if architecture == "vit_b_16":
            model = models.vit_b_16(weights=None)

            in_features = model.heads.head.in_features
            model.heads.head = nn.Linear(
                in_features,
                num_classes,
            )

            return model

        if architecture == "convnext_tiny":
            model = models.convnext_tiny(weights=None)

            in_features = model.classifier[2].in_features
            model.classifier[2] = nn.Linear(
                in_features,
                num_classes,
            )

            return model

        if architecture == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)

            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(
                in_features,
                num_classes,
            )

            return model

        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    @staticmethod
    def _load_state_dict(
        model_path: Path,
    ) -> OrderedDict[str, torch.Tensor] | dict[str, torch.Tensor]:
        checkpoint: Any = torch.load(
            model_path,
            map_location="cpu",
            weights_only=False,
        )

        if isinstance(checkpoint, nn.Module):
            return checkpoint.state_dict()

        if not isinstance(checkpoint, dict):
            raise TypeError(
                "Unsupported checkpoint format. Expected a state_dict, "
                "checkpoint dictionary, or saved torch.nn.Module."
            )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(
            checkpoint["model"],
            dict,
        ):
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        if not isinstance(state_dict, dict):
            raise TypeError(
                "The checkpoint does not contain a valid model state_dict."
            )

        cleaned_state_dict = OrderedDict()

        for key, value in state_dict.items():
            cleaned_key = key

            # Handles checkpoints saved using DataParallel/DDP.
            if cleaned_key.startswith("module."):
                cleaned_key = cleaned_key.removeprefix("module.")

            # Handles some custom wrappers.
            if cleaned_key.startswith("model."):
                cleaned_key = cleaned_key.removeprefix("model.")

            cleaned_state_dict[cleaned_key] = value

        return cleaned_state_dict

    @torch.inference_mode()
    def predict(
        self,
        image: Image.Image,
    ) -> PredictionResult:
        image = image.convert("RGB")

        input_tensor = self.transform(image)
        input_batch = input_tensor.unsqueeze(0).to(self.device)

        logits = self.model(input_batch)

        if isinstance(logits, tuple):
            logits = logits[0]

        if logits.ndim != 2:
            raise RuntimeError(
                "Expected model output with shape "
                "[batch_size, num_classes], but received "
                f"{tuple(logits.shape)}."
            )

        if logits.shape[1] != len(self.class_names):
            raise RuntimeError(
                "Model output class count does not match class_names. "
                f"Model returned {logits.shape[1]} classes but "
                f"{len(self.class_names)} names were provided."
            )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        scores = {
            class_name: float(probabilities[index].item())
            for index, class_name in enumerate(self.class_names)
        }

        return PredictionResult(
            predicted_class=self.class_names[predicted_index],
            confidence=float(
                probabilities[predicted_index].item()
            ),
            scores=scores,
        )