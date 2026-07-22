from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from app.inference.base import BasePredictor, PredictionResult


class UltralyticsPredictor(BasePredictor):
    def __init__(
        self,
        model_path: Path,
        device: str,
        image_size: int,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file was not found: {model_path}"
            )

        self.model = YOLO(str(model_path))

        print(f"Loading model: {model_path.resolve()}")

        self.model = YOLO(str(model_path))
        self.device = device
        self.image_size = image_size

        print(f"Model classes: {self.model.names}")
        print(f"Inference size: {self.image_size}")

    def predict(self, image: Image.Image) -> PredictionResult:
        image = image.convert("RGB")

        results = self.model.predict(
            source=image,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        if not results:
            raise RuntimeError("The model returned no prediction results.")

        result = results[0]

        if result.probs is None:
            raise RuntimeError(
                "The loaded Ultralytics model is not a classification model."
            )

        probabilities = result.probs.data.detach().cpu().tolist()
        class_names = result.names

        scores = {
            class_names[index]: float(probability)
            for index, probability in enumerate(probabilities)
        }

        predicted_index = int(result.probs.top1)
        predicted_class = class_names[predicted_index]
        confidence = float(result.probs.top1conf.item())

        return PredictionResult(
            predicted_class=predicted_class,
            confidence=confidence,
            scores=scores,
        )