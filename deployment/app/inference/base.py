from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: str
    confidence: float
    scores: dict[str, float]


class BasePredictor(ABC):
    @abstractmethod
    def predict(self, image: Image.Image) -> PredictionResult:
        """Run inference and return a standardised prediction result."""
        raise NotImplementedError