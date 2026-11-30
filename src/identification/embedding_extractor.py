"""Consistent ResNet50 image embeddings for LiveStock identity matching.

IMPORTANT:
- Use this exact extractor for BOTH registration and live detection.
- This version preserves aspect ratio by padding to a square before resizing.
- Existing embeddings made with the old direct Resize((224, 224)) preprocessing
  must be regenerated from the registered reference photos before using this
  extractor for matching. Do not mix old and new embeddings.
- ResNet50 ImageNet features are general-purpose, not a validated cattle
  re-identification model. Use conservative matching and manual review.
"""

from __future__ import annotations

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms


def resolve_device(cfg_device="cpu") -> str:
    """Resolve common config values such as cpu, cuda, cuda:0, or 0."""
    value = str(cfg_device).strip().lower()

    if value == "cpu" or not torch.cuda.is_available():
        return "cpu"

    if value in {"cuda", "gpu"}:
        return "cuda:0"

    if value.startswith("cuda:"):
        try:
            index = int(value.split(":", 1)[1])
            if index < torch.cuda.device_count():
                return value
        except (ValueError, IndexError):
            pass
        return "cuda:0"

    # Numeric GPU index, commonly "0".
    try:
        index = int(value)
        if 0 <= index < torch.cuda.device_count():
            return f"cuda:{index}"
    except ValueError:
        pass

    return "cuda:0"


class EmbeddingExtractor:
    """Extract normalized 2048-D ResNet50 embeddings from OpenCV BGR crops."""

    EMBEDDING_DIM = 2048
    INPUT_SIZE = 224

    def __init__(self, device: str = "cpu"):
        self.device = resolve_device(device)

        weights = torchvision.models.ResNet50_Weights.DEFAULT
        model = torchvision.models.resnet50(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval().to(self.device)

        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @staticmethod
    def _prepare_rgb(crop_bgr: np.ndarray) -> Image.Image:
        if not isinstance(crop_bgr, np.ndarray):
            raise ValueError("Input crop must be a NumPy array.")

        if (
            crop_bgr.size == 0
            or crop_bgr.ndim != 3
            or crop_bgr.shape[2] != 3
        ):
            raise ValueError("Input crop must be a non-empty BGR image.")

        if crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16:
            raise ValueError("Input crop is too small for reliable embedding.")

        rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
        image = Image.fromarray(rgb).convert("RGB")

        # Preserve the animal's aspect ratio; pad rather than stretch.
        image = ImageOps.pad(
            image,
            (224, 224),
            method=Image.Resampling.BILINEAR,
            color=(128, 128, 128),
            centering=(0.5, 0.5),
        )
        return image

    @torch.inference_mode()
    def embed_bgr(self, crop_bgr: np.ndarray) -> np.ndarray:
        image = self._prepare_rgb(crop_bgr)
        tensor = self.tf(image).unsqueeze(0).to(self.device)

        vector = self.model(tensor).squeeze(0)
        vector = vector.float().cpu().numpy().astype(np.float32)

        if vector.shape != (self.EMBEDDING_DIM,):
            raise RuntimeError(
                f"Expected {self.EMBEDDING_DIM}-D embedding, "
                f"received {vector.shape}"
            )

        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("ResNet50 produced an invalid embedding.")

        return vector / norm
