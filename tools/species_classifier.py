"""Species image classifier — Architecture component 1 (`tools/species_classifier.py`).

Loads the EfficientNet-B0 checkpoint fine-tuned in
`notebooks/04_classifier_finetune.ipynb` and exposes `classify_species(image)`
matching `ARCHITECTURE.md` Tool 1's interface:
    classify_species(image) -> {species, confidence, top3}

- `species` matches the slug convention used by `data/raw/species_profiles/`
  (e.g. "aquila_heliaca"), so the orchestrating agent (Stage 2) can pass a
  classifier result straight into `rag_lookup`/species-profile lookup
  without any translation step.
- Per `ARCHITECTURE.md`, inference is CPU-viable at this model size — no GPU
  required at serving time (training used one, inference doesn't need it).
- The model is loaded lazily on first call and cached at module level, so
  importing this module has no cost until `classify_species` is actually used.

Usage:
    python tools/species_classifier.py path/to/photo.jpg
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Union

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "models" / "classifier"
STATE_DICT_PATH = MODEL_DIR / "efficientnet_b0_state_dict.pt"
LABELS_PATH = MODEL_DIR / "labels.json"

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TOP_K = 3

ImageInput = Union[str, Path, "PIL.Image.Image", bytes]  # noqa: F821


@dataclass
class SpeciesPrediction:
    species: str
    confidence: float


@dataclass
class ClassificationResult:
    species: str
    confidence: float
    top3: list[SpeciesPrediction]


_model = None
_classes: list[str] | None = None
_transform = None
_device = None


def _load():
    global _model, _classes, _transform, _device
    if _model is not None:
        return

    import torch
    from torch import nn
    from torchvision import models, transforms

    if not STATE_DICT_PATH.exists():
        raise FileNotFoundError(
            f"{STATE_DICT_PATH} not found — run notebooks/04_classifier_finetune.ipynb first"
        )

    _classes = json.loads(LABELS_PATH.read_text())
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(_classes))
    model.load_state_dict(torch.load(STATE_DICT_PATH, map_location=_device))
    model.eval()
    _model = model.to(_device)

    _transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _to_pil(image: ImageInput):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        import io
        return Image.open(io.BytesIO(image)).convert("RGB")
    # File-like object, e.g. Streamlit's UploadedFile from st.file_uploader
    if hasattr(image, "read"):
        return Image.open(image).convert("RGB")
    raise TypeError(f"unsupported image input type: {type(image)!r}")


def classify_species(image: ImageInput) -> dict:
    """Classify a bird photo. Returns
    {"species": str, "confidence": float, "top3": [{"species", "confidence"}, ...]}
    with confidence as a 0-1 softmax probability."""
    _load()

    import torch

    img = _to_pil(image)
    x = _transform(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        probs = torch.softmax(_model(x), dim=1).cpu().numpy()[0]

    top_idx = probs.argsort()[::-1][:TOP_K]
    top3 = [SpeciesPrediction(species=_classes[i], confidence=float(probs[i])) for i in top_idx]

    result = ClassificationResult(
        species=top3[0].species,
        confidence=top3[0].confidence,
        top3=top3,
    )
    return {
        "species": result.species,
        "confidence": result.confidence,
        "top3": [asdict(p) for p in result.top3],
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python tools/species_classifier.py path/to/photo.jpg")
        sys.exit(1)
    result = classify_species(sys.argv[1])
    print(json.dumps(result, indent=2))
