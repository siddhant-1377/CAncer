"""Image prediction service (ResNet18 + Grad-CAM).

torch/torchvision are imported lazily so the API still starts, and the tabular endpoint still
works, on machines without PyTorch or before an image model has been trained.
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import IMAGE_CONFIDENCE_FLOOR


class ImageModelUnavailable(RuntimeError):
    """Raised when no usable image model is loaded."""


class ImageService:
    def __init__(self, model_dir: Path):
        self.model = None
        self.classes: list[str] = []
        self.image_size = 224
        self.load_error: str | None = None
        self._try_load(model_dir)

    @property
    def available(self) -> bool:
        return self.model is not None

    # ---------------------------------------------------------------- loading
    def _try_load(self, model_dir: Path) -> None:
        weights_path = model_dir / "image_model.pt"
        meta_path = model_dir / "image_classes.json"
        if not weights_path.exists() or not meta_path.exists():
            self.load_error = "No image model found. Train one with: python -m ml.train_image"
            return
        try:
            import torch
            import torch.nn as nn
            import torchvision
        except ImportError:
            self.load_error = "PyTorch is not installed. Run: pip install -r requirements-image.txt"
            return

        meta = json.loads(meta_path.read_text())
        self.classes = meta["classes"]
        self.image_size = meta.get("image_size", 224)

        model = torchvision.models.resnet18(weights=None)  # weights come from our own file
        model.fc = nn.Linear(model.fc.in_features, len(self.classes))
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        self.model = model

    def _preprocess(self, img: Image.Image):
        from torchvision import transforms

        return transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet stats
            ]
        )(img).unsqueeze(0)

    # ------------------------------------------------------------- prediction
    def predict(self, image_bytes: bytes, with_heatmap: bool = True) -> dict:
        if not self.available:
            raise ImageModelUnavailable(self.load_error)
        import torch

        img = Image.open(io.BytesIO(image_bytes))
        img.load()  # force decode now so corrupt files fail here, not later
        img = img.convert("RGB")
        x = self._preprocess(img)

        # Capture layer4 activations and their gradients for Grad-CAM.
        activations, gradients = [], []

        def forward_hook(_module, _inp, out):
            activations.append(out)
            out.register_hook(lambda grad: gradients.append(grad))

        handle = self.model.layer4.register_forward_hook(forward_hook) if with_heatmap else None
        try:
            with torch.set_grad_enabled(with_heatmap):
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0]
                top_idx = int(probs.argmax())
                if with_heatmap:
                    self.model.zero_grad()
                    logits[0, top_idx].backward()
        finally:
            if handle:
                handle.remove()

        confidence = float(probs[top_idx])
        result = {
            "prediction": self.classes[top_idx],
            "confidence": round(confidence, 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(self.classes, probs)},
            "uncertain": confidence < IMAGE_CONFIDENCE_FLOOR,
            "heatmap_png_base64": None,
        }
        if with_heatmap and activations and gradients:
            result["heatmap_png_base64"] = self._gradcam_overlay(activations[0], gradients[0], img)
        return result

    # --------------------------------------------------------------- Grad-CAM
    def _gradcam_overlay(self, activation, gradient, original: Image.Image) -> str:
        import torch

        weights = gradient.mean(dim=(2, 3), keepdim=True)  # importance of each feature map
        cam = torch.relu((weights * activation).sum(dim=1)).squeeze(0).detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        size = (self.image_size, self.image_size)
        cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(size, Image.BILINEAR)
        c = np.asarray(cam_img, dtype=np.float32) / 255.0
        # Simple blue -> green -> red ramp (avoids a matplotlib/OpenCV dependency).
        heat = np.stack(
            [np.clip(1.5 - np.abs(4 * c - 3), 0, 1), np.clip(1.5 - np.abs(4 * c - 2), 0, 1), np.clip(1.5 - np.abs(4 * c - 1), 0, 1)],
            axis=-1,
        )
        base = np.asarray(original.resize(size), dtype=np.float32) / 255.0
        overlay = (0.55 * base + 0.45 * heat).clip(0, 1)

        buf = io.BytesIO()
        Image.fromarray((overlay * 255).astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
