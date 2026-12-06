"""Computer vision module for Chest X-ray classification and Grad-CAM explainability."""

import hashlib
import logging
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from core.config import CLASSES, DISPLAY_NAMES, GRADCAM_DIR, MODEL_PATH

log = logging.getLogger(__name__)


class ThoracicClassifier:
    """Fine-tuned ResNet50 classifier with Grad-CAM spatial attribution on layer4."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model weights not found at {model_path}. Ensure models/best_resnet50.pth is present."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.resnet50(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(CLASSES))

        state_dict = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        self.gradients = None
        self.activations = None

        target_layer = self.model.layer4[-1].conv3
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _input, output) -> None:
        self.activations = output

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def _build_gradcam_overlay(self, original_image: Image.Image, save_path: Path) -> str:
        """Compute Grad-CAM heatmap overlay from the latest forward/backward pass."""
        gradients = self.gradients.detach().cpu().numpy()[0]
        activations = self.activations.detach().cpu().numpy()[0]

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for idx, weight in enumerate(weights):
            cam += weight * activations[idx, :, :]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam_min, cam_max = float(np.min(cam)), float(np.max(cam))
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255.0

        orig = np.array(original_image.resize((224, 224)), dtype=np.float32) / 255.0
        orig_bgr = orig[:, :, ::-1]

        overlay = cv2.addWeighted(orig_bgr, 0.6, heatmap, 0.4, 0)
        max_val = float(np.max(overlay))
        if max_val > 1e-8:
            overlay = overlay / max_val

        GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), np.uint8(255 * overlay))
        return save_path.name

    def analyze(self, image_path: str, generate_heatmap: bool = True) -> Dict:
        """Classify a chest X-ray image and optionally render a Grad-CAM overlay."""
        t0 = time.perf_counter()
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        self.model.eval()
        self.model.zero_grad()

        if generate_heatmap:
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted = torch.max(probabilities, dim=0)
            class_idx = int(predicted.item())
            outputs[0, class_idx].backward()

            stamp = hashlib.sha1(f"{image_path}-{time.time_ns()}".encode()).hexdigest()[:12]
            gradcam_file = GRADCAM_DIR / f"gradcam_{stamp}.png"
            gradcam_filename = self._build_gradcam_overlay(image, gradcam_file)
        else:
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]
                confidence, predicted = torch.max(probabilities, dim=0)
                class_idx = int(predicted.item())
            gradcam_filename = None

        probs_np = probabilities.detach().cpu().numpy()
        prob_map = {
            cls_name: round(float(probs_np[i]) * 100.0, 2)
            for i, cls_name in enumerate(CLASSES)
        }

        diagnosis = CLASSES[class_idx]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "diagnosis": diagnosis,
            "display_diagnosis": DISPLAY_NAMES.get(diagnosis, diagnosis),
            "confidence": round(float(confidence.item()) * 100.0, 2),
            "probabilities": prob_map,
            "gradcam_filename": gradcam_filename,
            "inference_ms": elapsed_ms,
        }
