"""Computer vision module for Chest X-ray classification and Grad-CAM explainability.

Supports the upgraded Heterogeneous Dual-Backbone Ensemble (ConvNeXtV2-Base + DenseNet201
at 288x288 with mild CLAHE, temperature calibration, 2-view TTA, and ConvNeXtV2 9x9 Grad-CAM),
with automatic fallback to legacy ResNet50 when ensemble weights are unavailable.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from core.config import (
    CLASSES,
    CONVNEXT_MODEL_PATH,
    DENSENET_MODEL_PATH,
    DISPLAY_NAMES,
    ENSEMBLE_IMG_SIZE,
    ENSEMBLE_METRICS_PATH,
    ENSEMBLE_TEMPERATURES,
    ENSEMBLE_WEIGHTS,
    GRADCAM_DIR,
    MODEL_PATH,
)

log = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def apply_mild_clahe(img_gray: np.ndarray) -> np.ndarray:
    """50/50 blend of raw grayscale radiograph and mild CLAHE (clipLimit=1.5, 8x8 grid)."""
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_gray)
    blended = cv2.addWeighted(img_gray, 0.5, enhanced, 0.5, 0)
    return cv2.cvtColor(blended, cv2.COLOR_GRAY2RGB)


def detect_available_vision_backend() -> Dict:
    """Inspect local model checkpoints without loading weights into RAM."""
    has_conv = CONVNEXT_MODEL_PATH.exists()
    has_dense = DENSENET_MODEL_PATH.exists()
    has_res = MODEL_PATH.exists()
    if has_conv and has_dense:
        return {
            "ready": True,
            "mode": "ensemble",
            "label": "ConvNeXtV2-Base + DenseNet201",
            "img_size": ENSEMBLE_IMG_SIZE,
            "gradcam_layer": "ConvNeXtV2 stages[-1].blocks[-1]",
        }
    if has_conv:
        return {
            "ready": True,
            "mode": "convnextv2_base",
            "label": "ConvNeXtV2-Base",
            "img_size": ENSEMBLE_IMG_SIZE,
            "gradcam_layer": "ConvNeXtV2 stages[-1].blocks[-1]",
        }
    if has_dense:
        return {
            "ready": True,
            "mode": "densenet201",
            "label": "DenseNet201",
            "img_size": ENSEMBLE_IMG_SIZE,
            "gradcam_layer": "DenseNet201 features.norm5",
        }
    if has_res:
        return {
            "ready": True,
            "mode": "resnet50",
            "label": "ResNet50 (Baseline)",
            "img_size": 224,
            "gradcam_layer": "layer4[-1].conv3",
        }
    return {
        "ready": False,
        "mode": "missing",
        "label": "Missing Checkpoints",
        "img_size": 288,
        "gradcam_layer": "N/A",
    }


class ThoracicClassifier:
    """Heterogeneous ConvNeXtV2-Base + DenseNet201 ensemble classifier with Grad-CAM attribution."""

    def __init__(self, model_path: Optional[Path] = None, use_tta: bool = True) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_tta = use_tta
        self.gradients = None
        self.activations = None

        self.convnext_model: Optional[nn.Module] = None
        self.densenet_model: Optional[nn.Module] = None
        self.resnet_model: Optional[nn.Module] = None

        self.weights = dict(ENSEMBLE_WEIGHTS)
        self.temps = dict(ENSEMBLE_TEMPERATURES)
        if ENSEMBLE_METRICS_PATH.exists():
            try:
                meta = json.loads(ENSEMBLE_METRICS_PATH.read_text(encoding="utf-8"))
                self.weights.update(meta.get("ensemble_weights", {}))
                self.temps.update(meta.get("temperatures", {}))
            except Exception:
                pass

        # Explicit legacy path override or auto-detect upgraded ensemble
        prefer_ensemble = model_path is None and (CONVNEXT_MODEL_PATH.exists() or DENSENET_MODEL_PATH.exists())
        if prefer_ensemble:
            try:
                import timm
            except ImportError as exc:
                log.warning("timm not installed (%s); falling back to ResNet50.", exc)
                prefer_ensemble = False

        if prefer_ensemble:
            import timm

            self.img_size = ENSEMBLE_IMG_SIZE
            self.use_clahe = True
            self.transform = transforms.Compose(
                [
                    transforms.Resize(
                        (self.img_size, self.img_size),
                        interpolation=transforms.InterpolationMode.BICUBIC,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )

            if CONVNEXT_MODEL_PATH.exists():
                m_conv = timm.create_model(
                    "convnextv2_base.fcmae_ft_in22k_in1k_384",
                    pretrained=False,
                    num_classes=len(CLASSES),
                )
                sd = torch.load(CONVNEXT_MODEL_PATH, map_location=self.device, weights_only=True)
                m_conv.load_state_dict(sd)
                m_conv.to(self.device).eval()
                self.convnext_model = m_conv

            if DENSENET_MODEL_PATH.exists():
                m_dense = timm.create_model(
                    "densenet201",
                    pretrained=False,
                    num_classes=len(CLASSES),
                )
                sd = torch.load(DENSENET_MODEL_PATH, map_location=self.device, weights_only=True)
                m_dense.load_state_dict(sd)
                m_dense.to(self.device).eval()
                self.densenet_model = m_dense

            if self.convnext_model is not None and self.densenet_model is not None:
                self.mode = "ensemble"
                self.model_label = "ConvNeXtV2-Base + DenseNet201 Ensemble"
                self.gradcam_layer_name = "ConvNeXtV2 stages[-1].blocks[-1]"
                target_layer = self.convnext_model.stages[-1].blocks[-1]
                self._gradcam_model = self.convnext_model
            elif self.convnext_model is not None:
                self.mode = "convnextv2_base"
                self.model_label = "ConvNeXtV2-Base"
                self.gradcam_layer_name = "ConvNeXtV2 stages[-1].blocks[-1]"
                target_layer = self.convnext_model.stages[-1].blocks[-1]
                self._gradcam_model = self.convnext_model
            else:
                self.mode = "densenet201"
                self.model_label = "DenseNet201"
                self.gradcam_layer_name = "DenseNet201 features.norm5"
                target_layer = self.densenet_model.features.norm5
                self._gradcam_model = self.densenet_model

            target_layer.register_forward_hook(self._forward_hook)
            target_layer.register_full_backward_hook(self._backward_hook)
            log.info("Loaded ChestScan Vision backend: %s (%dx%d, TTA=%s)", self.model_label, self.img_size, self.img_size, self.use_tta)
        else:
            res_path = Path(model_path or MODEL_PATH)
            if not res_path.exists():
                raise FileNotFoundError(
                    f"No model weights found. Expected {CONVNEXT_MODEL_PATH.name}/{DENSENET_MODEL_PATH.name} or {res_path}."
                )
            self.mode = "resnet50"
            self.model_label = "ResNet50 (Baseline)"
            self.gradcam_layer_name = "layer4[-1].conv3"
            self.img_size = 224
            self.use_clahe = False

            m_res = models.resnet50(weights=None)
            m_res.fc = nn.Linear(m_res.fc.in_features, len(CLASSES))
            sd = torch.load(res_path, map_location=self.device, weights_only=False)
            m_res.load_state_dict(sd)
            m_res.to(self.device).eval()
            self.resnet_model = m_res
            self._gradcam_model = m_res

            self.transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ]
            )
            target_layer = self.resnet_model.layer4[-1].conv3
            target_layer.register_forward_hook(self._forward_hook)
            target_layer.register_full_backward_hook(self._backward_hook)
            log.info("Loaded legacy ChestScan Vision backend: ResNet50 (224x224)")

    def _forward_hook(self, _module, _input, output) -> None:
        self.activations = output

    def _backward_hook(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def _prepare_input(self, image_path: str):
        """Load image from disk, apply optional mild CLAHE, and return (PIL_display_rgb, tensor)."""
        if self.use_clahe:
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                gray = np.array(Image.open(image_path).convert("L"))
            rgb_clahe = apply_mild_clahe(gray)
            pil_in = Image.fromarray(rgb_clahe)
            display_pil = Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
        else:
            pil_in = Image.open(image_path).convert("RGB")
            display_pil = pil_in
        tensor = self.transform(pil_in).unsqueeze(0).to(self.device)
        return display_pil, tensor

    def _forward_with_tta(self, model: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
        logits = model(tensor)
        if self.use_tta:
            logits_flip = model(torch.flip(tensor, dims=[3]))
            logits = 0.5 * (logits + logits_flip)
        return logits

    def _build_gradcam_overlay(self, original_image: Image.Image, save_path: Path) -> str:
        """Compute Grad-CAM heatmap overlay from the latest forward/backward pass."""
        act = self.activations.detach()
        grad = self.gradients.detach()
        if act.ndim == 4 and act.shape[1] < act.shape[-1]:
            act = act.permute(0, 3, 1, 2)
            grad = grad.permute(0, 3, 1, 2)

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)

        heatmap = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
        heatmap = np.float32(heatmap) / 255.0

        orig = np.array(
            original_image.resize((self.img_size, self.img_size), Image.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        orig_bgr = orig[:, :, ::-1]

        overlay = cv2.addWeighted(orig_bgr, 0.60, heatmap, 0.40, 0)
        max_val = float(np.max(overlay))
        if max_val > 1e-8:
            overlay = overlay / max_val

        GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), np.uint8(255 * overlay))
        return save_path.name

    def analyze(self, image_path: str, generate_heatmap: bool = True) -> Dict:
        """Classify a chest X-ray image and optionally render a Grad-CAM overlay."""
        t0 = time.perf_counter()
        display_img, image_tensor = self._prepare_input(image_path)

        with torch.no_grad():
            if self.mode == "ensemble":
                logits_c = self._forward_with_tta(self.convnext_model, image_tensor)
                logits_d = self._forward_with_tta(self.densenet_model, image_tensor)
                probs_c = torch.softmax(logits_c / float(self.temps["convnextv2_base"]), dim=1)[0]
                probs_d = torch.softmax(logits_d / float(self.temps["densenet201"]), dim=1)[0]
                w_c = float(self.weights["convnextv2_base"])
                w_d = float(self.weights["densenet201"])
                probabilities = (w_c * probs_c + w_d * probs_d) / (w_c + w_d)
            elif self.mode == "convnextv2_base":
                logits_c = self._forward_with_tta(self.convnext_model, image_tensor)
                probabilities = torch.softmax(logits_c / float(self.temps["convnextv2_base"]), dim=1)[0]
            elif self.mode == "densenet201":
                logits_d = self._forward_with_tta(self.densenet_model, image_tensor)
                probabilities = torch.softmax(logits_d / float(self.temps["densenet201"]), dim=1)[0]
            else:
                logits_r = self.resnet_model(image_tensor)
                probabilities = torch.softmax(logits_r, dim=1)[0]

        confidence, predicted = torch.max(probabilities, dim=0)
        class_idx = int(predicted.item())

        gradcam_filename = None
        if generate_heatmap:
            self._gradcam_model.eval()
            self._gradcam_model.zero_grad(set_to_none=True)
            gc_logits = self._gradcam_model(image_tensor)
            gc_logits[0, class_idx].backward()

            stamp = hashlib.sha1(f"{image_path}-{time.time_ns()}".encode()).hexdigest()[:12]
            gradcam_file = GRADCAM_DIR / f"gradcam_{stamp}.png"
            gradcam_filename = self._build_gradcam_overlay(display_img, gradcam_file)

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
            "gradcam_layer": self.gradcam_layer_name,
            "model_name": self.model_label,
            "inference_ms": elapsed_ms,
        }
