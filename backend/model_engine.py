"""
GeoSentinel Ship-Spotter — Plug-and-Play AI Model Engine
=========================================================
Wraps vessel detection behind a single `ShipDetectorEngine` class so you can
seamlessly switch between:

  1. "starter_aerial" (default when no custom checkpoint is present)
     Uses Ultralytics pretrained aerial Oriented Bounding Box (OBB) models
     trained on DOTA top-down satellite/aerial imagery:
       - Tries `yolo11n-obb.pt` first
       - Falls back to `yolov8n-obb.pt` if needed
     Filters predictions to maritime classes: ship, harbor, boat.

  2. "geosentinel_custom" (Stage 3 trained ViT + MultiScaleFPN + watershed)
     Automatically activates as soon as `models/geosentinel_custom_model.pt`
     is placed in the project `models/` directory (unless overridden by the
     `GEOSENTINEL_MODEL_MODE` environment variable).
     Supports checkpoints saved by `kaggle_train_geosentinel.ipynb`:
       - `vit_large_dual_gpu` (timm ViT-Large + MultiScaleFPN + 3-channel head)
       - `dinov3_7b_qlora` (DINOv3-7B 4-bit LoRA + MultiScaleFPN, when deps exist)
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.geosentinel_arch import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_TIERS,
    GeoSentinelNet,
)

logger = logging.getLogger("geosentinel.engine")

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Keep downloaded starter weights neatly inside backend/weights/
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

# Drop-in folder for Stage 3 custom trained checkpoints
MODELS_DIR = PROJECT_ROOT / "models"
CUSTOM_MODEL_FILENAME = "geosentinel_custom_model.pt"
DEFAULT_CUSTOM_CHECKPOINT = MODELS_DIR / CUSTOM_MODEL_FILENAME

# Maritime classes to keep from satellite/aerial detection models
MARITIME_CLASSES = {"ship", "harbor", "boat"}

# Starter model preference order (first available loads successfully)
STARTER_MODEL_CANDIDATES = ("yolo11n-obb.pt", "yolov8n-obb.pt")

# Port crowding thresholds based on total detected targets
CROWDING_LOW_MAX = 3       # 1–3   -> Low
CROWDING_MODERATE_MAX = 6  # 4–6   -> Moderate
                           # 7+    -> High


def detect_device() -> str:
    """Auto-select GPU (CUDA / Apple MPS) when available, otherwise CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def compute_size_threshold_px(image_width: int, image_height: int) -> float:
    """
    Adaptive pixel-length threshold for Small vs. Large vessel classification.
    Scales cleanly from small satellite tiles (512 px) to larger scenes (2000+ px).
    """
    longest_side = max(image_width, image_height)
    return float(max(32, min(120, round(longest_side * 0.06))))


def compute_crowding(total_count: int) -> Dict[str, str]:
    """Return the crowding status badge key, label, and plain-English note."""
    if total_count <= 0:
        return {
            "key": "clear",
            "label": "Low",
            "note": "No maritime targets detected above the confidence threshold.",
        }
    if total_count <= CROWDING_LOW_MAX:
        return {
            "key": "low",
            "label": "Low",
            "note": "Open berth capacity with light vessel traffic.",
        }
    if total_count <= CROWDING_MODERATE_MAX:
        return {
            "key": "moderate",
            "label": "Moderate",
            "note": "Balanced port activity across berths and channel.",
        }
    return {
        "key": "high",
        "label": "High",
        "note": "Heavy vessel concentration — monitor approach lanes.",
    }


def build_geojson_report(
    detections: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    filename: str,
    engine_mode: str,
    active_model: str,
    crowding: Dict[str, str],
    small_count: int,
    large_count: int,
    size_threshold_px: float,
) -> Dict[str, Any]:
    """
    Build a downloadable GeoJSON-style FeatureCollection.
    Coordinates are stored in image pixel space (top-left origin) until a
    georeferenced satellite image (GeoTIFF bounds/transform) is attached.
    """
    features: List[Dict[str, Any]] = []

    for det in detections:
        ring = [[round(pt[0], 2), round(pt[1], 2)] for pt in det["polygon"]]
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])

        features.append(
            {
                "type": "Feature",
                "id": det["id"],
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
                "properties": {
                    "id": det["id"],
                    "class_name": det["class_name"],
                    "label": det["name"],
                    "size_class": det["size_class"],
                    "confidence": round(det["confidence"], 4),
                    "length_px": round(det["length_px"], 2),
                    "width_px": round(det["width_px"], 2),
                    "angle_deg": round(det["angle_deg"], 2),
                    "center_px": [round(det["center"][0], 2), round(det["center"][1], 2)],
                    "bbox_px": det["bbox"],
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "generator": "GeoSentinel Ship-Spotter",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_image": filename,
            "image_size_px": {"width": image_width, "height": image_height},
            "coordinate_space": "pixel-space (top-left origin)",
            "engine_mode": engine_mode,
            "active_model": active_model,
            "total_ships": len(detections),
            "small_vessels": small_count,
            "large_vessels": large_count,
            "size_threshold_px": size_threshold_px,
            "crowding_level": crowding["label"],
        },
        "features": features,
    }


def _build_geosentinel_module(
    checkpoint_meta: Dict[str, Any],
    device: str,
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Reconstruct the exact Multi-Task GeoSentinel architecture saved by
    `train_airbus_local.py` or `kaggle_train_geosentinel.ipynb`, reading
    `backbone_name`, `embed_dim`, `fpn_dim`, and `image_size` dynamically
    from checkpoint metadata.
    """
    import torch

    model_mode = str(checkpoint_meta.get("model_mode", "vit_large_dual_gpu"))
    tier_defaults = MODEL_TIERS.get(model_mode, MODEL_TIERS["vit_large_dual_gpu"])

    # Also support checkpoints that nest architecture fields under `model_meta`
    nested_meta = checkpoint_meta.get("model_meta")
    meta_src = nested_meta if isinstance(nested_meta, dict) else checkpoint_meta

    backbone_name = str(meta_src.get("backbone_name") or tier_defaults["backbone_name"])
    image_size = int(meta_src.get("image_size") or checkpoint_meta.get("image_size") or tier_defaults["image_size"])
    fpn_dim = int(meta_src.get("fpn_dim") or tier_defaults["fpn_dim"])
    patch_size = int(meta_src.get("patch_size") or tier_defaults["patch_size"])
    meta_embed_dim = int(meta_src.get("embed_dim") or tier_defaults["embed_dim"])

    resolved_meta: Dict[str, Any] = {
        "model_mode": str(meta_src.get("model_mode") or model_mode),
        "backbone_name": backbone_name,
        "embed_dim": meta_embed_dim,
        "fpn_dim": fpn_dim,
        "patch_size": patch_size,
        "image_size": image_size,
        "epoch": checkpoint_meta.get("epoch"),
        "global_step": checkpoint_meta.get("global_step"),
        "best_f2": checkpoint_meta.get("best_f2"),
    }

    if resolved_meta["model_mode"] == "dinov3_7b_qlora":
        try:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModel, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "Loading a `dinov3_7b_qlora` checkpoint requires `transformers`, `peft`, "
                "and `bitsandbytes` installed in `.venv` (and a GPU with HF_TOKEN)."
            ) from exc

        hf_token = os.getenv("HF_TOKEN") or None
        if device == "cuda":
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            base_backbone = AutoModel.from_pretrained(
                backbone_name,
                token=hf_token,
                quantization_config=bnb_cfg,
                device_map="auto",
                torch_dtype=torch.float16,
            )
        else:
            base_backbone = AutoModel.from_pretrained(
                backbone_name,
                token=hf_token,
                torch_dtype=torch.float32,
            )

        target_modules = meta_src.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"])
        lora_cfg = LoraConfig(
            r=int(meta_src.get("lora_r", 16)),
            lora_alpha=int(meta_src.get("lora_alpha", 32)),
            target_modules=target_modules,
            lora_dropout=0.0,
            bias="none",
        )
        backbone = get_peft_model(base_backbone, lora_cfg)
        net = GeoSentinelNet(
            backbone=backbone,
            backbone_kind="hf",
            embed_dim=meta_embed_dim,
            patch_size=patch_size,
            fpn_dim=fpn_dim,
        )
        lora_sd = checkpoint_meta.get("lora_state_dict")
        if lora_sd:
            net.backbone.load_state_dict(lora_sd, strict=False)
        head_sd = (
            checkpoint_meta.get("head_state_dict")
            or checkpoint_meta.get("state_dict")
            or checkpoint_meta.get("model_state_dict")
        )
        if head_sd:
            net.load_state_dict(head_sd, strict=False)
        return net.eval(), f"DINOv3-7B QLoRA ({backbone_name})", resolved_meta

    # timm ViT tiers: `local_cpu_native` (vit_tiny_patch16_384, fpn=128)
    # and `vit_large_dual_gpu` (vit_large_patch16_384, fpn=256)
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "Custom ViT checkpoint found at models/geosentinel_custom_model.pt, "
            "but `timm` is not installed in `.venv`. Run: "
            "`.\\.venv\\Scripts\\python.exe -m pip install timm`"
        ) from exc

    backbone = timm.create_model(
        backbone_name,
        pretrained=False,
        img_size=image_size,
        num_classes=0,
        global_pool="",
    )
    actual_embed = int(getattr(backbone, "embed_dim", meta_embed_dim))
    resolved_meta["embed_dim"] = actual_embed
    net = GeoSentinelNet(
        backbone=backbone,
        backbone_kind="timm",
        embed_dim=actual_embed,
        patch_size=patch_size,
        fpn_dim=fpn_dim,
    )
    state_dict = (
        checkpoint_meta.get("state_dict")
        or checkpoint_meta.get("model_state_dict")
        or checkpoint_meta
    )
    cleaned = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    net.load_state_dict(cleaned, strict=False)

    if resolved_meta["model_mode"] == "local_cpu_native":
        label = f"GeoSentinel Local CPU ({backbone_name})"
    else:
        label = f"GeoSentinel ViT ({backbone_name})"
    return net.to(device).float().eval(), label, resolved_meta


def separate_ship_instances_watershed(
    fg_prob: np.ndarray,
    boundary_prob: np.ndarray,
    dist_pred: np.ndarray,
    fg_threshold: float = 0.45,
    seed_threshold: float = 0.42,
    min_area_px: int = 24,
) -> List[Dict[str, Any]]:
    """
    Marker-controlled watershed separator (OpenCV implementation, zero extra deps).
    Uses foreground probability minus predicted contact boundaries + distance peaks
    so touching moored ships split cleanly into separate oriented bounding boxes.
    """
    h, w = fg_prob.shape
    fg_mask = (fg_prob >= fg_threshold).astype(np.uint8)
    if fg_mask.sum() < min_area_px:
        return []

    # Carve contact seams between tightly packed ships before seeding
    interior_score = fg_prob * (1.0 - 0.65 * boundary_prob) * (0.35 + 0.65 * np.clip(dist_pred, 0.0, 1.0))
    seed_mask = ((interior_score >= seed_threshold) & (fg_mask == 1)).astype(np.uint8)

    # Clean tiny noise specks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    num_markers, markers = cv2.connectedComponents(seed_mask)

    if num_markers <= 1:
        # Fallback to plain connected components when no strong peaks exist
        num_labels, label_map = cv2.connectedComponents(fg_clean)
    else:
        sure_bg = cv2.dilate(fg_clean, kernel, iterations=2)
        unknown = cv2.subtract(sure_bg, seed_mask)

        # Shift markers so background = 1, unknown = 0, ships = 2..N
        ws_markers = markers.astype(np.int32) + 1
        ws_markers[unknown == 1] = 0

        # Build 3-channel topographic relief image (inverted distance + boundary ridge)
        relief = np.clip((1.0 - np.clip(dist_pred, 0.0, 1.0)) * 0.65 + boundary_prob * 0.35, 0.0, 1.0)
        relief_u8 = (relief * 255).astype(np.uint8)
        relief_bgr = cv2.cvtColor(relief_u8, cv2.COLOR_GRAY2BGR)

        cv2.watershed(relief_bgr, ws_markers)
        # Map watershed labels back to 0=bg, 1..K=instances
        label_map = np.where(ws_markers > 1, ws_markers - 1, 0).astype(np.int32)
        label_map[fg_clean == 0] = 0
        num_labels = int(label_map.max()) + 1

    instances: List[Dict[str, Any]] = []
    for label_id in range(1, num_labels):
        inst_mask = (label_map == label_id).astype(np.uint8)
        area = int(inst_mask.sum())
        if area < min_area_px:
            continue

        contours, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < min_area_px:
            continue

        rect = cv2.minAreaRect(largest)
        (cx, cy), (rw, rh), angle_deg = rect
        box_pts = cv2.boxPoints(rect)

        mean_conf = float(np.mean(fg_prob[inst_mask == 1]))
        length_px = max(float(rw), float(rh))
        width_px = min(float(rw), float(rh))

        instances.append(
            {
                "polygon": box_pts,
                "center": (float(cx), float(cy)),
                "length_px": length_px,
                "width_px": width_px,
                "angle_rad": float(np.radians(angle_deg)),
                "confidence": min(0.99, max(0.01, mean_conf)),
                "mask_hw": (h, w),
            }
        )

    return instances


class ShipDetectorEngine:
    """
    Unified interface for ship detection models with zero-rewrite swapping.

    Auto-switch behavior (default when GEOSENTINEL_MODEL_MODE is unset):
      - If `models/geosentinel_custom_model.pt` exists -> `geosentinel_custom`
      - Otherwise                                      -> `starter_aerial`
    """

    AVAILABLE_MODES = ("starter_aerial", "geosentinel_custom")

    def __init__(
        self,
        mode: Optional[str] = None,
        confidence_threshold: float = 0.25,
        custom_checkpoint_path: Optional[str] = None,
    ) -> None:
        env_mode = (mode or os.getenv("GEOSENTINEL_MODEL_MODE") or "").strip()
        if env_mode and env_mode not in self.AVAILABLE_MODES:
            raise ValueError(
                f"Unknown engine mode '{env_mode}'. Expected one of: {self.AVAILABLE_MODES}"
            )
        self._explicit_mode: Optional[str] = env_mode or None
        self.confidence_threshold = confidence_threshold
        self.custom_checkpoint_path = Path(
            custom_checkpoint_path
            or os.getenv("GEOSENTINEL_CHECKPOINT")
            or str(DEFAULT_CUSTOM_CHECKPOINT)
        )

        self.mode: str = self._resolve_desired_mode()
        self.device: str = "cpu"
        self.model: Any = None
        self.custom_image_size: int = 384
        self.custom_model_metadata: Dict[str, Any] = {}
        self.active_model_name: str = "uninitialized"
        self.display_name: str = "Not Loaded"
        self.ready: bool = False
        self.load_error: Optional[str] = None
        self._loaded_custom_mtime: Optional[float] = None
        self._lock = threading.Lock()

    def _custom_checkpoint_exists(self) -> bool:
        try:
            return self.custom_checkpoint_path.is_file() and self.custom_checkpoint_path.stat().st_size > 0
        except OSError:
            return False

    def _resolve_desired_mode(self) -> str:
        if self._explicit_mode:
            return self._explicit_mode
        return "geosentinel_custom" if self._custom_checkpoint_exists() else "starter_aerial"

    def sync_model_mode(self) -> None:
        """
        Hot-switch seamlessly if the user drops (or removes)
        `models/geosentinel_custom_model.pt` while the server is already running.
        """
        if self._explicit_mode:
            return

        desired = self._resolve_desired_mode()
        custom_mtime = None
        if desired == "geosentinel_custom":
            try:
                custom_mtime = self.custom_checkpoint_path.stat().st_mtime
            except OSError:
                desired = "starter_aerial"

        needs_switch = (desired != self.mode) or (
            desired == "geosentinel_custom"
            and self.ready
            and custom_mtime is not None
            and custom_mtime != self._loaded_custom_mtime
        )
        if not needs_switch:
            return

        with self._lock:
            # Re-check inside lock
            desired = self._resolve_desired_mode()
            if desired == self.mode and (
                desired != "geosentinel_custom"
                or (self._custom_checkpoint_exists() and self.custom_checkpoint_path.stat().st_mtime == self._loaded_custom_mtime)
            ):
                return

            logger.info("Model slot change detected: switching %s -> %s", self.mode, desired)
            if desired == "geosentinel_custom":
                try:
                    self._load_geosentinel_custom()
                    self.mode = "geosentinel_custom"
                    self.load_error = None
                except Exception as exc:
                    # Keep starter_aerial working smoothly if the dropped checkpoint fails to load
                    logger.warning(
                        "Custom checkpoint failed to load (%s); keeping starter_aerial active.",
                        exc,
                    )
                    self.load_error = str(exc)
                    if self.mode != "starter_aerial" or not self.ready:
                        self.mode = "starter_aerial"
                        self._load_starter_aerial()
            else:
                self.mode = "starter_aerial"
                self._loaded_custom_mtime = None
                self._load_starter_aerial()

    def load(self) -> None:
        """Load the model weights for the active mode."""
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self.ready = False
        self.load_error = None
        self.mode = self._resolve_desired_mode()

        try:
            if self.mode == "geosentinel_custom":
                self._load_geosentinel_custom()
            else:
                self._load_starter_aerial()
        except Exception as exc:
            self.load_error = str(exc)
            logger.exception("Failed to load model for mode '%s': %s", self.mode, exc)
            # In automatic mode, fall back cleanly to starter_aerial if custom model failed
            if not self._explicit_mode and self.mode == "geosentinel_custom":
                logger.warning("Falling back to starter_aerial mode...")
                self.mode = "starter_aerial"
                try:
                    self._load_starter_aerial()
                except Exception as fallback_exc:
                    self.load_error = str(fallback_exc)
                    logger.exception("Fallback starter_aerial load also failed: %s", fallback_exc)

    def _load_starter_aerial(self) -> None:
        """Load Ultralytics aerial OBB model (yolo11n-obb.pt -> yolov8n-obb.pt fallback)."""
        from ultralytics import YOLO

        self.device = detect_device()
        last_err: Optional[Exception] = None
        for model_filename in STARTER_MODEL_CANDIDATES:
            target_path = WEIGHTS_DIR / model_filename
            try:
                logger.info("Loading starter aerial model: %s (device=%s)", model_filename, self.device)
                self.model = YOLO(str(target_path))
                self.active_model_name = model_filename
                self.display_name = "Starter Satellite Model"
                self.ready = True
                logger.info("Ready: %s on %s", model_filename, self.device)
                return
            except Exception as exc:
                last_err = exc
                logger.warning("Could not load %s (%s). Trying fallback...", model_filename, exc)

        raise RuntimeError(f"Unable to load any starter OBB model: {last_err}")

    def _load_geosentinel_custom(self) -> None:
        """Load a downloaded Stage 3 `geosentinel_custom_model.pt` checkpoint."""
        import torch

        ckpt_path = self.custom_checkpoint_path
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Custom checkpoint not found at '{ckpt_path}'. "
                "Drop `geosentinel_custom_model.pt` inside `models/` to activate it."
            )

        self.device = detect_device()
        logger.info("Loading custom GeoSentinel checkpoint: %s (device=%s)", ckpt_path, self.device)
        checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid checkpoint format: expected a dictionary saved by kaggle_train_geosentinel.ipynb.")

        net, display_label, resolved_meta = _build_geosentinel_module(checkpoint, self.device)
        self.model = net
        self.custom_image_size = int(resolved_meta["image_size"])
        self.custom_model_metadata = resolved_meta
        self.active_model_name = ckpt_path.name
        self.display_name = display_label
        self._loaded_custom_mtime = ckpt_path.stat().st_mtime
        self.ready = True
        logger.info(
            "Ready: %s (%s | embed=%s fpn=%s img=%s) on %s",
            self.active_model_name,
            self.display_name,
            resolved_meta.get("embed_dim"),
            resolved_meta.get("fpn_dim"),
            resolved_meta.get("image_size"),
            self.device,
        )

    def get_status(self) -> Dict[str, Any]:
        """Return health & diagnostic metadata for the /health endpoint."""
        self.sync_model_mode()
        return {
            "status": "ok" if self.ready else "degraded",
            "ready": self.ready,
            "engine_mode": self.mode,
            "active_model": self.active_model_name,
            "display_name": self.display_name,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "classes_filter": sorted(MARITIME_CLASSES),
            "available_modes": list(self.AVAILABLE_MODES),
            "custom_model_path": str(self.custom_checkpoint_path),
            "custom_model_detected": self._custom_checkpoint_exists(),
            "custom_model_metadata": self.custom_model_metadata if self.mode == "geosentinel_custom" else None,
            "error": self.load_error,
        }

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """Run vessel detection on a PIL RGB image and return structured results."""
        self.sync_model_mode()
        if not self.ready or self.model is None:
            raise RuntimeError(
                self.load_error or f"Model engine '{self.mode}' is not ready yet."
            )

        rgb_image = image.convert("RGB")
        img_w, img_h = rgb_image.size
        size_threshold_px = compute_size_threshold_px(img_w, img_h)

        if self.mode == "starter_aerial":
            detections = self._predict_starter_aerial(rgb_image, img_w, img_h, size_threshold_px)
        elif self.mode == "geosentinel_custom":
            detections = self._predict_geosentinel_custom(rgb_image, img_w, img_h, size_threshold_px)
        else:
            detections = []

        # Sort highest confidence first so IDs read cleanly in the UI manifest
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        for idx, det in enumerate(detections, start=1):
            det["id"] = f"AI-{idx:02d}"

        small_count = sum(1 for d in detections if d["size_class"] == "small")
        large_count = sum(1 for d in detections if d["size_class"] == "large")
        crowding = compute_crowding(len(detections))

        class_breakdown: Dict[str, int] = {}
        for det in detections:
            cls = det["class_name"]
            class_breakdown[cls] = class_breakdown.get(cls, 0) + 1

        return {
            "detections": detections,
            "image_width": img_w,
            "image_height": img_h,
            "total_ships": len(detections),
            "small_vessels": small_count,
            "large_vessels": large_count,
            "size_threshold_px": size_threshold_px,
            "class_breakdown": class_breakdown,
            "crowding": crowding,
        }

    def _predict_starter_aerial(
        self,
        rgb_image: Image.Image,
        img_w: int,
        img_h: int,
        size_threshold_px: float,
    ) -> List[Dict[str, Any]]:
        """Run Ultralytics OBB inference and filter to maritime classes."""
        image_np = np.array(rgb_image)
        results = self.model.predict(
            source=image_np,
            conf=self.confidence_threshold,
            imgsz=1024,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        names_map: Dict[int, str] = result.names or {}
        detections: List[Dict[str, Any]] = []

        # Preferred path: Oriented Bounding Boxes (OBB)
        if getattr(result, "obb", None) is not None and len(result.obb) > 0:
            polys = result.obb.xyxyxyxy.cpu().numpy()   # shape: (N, 4, 2)
            xywhr = result.obb.xywhr.cpu().numpy()      # shape: (N, 5): cx, cy, w, h, rad
            confs = result.obb.conf.cpu().numpy()       # shape: (N,)
            cls_ids = result.obb.cls.cpu().numpy()      # shape: (N,)

            for poly, box_r, conf, cls_id in zip(polys, xywhr, confs, cls_ids):
                class_name = str(names_map.get(int(cls_id), "")).lower().strip()
                if class_name not in MARITIME_CLASSES:
                    continue

                cx, cy, bw, bh, angle_rad = [float(v) for v in box_r]
                length_px = max(bw, bh)
                width_px = min(bw, bh)
                polygon_pts = self._clamp_polygon(poly, img_w, img_h)
                bbox = self._polygon_to_bbox(polygon_pts)

                detections.append(
                    self._format_detection(
                        class_name=class_name,
                        confidence=float(conf),
                        polygon=polygon_pts,
                        bbox=bbox,
                        center=(cx, cy),
                        length_px=length_px,
                        width_px=width_px,
                        angle_rad=angle_rad,
                        size_threshold_px=size_threshold_px,
                    )
                )
            return detections

        # Fallback path if a standard axis-aligned detection model is loaded
        if getattr(result, "boxes", None) is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy()

            for coords, conf, cls_id in zip(xyxy, confs, cls_ids):
                class_name = str(names_map.get(int(cls_id), "")).lower().strip()
                if class_name not in MARITIME_CLASSES:
                    continue

                x1, y1, x2, y2 = [float(v) for v in coords]
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
                polygon_pts = self._clamp_polygon(poly, img_w, img_h)

                detections.append(
                    self._format_detection(
                        class_name=class_name,
                        confidence=float(conf),
                        polygon=polygon_pts,
                        bbox={"x": x1, "y": y1, "w": w, "h": h},
                        center=(x1 + w / 2, y1 + h / 2),
                        length_px=max(w, h),
                        width_px=min(w, h),
                        angle_rad=0.0,
                        size_threshold_px=size_threshold_px,
                    )
                )

        return detections

    def _predict_geosentinel_custom(
        self,
        rgb_image: Image.Image,
        img_w: int,
        img_h: int,
        size_threshold_px: float,
    ) -> List[Dict[str, Any]]:
        """Run Stage 3 ViT + MultiScaleFPN inference followed by watershed ship separation."""
        import torch

        target_sz = self.custom_image_size
        resized = np.array(rgb_image.resize((target_sz, target_sz), Image.BILINEAR), dtype=np.float32) / 255.0
        normed = (resized - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(normed).permute(2, 0, 1).unsqueeze(0)

        input_device = self.device
        try:
            first_param = next(self.model.parameters())
            input_device = str(first_param.device)
            dtype = first_param.dtype
            tensor = tensor.to(device=input_device, dtype=dtype)
        except StopIteration:
            tensor = tensor.to(input_device)

        with torch.no_grad():
            outputs = self.model(tensor)

        ship_logits = outputs["ship_logits"][0].float().cpu().numpy()  # (3, H, W)
        presence_prob = float(torch.sigmoid(outputs["presence_logit"][0]).float().cpu().item())

        # Empty-ocean fast gate (avoids spurious noise on open sea tiles)
        if presence_prob < 0.2:
            return []

        fg_prob = 1.0 / (1.0 + np.exp(-np.clip(ship_logits[0], -20, 20)))
        boundary_prob = 1.0 / (1.0 + np.exp(-np.clip(ship_logits[1], -20, 20)))
        dist_pred = 1.0 / (1.0 + np.exp(-np.clip(ship_logits[2], -20, 20)))

        raw_instances = separate_ship_instances_watershed(
            fg_prob=fg_prob,
            boundary_prob=boundary_prob,
            dist_pred=dist_pred,
            fg_threshold=max(0.35, self.confidence_threshold),
        )

        scale_x = img_w / float(target_sz)
        scale_y = img_h / float(target_sz)
        detections: List[Dict[str, Any]] = []

        for inst in raw_instances:
            scaled_poly = inst["polygon"].copy()
            scaled_poly[:, 0] *= scale_x
            scaled_poly[:, 1] *= scale_y
            polygon_pts = self._clamp_polygon(scaled_poly, img_w, img_h)
            bbox = self._polygon_to_bbox(polygon_pts)

            # Recompute pixel length & width accurately after scaling back to original size
            edge0 = float(np.linalg.norm(np.array(polygon_pts[1]) - np.array(polygon_pts[0])))
            edge1 = float(np.linalg.norm(np.array(polygon_pts[2]) - np.array(polygon_pts[1])))
            length_px = max(edge0, edge1)
            width_px = min(edge0, edge1)
            cx = float(np.mean([p[0] for p in polygon_pts]))
            cy = float(np.mean([p[1] for p in polygon_pts]))

            detections.append(
                self._format_detection(
                    class_name="ship",
                    confidence=float(inst["confidence"] * (0.5 + 0.5 * presence_prob)),
                    polygon=polygon_pts,
                    bbox=bbox,
                    center=(cx, cy),
                    length_px=length_px,
                    width_px=width_px,
                    angle_rad=inst["angle_rad"],
                    size_threshold_px=size_threshold_px,
                )
            )

        return detections

    @staticmethod
    def _clamp_polygon(poly: np.ndarray, img_w: int, img_h: int) -> List[List[float]]:
        pts: List[List[float]] = []
        for x, y in poly:
            cx = max(0.0, min(float(img_w), float(x)))
            cy = max(0.0, min(float(img_h), float(y)))
            pts.append([round(cx, 2), round(cy, 2)])
        return pts

    @staticmethod
    def _polygon_to_bbox(poly: List[List[float]]) -> Dict[str, float]:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        return {
            "x": round(x1, 2),
            "y": round(y1, 2),
            "w": round(x2 - x1, 2),
            "h": round(y2 - y1, 2),
        }

    @staticmethod
    def _format_detection(
        class_name: str,
        confidence: float,
        polygon: List[List[float]],
        bbox: Dict[str, float],
        center: Tuple[float, float],
        length_px: float,
        width_px: float,
        angle_rad: float,
        size_threshold_px: float,
    ) -> Dict[str, Any]:
        pretty_names = {
            "ship": "Detected Ship",
            "boat": "Detected Boat",
            "harbor": "Harbor Structure",
        }
        size_class = "large" if length_px >= size_threshold_px else "small"
        return {
            "id": "",  # Assigned after sorting by confidence
            "class_name": class_name,
            "name": pretty_names.get(class_name, class_name.title()),
            "size_class": size_class,
            "confidence": round(confidence, 4),
            "polygon": polygon,
            "bbox": bbox,
            "center": [round(center[0], 2), round(center[1], 2)],
            "length_px": round(length_px, 2),
            "width_px": round(width_px, 2),
            "angle_rad": round(angle_rad, 4),
            "angle_deg": round(float(np.degrees(angle_rad)), 2),
        }
