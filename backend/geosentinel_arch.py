"""
GeoSentinel Ship-Spotter — Shared Neural Architecture, Losses & Watershed Metrics
================================================================================
Single source of truth imported by both:
  - `backend/model_engine.py` (local inference on CPU/GPU)
  - `train_airbus_local.py` (crash-safe local CPU training)

Architecture and state_dict keys match `kaggle_train_geosentinel.ipynb` 1-to-1 so
checkpoints trained on Kaggle OR locally load dynamically without rewriting code.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, label as nd_label

# ImageNet normalization constants used across both Kaggle & local CPU tiers
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Selectable GeoSentinel model tiers
MODEL_TIERS: Dict[str, Dict[str, Any]] = {
    "local_cpu_native": {
        "label": "Local CPU Native (ViT-Tiny 384)",
        "backbone_name": "vit_tiny_patch16_384",
        "embed_dim": 192,
        "patch_size": 16,
        "fpn_dim": 128,
        "image_size": 384,
        "batch_size": 2,
        "grad_accum_steps": 4,
        "num_workers": 0,
        "num_threads": 8,
    },
    "vit_large_dual_gpu": {
        "label": "Kaggle Dual-GPU (ViT-Large 512)",
        "backbone_name": "vit_large_patch16_384",
        "embed_dim": 1024,
        "patch_size": 16,
        "fpn_dim": 256,
        "image_size": 512,
        "batch_size": 4,
        "grad_accum_steps": 4,
        "num_workers": 2,
        "num_threads": 4,
    },
    "dinov3_7b_qlora": {
        "label": "Kaggle Flagship (DINOv3-7B QLoRA)",
        "backbone_name": "facebook/dinov3-vit7b16-pretrain-sat493m",
        "embed_dim": 4096,
        "patch_size": 16,
        "fpn_dim": 256,
        "image_size": 512,
        "batch_size": 1,
        "grad_accum_steps": 8,
        "num_workers": 2,
        "num_threads": 4,
    },
}


# ---------------------------------------------------------------------------
# Neural Network Modules (exact state_dict key parity with Kaggle notebook)
# ---------------------------------------------------------------------------
class ConvGNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        groups = min(32, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiScaleFPNDecoder(nn.Module):
    """Multi-scale pyramid decoder mapping ViT patch grids back to full resolution masks."""

    def __init__(self, in_ch: int, fpn_dim: int = 256) -> None:
        super().__init__()
        self.proj = ConvGNAct(in_ch, fpn_dim, kernel_size=1, padding=0)
        self.down_p5 = ConvGNAct(fpn_dim, fpn_dim, kernel_size=3, stride=2, padding=1)
        self.up_p3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(fpn_dim, fpn_dim),
        )
        self.up_p2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(fpn_dim, fpn_dim),
        )
        self.smooth_p4 = ConvGNAct(fpn_dim, fpn_dim)
        self.smooth_p3 = ConvGNAct(fpn_dim, fpn_dim)
        self.smooth_p2 = ConvGNAct(fpn_dim, fpn_dim)
        self.fuse = nn.Sequential(
            ConvGNAct(fpn_dim * 4, fpn_dim),
            ConvGNAct(fpn_dim, fpn_dim),
        )
        self.out_up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(fpn_dim, fpn_dim // 2),
        )
        self.out_up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvGNAct(fpn_dim // 2, fpn_dim // 4),
        )

    def forward(self, feat_32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        p4 = self.proj(feat_32)
        p5 = self.down_p5(p4)
        p3 = self.up_p3(p4)
        p2 = self.up_p2(p3)

        p4_f = self.smooth_p4(
            p4 + F.interpolate(p5, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p3_f = self.smooth_p3(
            p3 + F.interpolate(p4_f, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2_f = self.smooth_p2(
            p2 + F.interpolate(p3_f, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        )

        target_hw = p2_f.shape[-2:]
        fused = self.fuse(
            torch.cat(
                [
                    p2_f,
                    F.interpolate(p3_f, size=target_hw, mode="bilinear", align_corners=False),
                    F.interpolate(p4_f, size=target_hw, mode="bilinear", align_corners=False),
                    F.interpolate(p5, size=target_hw, mode="bilinear", align_corners=False),
                ],
                dim=1,
            )
        )
        hi_res = self.out_up2(self.out_up1(fused))
        return hi_res, p5


class GeoSentinelNet(nn.Module):
    """Multi-task ViT + MultiScaleFPNDecoder + 3-channel vessel head + presence gate."""

    def __init__(
        self,
        backbone: nn.Module,
        backbone_kind: str,
        embed_dim: int,
        patch_size: int = 16,
        fpn_dim: int = 256,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone_kind = backbone_kind
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.fpn_dim = int(fpn_dim)
        self.decoder = MultiScaleFPNDecoder(self.embed_dim, fpn_dim=self.fpn_dim)
        # 3-channel vessel instance head: (0) foreground, (1) boundary, (2) distance_transform
        self.ship_head = nn.Conv2d(self.fpn_dim // 4, 3, kernel_size=1)
        # Tile-level ship presence gate (reduces false alarms on empty ocean tiles)
        self.presence_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.fpn_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        # Atmospheric contrail head (kept for exact Kaggle state_dict key compatibility)
        self.contrail_head = nn.Conv2d(self.fpn_dim // 4, 1, kernel_size=1)

    def _extract_spatial(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        h_p = h // self.patch_size
        w_p = w // self.patch_size
        grid_tokens = h_p * w_p

        if self.backbone_kind == "timm":
            tokens = self.backbone.forward_features(x)
        else:
            outputs = self.backbone(pixel_values=x)
            tokens = outputs.last_hidden_state

        if tokens.ndim == 4:
            return tokens
        # Slicing the last h_p * w_p tokens safely handles CLS + register tokens
        patch_tokens = tokens[:, -grid_tokens:, :]
        return patch_tokens.transpose(1, 2).contiguous().view(x.shape[0], self.embed_dim, h_p, w_p)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        spatial = self._extract_spatial(x)
        dec_param = next(self.decoder.parameters())
        if spatial.device != dec_param.device or spatial.dtype != dec_param.dtype:
            spatial = spatial.to(device=dec_param.device, dtype=dec_param.dtype)
        hi_res, p5 = self.decoder(spatial)
        if hi_res.shape[-2:] != x.shape[-2:]:
            hi_res = F.interpolate(hi_res, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {
            "ship_logits": self.ship_head(hi_res),
            "presence_logit": self.presence_gate(p5).squeeze(-1),
            "contrail_logits": self.contrail_head(hi_res),
        }


def build_local_cpu_model(
    pretrained: bool = True,
    image_size: int = 384,
    fpn_dim: int = 128,
    backbone_name: str = "vit_tiny_patch16_384",
    patch_size: int = 16,
) -> Tuple[GeoSentinelNet, Dict[str, Any]]:
    """Build the native-fit local CPU GeoSentinel tier (`vit_tiny_patch16_384`)."""
    import timm

    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        img_size=int(image_size),
        num_classes=0,
        global_pool="",
    )
    embed_dim = int(getattr(backbone, "embed_dim", 192))
    net = GeoSentinelNet(
        backbone=backbone,
        backbone_kind="timm",
        embed_dim=embed_dim,
        patch_size=int(patch_size),
        fpn_dim=int(fpn_dim),
    )
    meta = {
        "model_mode": "local_cpu_native",
        "backbone_name": backbone_name,
        "embed_dim": embed_dim,
        "patch_size": int(patch_size),
        "fpn_dim": int(fpn_dim),
        "image_size": int(image_size),
    }
    return net, meta


# ---------------------------------------------------------------------------
# float32-Safe Recall-Biased Losses
# ---------------------------------------------------------------------------
class FocalTverskyLoss(nn.Module):
    """float32-safe Focal Tversky loss (alpha=0.3 FP, beta=0.7 FN -> recall-biased)."""

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 0.75,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float().clamp(min=-30.0, max=30.0)
        targets_f = targets.float().clamp(min=0.0, max=1.0)
        probs = torch.sigmoid(logits_f)
        dims = (1, 2)
        tp = (probs * targets_f).sum(dim=dims)
        fp = (probs * (1.0 - targets_f)).sum(dim=dims)
        fn = ((1.0 - probs) * targets_f).sum(dim=dims)
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss_term = (1.0 - tversky).clamp(min=1e-6)
        return torch.pow(loss_term, self.gamma).mean()


class DiceLoss(nn.Module):
    """float32-safe binary Dice loss for contact boundary channel."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float().clamp(min=-30.0, max=30.0))
        targets_f = targets.float().clamp(min=0.0, max=1.0)
        dims = (1, 2)
        inter = (probs * targets_f).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        return (1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)).clamp(min=0.0).mean()


class GeoSentinelLoss(nn.Module):
    """Combined 3-channel instance + presence-gate loss (float32-safe on CPU)."""

    def __init__(self) -> None:
        super().__init__()
        self.fg_tversky = FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-6)
        self.boundary_bce = nn.BCEWithLogitsLoss()
        self.boundary_dice = DiceLoss(smooth=1e-6)
        self.dist_smooth_l1 = nn.SmoothL1Loss()
        self.gate_bce = nn.BCEWithLogitsLoss()

    def ship_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        ship_target: torch.Tensor,
        presence_target: torch.Tensor,
    ) -> torch.Tensor:
        ship_logits = outputs["ship_logits"].float()
        ship_target = ship_target.float()
        presence_logit = outputs["presence_logit"].float()
        presence_target = presence_target.float()

        fg_loss = self.fg_tversky(ship_logits[:, 0], ship_target[:, 0])
        bd_loss = (
            0.5 * self.boundary_bce(ship_logits[:, 1], ship_target[:, 1])
            + 0.5 * self.boundary_dice(ship_logits[:, 1], ship_target[:, 1])
        )
        dist_pred = torch.sigmoid(ship_logits[:, 2].clamp(min=-30.0, max=30.0))
        dist_loss = self.dist_smooth_l1(dist_pred, ship_target[:, 2])
        gate_loss = self.gate_bce(presence_logit, presence_target)
        return 1.2 * fg_loss + 0.7 * bd_loss + 0.6 * dist_loss + 0.3 * gate_loss


# ---------------------------------------------------------------------------
# Airbus RLE Decoding & 3-Channel Target Generation
# ---------------------------------------------------------------------------
def rle_decode(mask_rle: str, shape: Tuple[int, int] = (768, 768)) -> np.ndarray:
    """Decode Kaggle Airbus column-major (Fortran order), 1-indexed RLE string."""
    s = mask_rle.strip().split()
    starts = np.asarray(s[0::2], dtype=np.int64) - 1
    lengths = np.asarray(s[1::2], dtype=np.int64)
    ends = starts + lengths
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        flat[lo:hi] = 1
    return flat.reshape(shape, order="F")


def build_airbus_3ch_targets(
    rle_list: List[str],
    orig_shape: Tuple[int, int] = (768, 768),
    out_size: int = 384,
) -> np.ndarray:
    """
    Build 3-channel target tensor (3, out_size, out_size):
      ch 0: foreground mask (union of all ships)
      ch 1: hull contact & perimeter boundary mask
      ch 2: per-instance normalized distance transform in [0, 1]
    """
    fg = np.zeros(orig_shape, dtype=np.float32)
    boundary = np.zeros(orig_shape, dtype=np.float32)
    dist_map = np.zeros(orig_shape, dtype=np.float32)
    overlap_counter = np.zeros(orig_shape, dtype=np.uint8)

    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for rle in rle_list:
        if not isinstance(rle, str) or not rle.strip():
            continue
        inst = rle_decode(rle, orig_shape)
        if inst.sum() == 0:
            continue

        fg = np.maximum(fg, inst.astype(np.float32))
        eroded = cv2.erode(inst, k_edge, iterations=1)
        boundary = np.maximum(boundary, (inst - eroded).astype(np.float32))

        dilated = cv2.dilate(inst, k_gap, iterations=1)
        overlap_counter = np.clip(overlap_counter + dilated, 0, 10)

        dt = distance_transform_edt(inst)
        max_dt = float(dt.max())
        if max_dt > 0:
            dist_map = np.maximum(dist_map, (dt / max_dt).astype(np.float32))

    contact = (overlap_counter >= 2).astype(np.float32)
    boundary = np.maximum(boundary, contact)

    fg_r = cv2.resize(fg, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    bd_r = cv2.resize(boundary, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    dt_r = cv2.resize(dist_map, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return np.stack([fg_r, bd_r, np.clip(dt_r, 0.0, 1.0)], axis=0).astype(np.float32)


def normalize_image_rgb(image_01: np.ndarray) -> torch.Tensor:
    normed = (image_01.astype(np.float32) - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normed).permute(2, 0, 1).contiguous()


# ---------------------------------------------------------------------------
# Marker-Controlled Watershed Separation & Kaggle F2@IoU Validation Metric
# ---------------------------------------------------------------------------
def separate_ship_watershed_masks(
    fg_prob: np.ndarray,
    boundary_prob: np.ndarray,
    dist_pred: np.ndarray,
    fg_thresh: float = 0.45,
    seed_thresh: float = 0.42,
    min_area: int = 24,
) -> List[np.ndarray]:
    """Split touching ship hulls into individual binary instance masks."""
    fg_mask = fg_prob >= fg_thresh
    if fg_mask.sum() < min_area:
        return []

    score = fg_prob * (1.0 - 0.65 * boundary_prob) * (0.35 + 0.65 * np.clip(dist_pred, 0.0, 1.0))
    seeds = (score >= seed_thresh) & fg_mask
    markers, num_markers = nd_label(seeds)

    if num_markers == 0:
        labels, n_inst = nd_label(fg_mask)
    else:
        try:
            from skimage.segmentation import watershed

            elevation = (1.0 - np.clip(dist_pred, 0.0, 1.0)) * 0.65 + boundary_prob * 0.35
            labels = watershed(elevation, markers, mask=fg_mask)
            n_inst = int(labels.max())
        except Exception:
            # OpenCV watershed fallback if scikit-image is unavailable
            ws_markers = markers.astype(np.int32) + 1
            fg_u8 = fg_mask.astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            sure_bg = cv2.dilate(fg_u8, kernel, iterations=2)
            unknown = cv2.subtract(sure_bg, seeds.astype(np.uint8))
            ws_markers[unknown == 1] = 0
            relief = np.clip((1.0 - np.clip(dist_pred, 0.0, 1.0)) * 0.65 + boundary_prob * 0.35, 0.0, 1.0)
            relief_bgr = cv2.cvtColor((relief * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            cv2.watershed(relief_bgr, ws_markers)
            labels = np.where((ws_markers > 1) & fg_mask, ws_markers - 1, 0)
            n_inst = int(labels.max())

    masks: List[np.ndarray] = []
    for inst_id in range(1, n_inst + 1):
        m = labels == inst_id
        if m.sum() >= min_area:
            masks.append(m)
    return masks


def compute_f2_at_iou(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
    thresholds: Optional[List[float]] = None,
) -> float:
    """Kaggle Airbus F2 score averaged across IoU thresholds 0.50..0.95."""
    if thresholds is None:
        thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    if len(gt_masks) == 0:
        return 1.0 if len(pred_masks) == 0 else 0.0
    if len(pred_masks) == 0:
        return 0.0

    iou_mat = np.zeros((len(pred_masks), len(gt_masks)), dtype=np.float32)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            inter = np.logical_and(pm, gm).sum()
            if inter == 0:
                continue
            union = np.logical_or(pm, gm).sum()
            iou_mat[i, j] = inter / float(union + 1e-6)

    scores: List[float] = []
    for thr in thresholds:
        matched_gt = set()
        tp = 0
        for i in range(len(pred_masks)):
            best_j, best_iou = -1, thr
            for j in range(len(gt_masks)):
                if j in matched_gt:
                    continue
                if iou_mat[i, j] > best_iou:
                    best_iou = iou_mat[i, j]
                    best_j = j
            if best_j >= 0:
                tp += 1
                matched_gt.add(best_j)
        fp = len(pred_masks) - tp
        fn = len(gt_masks) - tp
        denom = 5 * tp + 4 * fn + fp
        scores.append((5 * tp) / denom if denom > 0 else 1.0)
    return float(np.mean(scores))


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
