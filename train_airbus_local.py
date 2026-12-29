"""
GeoSentinel Ship-Spotter — Crash-Safe Local CPU Trainer (`vit_tiny_patch16_384`)
================================================================================
Native-fit local training pipeline modeled on MedSentinel 3D's exact-cursor
atomic checkpointing:

  - Tier `local_cpu_native`: `timm` `vit_tiny_patch16_384` (pretrained=True),
    `img_size=384`, `fpn_dim=128`, `BATCH_SIZE=2`, `GRAD_ACCUM_STEPS=4`,
    `NUM_WORKERS=0`, `torch.set_num_threads(8)`, float32-safe FocalTverskyLoss.
  - Preserves `GeoSentinelNet` + `MultiScaleFPNDecoder` + 3-channel vessel head
    (`foreground`, `boundary`, `distance_transform`) + `presence_gate` +
    marker-controlled watershed `F2@IoU` validation.
  - Rapid CSV indexing via `zip(df["ImageId"], df["EncodedPixels"])` and
    try/except fallback loading that logs & skips corrupt JPEGs (e.g. `6384c3e78.jpg`).
  - Atomic SHA-256 checkpoints in `models/airbus_local/` every 25 tiles or
    5 minutes, and immediately on Pause or SIGINT/SIGTERM/SIGBREAK.
  - On startup, verifies SHA-256 (auto-falling back to `ckpt_backup.pt`) and
    resumes from `exact_cursor + 1` using the saved deterministic `epoch_ids`.
  - Exports improved weights atomically to `models/geosentinel_custom_model.pt`.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.ndimage import label as nd_label

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.checkpoint_manager import (
    AIRBUS_LOCAL_DIR,
    CUSTOM_MODEL_PATH,
    MAX_LOSS_HISTORY,
    CheckpointManager,
    atomic_write_json,
    read_json_safe,
    utc_now_iso,
)
from backend.geosentinel_arch import (
    MODEL_TIERS,
    GeoSentinelLoss,
    build_local_cpu_model,
    compute_f2_at_iou,
    count_parameters,
    normalize_image_rgb,
    separate_ship_watershed_masks,
    build_airbus_3ch_targets,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "airbus"
LOGS_DIR = PROJECT_ROOT / "logs"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "train_airbus_local.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("geosentinel.train_local")

# Default native-fit local CPU hyperparameters
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 4
NUM_WORKERS = 0
NUM_THREADS = 8
IMG_SIZE = 384
FPN_DIM = 128


def index_airbus_csv(
    csv_path: Path,
    img_dir: Path,
    seed: int = 42,
    val_ratio: float = 0.10,
) -> Dict[str, Any]:
    """Rapidly index `train_ship_segmentations_v2.csv` via zip(ImageId, EncodedPixels)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Airbus CSV not found at '{csv_path}'.")
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Airbus image folder not found at '{img_dir}'.")

    logger.info("Indexing Airbus CSV annotations from %s ...", csv_path)
    df = pd.read_csv(csv_path)
    rle_map: Dict[str, List[str]] = {}
    for img_id, rle in zip(df["ImageId"], df["EncodedPixels"]):
        if img_id not in rle_map:
            rle_map[img_id] = []
        if isinstance(rle, str) and rle.strip():
            rle_map[img_id].append(rle)

    # Filter strictly to JPEGs currently present on disk (safe for partial extraction too)
    available_files = {
        entry.name
        for entry in os.scandir(img_dir)
        if entry.is_file() and entry.name.lower().endswith(".jpg")
    }
    ship_ids_all = sorted(img_id for img_id, rles in rle_map.items() if rles and img_id in available_files)
    empty_ids_all = sorted(img_id for img_id, rles in rle_map.items() if not rles and img_id in available_files)

    if not ship_ids_all and not empty_ids_all:
        raise RuntimeError(
            f"No matching Airbus JPEGs found in '{img_dir}'. "
            "Run the Airbus dataset downloader first."
        )

    rng = random.Random(seed)
    rng.shuffle(ship_ids_all)
    rng.shuffle(empty_ids_all)

    val_ship_cut = min(len(ship_ids_all) - 1, max(1, int(len(ship_ids_all) * val_ratio))) if len(ship_ids_all) > 1 else 0
    val_empty_cut = min(len(empty_ids_all) - 1, max(1, int(len(empty_ids_all) * val_ratio))) if len(empty_ids_all) > 1 else 0

    val_ship_ids = ship_ids_all[:val_ship_cut]
    train_ship_ids = ship_ids_all[val_ship_cut:] or ship_ids_all
    val_empty_ids = empty_ids_all[:val_empty_cut]
    train_empty_ids = empty_ids_all[val_empty_cut:]

    logger.info(
        "Airbus indexed: %d ship tiles + %d empty tiles available on disk | train=%d/%d val=%d/%d",
        len(ship_ids_all),
        len(empty_ids_all),
        len(train_ship_ids),
        len(train_empty_ids),
        len(val_ship_ids),
        len(val_empty_ids),
    )
    return {
        "rle_map": rle_map,
        "train_ship_ids": train_ship_ids,
        "train_empty_ids": train_empty_ids,
        "val_ship_ids": val_ship_ids,
        "val_empty_ids": val_empty_ids,
        "total_available": len(ship_ids_all) + len(empty_ids_all),
    }


def build_deterministic_epoch_ids(
    ship_ids: List[str],
    empty_ids: List[str],
    sample_count: int,
    epoch: int,
    seed: int = 42,
    ship_ratio: float = 0.70,
) -> List[str]:
    """Generate a reproducible ordered tile list for an epoch (70% ship / 30% empty)."""
    rng = random.Random(seed + epoch * 10007)
    if sample_count <= 0:
        combined = list(ship_ids) + list(empty_ids)
        rng.shuffle(combined)
        return combined

    target_ship = min(int(round(sample_count * ship_ratio)), len(ship_ids))
    target_empty = min(sample_count - target_ship, len(empty_ids))
    # Fill remainder if one pool is small
    if target_ship + target_empty < sample_count:
        extra_ship = min(sample_count - (target_ship + target_empty), len(ship_ids) - target_ship)
        target_ship += extra_ship

    chosen_ship = rng.sample(ship_ids, target_ship) if target_ship > 0 else []
    chosen_empty = rng.sample(empty_ids, target_empty) if target_empty > 0 else []
    epoch_ids = chosen_ship + chosen_empty
    rng.shuffle(epoch_ids)
    return epoch_ids


def apply_d4_augmentation(image_01: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = random.randint(0, 3)
    if k:
        image_01 = np.rot90(image_01, k=k, axes=(0, 1)).copy()
        target = np.rot90(target, k=k, axes=(1, 2)).copy()
    if random.random() < 0.5:
        image_01 = np.fliplr(image_01).copy()
        target = np.flip(target, axis=2).copy()
    return image_01, target


def load_airbus_tile_safe(
    img_dir: Path,
    rle_map: Dict[str, List[str]],
    candidate_ids: List[str],
    start_idx: int,
    image_size: int,
    augment: bool,
    corrupt_log_path: Path,
    corrupt_seen: set,
    max_attempts: int = 9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Load one Airbus tile with try/except fallback loop skipping corrupted JPEGs."""
    n = len(candidate_ids)
    cur_idx = start_idx
    last_exc: Optional[Exception] = None

    for attempt in range(max_attempts):
        img_id = candidate_ids[cur_idx]
        img_path = img_dir / img_id
        try:
            with Image.open(img_path) as im:
                im.load()  # Force full JPEG decode inside try/except to catch truncated files
                im = im.convert("RGB")
                orig_w, orig_h = im.size
                if (orig_w, orig_h) != (image_size, image_size):
                    im = im.resize((image_size, image_size), Image.BILINEAR)
                image_01 = np.asarray(im, dtype=np.float32) / 255.0

            rles = rle_map.get(img_id, [])
            targets = build_airbus_3ch_targets(rles, orig_shape=(orig_h, orig_w), out_size=image_size)
            if augment:
                image_01, targets = apply_d4_augmentation(image_01, targets)

            has_ship = torch.tensor(1.0 if targets[0].sum() > 0 else 0.0, dtype=torch.float32)
            return (
                normalize_image_rgb(image_01),
                torch.from_numpy(targets),
                has_ship,
                img_id,
            )
        except Exception as exc:
            last_exc = exc
            if img_id not in corrupt_seen:
                corrupt_seen.add(img_id)
                logger.warning(
                    "Skipping corrupt/unreadable Airbus JPEG %s (attempt %d/%d): %s",
                    img_id,
                    attempt + 1,
                    max_attempts,
                    exc,
                )
                try:
                    with open(corrupt_log_path, "a", encoding="utf-8") as log_f:
                        log_f.write(f"{utc_now_iso()}\t{img_id}\t{exc}\n")
                except OSError:
                    pass
            cur_idx = random.randint(0, n - 1)

    raise RuntimeError(
        f"Failed to load a valid Airbus JPEG after {max_attempts} attempts (last error: {last_exc})"
    ) from last_exc


def evaluate_airbus_f2_local(
    model: torch.nn.Module,
    img_dir: Path,
    rle_map: Dict[str, List[str]],
    val_ids: List[str],
    image_size: int,
    corrupt_log_path: Path,
    corrupt_seen: set,
    batch_size: int = 2,
    device: str = "cpu",
) -> float:
    """Evaluate marker-controlled watershed F2@IoU across validation tiles."""
    if not val_ids:
        return 0.0
    model.eval()
    f2_scores: List[float] = []
    logger.info("Running watershed F2@IoU validation on %d tiles...", len(val_ids))

    with torch.no_grad():
        for start in range(0, len(val_ids), batch_size):
            end = min(start + batch_size, len(val_ids))
            imgs: List[torch.Tensor] = []
            tgts: List[np.ndarray] = []
            for idx in range(start, end):
                img_t, tgt_t, _pres, _id = load_airbus_tile_safe(
                    img_dir=img_dir,
                    rle_map=rle_map,
                    candidate_ids=val_ids,
                    start_idx=idx,
                    image_size=image_size,
                    augment=False,
                    corrupt_log_path=corrupt_log_path,
                    corrupt_seen=corrupt_seen,
                )
                imgs.append(img_t)
                tgts.append(tgt_t.numpy())

            batch_x = torch.stack(imgs, dim=0).to(device=device, dtype=torch.float32)
            outputs = model(batch_x)
            ship_logits = outputs["ship_logits"].float().cpu().numpy()
            pres_probs = torch.sigmoid(outputs["presence_logit"]).float().cpu().numpy()

            for b in range(len(imgs)):
                gt_fg = tgts[b][0] > 0.5
                gt_labels, gt_n = nd_label(gt_fg)
                gt_masks = [
                    (gt_labels == inst_id)
                    for inst_id in range(1, gt_n + 1)
                    if (gt_labels == inst_id).sum() >= 16
                ]

                if pres_probs[b] < 0.2:
                    pred_masks = []
                else:
                    fg_p = 1.0 / (1.0 + np.exp(-np.clip(ship_logits[b, 0], -20, 20)))
                    bd_p = 1.0 / (1.0 + np.exp(-np.clip(ship_logits[b, 1], -20, 20)))
                    dt_p = 1.0 / (1.0 + np.exp(-np.clip(ship_logits[b, 2], -20, 20)))
                    pred_masks = separate_ship_watershed_masks(fg_p, bd_p, dt_p)

                f2_scores.append(compute_f2_at_iou(pred_masks, gt_masks))

    model.train()
    return float(np.mean(f2_scores)) if f2_scores else 0.0


def write_training_status(ckpt_mgr: CheckpointManager, status: Dict[str, Any]) -> None:
    status["updated_at"] = utc_now_iso()
    atomic_write_json(ckpt_mgr.status_path, status)


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    tier_name = str(args.tier)
    if tier_name != "local_cpu_native":
        logger.warning("Tier '%s' requested; local script uses 'local_cpu_native'.", tier_name)

    # Configure deterministic seeds & CPU threading (explicitly requested: NUM_THREADS=8, NUM_WORKERS=0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if (torch.cuda.is_available() and not args.force_cpu) else "cpu"
    if device == "cpu":
        torch.set_num_threads(int(args.num_threads))
    logger.info(
        "GeoSentinel local trainer starting | tier=%s device=%s threads=%d batch_size=%d grad_accum=%d num_workers=%d",
        tier_name,
        device,
        int(args.num_threads),
        int(args.batch_size),
        int(args.grad_accum_steps),
        int(args.num_workers),
    )

    data_dir = Path(args.data_dir)
    csv_path = data_dir / "train_ship_segmentations_v2.csv"
    img_dir = data_dir / "train_v2"
    ckpt_dir = Path(args.ckpt_dir)
    export_path = Path(args.export_path)
    corrupt_log_path = LOGS_DIR / "corrupt_airbus_images.log"
    corrupt_seen: set = set()

    ckpt_mgr = CheckpointManager(
        ckpt_dir=ckpt_dir,
        export_model_path=export_path,
        min_free_disk_gb=float(args.min_free_disk_gb),
    )
    ckpt_mgr.pause_flag_path.unlink(missing_ok=True)
    ckpt_mgr.force_ckpt_flag_path.unlink(missing_ok=True)

    # Register graceful signal handlers (sets shutdown event; loop performs atomic save cleanly)
    ckpt_mgr.register_signal_handlers(on_save_callback=None)

    index_data = index_airbus_csv(csv_path, img_dir, seed=args.seed)
    rle_map = index_data["rle_map"]
    train_ship_ids = index_data["train_ship_ids"]
    train_empty_ids = index_data["train_empty_ids"]
    val_ship_ids = index_data["val_ship_ids"]
    val_empty_ids = index_data["val_empty_ids"]

    val_ids = build_deterministic_epoch_ids(
        val_ship_ids, val_empty_ids, sample_count=int(args.val_samples), epoch=0, seed=args.seed + 99
    )

    # Build native-fit `vit_tiny_patch16_384` model in float32
    tier_cfg = MODEL_TIERS["local_cpu_native"]
    pretrained = not bool(args.skip_pretrained)
    logger.info(
        "Building %s (pretrained=%s, img_size=%d, fpn_dim=%d)...",
        tier_cfg["backbone_name"],
        pretrained,
        int(tier_cfg["image_size"]),
        int(tier_cfg["fpn_dim"]),
    )
    model, model_meta = build_local_cpu_model(
        pretrained=pretrained,
        image_size=int(tier_cfg["image_size"]),
        fpn_dim=int(tier_cfg["fpn_dim"]),
        backbone_name=str(tier_cfg["backbone_name"]),
        patch_size=int(tier_cfg["patch_size"]),
    )
    model = model.to(device=device, dtype=torch.float32)
    param_stats = count_parameters(model)
    logger.info(
        "Model built: total=%.2fM params | trainable=%.2fM params",
        param_stats["total"] / 1e6,
        param_stats["trainable"] / 1e6,
    )

    criterion = GeoSentinelLoss()
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(args.lr) * 0.1},
            {"params": head_params, "lr": float(args.lr)},
        ],
        weight_decay=float(args.weight_decay),
    )

    # Estimate scheduler horizon across all epochs
    approx_epoch_tiles = (
        int(args.samples_per_epoch)
        if int(args.samples_per_epoch) > 0
        else len(train_ship_ids) + len(train_empty_ids)
    )
    est_batches_per_epoch = max(1, math.ceil(approx_epoch_tiles / int(args.batch_size)))
    est_opt_steps_per_epoch = max(1, math.ceil(est_batches_per_epoch / int(args.grad_accum_steps)))
    total_opt_steps = max(1, est_opt_steps_per_epoch * int(args.epochs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_opt_steps, eta_min=1e-6
    )

    # Crash-safe SHA-256 startup verification + automatic backup fallback
    ckpt_payload, diag = ckpt_mgr.load_latest_checkpoint(expected_model_mode="local_cpu_native")
    recovery_notice = diag.get("recovery_notice")
    sha256_verified = diag.get("sha256_verified", False)
    sha256_short = diag.get("sha256_short")

    start_epoch = 1
    resume_cursor = 0
    global_step = 0
    best_f2 = -1.0
    last_val_f2: Optional[float] = None
    last_loss: Optional[float] = None
    loss_history: List[Dict[str, Any]] = []
    elapsed_prior = 0.0
    saved_epoch_ids: Optional[List[str]] = None

    if ckpt_payload is not None:
        restored = ckpt_mgr.apply_resume_state(
            ckpt_payload,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            restore_rng=True,
        )
        global_step = restored["global_step"]
        best_f2 = restored["best_f2"]
        last_val_f2 = restored["last_val_f2"]
        last_loss = restored["last_loss"]
        loss_history = restored["loss_history"]
        elapsed_prior = restored["elapsed_training_seconds"]

        if restored["epoch_complete"]:
            start_epoch = restored["epoch"] + 1
            resume_cursor = 0
            saved_epoch_ids = None
            logger.info("Previous Epoch %d complete — starting Epoch %d from cursor 0.", restored["epoch"], start_epoch)
        else:
            start_epoch = restored["epoch"]
            resume_cursor = restored["next_cursor"]  # exact_cursor + 1
            saved_epoch_ids = restored["epoch_ids"]
            logger.info(
                "Resuming Epoch %d from exact_cursor + 1 = %d / %d (global_step=%d, sha256=%s).",
                start_epoch,
                resume_cursor,
                len(saved_epoch_ids),
                global_step,
                sha256_short,
            )

    run_start_mono = time.monotonic()
    last_ckpt_mono = run_start_mono
    tiles_since_ckpt = 0
    session_batches = 0
    session_opt_steps = 0
    final_status = "completed"
    final_message = "Training complete."

    status_state: Dict[str, Any] = {
        "status": "running",
        "message": "Starting training loop...",
        "pid": os.getpid(),
        "tier": "local_cpu_native",
        "backbone_name": model_meta["backbone_name"],
        "image_size": model_meta["image_size"],
        "fpn_dim": model_meta["fpn_dim"],
        "batch_size": int(args.batch_size),
        "grad_accum_steps": int(args.grad_accum_steps),
        "num_workers": int(args.num_workers),
        "num_threads": int(args.num_threads),
        "device": device,
        "params_m": round(param_stats["total"] / 1e6, 2),
        "epoch": start_epoch,
        "total_epochs": int(args.epochs),
        "exact_cursor": resume_cursor - 1,
        "total_tiles_in_epoch": len(saved_epoch_ids) if saved_epoch_ids else approx_epoch_tiles,
        "global_step": global_step,
        "loss": round(last_loss, 6) if last_loss is not None else None,
        "best_f2": round(best_f2, 6) if best_f2 >= 0 else None,
        "last_val_f2": round(last_val_f2, 6) if last_val_f2 is not None else None,
        "loss_history": loss_history[-60:],
        "sha256_short": sha256_short,
        "sha256_verified": sha256_verified,
        "recovery_notice": recovery_notice,
        "corrupt_skipped_count": len(corrupt_seen),
        "elapsed_seconds": round(elapsed_prior, 1),
        "checkpoint_cadence": f"{args.ckpt_every_tiles} tiles / {args.ckpt_every_seconds // 60}m",
    }
    write_training_status(ckpt_mgr, status_state)

    try:
        for epoch in range(start_epoch, int(args.epochs) + 1):
            if epoch == start_epoch and saved_epoch_ids is not None:
                epoch_ids = saved_epoch_ids
                start_cursor = resume_cursor
            else:
                epoch_ids = build_deterministic_epoch_ids(
                    train_ship_ids,
                    train_empty_ids,
                    sample_count=int(args.samples_per_epoch),
                    epoch=epoch,
                    seed=args.seed,
                    ship_ratio=0.70,
                )
                start_cursor = 0
                saved_epoch_ids = None

            total_tiles = len(epoch_ids)
            if start_cursor >= total_tiles:
                continue

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_counter = 0
            last_cursor_done = start_cursor - 1

            status_state["epoch"] = epoch
            status_state["total_tiles_in_epoch"] = total_tiles
            status_state["exact_cursor"] = last_cursor_done
            status_state["message"] = f"Epoch {epoch}/{args.epochs} — cursor {start_cursor}/{total_tiles}"
            write_training_status(ckpt_mgr, status_state)

            stopped_early = False
            cursor = start_cursor

            while cursor < total_tiles:
                batch_indices = list(range(cursor, min(cursor + int(args.batch_size), total_tiles)))
                imgs: List[torch.Tensor] = []
                targets: List[torch.Tensor] = []
                presences: List[torch.Tensor] = []

                for tile_idx in batch_indices:
                    img_t, tgt_t, pres_t, _loaded_id = load_airbus_tile_safe(
                        img_dir=img_dir,
                        rle_map=rle_map,
                        candidate_ids=epoch_ids,
                        start_idx=tile_idx,
                        image_size=int(model_meta["image_size"]),
                        augment=True,
                        corrupt_log_path=corrupt_log_path,
                        corrupt_seen=corrupt_seen,
                    )
                    imgs.append(img_t)
                    targets.append(tgt_t)
                    presences.append(pres_t)

                batch_x = torch.stack(imgs, dim=0).to(device=device, dtype=torch.float32)
                batch_y = torch.stack(targets, dim=0).to(device=device, dtype=torch.float32)
                batch_p = torch.stack(presences, dim=0).to(device=device, dtype=torch.float32)

                # Pure float32 forward/backward (no autocast on CPU!)
                outputs = model(batch_x)
                raw_loss = criterion.ship_loss(outputs, batch_y, batch_p)
                if not torch.isfinite(raw_loss):
                    logger.warning("Non-finite loss detected at cursor %d — skipping optimizer step.", batch_indices[-1])
                    optimizer.zero_grad(set_to_none=True)
                    accum_counter = 0
                else:
                    scaled_loss = raw_loss / float(args.grad_accum_steps)
                    scaled_loss.backward()
                    accum_counter += 1

                    loss_val = float(raw_loss.item())
                    last_loss = loss_val

                    is_epoch_tail = (batch_indices[-1] + 1) >= total_tiles
                    if accum_counter >= int(args.grad_accum_steps) or is_epoch_tail:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        accum_counter = 0
                        global_step += 1
                        session_opt_steps += 1

                    loss_history.append(
                        {
                            "step": global_step,
                            "cursor": batch_indices[-1],
                            "epoch": epoch,
                            "loss": round(loss_val, 5),
                            "timestamp": utc_now_iso(),
                        }
                    )
                    loss_history = loss_history[-MAX_LOSS_HISTORY:]

                last_cursor_done = batch_indices[-1]
                cursor = last_cursor_done + 1
                tiles_since_ckpt += len(batch_indices)
                session_batches += 1

                elapsed_total = elapsed_prior + (time.monotonic() - run_start_mono)
                status_state.update(
                    {
                        "epoch": epoch,
                        "exact_cursor": last_cursor_done,
                        "total_tiles_in_epoch": total_tiles,
                        "global_step": global_step,
                        "loss": round(last_loss, 6) if last_loss is not None else None,
                        "loss_history": loss_history[-60:],
                        "corrupt_skipped_count": len(corrupt_seen),
                        "elapsed_seconds": round(elapsed_total, 1),
                        "message": (
                            f"Epoch {epoch}/{args.epochs} • cursor {last_cursor_done + 1}/{total_tiles} "
                            f"• loss {last_loss:.4f}"
                            if last_loss is not None
                            else f"Epoch {epoch}/{args.epochs} • cursor {last_cursor_done + 1}/{total_tiles}"
                        ),
                    }
                )
                write_training_status(ckpt_mgr, status_state)

                # Decide whether to persist an atomic checkpoint right now
                pause_hit = ckpt_mgr.pause_flag_path.exists()
                sig_hit = ckpt_mgr.shutdown_requested
                force_hit = ckpt_mgr.force_ckpt_flag_path.exists()
                max_batches_hit = args.max_batches is not None and session_batches >= int(args.max_batches)
                max_steps_hit = args.max_steps is not None and session_opt_steps >= int(args.max_steps)
                cadence_hit = (
                    tiles_since_ckpt >= int(args.ckpt_every_tiles)
                    or (time.monotonic() - last_ckpt_mono) >= int(args.ckpt_every_seconds)
                )

                should_stop = pause_hit or sig_hit or max_batches_hit or max_steps_hit
                if cadence_hit or force_hit or should_stop:
                    reason = (
                        "pause"
                        if pause_hit
                        else "signal_shutdown"
                        if sig_hit
                        else "force_checkpoint"
                        if force_hit
                        else "max_batches"
                        if max_batches_hit
                        else "max_steps"
                        if max_steps_hit
                        else "periodic"
                    )
                    ckpt_meta = ckpt_mgr.save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        model_meta=model_meta,
                        epoch=epoch,
                        exact_cursor=last_cursor_done,
                        global_step=global_step,
                        epoch_ids=epoch_ids,
                        best_f2=best_f2,
                        last_loss=last_loss,
                        loss_history=loss_history,
                        elapsed_training_seconds=elapsed_total,
                        reason=reason,
                        export_weights=False,
                        last_val_f2=last_val_f2,
                        epoch_complete=(last_cursor_done + 1 >= total_tiles),
                    )
                    ckpt_mgr.force_ckpt_flag_path.unlink(missing_ok=True)
                    tiles_since_ckpt = 0
                    last_ckpt_mono = time.monotonic()
                    status_state["sha256_short"] = ckpt_meta["sha256_short"]
                    status_state["sha256_verified"] = True
                    write_training_status(ckpt_mgr, status_state)

                if should_stop:
                    stopped_early = True
                    final_status = "paused"
                    final_message = (
                        f"Paused safely at Epoch {epoch}, exact_cursor={last_cursor_done} "
                        f"(resumes at {last_cursor_done + 1}/{total_tiles})."
                    )
                    logger.info(final_message)
                    break

            if stopped_early:
                break

            # End-of-epoch watershed F2@IoU validation & atomic best-weight export
            val_f2 = evaluate_airbus_f2_local(
                model=model,
                img_dir=img_dir,
                rle_map=rle_map,
                val_ids=val_ids,
                image_size=int(model_meta["image_size"]),
                corrupt_log_path=corrupt_log_path,
                corrupt_seen=corrupt_seen,
                batch_size=int(args.batch_size),
                device=device,
            )
            last_val_f2 = val_f2
            improved = val_f2 > best_f2 or not export_path.exists()
            if improved:
                best_f2 = max(best_f2, val_f2)

            elapsed_total = elapsed_prior + (time.monotonic() - run_start_mono)
            ckpt_meta = ckpt_mgr.save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                model_meta=model_meta,
                epoch=epoch,
                exact_cursor=total_tiles - 1,
                global_step=global_step,
                epoch_ids=epoch_ids,
                best_f2=best_f2,
                last_loss=last_loss,
                loss_history=loss_history,
                elapsed_training_seconds=elapsed_total,
                reason="epoch_end",
                export_weights=improved,
                last_val_f2=val_f2,
                epoch_complete=True,
            )
            tiles_since_ckpt = 0
            last_ckpt_mono = time.monotonic()

            status_state.update(
                {
                    "epoch": epoch,
                    "exact_cursor": total_tiles - 1,
                    "best_f2": round(best_f2, 6),
                    "last_val_f2": round(val_f2, 6),
                    "sha256_short": ckpt_meta["sha256_short"],
                    "sha256_verified": True,
                    "elapsed_seconds": round(elapsed_total, 1),
                    "message": f"Epoch {epoch}/{args.epochs} complete • val F2@IoU={val_f2:.4f}",
                }
            )
            write_training_status(ckpt_mgr, status_state)
            logger.info(
                "Epoch %d/%d finished | loss=%.4f | val_F2@IoU=%.4f | best_F2=%.4f | exported=%s",
                epoch,
                args.epochs,
                last_loss if last_loss is not None else float("nan"),
                val_f2,
                best_f2,
                improved,
            )

        status_state["status"] = final_status
        status_state["message"] = final_message
        status_state["pid"] = None
        write_training_status(ckpt_mgr, status_state)
        return status_state

    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        status_state["status"] = "error"
        status_state["message"] = f"Error: {exc}"
        status_state["pid"] = None
        write_training_status(ckpt_mgr, status_state)
        raise
    finally:
        ckpt_mgr.unregister_signal_handlers()
        ckpt_mgr.pause_flag_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Crash-safe local CPU Airbus trainer for GeoSentinel.")
    p.add_argument("--tier", default="local_cpu_native")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--samples-per-epoch", type=int, default=2000, help="0 = use all available tiles")
    p.add_argument("--val-samples", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--grad-accum-steps", type=int, default=GRAD_ACCUM_STEPS)
    p.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    p.add_argument("--num-threads", type=int, default=NUM_THREADS)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ckpt-every-tiles", type=int, default=25)
    p.add_argument("--ckpt-every-seconds", type=int, default=300)
    p.add_argument("--min-free-disk-gb", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-batches", type=int, default=None, help="Stop & checkpoint after N batches")
    p.add_argument("--max-steps", type=int, default=None, help="Stop & checkpoint after N optimizer steps")
    p.add_argument("--skip-pretrained", action="store_true", help="Skip downloading ImageNet weights")
    p.add_argument("--force-cpu", action="store_true")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--ckpt-dir", default=str(AIRBUS_LOCAL_DIR))
    p.add_argument("--export-path", default=str(CUSTOM_MODEL_PATH))
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
