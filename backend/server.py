"""
GeoSentinel Ship-Spotter — Local FastAPI Backend Server (Port 8002)
====================================================================
Runs on http://127.0.0.1:8002 (leaving port 8001 free for MedSentinel 3D) and serves:
  - AI detection API (`GET /health`, `POST /analyze`)
  - Resumable Airbus dataset downloader API (`/api/download/*`)
  - Crash-safe local CPU training API (`/api/training/*`)
  - Static web dashboard (`index.html`, `style.css`, `app.js`)

Run manually anytime with:
  .venv\\Scripts\\python -m uvicorn backend.server:app --host 127.0.0.1 --port 8002
"""

from __future__ import annotations

import io
import logging
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import psutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from backend.checkpoint_manager import (
    AIRBUS_LOCAL_DIR,
    CUSTOM_MODEL_PATH,
    CheckpointManager,
    get_free_disk_gb,
    read_json_safe,
)
from backend.model_engine import ShipDetectorEngine, build_geojson_report
from download_airbus_local import count_extracted_train_images, get_airbus_paths, init_manifest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("geosentinel.server")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_PORT = 8002
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DATA_DIR = PROJECT_ROOT / "data" / "airbus"
AIRBUS_PATHS = get_airbus_paths(DATA_DIR)
DOWNLOADER_SCRIPT = PROJECT_ROOT / "download_airbus_local.py"
TRAINER_SCRIPT = PROJECT_ROOT / "train_airbus_local.py"

# Single shared engine & checkpoint manager instances
engine = ShipDetectorEngine()
ckpt_mgr = CheckpointManager(ckpt_dir=AIRBUS_LOCAL_DIR, export_model_path=CUSTOM_MODEL_PATH)

_proc_lock = threading.Lock()
_download_proc: Optional[subprocess.Popen] = None
_trainer_proc: Optional[subprocess.Popen] = None


def _is_pid_running_script(pid: Optional[int], keyword: str) -> bool:
    if not pid:
        return False
    try:
        if psutil.pid_exists(int(pid)):
            cmdline = " ".join(psutil.Process(int(pid)).cmdline()).lower()
            return keyword.lower() in cmdline
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False
    return False


def _is_download_active(manifest: Dict[str, Any]) -> bool:
    if _download_proc is not None and _download_proc.poll() is None:
        return True
    return _is_pid_running_script(manifest.get("pid"), "download_airbus_local.py")


def _is_trainer_active(status: Dict[str, Any]) -> bool:
    if _trainer_proc is not None and _trainer_proc.poll() is None:
        return True
    return _is_pid_running_script(status.get("pid"), "train_airbus_local.py")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting GeoSentinel Ship-Spotter backend on port %d (mode=%s)...", SERVER_PORT, engine.mode)
    engine.load()
    yield
    logger.info("Shutting down GeoSentinel Ship-Spotter backend.")


app = FastAPI(
    title="GeoSentinel Ship-Spotter API",
    description="Local plug-and-play maritime AI detection & crash-safe training backend.",
    version="2.0.0",
    lifespan=lifespan,
)

# Full CORS so opening index.html directly from Desktop/file:// still connects cleanly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health & Inference API
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return engine readiness, active model name, port, and compute device."""
    status = engine.get_status()
    status["port"] = SERVER_PORT
    status["custom_model_ready"] = CUSTOM_MODEL_PATH.is_file() and CUSTOM_MODEL_PATH.stat().st_size > 0
    return status


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Accept a satellite JPG/PNG upload, run ShipDetectorEngine, return detections + GeoJSON."""
    if not engine.ready:
        raise HTTPException(
            status_code=503,
            detail=engine.load_error or "AI model engine is not ready.",
        )

    filename = file.filename or "satellite-upload.png"
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if ext not in ALLOWED_EXTENSIONS and not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid JPG, PNG, or WEBP satellite image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 25 MB upload limit.")

    try:
        pil_image = Image.open(io.BytesIO(raw_bytes))
        pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc

    try:
        result = engine.predict(pil_image)
    except Exception as exc:
        logger.exception("Inference error on '%s': %s", filename, exc)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    geojson = build_geojson_report(
        detections=result["detections"],
        image_width=result["image_width"],
        image_height=result["image_height"],
        filename=filename,
        engine_mode=engine.mode,
        active_model=engine.active_model_name,
        crowding=result["crowding"],
        small_count=result["small_vessels"],
        large_count=result["large_vessels"],
        size_threshold_px=result["size_threshold_px"],
    )

    return {
        "filename": filename,
        "engine_mode": engine.mode,
        "active_model": engine.active_model_name,
        "display_name": engine.display_name,
        "device": engine.device,
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "total_ships": result["total_ships"],
        "small_vessels": result["small_vessels"],
        "large_vessels": result["large_vessels"],
        "size_threshold_px": result["size_threshold_px"],
        "class_breakdown": result["class_breakdown"],
        "crowding": result["crowding"],
        "detections": result["detections"],
        "geojson": geojson,
    }


# ---------------------------------------------------------------------------
# Resumable Airbus Dataset Downloader API (~30 GB Only)
# ---------------------------------------------------------------------------
@app.get("/api/download/status")
def download_status() -> Dict[str, Any]:
    manifest = init_manifest(DATA_DIR)
    running = _is_download_active(manifest)
    if manifest.get("status") == "running" and not running:
        manifest["status"] = "paused" if manifest.get("downloaded_bytes", 0) > 0 else "idle"
        manifest["download_rate_mbps"] = 0.0
    manifest["is_running"] = running
    manifest["free_disk_gb_c"] = round(get_free_disk_gb(DATA_DIR), 2)
    manifest["csv_exists"] = AIRBUS_PATHS["csv_path"].is_file()
    manifest["dataset_ready"] = (
        manifest["csv_exists"] and int(manifest.get("extracted_images_count") or 0) > 0
    )
    return manifest


@app.post("/api/download/start")
def download_start() -> Dict[str, Any]:
    global _download_proc
    with _proc_lock:
        manifest = init_manifest(DATA_DIR)
        if _is_download_active(manifest):
            manifest["is_running"] = True
            return manifest
        AIRBUS_PATHS["pause_flag_path"].unlink(missing_ok=True)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _download_proc = subprocess.Popen(
            [sys.executable, str(DOWNLOADER_SCRIPT), "--data-dir", str(DATA_DIR)],
            cwd=str(PROJECT_ROOT),
            creationflags=flags,
        )
        manifest["status"] = "running"
        manifest["status_message"] = "Launching resumable Airbus downloader..."
        manifest["pid"] = _download_proc.pid
        manifest["is_running"] = True
        return manifest


@app.post("/api/download/pause")
def download_pause() -> Dict[str, Any]:
    AIRBUS_PATHS["data_dir"].mkdir(parents=True, exist_ok=True)
    AIRBUS_PATHS["pause_flag_path"].write_text("pause\n", encoding="utf-8")
    manifest = init_manifest(DATA_DIR)
    manifest["status_message"] = "Pause requested — stopping safely after current chunk..."
    manifest["is_running"] = _is_download_active(manifest)
    return manifest


# ---------------------------------------------------------------------------
# Crash-Safe Local CPU Training API (`vit_tiny_patch16_384`)
# ---------------------------------------------------------------------------
@app.get("/api/training/status")
def training_status() -> Dict[str, Any]:
    status = read_json_safe(ckpt_mgr.status_path) or {}
    ckpt_summary = ckpt_mgr.get_summary(verify_sha_live=True)
    meta = ckpt_summary.get("meta") or {}

    running = _is_trainer_active(status)
    effective_status = status.get("status", "idle")
    if effective_status == "running" and not running:
        effective_status = "paused" if ckpt_summary["latest_exists"] else "idle"

    csv_exists = AIRBUS_PATHS["csv_path"].is_file()
    train_images_count = count_extracted_train_images(AIRBUS_PATHS["train_dir"])
    dataset_ready = csv_exists and train_images_count > 0

    return {
        "status": effective_status,
        "is_running": running,
        "message": status.get("message") or (
            "Ready to train local CPU tier (vit_tiny_patch16_384)."
            if dataset_ready
            else "Download Airbus dataset first (or add CSV + train_v2/)."
        ),
        "tier": status.get("tier", "local_cpu_native"),
        "backbone_name": status.get("backbone_name", "vit_tiny_patch16_384"),
        "image_size": status.get("image_size", 384),
        "fpn_dim": status.get("fpn_dim", 128),
        "batch_size": status.get("batch_size", 2),
        "grad_accum_steps": status.get("grad_accum_steps", 4),
        "num_workers": status.get("num_workers", 0),
        "num_threads": status.get("num_threads", 8),
        "device": status.get("device", engine.device),
        "epoch": status.get("epoch") if status.get("epoch") is not None else meta.get("epoch", 0),
        "total_epochs": status.get("total_epochs", 5),
        "exact_cursor": status.get("exact_cursor") if status.get("exact_cursor") is not None else meta.get("exact_cursor", -1),
        "total_tiles_in_epoch": status.get("total_tiles_in_epoch") or meta.get("total_tiles_in_epoch", 0),
        "global_step": status.get("global_step") if status.get("global_step") is not None else meta.get("global_step", 0),
        "loss": status.get("loss") if status.get("loss") is not None else meta.get("last_loss"),
        "best_f2": status.get("best_f2") if status.get("best_f2") is not None else meta.get("best_f2"),
        "last_val_f2": status.get("last_val_f2") if status.get("last_val_f2") is not None else meta.get("last_val_f2"),
        "loss_history": status.get("loss_history") or meta.get("loss_history") or [],
        "corrupt_skipped_count": status.get("corrupt_skipped_count", 0),
        "elapsed_seconds": status.get("elapsed_seconds") or meta.get("elapsed_training_seconds", 0.0),
        "checkpoint_cadence": status.get("checkpoint_cadence", "25 tiles / 5m"),
        "recovery_notice": status.get("recovery_notice"),
        "sha256_verified": ckpt_summary["sha256_verified"],
        "sha256_short": meta.get("sha256_short") or status.get("sha256_short"),
        "last_save_timestamp": meta.get("timestamp"),
        "backup_exists": ckpt_summary["backup_exists"],
        "latest_size_mb": ckpt_summary["latest_size_mb"],
        "export_exists": ckpt_summary["export_exists"],
        "free_disk_gb": ckpt_summary["free_disk_gb"],
        "dataset_ready": dataset_ready,
        "csv_exists": csv_exists,
        "train_images_count": train_images_count,
        "updated_at": status.get("updated_at"),
    }


@app.post("/api/training/start")
def training_start() -> Dict[str, Any]:
    global _trainer_proc
    with _proc_lock:
        current = training_status()
        if current["is_running"]:
            return current
        if not current["dataset_ready"]:
            raise HTTPException(
                status_code=400,
                detail="Airbus dataset not found in data/airbus/. Download it first before starting training.",
            )
        ckpt_mgr.pause_flag_path.unlink(missing_ok=True)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        _trainer_proc = subprocess.Popen(
            [
                sys.executable,
                str(TRAINER_SCRIPT),
                "--data-dir",
                str(DATA_DIR),
                "--ckpt-dir",
                str(AIRBUS_LOCAL_DIR),
                "--export-path",
                str(CUSTOM_MODEL_PATH),
            ],
            cwd=str(PROJECT_ROOT),
            creationflags=flags,
        )
        current["status"] = "running"
        current["is_running"] = True
        current["message"] = "Launching crash-safe local CPU trainer..."
        return current


@app.post("/api/training/pause")
def training_pause() -> Dict[str, Any]:
    ckpt_mgr.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr.pause_flag_path.write_text("pause\n", encoding="utf-8")
    current = training_status()
    current["message"] = "Pause requested — saving atomic SHA-256 checkpoint..."
    return current


@app.post("/api/training/force-checkpoint")
def training_force_checkpoint() -> Dict[str, Any]:
    ckpt_mgr.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_mgr.force_ckpt_flag_path.write_text("ckpt\n", encoding="utf-8")
    return {"ok": True, "message": "Force checkpoint requested."}


# ---------------------------------------------------------------------------
# Explicit Static Dashboard Routes (avoids exposing backend/ or .venv/)
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
def serve_index() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "index.html")


@app.get("/style.css", include_in_schema=False)
def serve_css() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "style.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def serve_js() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "app.js", media_type="application/javascript")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.server:app", host="127.0.0.1", port=SERVER_PORT, reload=False)
