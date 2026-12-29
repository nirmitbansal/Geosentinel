"""
GeoSentinel Ship-Spotter — Crash-Safe Exact-Cursor Checkpoint Manager
======================================================================
Modeled directly on MedSentinel 3D's atomic checkpointing design:

  1. Check free disk headroom before writing any checkpoint.
  2. Write full training state to `ckpt_latest.tmp`, flush, and `os.fsync()`.
  3. Verify non-zero size and compute SHA-256 digest.
  4. Rotate previous SHA-verified `ckpt_latest.pt` -> `ckpt_backup.tmp` -> `os.replace(..., ckpt_backup.pt)`.
  5. Atomically swap `ckpt_latest.tmp` -> `ckpt_latest.pt` via Windows-safe `os.replace()`.
  6. Atomically write `checkpoint_meta.json` storing:
       sha256, epoch, exact_cursor, global_step, best_f2, loss_history, timestamp, epoch_ids.
  7. Export improved weights-only checkpoints atomically to
     `models/geosentinel_custom_model.pt` so live inference upgrades automatically.
  8. On startup, auto-verify SHA-256 against `checkpoint_meta.json` and automatically
     fall back to `ckpt_backup.pt` if `ckpt_latest.pt` is missing or corrupted.
  9. Register graceful shutdown handlers for SIGINT, SIGTERM, and Windows SIGBREAK.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("geosentinel.checkpoint")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
AIRBUS_LOCAL_DIR = MODELS_DIR / "airbus_local"
CUSTOM_MODEL_PATH = MODELS_DIR / "geosentinel_custom_model.pt"

SCHEMA_VERSION = 1
MAX_LOSS_HISTORY = 200
DEFAULT_MIN_FREE_DISK_GB = 10.0

REQUIRED_CKPT_KEYS = {
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "epoch",
    "exact_cursor",
    "global_step",
    "epoch_ids",
    "total_tiles_in_epoch",
    "best_f2",
    "loss_history",
    "rng_states",
    "model_meta",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_free_disk_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def os_replace_retry(src: Path, dst: Path, max_attempts: int = 12) -> None:
    """Windows-safe os.replace() retrying transient WinError 5/32 reader/AV locks."""
    delay = 0.15
    for attempt in range(1, max_attempts + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == max_attempts:
                raise
            time.sleep(delay)
            delay = min(1.0, delay * 1.45)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(data, indent=2, default=str).encode("utf-8")
    with open(tmp_path, "wb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise IOError(f"Atomic JSON write produced empty file: {tmp_path}")
    os_replace_retry(tmp_path, path)


def read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Failed to parse JSON %s: %s", path.name, exc)
        return None


def capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": None,
    }
    if torch.cuda.is_available():
        try:
            states["cuda"] = torch.cuda.get_rng_state_all()
        except Exception as exc:
            logger.warning("Could not capture CUDA RNG state: %s", exc)
    return states


def restore_rng_states(states: Optional[Dict[str, Any]]) -> None:
    if not states:
        return
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("numpy") is not None:
        np.random.set_state(states["numpy"])
    if states.get("torch") is not None:
        ts = states["torch"]
        if isinstance(ts, torch.Tensor):
            ts = ts.to(device="cpu", dtype=torch.uint8)
        torch.set_rng_state(ts)
    if states.get("cuda") is not None and torch.cuda.is_available():
        try:
            cuda_states = [
                s.to(device="cpu", dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
                for s in states["cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception as exc:
            logger.warning("Could not restore CUDA RNG state: %s", exc)


class CheckpointManager:
    """Atomic SHA-256 verified checkpointing with backup fallback & exact mid-epoch cursor."""

    def __init__(
        self,
        ckpt_dir: Optional[Path] = None,
        export_model_path: Optional[Path] = None,
        min_free_disk_gb: float = DEFAULT_MIN_FREE_DISK_GB,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else AIRBUS_LOCAL_DIR
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.export_model_path = Path(export_model_path) if export_model_path else CUSTOM_MODEL_PATH
        self.export_model_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_free_disk_gb = float(min_free_disk_gb)

        self.latest_path = self.ckpt_dir / "ckpt_latest.pt"
        self.latest_tmp_path = self.ckpt_dir / "ckpt_latest.tmp"
        self.backup_path = self.ckpt_dir / "ckpt_backup.pt"
        self.backup_tmp_path = self.ckpt_dir / "ckpt_backup.tmp"
        self.meta_path = self.ckpt_dir / "checkpoint_meta.json"
        self.export_meta_path = self.ckpt_dir / "exported_model_meta.json"
        self.status_path = self.ckpt_dir / "training_status.json"
        self.pause_flag_path = self.ckpt_dir / "pause.flag"
        self.force_ckpt_flag_path = self.ckpt_dir / "force_ckpt.flag"

        self._lock = threading.RLock()
        self._shutdown_requested = threading.Event()
        self._save_callback: Optional[Callable[[str], None]] = None
        self._handling_signal = False
        self._installed_signals: List[int] = []
        self._original_handlers: Dict[int, Any] = {}
        self._sha_cache: Dict[str, Tuple[float, int, str]] = {}

    def _cached_sha256(self, path: Path) -> str:
        st = path.stat()
        key = str(path)
        hit = self._sha_cache.get(key)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
        digest = compute_sha256(path)
        self._sha_cache[key] = (st.st_mtime, st.st_size, digest)
        return digest

    def _ensure_disk_headroom(self) -> float:
        free_gb = get_free_disk_gb(self.ckpt_dir)
        if free_gb < self.min_free_disk_gb:
            raise IOError(
                f"Checkpoint safety stop: only {free_gb:.2f} GB free, below required "
                f"{self.min_free_disk_gb:.1f} GB headroom."
            )
        return free_gb

    def _rotate_latest_to_backup(self) -> Optional[str]:
        if not self.latest_path.exists():
            return None
        try:
            if self.latest_path.stat().st_size <= 0:
                return None
            existing_meta = read_json_safe(self.meta_path)
            existing_sha = compute_sha256(self.latest_path)
            if existing_meta and existing_meta.get("sha256") and existing_meta["sha256"] != existing_sha:
                logger.warning(
                    "Skipping backup rotation: existing ckpt_latest.pt failed SHA-256 "
                    "(preserving previous intact ckpt_backup.pt)."
                )
                return existing_meta.get("backup_sha256")

            with open(self.latest_path, "rb") as src, open(self.backup_tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            if self.backup_tmp_path.stat().st_size <= 0:
                self.backup_tmp_path.unlink(missing_ok=True)
                return None
            os_replace_retry(self.backup_tmp_path, self.backup_path)
            return existing_sha
        except Exception as exc:
            logger.warning("Backup rotation warning: %s", exc)
            self.backup_tmp_path.unlink(missing_ok=True)
            return None

    def save_checkpoint(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        model_meta: Dict[str, Any],
        epoch: int,
        exact_cursor: int,
        global_step: int,
        epoch_ids: List[str],
        best_f2: float,
        last_loss: Optional[float],
        loss_history: List[Dict[str, Any]],
        elapsed_training_seconds: float,
        reason: str = "periodic",
        export_weights: bool = False,
        last_val_f2: Optional[float] = None,
        epoch_complete: bool = False,
    ) -> Dict[str, Any]:
        """Atomically persist exact-cursor training state (+ optional weights-only export)."""
        with self._lock:
            free_gb = self._ensure_disk_headroom()
            timestamp = utc_now_iso()
            trimmed_history = list(loss_history)[-MAX_LOSS_HISTORY:]

            payload: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "saved_at": timestamp,
                "reason": reason,
                "model_meta": dict(model_meta),
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "epoch": int(epoch),
                "exact_cursor": int(exact_cursor),
                "epoch_complete": bool(epoch_complete),
                "global_step": int(global_step),
                "epoch_ids": list(epoch_ids),
                "total_tiles_in_epoch": len(epoch_ids),
                "best_f2": float(best_f2),
                "last_val_f2": float(last_val_f2) if last_val_f2 is not None else None,
                "last_loss": float(last_loss) if last_loss is not None else None,
                "loss_history": trimmed_history,
                "elapsed_training_seconds": float(elapsed_training_seconds),
                "rng_states": capture_rng_states(),
            }

            with open(self.latest_tmp_path, "wb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())

            size_bytes = self.latest_tmp_path.stat().st_size
            if size_bytes <= 0:
                self.latest_tmp_path.unlink(missing_ok=True)
                raise IOError("Atomic checkpoint write produced 0-byte ckpt_latest.tmp")

            sha256_hex = compute_sha256(self.latest_tmp_path)
            backup_sha = self._rotate_latest_to_backup()
            os_replace_retry(self.latest_tmp_path, self.latest_path)

            meta: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "sha256": sha256_hex,
                "sha256_short": sha256_hex[:12],
                "backup_sha256": backup_sha,
                "backup_sha256_short": backup_sha[:12] if backup_sha else None,
                "epoch": int(epoch),
                "exact_cursor": int(exact_cursor),
                "epoch_complete": bool(epoch_complete),
                "total_tiles_in_epoch": len(epoch_ids),
                "global_step": int(global_step),
                "best_f2": round(float(best_f2), 6),
                "last_val_f2": round(float(last_val_f2), 6) if last_val_f2 is not None else None,
                "last_loss": round(float(last_loss), 6) if last_loss is not None else None,
                "loss_history": trimmed_history,
                "timestamp": timestamp,
                "epoch_ids": list(epoch_ids),
                "model_meta": dict(model_meta),
                "elapsed_training_seconds": round(float(elapsed_training_seconds), 2),
                "file_size_bytes": int(size_bytes),
                "free_disk_gb": round(float(free_gb), 2),
                "reason": reason,
            }
            atomic_write_json(self.meta_path, meta)

            if export_weights:
                self.export_inference_model(
                    model=model,
                    model_meta=model_meta,
                    epoch=epoch,
                    global_step=global_step,
                    best_f2=best_f2,
                    timestamp=timestamp,
                )

            logger.info(
                "Atomic save [%s] epoch=%d cursor=%d/%d step=%d best_f2=%.4f sha256=%s size=%.2fMB",
                reason,
                epoch,
                exact_cursor,
                len(epoch_ids),
                global_step,
                best_f2,
                sha256_hex[:12],
                size_bytes / (1024 * 1024),
            )
            return meta

    def export_inference_model(
        self,
        *,
        model: torch.nn.Module,
        model_meta: Dict[str, Any],
        epoch: int,
        global_step: int,
        best_f2: float,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically export weights-only checkpoint to models/geosentinel_custom_model.pt."""
        self._ensure_disk_headroom()
        ts = timestamp or utc_now_iso()
        export_tmp = self.export_model_path.with_suffix(".pt.tmp")
        export_payload: Dict[str, Any] = dict(model_meta)
        export_payload.update(
            {
                "format_version": 2,
                "weights_only": True,
                "saved_at": ts,
                "epoch": int(epoch),
                "global_step": int(global_step),
                "best_f2": float(best_f2),
                "state_dict": {
                    k: v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu()
                    for k, v in model.state_dict().items()
                },
            }
        )
        with open(export_tmp, "wb") as f:
            torch.save(export_payload, f)
            f.flush()
            os.fsync(f.fileno())
        sz = export_tmp.stat().st_size
        if sz <= 0:
            export_tmp.unlink(missing_ok=True)
            raise IOError("Export produced empty geosentinel_custom_model.pt.tmp")
        export_sha = compute_sha256(export_tmp)
        os_replace_retry(export_tmp, self.export_model_path)

        export_meta = {
            "path": str(self.export_model_path),
            "sha256": export_sha,
            "sha256_short": export_sha[:12],
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_f2": round(float(best_f2), 6),
            "timestamp": ts,
            "file_size_bytes": int(sz),
            "model_meta": dict(model_meta),
        }
        atomic_write_json(self.export_meta_path, export_meta)
        logger.info(
            "Exported inference weights -> %s (%.2f MB | sha256=%s | best_f2=%.4f)",
            self.export_model_path.name,
            sz / (1024 * 1024),
            export_sha[:12],
            best_f2,
        )
        return export_meta

    def _validate_and_load_file(
        self,
        path: Path,
        expected_sha256: Optional[str],
        label: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str]]:
        if not path.exists():
            return None, None, f"{label} ({path.name}) does not exist."
        try:
            size = path.stat().st_size
        except OSError as exc:
            return None, None, f"{label} ({path.name}) stat error: {exc}"
        if size <= 0:
            return None, None, f"{label} ({path.name}) is empty (0 bytes)."

        actual_sha = compute_sha256(path)
        if expected_sha256 and actual_sha != expected_sha256:
            return (
                None,
                actual_sha,
                f"{label} ({path.name}) failed SHA-256 verification "
                f"(expected {expected_sha256[:12]}..., got {actual_sha[:12]}...).",
            )

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            return None, actual_sha, f"{label} ({path.name}) is corrupted or unreadable: {exc}"

        if not isinstance(payload, dict):
            return None, actual_sha, f"{label} ({path.name}) payload is not a dict."
        missing = REQUIRED_CKPT_KEYS - set(payload.keys())
        if missing:
            return None, actual_sha, f"{label} ({path.name}) missing keys: {sorted(missing)}"
        return payload, actual_sha, None

    def load_latest_checkpoint(
        self,
        expected_model_mode: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        meta = read_json_safe(self.meta_path)
        expected_latest_sha = meta.get("sha256") if meta else None
        expected_backup_sha = meta.get("backup_sha256") if meta else None

        diagnostics: Dict[str, Any] = {
            "found": False,
            "source": None,
            "sha256": None,
            "sha256_short": None,
            "sha256_verified": False,
            "recovered_from_backup": False,
            "recovery_notice": None,
        }

        if not self.latest_path.exists() and not self.backup_path.exists():
            diagnostics["recovery_notice"] = None
            return None, diagnostics

        payload, actual_sha, err_latest = self._validate_and_load_file(
            self.latest_path, expected_sha256=expected_latest_sha, label="Primary checkpoint"
        )
        if payload is not None:
            mode = (payload.get("model_meta") or {}).get("model_mode")
            if expected_model_mode and mode != expected_model_mode:
                msg = (
                    f"Primary checkpoint mode '{mode}' does not match '{expected_model_mode}'. "
                    "Starting fresh."
                )
                logger.warning(msg)
                diagnostics["recovery_notice"] = msg
                return None, diagnostics

            verified = bool(expected_latest_sha and actual_sha == expected_latest_sha)
            diagnostics.update(
                {
                    "found": True,
                    "source": self.latest_path.name,
                    "sha256": actual_sha,
                    "sha256_short": actual_sha[:12] if actual_sha else None,
                    "sha256_verified": verified,
                }
            )
            logger.info(
                "Verified %s (sha256=%s, epoch=%d, exact_cursor=%d/%d, step=%d).",
                self.latest_path.name,
                diagnostics["sha256_short"],
                payload["epoch"],
                payload["exact_cursor"],
                payload["total_tiles_in_epoch"],
                payload["global_step"],
            )
            return payload, diagnostics

        logger.warning("Primary checkpoint unusable: %s Trying ckpt_backup.pt...", err_latest)
        backup_payload, backup_sha, err_backup = self._validate_and_load_file(
            self.backup_path, expected_sha256=expected_backup_sha, label="Backup checkpoint"
        )
        if backup_payload is None and expected_backup_sha and err_backup and "SHA-256" in err_backup:
            logger.warning("Backup SHA mismatch vs meta; trying raw backup integrity load...")
            backup_payload, backup_sha, err_backup = self._validate_and_load_file(
                self.backup_path, expected_sha256=None, label="Backup checkpoint (fallback)"
            )

        if backup_payload is not None:
            mode = (backup_payload.get("model_meta") or {}).get("model_mode")
            if expected_model_mode and mode != expected_model_mode:
                msg = f"Backup checkpoint mode '{mode}' does not match '{expected_model_mode}'."
                diagnostics["recovery_notice"] = msg
                return None, diagnostics

            notice = (
                f"Recovered from backup checkpoint '{self.backup_path.name}' "
                f"(SHA-256 {backup_sha[:12] if backup_sha else 'n/a'}) because primary failed: "
                f"{err_latest} Resuming at Epoch {backup_payload['epoch']}, "
                f"cursor {int(backup_payload['exact_cursor']) + 1}/{backup_payload['total_tiles_in_epoch']}."
            )
            logger.warning(notice)
            diagnostics.update(
                {
                    "found": True,
                    "source": self.backup_path.name,
                    "sha256": backup_sha,
                    "sha256_short": backup_sha[:12] if backup_sha else None,
                    "sha256_verified": bool(expected_backup_sha and backup_sha == expected_backup_sha),
                    "recovered_from_backup": True,
                    "recovery_notice": notice,
                }
            )
            return backup_payload, diagnostics

        notice = (
            f"Checkpoint recovery failed: primary ({err_latest}) and backup ({err_backup}) "
            "were both unreadable. Starting fresh training run."
        )
        logger.error(notice)
        diagnostics["recovery_notice"] = notice
        return None, diagnostics

    def apply_resume_state(
        self,
        payload: Dict[str, Any],
        *,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
        restore_rng: bool = True,
    ) -> Dict[str, Any]:
        model.load_state_dict(payload["model_state_dict"])
        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            try:
                optimizer.load_state_dict(payload["optimizer_state_dict"])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)
            except Exception as exc:
                logger.warning("Could not restore optimizer state: %s", exc)
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            try:
                scheduler.load_state_dict(payload["scheduler_state_dict"])
            except Exception as exc:
                logger.warning("Could not restore scheduler state: %s", exc)
        if restore_rng:
            restore_rng_states(payload.get("rng_states"))

        return {
            "epoch": int(payload["epoch"]),
            "exact_cursor": int(payload["exact_cursor"]),
            "next_cursor": int(payload["exact_cursor"]) + 1,
            "epoch_complete": bool(payload.get("epoch_complete", False)),
            "global_step": int(payload["global_step"]),
            "epoch_ids": list(payload["epoch_ids"]),
            "total_tiles_in_epoch": int(payload["total_tiles_in_epoch"]),
            "best_f2": float(payload.get("best_f2", -1.0)),
            "last_val_f2": payload.get("last_val_f2"),
            "last_loss": payload.get("last_loss"),
            "loss_history": list(payload.get("loss_history") or []),
            "elapsed_training_seconds": float(payload.get("elapsed_training_seconds", 0.0)),
            "saved_at": payload.get("saved_at"),
        }

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_requested.is_set()

    def clear_shutdown(self) -> None:
        self._shutdown_requested.clear()

    def register_signal_handlers(self, on_save_callback: Optional[Callable[[str], None]] = None) -> None:
        self._save_callback = on_save_callback
        candidate_sigs: List[int] = [signal.SIGINT, signal.SIGTERM]
        sigbreak = getattr(signal, "SIGBREAK", None)
        if sigbreak is not None:
            candidate_sigs.append(sigbreak)

        def _handler(signum: int, _frame: Any) -> None:
            if self._handling_signal:
                return
            self._handling_signal = True
            sig_name = signal.Signals(signum).name if signum in signal.Signals._value2member_map_ else str(signum)
            self._shutdown_requested.set()
            logger.warning("Received %s — requesting immediate atomic checkpoint save...", sig_name)
            try:
                if self._save_callback is not None:
                    self._save_callback(f"signal_{sig_name}")
            except Exception as exc:
                logger.error("Emergency checkpoint save on %s failed: %s", sig_name, exc)
            finally:
                self._handling_signal = False

        for sig in candidate_sigs:
            try:
                self._original_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handler)
                self._installed_signals.append(sig)
            except (ValueError, OSError):
                pass

    def unregister_signal_handlers(self) -> None:
        for sig in self._installed_signals:
            try:
                if sig in self._original_handlers:
                    signal.signal(sig, self._original_handlers[sig])
            except (ValueError, OSError):
                pass
        self._installed_signals.clear()

    def get_summary(self, verify_sha_live: bool = True) -> Dict[str, Any]:
        meta = read_json_safe(self.meta_path)
        export_meta = read_json_safe(self.export_meta_path)
        latest_exists = self.latest_path.exists() and self.latest_path.stat().st_size > 0
        backup_exists = self.backup_path.exists() and self.backup_path.stat().st_size > 0
        export_exists = self.export_model_path.exists() and self.export_model_path.stat().st_size > 0

        sha_verified: Optional[bool] = None
        if verify_sha_live and latest_exists and meta and meta.get("sha256"):
            try:
                sha_verified = self._cached_sha256(self.latest_path) == meta["sha256"]
            except OSError:
                sha_verified = False
        elif latest_exists and meta and meta.get("sha256"):
            sha_verified = True

        # Omit huge epoch_ids list from fast UI polling summary
        compact_meta = None
        if meta:
            compact_meta = {k: v for k, v in meta.items() if k != "epoch_ids"}

        return {
            "ckpt_dir": str(self.ckpt_dir),
            "free_disk_gb": round(get_free_disk_gb(self.ckpt_dir), 2),
            "min_free_disk_gb": self.min_free_disk_gb,
            "latest_exists": latest_exists,
            "latest_size_mb": round(self.latest_path.stat().st_size / (1024 * 1024), 2) if latest_exists else 0.0,
            "backup_exists": backup_exists,
            "backup_size_mb": round(self.backup_path.stat().st_size / (1024 * 1024), 2) if backup_exists else 0.0,
            "export_exists": export_exists,
            "export_path": str(self.export_model_path),
            "export_meta": export_meta,
            "sha256_verified": sha_verified,
            "meta": compact_meta,
        }
