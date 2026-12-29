"""
GeoSentinel Ship-Spotter — Resumable Airbus Dataset Downloader (~30 GB Only)
============================================================================
Downloads and extracts ONLY the `airbus-ship-detection` training assets
(`train_ship_segmentations_v2.csv` + `train_v2/`) into:

    <project_root>/data/airbus/

explicitly skipping Google Research Contrails and `test_v2/`.

Features:
  - Free disk space check on C: before downloading or extracting.
  - HTTP Range resume with persisted ETag / Last-Modified validator marker so
    interrupted downloads resume cleanly from the exact byte offset.
  - Selective crash-safe extraction skipping already-extracted files with
    matching sizes (writes via `.tmp` + Windows-safe `os.replace`).
  - Live progress updates in `data/airbus/download_manifest.json` + graceful
    Pause via `data/airbus/pause.flag` or SIGINT/SIGTERM/SIGBREAK.
  - Fast CSV indexing via `zip(df["ImageId"], df["EncodedPixels"])` and
    `try/except Image.open` verification logging & skipping corrupt JPEGs
    (such as `6384c3e78.jpg`).
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import shutil
import signal
import sys
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import pandas as pd
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.checkpoint_manager import (
    atomic_write_json,
    get_free_disk_gb,
    os_replace_retry,
    read_json_safe,
    utc_now_iso,
)

COMPETITION_NAME = "airbus-ship-detection"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "airbus"
LOGS_DIR = PROJECT_ROOT / "logs"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "download_airbus.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("geosentinel.download")

EXPECTED_TRAIN_IMAGES_APPROX = 192556
EXPECTED_ARCHIVE_BYTES_APPROX = 30 * (1024 ** 3)  # ~30 GB archive (compressed)
DEFAULT_MIN_FREE_GB = 45.0
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def get_airbus_paths(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Path]:
    return {
        "data_dir": data_dir,
        "downloads_dir": data_dir / "downloads",
        "zip_path": data_dir / "downloads" / f"{COMPETITION_NAME}.zip",
        "partial_meta_path": data_dir / "downloads" / f"{COMPETITION_NAME}.zip.partial.json",
        "csv_path": data_dir / "train_ship_segmentations_v2.csv",
        "train_dir": data_dir / "train_v2",
        "manifest_path": data_dir / "download_manifest.json",
        "pause_flag_path": data_dir / "pause.flag",
        "index_summary_path": data_dir / "dataset_index_summary.json",
        "corrupt_log_path": LOGS_DIR / "corrupt_airbus_images.log",
    }


def count_extracted_train_images(train_dir: Path) -> int:
    if not train_dir.is_dir():
        return 0
    count = 0
    try:
        with os.scandir(train_dir) as it:
            for entry in it:
                if entry.is_file() and entry.name.lower().endswith(".jpg"):
                    count += 1
    except OSError:
        pass
    return count


def init_manifest(data_dir: Path = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    paths = get_airbus_paths(data_dir)
    existing = read_json_safe(paths["manifest_path"])
    if existing and existing.get("competition") == COMPETITION_NAME:
        existing["free_disk_gb_c"] = round(get_free_disk_gb(data_dir), 2)
        return existing
    return {
        "competition": COMPETITION_NAME,
        "target_dir": str(data_dir),
        "status": "idle",
        "phase": "idle",
        "status_message": "Idle — ready to download Airbus train_v2 + CSV (~30 GB, skips Contrails).",
        "downloaded_bytes": 0,
        "total_target_bytes": EXPECTED_ARCHIVE_BYTES_APPROX,
        "downloaded_gb": 0.0,
        "total_target_gb": round(EXPECTED_ARCHIVE_BYTES_APPROX / (1024 ** 3), 2),
        "free_disk_gb_c": round(get_free_disk_gb(data_dir), 2),
        "min_free_gb": DEFAULT_MIN_FREE_GB,
        "extracted_images_count": count_extracted_train_images(paths["train_dir"]),
        "total_images_target": EXPECTED_TRAIN_IMAGES_APPROX,
        "skipped_existing_count": 0,
        "corrupt_skipped_count": 0,
        "ship_tiles_count": 0,
        "empty_tiles_count": 0,
        "download_rate_mbps": 0.0,
        "eta_minutes": None,
        "error_message": None,
        "pid": None,
        "updated_at": utc_now_iso(),
    }


def save_manifest(paths: Dict[str, Path], manifest: Dict[str, Any]) -> None:
    manifest["free_disk_gb_c"] = round(get_free_disk_gb(paths["data_dir"]), 2)
    manifest["downloaded_gb"] = round(float(manifest.get("downloaded_bytes", 0)) / (1024 ** 3), 3)
    target_b = float(manifest.get("total_target_bytes") or EXPECTED_ARCHIVE_BYTES_APPROX)
    manifest["total_target_gb"] = round(target_b / (1024 ** 3), 2)
    manifest["updated_at"] = utc_now_iso()
    atomic_write_json(paths["manifest_path"], manifest)


def verify_and_index_airbus_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    check_all_images: bool = False,
    sample_check_count: int = 200,
) -> Dict[str, Any]:
    """
    Rapidly index `train_ship_segmentations_v2.csv` via `zip(ImageId, EncodedPixels)`
    and test JPEG readability inside try/except so corrupt files (e.g. `6384c3e78.jpg`)
    are logged and skipped safely.
    """
    paths = get_airbus_paths(data_dir)
    csv_path = paths["csv_path"]
    train_dir = paths["train_dir"]
    corrupt_log = paths["corrupt_log_path"]

    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    rle_map: Dict[str, List[str]] = {}
    for img_id, rle in zip(df["ImageId"], df["EncodedPixels"]):
        if img_id not in rle_map:
            rle_map[img_id] = []
        if isinstance(rle, str) and rle.strip():
            rle_map[img_id].append(rle)

    ship_ids = [img_id for img_id, rles in rle_map.items() if rles]
    empty_ids = [img_id for img_id, rles in rle_map.items() if not rles]

    # Always explicitly check known Airbus corrupt tile `6384c3e78.jpg` if present
    to_check: List[str] = []
    if (train_dir / "6384c3e78.jpg").exists():
        to_check.append("6384c3e78.jpg")

    all_ids = list(rle_map.keys())
    if check_all_images:
        to_check.extend(i for i in all_ids if i != "6384c3e78.jpg")
    elif all_ids:
        rng = random.Random(42)
        sample_k = min(sample_check_count, len(all_ids))
        to_check.extend(i for i in rng.sample(all_ids, sample_k) if i != "6384c3e78.jpg")

    corrupt_files: List[str] = []
    missing_files = 0
    for img_id in to_check:
        img_path = train_dir / img_id
        if not img_path.exists():
            missing_files += 1
            continue
        try:
            with Image.open(img_path) as im:
                im.load()
        except Exception as exc:
            corrupt_files.append(img_id)
            logger.warning("Skipping corrupt Airbus JPEG %s: %s", img_id, exc)
            try:
                with open(corrupt_log, "a", encoding="utf-8") as log_f:
                    log_f.write(f"{utc_now_iso()}\t{img_id}\t{exc}\n")
            except OSError:
                pass

    summary = {
        "indexed_at": utc_now_iso(),
        "total_csv_unique_ids": len(rle_map),
        "ship_tiles_count": len(ship_ids),
        "empty_tiles_count": len(empty_ids),
        "extracted_images_count": count_extracted_train_images(train_dir),
        "checked_images_count": len(to_check),
        "missing_in_checked": missing_files,
        "corrupt_files": corrupt_files,
        "corrupt_skipped_count": len(corrupt_files),
    }
    atomic_write_json(paths["index_summary_path"], summary)
    return summary


def _open_kaggle_archive_response():
    """Authenticate via ~/.kaggle/kaggle.json and request the competition zip stream."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.competitions.types.competition_api_service import ApiDownloadDataFilesRequest

    api = KaggleApi()
    api.authenticate()
    client = api.build_kaggle_client()
    request = ApiDownloadDataFilesRequest()
    request.competition_name = COMPETITION_NAME
    response = client.competitions.competition_api_client.download_data_files(request)
    return client, response


def _download_resumable_archive(
    paths: Dict[str, Path],
    manifest: Dict[str, Any],
    stop_event: threading.Event,
    min_free_gb: float,
    max_retries: int = 8,
) -> Path:
    """Download `airbus-ship-detection.zip` with exact byte-offset HTTP Range resume."""
    paths["downloads_dir"].mkdir(parents=True, exist_ok=True)
    zip_path = paths["zip_path"]
    partial_meta_path = paths["partial_meta_path"]

    free_gb = get_free_disk_gb(paths["data_dir"])
    if free_gb < min_free_gb and not zip_path.exists():
        raise IOError(
            f"Insufficient disk space on {paths['data_dir'].anchor}: "
            f"{free_gb:.2f} GB free, need at least {min_free_gb:.1f} GB."
        )

    attempt = 0
    speed_window: Deque[Tuple[float, int]] = deque(maxlen=60)
    last_manifest_write = 0.0

    while attempt <= max_retries:
        if stop_event.is_set() or paths["pause_flag_path"].exists():
            raise InterruptedError("Paused")

        client = None
        resp = None
        try:
            manifest["phase"] = "downloading"
            manifest["status_message"] = "Requesting signed Kaggle download URL..."
            save_manifest(paths, manifest)

            client, resp = _open_kaggle_archive_response()
            content_length = resp.headers.get("Content-Length")
            total_size = int(content_length) if content_length else int(manifest.get("total_target_bytes") or 0)
            validator = resp.headers.get("ETag") or resp.headers.get("Last-Modified")
            accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
            signed_url = resp.url

            if total_size > 0:
                manifest["total_target_bytes"] = total_size

            local_size = zip_path.stat().st_size if zip_path.exists() else 0
            saved_partial = read_json_safe(partial_meta_path) or {}

            # Completed zip already exists on disk!
            if total_size > 0 and local_size == total_size:
                logger.info("Archive already downloaded completely (%d bytes). Skipping download.", local_size)
                partial_meta_path.unlink(missing_ok=True)
                manifest["downloaded_bytes"] = local_size
                save_manifest(paths, manifest)
                return zip_path

            can_resume = (
                local_size > 0
                and accept_ranges
                and (total_size == 0 or local_size < total_size)
                and (
                    (validator and saved_partial.get("validator") == validator)
                    or (total_size > 0 and saved_partial.get("total_size") == total_size)
                )
            )

            # Check remaining free disk space against remaining bytes (+ 5 GB buffer)
            remaining_gb = max(0, (total_size - (local_size if can_resume else 0))) / (1024 ** 3)
            cur_free_gb = get_free_disk_gb(paths["data_dir"])
            if cur_free_gb < max(5.0, min(min_free_gb, remaining_gb + 5.0)):
                raise IOError(
                    f"Low disk space on {paths['data_dir'].anchor}: {cur_free_gb:.2f} GB free, "
                    f"remaining download needs ~{remaining_gb:.1f} GB (+ headroom)."
                )

            if can_resume:
                logger.info(
                    "Resuming Airbus download at %.2f GB / %.2f GB (HTTP Range).",
                    local_size / (1024 ** 3),
                    total_size / (1024 ** 3),
                )
                try:
                    resp.close()
                except Exception:
                    pass
                range_headers = {"Range": f"bytes={local_size}-"}
                resp = requests.get(signed_url, headers=range_headers, stream=True, timeout=(30, 180))
                if resp.status_code == 206:
                    open_mode = "ab"
                    downloaded = local_size
                elif resp.status_code == 200:
                    logger.warning("Server returned 200 instead of 206; restarting file cleanly.")
                    open_mode = "wb"
                    downloaded = 0
                else:
                    resp.raise_for_status()
                    open_mode = "wb"
                    downloaded = 0
            else:
                open_mode = "wb"
                downloaded = 0
                if local_size > 0:
                    logger.warning(
                        "Existing partial archive did not match remote validator; restarting cleanly."
                    )

            atomic_write_json(
                partial_meta_path,
                {
                    "validator": validator,
                    "total_size": total_size,
                    "updated_at": utc_now_iso(),
                },
            )

            speed_window.clear()
            session_start = time.monotonic()
            speed_window.append((session_start, downloaded))

            with open(zip_path, open_mode) as out_f:
                for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                    if stop_event.is_set() or paths["pause_flag_path"].exists():
                        out_f.flush()
                        os.fsync(out_f.fileno())
                        manifest["downloaded_bytes"] = downloaded
                        save_manifest(paths, manifest)
                        raise InterruptedError("Paused")
                    if not chunk:
                        continue
                    out_f.write(chunk)
                    downloaded += len(chunk)

                    now = time.monotonic()
                    if (now - last_manifest_write) >= 1.0:
                        speed_window.append((now, downloaded))
                        dt = now - speed_window[0][0]
                        db = downloaded - speed_window[0][1]
                        mbps = (db / (1024 ** 2)) / dt if dt >= 0.8 else (downloaded / (1024 ** 2)) / max(0.5, now - session_start)
                        mbps = max(0.0, mbps)
                        rem_b = max(0, total_size - downloaded) if total_size > 0 else 0
                        eta_m = ((rem_b / (1024 ** 2)) / mbps) / 60.0 if mbps > 0.05 and total_size > 0 else None
                        manifest["downloaded_bytes"] = downloaded
                        manifest["download_rate_mbps"] = round(mbps, 2)
                        manifest["eta_minutes"] = round(eta_m, 1) if eta_m is not None else None
                        manifest["status_message"] = (
                            f"Downloading archive: {downloaded / (1024 ** 3):.2f} / "
                            f"{(total_size or EXPECTED_ARCHIVE_BYTES_APPROX) / (1024 ** 3):.2f} GB "
                            f"({mbps:.1f} MB/s)"
                        )
                        save_manifest(paths, manifest)
                        last_manifest_write = now

                out_f.flush()
                os.fsync(out_f.fileno())

            final_sz = zip_path.stat().st_size
            if total_size > 0 and final_sz != total_size:
                raise IOError(f"Archive size mismatch: got {final_sz}, expected {total_size}.")

            partial_meta_path.unlink(missing_ok=True)
            manifest["downloaded_bytes"] = final_sz
            manifest["download_rate_mbps"] = 0.0
            manifest["eta_minutes"] = 0.0
            save_manifest(paths, manifest)
            logger.info("Airbus archive download complete: %.2f GB", final_sz / (1024 ** 3))
            return zip_path

        except InterruptedError:
            raise
        except Exception as exc:
            attempt += 1
            if attempt > max_retries:
                raise IOError(f"Airbus download failed after {max_retries} retries: {exc}") from exc
            delay = min(60.0, (2 ** attempt) + random.uniform(0.2, 1.5))
            logger.warning("Download attempt %d/%d error (%s). Retrying in %.1fs...", attempt, max_retries, exc, delay)
            manifest["status_message"] = f"Retrying download ({attempt}/{max_retries}) after network hiccup..."
            save_manifest(paths, manifest)
            time.sleep(delay)
        finally:
            try:
                if resp is not None:
                    resp.close()
            except Exception:
                pass
            try:
                if client is not None and hasattr(client, "__exit__"):
                    client.__exit__(None, None, None)
            except Exception:
                pass

    raise IOError("Exhausted download retries.")


def _extract_train_only(
    paths: Dict[str, Path],
    manifest: Dict[str, Any],
    stop_event: threading.Event,
    remove_zip_after: bool = False,
) -> Dict[str, Any]:
    """
    Extract ONLY `train_ship_segmentations_v2.csv` and `train_v2/*.jpg`,
    explicitly skipping `test_v2/`, `sample_submission_v2.csv`, and any existing
    files whose size already matches the archive entry.
    """
    zip_path = paths["zip_path"]
    data_dir = paths["data_dir"]
    train_dir = paths["train_dir"]
    train_dir.mkdir(parents=True, exist_ok=True)

    manifest["phase"] = "extracting"
    manifest["status_message"] = "Inspecting archive contents (skipping test_v2 & Contrails)..."
    save_manifest(paths, manifest)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = []
        for info in zf.infolist():
            norm = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            if norm == "train_ship_segmentations_v2.csv" or norm.endswith("/train_ship_segmentations_v2.csv"):
                members.append((info, paths["csv_path"]))
            elif ("train_v2/" in norm) and norm.lower().endswith(".jpg"):
                rel_name = norm.split("train_v2/", 1)[1]
                if "/" in rel_name:
                    continue
                members.append((info, train_dir / rel_name))

        total_members = len(members)
        train_img_target = sum(1 for _, dst in members if dst.parent == train_dir)
        manifest["total_images_target"] = train_img_target
        save_manifest(paths, manifest)
        logger.info("Extracting %d training items (skipping non-train files)...", total_members)

        extracted = 0
        skipped = 0
        last_update = 0.0

        for idx, (info, dst) in enumerate(members, start=1):
            if stop_event.is_set() or paths["pause_flag_path"].exists():
                manifest["extracted_images_count"] = count_extracted_train_images(train_dir)
                manifest["skipped_existing_count"] = skipped
                save_manifest(paths, manifest)
                raise InterruptedError("Paused")

            if dst.exists() and dst.stat().st_size == info.file_size:
                skipped += 1
            else:
                tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
                with zf.open(info, "r") as src, open(tmp_dst, "wb") as out_f:
                    shutil.copyfileobj(src, out_f, length=512 * 1024)
                os_replace_retry(tmp_dst, dst)
                extracted += 1

            now = time.monotonic()
            if idx == total_members or (now - last_update) >= 1.0:
                manifest["extracted_images_count"] = min(train_img_target, extracted + skipped - (1 if paths["csv_path"].exists() else 0))
                manifest["skipped_existing_count"] = skipped
                manifest["status_message"] = (
                    f"Extracting train_v2: {idx:,}/{total_members:,} "
                    f"(new={extracted:,}, skipped={skipped:,})"
                )
                save_manifest(paths, manifest)
                last_update = now

    if remove_zip_after:
        logger.info("Removing archive %s to reclaim disk space...", zip_path.name)
        zip_path.unlink(missing_ok=True)

    return {"extracted_new": extracted, "skipped_existing": skipped, "total_members": total_members}


def run_download(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    remove_zip_after: bool = False,
    verify_all: bool = False,
) -> Dict[str, Any]:
    paths = get_airbus_paths(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths["pause_flag_path"].unlink(missing_ok=True)

    stop_event = threading.Event()

    def _sig_handler(signum: int, _frame: Any) -> None:
        logger.warning("Downloader received signal %s — pausing cleanly...", signum)
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            try:
                signal.signal(sig, _sig_handler)
            except (ValueError, OSError):
                pass

    manifest = init_manifest(data_dir)
    manifest["min_free_gb"] = float(min_free_gb)
    manifest["error_message"] = None
    manifest["pid"] = os.getpid()
    manifest["status"] = "running"
    save_manifest(paths, manifest)

    try:
        # Step 0: Check if already fully extracted & indexed
        existing_imgs = count_extracted_train_images(paths["train_dir"])
        if paths["csv_path"].is_file() and existing_imgs >= 190000:
            logger.info("Dataset already extracted (%d images). Verifying CSV index...", existing_imgs)
        else:
            free_gb = get_free_disk_gb(data_dir)
            if free_gb < min_free_gb and not paths["zip_path"].exists():
                raise IOError(
                    f"Only {free_gb:.2f} GB free on {data_dir.anchor} (need >= {min_free_gb:.1f} GB)."
                )
            _download_resumable_archive(paths, manifest, stop_event, min_free_gb=min_free_gb)
            _extract_train_only(paths, manifest, stop_event, remove_zip_after=remove_zip_after)

        manifest["phase"] = "indexing"
        manifest["status_message"] = "Indexing CSV via zip(ImageId, EncodedPixels) & verifying JPEGs..."
        save_manifest(paths, manifest)

        summary = verify_and_index_airbus_dataset(data_dir, check_all_images=verify_all)
        manifest.update(
            {
                "status": "completed",
                "phase": "ready",
                "extracted_images_count": summary["extracted_images_count"],
                "ship_tiles_count": summary["ship_tiles_count"],
                "empty_tiles_count": summary["empty_tiles_count"],
                "corrupt_skipped_count": summary["corrupt_skipped_count"],
                "download_rate_mbps": 0.0,
                "eta_minutes": 0.0,
                "status_message": (
                    f"Ready — {summary['extracted_images_count']:,} train JPEGs "
                    f"({summary['ship_tiles_count']:,} ship, {summary['empty_tiles_count']:,} empty)"
                ),
                "pid": None,
            }
        )
        save_manifest(paths, manifest)
        logger.info(manifest["status_message"])
        return manifest

    except InterruptedError:
        manifest["status"] = "paused"
        manifest["download_rate_mbps"] = 0.0
        manifest["status_message"] = "Paused safely — click Start / Resume to continue from exact byte/file."
        manifest["pid"] = None
        save_manifest(paths, manifest)
        logger.info("Airbus download paused cleanly.")
        return manifest

    except Exception as exc:
        logger.exception("Airbus downloader error: %s", exc)
        manifest["status"] = "error"
        manifest["error_message"] = str(exc)
        manifest["status_message"] = f"Error: {exc}"
        manifest["download_rate_mbps"] = 0.0
        manifest["pid"] = None
        save_manifest(paths, manifest)
        raise

    finally:
        paths["pause_flag_path"].unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable local Airbus Ship Detection downloader (~30 GB).")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--min-free-gb", type=float, default=DEFAULT_MIN_FREE_GB)
    p.add_argument("--remove-zip-after", action="store_true", help="Delete zip after verified extraction")
    p.add_argument("--verify-all", action="store_true", help="Decode every JPEG to catch all corrupt files")
    p.add_argument("--index-only", action="store_true", help="Only index CSV & check JPEG readability")
    return p.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    target_dir = Path(cli_args.data_dir)
    if cli_args.index_only:
        res = verify_and_index_airbus_dataset(target_dir, check_all_images=cli_args.verify_all)
        print(res)
    else:
        run_download(
            data_dir=target_dir,
            min_free_gb=cli_args.min_free_gb,
            remove_zip_after=cli_args.remove_zip_after,
            verify_all=cli_args.verify_all,
        )
