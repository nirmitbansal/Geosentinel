# GeoSentinel Ship-Spotter

A local, beginner-friendly satellite maritime detection dashboard with a plug-and-play FastAPI AI engine and a crash-safe, exact-cursor local CPU training pipeline.

> **Status:** Complete local baseline verified on port **`8002`** (`local_cpu_native` · `vit_tiny_patch16_384` · `7.36M` params · best validation `F2@IoU = 0.324449`).

---

## Preview

_Screenshots and demo GIF coming soon._
<!-- Uncomment after capturing screenshots or a short screen recording:
![GeoSentinel Dashboard](docs/screenshots/dashboard-overview.png)
![Ship Detection Overlay](docs/screenshots/detection-demo.gif)
-->

---

## Key Features

- **Plug-and-Play Model Engine (`backend/model_engine.py`):**
  - `starter_aerial` mode: auto-loads Ultralytics aerial Oriented Bounding Box model (`yolo11n-obb.pt`, falling back to `yolov8n-obb.pt`) filtered to maritime classes (`ship`, `harbor`, `boat`).
  - `geosentinel_custom` mode: auto-activates when `models/geosentinel_custom_model.pt` is present, dynamically reading `backbone_name`, `embed_dim`, `fpn_dim`, `patch_size`, and `image_size` from checkpoint metadata. Supports `local_cpu_native`, `vit_large_dual_gpu`, and `dinov3_7b_qlora`.
- **Multi-Task Instance Architecture (`backend/geosentinel_arch.py`):**
  - `GeoSentinelNet` + `MultiScaleFPNDecoder` + 3-channel vessel instance head (`foreground`, `boundary`, `distance_transform`) + tile-level `presence_gate` + marker-controlled watershed separation for touching moored ships.
- **Crash-Safe Local Training (`train_airbus_local.py` & `backend/checkpoint_manager.py`):**
  - Exact-cursor mid-epoch checkpointing (`.tmp` → `fsync` → SHA-256 → verified backup rotation → atomic `os.replace`) every 25 tiles or 5 minutes, and immediately on Pause or `SIGINT`/`SIGTERM`/`SIGBREAK`.
  - Auto-verifies SHA-256 on startup with automatic fallback to `ckpt_backup.pt`, resuming at `exact_cursor + 1` using saved deterministic `epoch_ids`.
- **Resumable Airbus Dataset Downloader (`download_airbus_local.py`):**
  - HTTP `Range` resumable download of `airbus-ship-detection` (`train_ship_segmentations_v2.csv` + `train_v2/` only; skips `test_v2/` and Contrails), disk-space guardrails, and `try/except` skipping for corrupt JPEGs.
- **Zero-Build Web Dashboard (`index.html`, `style.css`, `app.js`):**
  - Live AI connection pill (`Offline Demo Mode` fallback when backend is off), Sample Harbor scene, Satellite Photo upload + rotated OBB overlays, vessel manifest, crowding badge, GeoJSON export, plus live Airbus Download and Crash-Safe Training control panels.

---

## Training Results Snapshot

Full epoch logs, SHA-256 backup records, and per-tile inference tables are in [`TRAINING_RESULTS.md`](TRAINING_RESULTS.md).

| Metric | Value |
| --- | --- |
| **Model Tier** | `local_cpu_native` (`vit_tiny_patch16_384` + `MultiScaleFPNDecoder`) |
| **Parameters** | `7,355,397` (`7.36M`, all trainable) |
| **Input Resolution** | `384 × 384` (`embed_dim=192`, `fpn_dim=128`, `patch_size=16`) |
| **Dataset** | Airbus Ship Detection (`192,556` train JPEGs: `42,556` ship, `150,000` empty, `1` corrupt skipped) |
| **Training Run** | `5 / 5` epochs · `1,250` optimizer steps (`10,000` tile iterations) · `4h 45m 49s` on CPU (8 threads) |
| **Best Validation `F2@IoU`** | **`0.324449`** (Epoch 4, `step 1,000` — exported to `models/geosentinel_custom_model.pt`) |
| **Final Loss (Epoch 5)** | `2.087232` *(mean of last 20 batches: `1.6469`)* |
| **Live Sample Check (10 held-out tiles)** | `5 / 5` ship tiles detected (`presence_prob 0.9922–0.9929`) · `4 / 5` empty tiles suppressed (`0.0115–0.0495`) · `390.8 ms` mean CPU latency |

> **Honest limitation:** On this compact `7.36M`-param CPU baseline, the presence gate reliably separates ship vs. empty-ocean tiles, but pixel-level hull masks on small ships remain coarse against strict `0.50..0.95` IoU thresholds. Run [`kaggle_train_geosentinel.ipynb`](kaggle_train_geosentinel.ipynb) on Kaggle Dual T4 GPUs (`vit_large_patch16_384` at `512 × 512` or optional `dinov3_7b_qlora`) for sharper segmentation masks.

---

## Quick Start (Local Dashboard on Port `8002`)

### 1. Create Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

*(If you have an NVIDIA CUDA GPU, omit `--extra-index-url https://download.pytorch.org/whl/cpu` to install the CUDA build of PyTorch.)*

### 2. Launch the Dashboard

**Windows shortcut:**
```powershell
.\start_dashboard.bat
```

**Cross-platform command:**
```bash
# Windows: .\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8002
# macOS/Linux: python -m uvicorn backend.server:app --host 127.0.0.1 --port 8002
```

Then open **http://127.0.0.1:8002** in your browser. *(Port `8002` is used by default so port `8001` remains free for sibling projects.)*

---

## Model Weights (Not Committed to Git)

Large `.pt` weights and raw datasets are excluded via `.gitignore`. Download the trained checkpoint from the GitHub Release below (recommended), or use one of the fallback/training options:

### 1. Download Pretrained `v1.0.0` Weights (Recommended)

- **Release page:** https://github.com/nirmitbansal/Geosentinel/releases/tag/v1.0.0
- **Direct download:** https://github.com/nirmitbansal/Geosentinel/releases/download/v1.0.0/geosentinel_custom_model.pt
- **Save to exact path:** `models/geosentinel_custom_model.pt` *(automatically detected by the port `8002` dashboard — no config change needed)*
- **File size:** `28.11 MB` (`29,479,796` bytes) · **SHA-256:** `d20acc8e6db5006c6a16ec86c817fbfc2e75bf806a95725b5bf48fd1c4012fbd`

**Windows (PowerShell):**
```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest -Uri "https://github.com/nirmitbansal/Geosentinel/releases/download/v1.0.0/geosentinel_custom_model.pt" -OutFile "models/geosentinel_custom_model.pt"
```

**macOS / Linux:**
```bash
mkdir -p models
curl -L -o models/geosentinel_custom_model.pt "https://github.com/nirmitbansal/Geosentinel/releases/download/v1.0.0/geosentinel_custom_model.pt"
```

### 2. Other Options

- **Starter Satellite Model (zero manual download):** Leave `models/geosentinel_custom_model.pt` absent; the backend auto-downloads `yolo11n-obb.pt` (~5.5 MB) into `backend/weights/`.
- **Train Locally on CPU:** Configure Kaggle API credentials (`~/.kaggle/kaggle.json`), accept the [Airbus Ship Detection Challenge](https://www.kaggle.com/c/airbus-ship-detection) rules, click **Start / Resume** in the dashboard's **AIRBUS DATASET DOWNLOAD** panel (or run `python download_airbus_local.py`), then click **Start / Resume** under **CRASH-SAFE TRAINING** (or run `python train_airbus_local.py`). Best weights export automatically to `models/geosentinel_custom_model.pt`.
- **Train on Kaggle Dual-T4 GPUs (higher accuracy):** Upload [`kaggle_train_geosentinel.ipynb`](kaggle_train_geosentinel.ipynb) to Kaggle, attach the Airbus dataset, enable **GPU T4 × 2**, run all cells, and save the exported `geosentinel_custom_model.pt` to `models/geosentinel_custom_model.pt`.

---

## API Endpoints (`http://127.0.0.1:8002`)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Active engine mode, model name, metadata, device, and port readiness |
| `POST /analyze` | Upload JPG/PNG/WEBP image; returns OBB polygons, vessel counts, crowding, and GeoJSON |
| `GET /api/download/status` · `POST /api/download/{start,pause}` | Manage resumable Airbus dataset download & extraction |
| `GET /api/training/status` · `POST /api/training/{start,pause,force-checkpoint}` | Manage crash-safe local CPU training & manual atomic saves |

---

## Project Layout

```text
├── app.js                          # Vanilla JS dashboard, canvas overlays, GeoJSON export & live polling
├── index.html                      # Command-center UI shell
├── style.css                       # Dark satellite theme (zero build step)
├── start_dashboard.bat             # Windows launcher for port 8002
├── download_airbus_local.py        # Resumable Airbus train_v2 + CSV downloader
├── train_airbus_local.py           # Crash-safe local CPU trainer (vit_tiny_patch16_384)
├── kaggle_train_geosentinel.ipynb  # Optional Dual-T4 Kaggle trainer (ViT-Large / DINOv3-7B QLoRA)
├── requirements.txt                # Runtime & training dependencies
├── TRAINING_RESULTS.md             # Full metrics, epoch log & inference verification
├── backend/
│   ├── server.py                   # FastAPI server (port 8002) & explicit static file routes
│   ├── model_engine.py             # Plug-and-play ShipDetectorEngine (YOLO OBB + custom ViT)
│   ├── geosentinel_arch.py         # Shared GeoSentinelNet, FPN decoder, FocalTverskyLoss & watershed
│   └── checkpoint_manager.py       # Atomic SHA-256 checkpointing & backup fallback manager
└── models/
    └── README.txt                  # Drop-in slot guide for geosentinel_custom_model.pt
```

---

## License

Released under the [MIT License](LICENSE).
