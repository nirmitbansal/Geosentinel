# GeoSentinel Ship-Spotter — Training Results & Final Verification

**Generated:** 2026-12-25 (UTC+05:30)  
**Project Root:** `<project-root>` *(relative to repository root)*  
**Status:** Complete · Live on `http://127.0.0.1:8002` · SHA-256 Verified & Backed Up

---

## 1. Model & Architecture Summary

| Property | Value |
| --- | --- |
| **Model Tier** | `local_cpu_native` |
| **Backbone** | `timm` `vit_tiny_patch16_384` (`pretrained=True`, ImageNet-21k→1k) |
| **Architecture** | `GeoSentinelNet` + `MultiScaleFPNDecoder` + 3-ch ship head (`foreground`, `boundary`, `distance_transform`) + `presence_gate` |
| **Parameter Count** | `7,355,397` total / `7,355,397` trainable (`7.36M`) |
| **Embedding / FPN Dim** | `embed_dim=192` · `fpn_dim=128` · `patch_size=16` |
| **Input Resolution** | `384 × 384` |
| **Loss Function** | `float32`-safe `FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=0.75, clamp min=1e-6)` + Boundary BCE/Dice + SmoothL1 Distance + Presence Gate BCE |
| **Compute Config** | CPU (`torch.set_num_threads(8)`) · `BATCH_SIZE=2` · `GRAD_ACCUM_STEPS=4` · `NUM_WORKERS=0` |
| **Dataset** | Airbus Ship Detection (`192,556` train JPEGs: `42,556` ship, `150,000` empty, `1` corrupt skipped; 70/30 ship/empty epoch sampling) |
| **Validation Split** | Held-out 10% split (`120` tiles evaluated per epoch via marker-controlled watershed `F2@IoU` across `0.50..0.95`) |

---

## 2. Training Run Summary

| Metric | Value |
| --- | --- |
| **Epochs Completed** | `5 / 5` (`2,000` tiles/epoch = `10,000` tile iterations) |
| **Optimizer Steps Completed** | `1,250` (`250` steps/epoch) |
| **Total Elapsed Training Time** | `17,149.14 s` (`4h 45m 49s`) |
| **Best Validation `F2@IoU`** | **`0.324449`** (Epoch 4, `step 1,000` — exported to `geosentinel_custom_model.pt`) |
| **Final Validation `F2@IoU`** | `0.303408` (Epoch 5, `step 1,250`) |
| **Final Batch Loss (Epoch 5)** | `2.087232` *(last-20-batch mean: `1.6469`; tail 200-batch range: `1.2921 – 2.3442`)* |
| **Crash-Safe Checkpointing** | Atomic `.tmp` → `fsync` → SHA-256 → backup rotation → `os.replace`; resumed cleanly twice from `exact_cursor + 1` (`1618/2000`, `1758/2000`) |
| **Final `ckpt_latest.pt` SHA-256** | `5e263922a877286a4f75160eb16bc0cc083f28195dd7434af98c36d55c476ea2` *(verified intact)* |

### Epoch-by-Epoch Validation Log

| Epoch | Optimizer Step | End-of-Epoch Loss | Val `F2@IoU` (120 tiles) | Exported Best? |
| --- | --- | --- | --- | --- |
| 1 / 5 | 250 | `1.7269` | `0.2758` | Yes (`e9116b433a1d`) |
| 2 / 5 | 500 | `1.6212` | `0.2525` | No |
| 3 / 5 | 750 | `2.2183` | `0.2916` | Yes (`70f750b62659`) |
| **4 / 5** | **1,000** | **`1.6133`** | **`0.3244`** | **Yes (`d20acc8e6db5`) — Final Weights** |
| 5 / 5 | 1,250 | `2.0872` | `0.3034` | No |

---

## 3. Verified Backup (`models/final_backup/`)

All files were copied from `models/` and `models/airbus_local/` and verified with matching source/destination SHA-256 hashes. No newer `.pt` file was found in Windows `Downloads`.

| File | Size | SHA-256 |
| --- | --- | --- |
| `geosentinel_custom_model.pt` | `29,479,796` B (`28.11 MB`) | `d20acc8e6db5006c6a16ec86c817fbfc2e75bf806a95725b5bf48fd1c4012fbd` |
| `checkpoint_meta.json` | `71,847` B (`0.07 MB`) | `805e1456b2de3538d0e7c3378330e20143694b0ef3ccde792a95994204f9d850` |
| `exported_model_meta.json` | `530` B | `f7a5686f26aa5f54c41e3f2d80cfa01d6133649efc77aa912550d53ff94e967f` |
| `training_status.json` | `9,451` B (`0.01 MB`) | `11c2cb3582125d304ed8a484edf221bde3aaad0c440840e6be086225a6bf369b` |

*(The full Epoch-5 resumable training checkpoint remains at `models/airbus_local/ckpt_latest.pt`, `88,552,836` bytes, SHA-256 `5e263922a877286a4f75160eb16bc0cc083f28195dd7434af98c36d55c476ea2`, with `ckpt_backup.pt` alongside it.)*

---

## 4. End-to-End Live Inference Verification

Loaded `models/geosentinel_custom_model.pt` through `ShipDetectorEngine` (`geosentinel_custom` mode) on CPU and verified across 10 held-out Airbus tiles (`5` ship + `5` empty-ocean):

- **Dynamic loader:** Passed (`GeoSentinel Local CPU (vit_tiny_patch16_384)`, `embed=192`, `fpn=128`, `img=384`, `epoch=4`, `global_step=1000`, `best_f2=0.324449`).
- **Output tensors:** `ship_logits` shape `[3, 384, 384]`, all values finite.
- **Mean CPU inference latency:** `390.8 ms` per image.
- **Sample mean `F2@IoU`:** `0.4100` (5/5 ship tiles passed presence gate at `0.9922–0.9929` and returned 1 watershed mask each; 4/5 empty-ocean tiles suppressed cleanly at `0.0115–0.0495`).

| Type | Image ID | GT Ships | Presence Prob | Watershed Masks | Engine Ships | `F2@IoU` | Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ship | `156959a3b.jpg` | 1 | `0.9923` | 1 | 1 | `0.0000` | `504.0 ms` |
| Ship | `80566727a.jpg` | 1 | `0.9922` | 1 | 1 | `0.0000` | `351.7 ms` |
| Ship | `9c93c9cf6.jpg` | 1 | `0.9926` | 1 | 1 | `0.0000` | `362.8 ms` |
| Ship | `d942ce788.jpg` | 1 | `0.9929` | 1 | 1 | `0.0000` | `383.9 ms` |
| Ship | `bc85aa6de.jpg` | 1 | `0.9928` | 1 | 1 | `0.1000` | `389.1 ms` |
| Empty | `e8290ba64.jpg` | 0 | `0.9845` | 2 | 2 | `0.0000` | `380.5 ms` |
| Empty | `02d928c1e.jpg` | 0 | `0.0121` | 0 | 0 | `1.0000` | `373.5 ms` |
| Empty | `d3ca265e0.jpg` | 0 | `0.0495` | 0 | 0 | `1.0000` | `396.2 ms` |
| Empty | `002abf883.jpg` | 0 | `0.0115` | 0 | 0 | `1.0000` | `385.8 ms` |
| Empty | `1a3ee73e7.jpg` | 0 | `0.0138` | 0 | 0 | `1.0000` | `380.9 ms` |

### Portfolio Diagnostic Note
On this compact `7.36M`-param CPU baseline (`1,250` steps at `384 × 384`), the **presence gate** separates ships vs. empty ocean reliably (`5/5` ship tiles detected, `4/5` empty tiles suppressed), and the watershed pipeline produces valid separated instance masks and bounding boxes cleanly. However, pixel-level mask tightness on small hulls is still coarse (many `ship` tiles score `F2@IoU = 0.0–0.1` against strict `0.50..0.95` IoU thresholds). Scaling up to Kaggle's Dual-T4 notebook (`kaggle_train_geosentinel.ipynb`, `vit_large_patch16_384` at `512 × 512` or `dinov3_7b_qlora`) is the natural next upgrade to push pixel-level `F2@IoU` significantly higher.

---

## 5. How to Run / Resume Later

- **Dashboard:** `http://127.0.0.1:8002` (auto-loads `models/geosentinel_custom_model.pt`; port `8001` stays free for MedSentinel 3D)
- **Swap in a Kaggle checkpoint anytime:** Replace `models/geosentinel_custom_model.pt` — the engine reads `backbone_name`, `embed_dim`, `fpn_dim`, and `image_size` dynamically from checkpoint metadata.
