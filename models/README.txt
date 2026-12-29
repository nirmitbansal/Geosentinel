GeoSentinel Custom Model Slot
==============================

When your Stage 3 Kaggle training finishes, download the single file:

    geosentinel_custom_model.pt

and place it directly inside this folder:

    models/geosentinel_custom_model.pt

The local GeoSentinel backend automatically detects this file and switches
/health and /analyze from the starter YOLO model to your custom trained
ViT + MultiScaleFPN + watershed ship detector.

Remove (or rename) the file anytime to switch back to starter_aerial mode.
