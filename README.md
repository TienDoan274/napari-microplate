# napari-microplate

[![PyPI](https://img.shields.io/pypi/v/napari-microplate.svg)](https://pypi.org/project/napari-microplate)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![napari hub](https://img.shields.io/badge/napari-plugin-microplate-green.svg)](https://napari-hub.org)

A [napari](https://napari.org) plugin for end-to-end analysis of microbiology
**microplate images**: align the plate, detect every well, and classify each
well as **Growth / NoGrowth / NoAgar**.

The plugin runs a three-stage pipeline directly in the napari viewer and
renders the result as overlay layers you can inspect interactively.

```
raw microplate image (any camera, any resolution, landscape or portrait)
   │
   ├──► Stage 1 — Align plate       (EfficientNet-B3 corner regression, grayscale)
   │       4-corner detection → perspective warp → canonical plate
   ├──► Stage 2 — Detect wells      (YOLOv8n, single-channel grayscale, ch=1)
   │       YOLO boxes → completed into the full 16×24 lattice → always 384 wells (A1..P24)
   └──► Stage 3 — Classify wells    (CNN on 64×64 well crops)
           Growth / NoGrowth / NoAgar + confidence
```

All three models are ONNX files run with onnxruntime — the same models and the
same pre/post-processing as the acam_asialab Python evaluation and the
mobile app, so the plugin returns the same result on the same image.

Dark or low-contrast photos are handled automatically:
- Stage 2 re-runs YOLO on a contrast-stretched copy when too many wells are missed;
- Stage 3 brightens the whole plate by one gain (from the median well brightness) when
  it is darker than the training photos. Normal photos are left untouched.

Both are reported in the log and in the result (`contrast_boosted`, `brightness_gain`).

## Installation

```bash
pip install napari-microplate
```

This installs the plugin and its dependencies (napari, OpenCV, onnxruntime —
**no PyTorch needed**). On first run the model bundle (~60 MB) is downloaded
automatically from the HuggingFace Hub and cached under
`~/.cache/napari_microplate/bundle/`. Inference runs on the CPU (a few seconds
per plate).

> 📖 **Step-by-step guide with screenshots:** see [USAGE.md](USAGE.md).

## Usage

1. Launch napari:

   ```bash
   napari
   ```

2. Open a raw microplate image (`File → Open file(s)` or drag-and-drop).

3. Start the plugin: **`Plugins → Microplate Pipeline`**.

4. In the dock widget:
   - select one or more **Image layers** holding your microplate images
     (Ctrl/Shift-click to select several → batch mode),
   - (optional) tick **Save PNG** and choose a **Save dir**,
   - click **Run Pipeline**.

The pipeline runs in a background thread — stage-by-stage logs stream into the
**Logs** panel (and the terminal) while the viewer stays responsive.

For each image, two layers are added and every other layer is hidden:

| Layer | Type | Content |
|-------|------|---------|
| `aligned_plate` | Image (RGB) | Plate after Stage 1 perspective warp, in original colors when the input has color (grayscale inputs stay gray) |
| `wells` | Shapes (rectangles) | One rectangle per well — **border** colored by predicted class, with the classification confidence score rendered on each well |

Well counts (`Growth / NoGrowth / NoAgar`) are shown in the log panel and in
the napari status bar.

**Batch mode.** When you select multiple image layers, each image is processed
in turn and its result layers are named after the source layer:
`aligned_plate (<layer>)` and `wells (<layer>)`. After the batch only the last
image's pair stays visible — toggle the other pairs back on in the layer list.
If **Save PNG** is ticked, one annotated PNG per image is written as
`pipeline_<layer>.png`.

## Configuration

| Environment variable | Purpose | Default |
|----------------------|---------|---------|
| `MICROPLATE_HF_REPO` | HuggingFace repo id for the weights | `tiendoan/napari-microplate-weights` |
| `MICROPLATE_WEIGHTS_DIR` | Local folder holding the model bundle (skip download) — e.g. acam_asialab `weights/release/` to test newly exported models | *unset* |

To run fully offline, put the bundle files into a folder and set
`MICROPLATE_WEIGHTS_DIR` to that folder:

```
$MICROPLATE_WEIGHTS_DIR/
  stage1_corners.onnx
  stage2_wells.onnx
  stage3_classifier.onnx
  stage3_meta.json
  grid_template.json
```

### Updating the models

The bundle is exported by acam_asialab `pipelines/40_export_models.py` into
`weights/release/`. To ship new models:

```bash
python scripts/sync_acam.py                              # re-vendor acam if its code changed
python scripts/upload_weights_to_hf.py --version v2.0.1  # upload bundle + bump VERSION
```

Users' caches refresh automatically when the HF `VERSION` changes.

## Programmatic use (without the GUI)

```python
from napari_microplate._pipeline import MicroplatePipeline

pipe = MicroplatePipeline()          # loads weights lazily on first run
result = pipe.run("plate.png")       # path to a raw microplate image

print(result["boxes"])               # 384 × (x1,y1,x2,y2,yolo_conf), A1..P24 row-major
print(result["classes"])             # [0, 1, 2, ...]  (0=Growth,1=NoGrowth,2=NoAgar)
print(result["confs"])               # classification confidence per well
print(result["interpolated"])        # True = well filled from the grid (YOLO missed it)
print(result["warnings"])            # QC codes, e.g. ["low_resolution"]
print(result["brightness_gain"])     # 1.0 = normal photo; > 1 = dark plate brightened before Stage 3
```

To get the aligned plate in original colors, pass the BGR image alongside the
grayscale one:

```python
bgr = cv2.imread("plate.png", cv2.IMREAD_COLOR)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
result = pipe.run_array(gray, img_color=bgr, log=print)
cv2.imwrite("aligned_color.png", result["plate_color"])
```

## License

Copyright (C) 2026 Tien Doan. Distributed under the
**GNU Affero General Public License v3.0 or later (AGPL-3.0+)** — see
[LICENSE](LICENSE).

This package vendors the inference modules of the acam library under
`napari_microplate/_vendor/acam/` (synced by `scripts/sync_acam.py`). The
Stage 2 model was trained with a modified Ultralytics fork (AGPL-3.0). See
[NOTICE](NOTICE) for details.

## Citation

If you use this plugin in published research, please cite the accompanying paper
(see `paper/` in the source repository).
