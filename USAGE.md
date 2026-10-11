# napari-microplate — Usage Guide

Step-by-step guide for running the microplate analysis pipeline inside
[napari](https://napari.org). For installation, configuration and
programmatic (headless) use, see the [README](README.md).

**Pipeline overview**

```
raw microplate image
   ├──► Stage 1 — Align plate      (EfficientNet-B3 corner regression)
   ├──► Stage 2 — Detect wells     (YOLOv8n + lattice completion → always 384 wells)
   └──► Stage 3 — Classify wells   (CNN: Growth / NoGrowth / NoAgar
                                    + confidence score)
```

---

## 1. Open your plate images

Launch napari and open one or more raw microplate photos
(`File → Open file(s)` or drag-and-drop). Each image becomes an **Image
layer** in the layer list.

![Open images](docs/images/01-open-images.png)

## 2. Start the plugin

Open the dock widget via **`Plugins → Microplate Pipeline`**. It appears
docked on the right and automatically lists all image layers currently open.

## 3. Select image layer(s)

- Click **one layer** for a single-image run.
- **Ctrl-click / Shift-click** several layers for a **batch run**.

Layers produced by the plugin itself (`aligned_plate…`) are excluded from
the list, so you can never re-run the pipeline on an already-aligned image.

The label under the list always shows how many layers are selected.

## 4. Run the pipeline

Click **Run Pipeline**. The pipeline runs in a background thread — the
viewer stays responsive — and every stage streams into the **Logs** panel
(the same lines are printed to the terminal):

```
[14:02:11] ▶ Running pipeline on 1 layer(s): 25Q-18L
[14:02:11] 25Q-18L: starting
[14:02:11] [Init] Loading models (first time)...
[14:02:27] [Init] ready (onnxruntime CPU, stage 3: cnn)
[14:02:27] [Stage 1/3] Aligning plate...
[14:02:29] [Stage 1/3] done in 2.10s → plate 3800×2531 px
[14:02:29] [Stage 2/3] Detecting wells...
[14:02:30] [Stage 2/3] 386 YOLO boxes → 384 wells (0 filled from grid) in 1.30s
[14:02:30] [Stage 3/3] Classifying wells...
[14:02:30] [Stage 3/3] in 0.30s — 🟢 Growth=342 | 🔴 NoGrowth=3 | 🟣 NoAgar=39
[14:02:30] [Done] total 3.70s
[14:02:31] 25Q-18L: wells=384 — 🟢 Growth=342 | 🔴 NoGrowth=3 | 🟣 NoAgar=39 | mean conf 0.68
[14:02:31] ✅ Done: 384 wells
```

> The very first run downloads the model bundle (~60 MB) from the
> HuggingFace Hub and then caches them locally — subsequent starts are fast.

![Run logs](docs/images/02-run-logs.png)

## 5. Read the results

After each image finishes, two new layers are added and **every other layer
is hidden** so the result is immediately visible:

| Layer | Type | Content |
|-------|------|---------|
| `aligned_plate` | Image (RGB) | Plate after Stage 1 perspective warp, shown in **original colors** (grayscale inputs stay grayscale) |
| `wells` | Shapes (rectangles) | One rectangle per detected well — **border colored by predicted class**, with the **classification confidence** printed on each well |

**Color legend**

| Border | Class |
|--------|-------|
| 🟢 green | Growth |
| 🔴 red | NoGrowth |
| 🟣 purple | NoAgar |

The number on each well (e.g. `0.85`) is the Stage 3 CNN confidence — the
probability of the predicted class. The run summary in the log panel also
reports the mean confidence across all wells.

![Result overlay](docs/images/03-result-overlay.png)

To inspect the hidden source layers again, toggle their eye icon in the
layer list on the left.

## 6. Batch mode

Select **several image layers** before clicking Run Pipeline. Each image is
processed in turn and its result layers are named after the source layer:

```
aligned_plate (25Q-18L)        wells (25Q-18L)
aligned_plate (25Q-18L_aug0)   wells (25Q-18L_aug0)
```

- The log prefixes each image with its progress: `[1/2]`, `[2/2]`, …
- Only the **last** image's pair stays visible; the earlier pairs remain in
  the layer list (hidden) — toggle them back on to compare plates.
- If one image fails, the error is logged and the batch **continues** with
  the next image.

![Batch layers](docs/images/04-batch-layers.png)

## 7. Save annotated PNGs

Tick **Save PNG**, choose an output folder (**Browse…**), and one
fully-annotated image is written per input:

```
<save dir>/pipeline_<layer name>.png
```

The PNG shows the aligned plate in original colors with color-coded well
boxes, corner ticks and `class conf` labels — ready for reports.

## 8. Tips & troubleshooting

| Symptom | Fix |
|---------|-----|
| First run is slow | The model bundle is downloading once (~60 MB); watch the log panel for progress |
| Download error / offline machine | Pre-download the bundle files and set `MICROPLATE_WEIGHTS_DIR` (see [README](README.md#configuration)) |
| Re-running a layer duplicates layers | It doesn't — same-name result layers are replaced automatically |
| Wells look wrong | Check the log panel: Stage 2 reports how many wells YOLO found and how many were filled from the grid. A ⚠ warning (many wells filled from the grid / off the grid) usually means the plate corners are off; `low_resolution` means the wells are too small in the photo for reliable classification |
