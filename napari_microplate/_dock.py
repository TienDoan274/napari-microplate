"""napari dock widget for the full microplate pipeline.

The npe2 manifest points to `MicroplateWidget` (a class napari instantiates
with `napari_viewer` injected). Clicking "Run Pipeline" takes the selected
image layers (1 layer = single run, several = batch) → runs the 3 stages in a
thread_worker (GUI stays responsive, per-stage logs stream into the panel) →
adds 2 layers per image: aligned_plate (original colors when the input has
color) + wells (border colored per class, with the classification confidence
on each well), and hides every other layer. Optional per-image PNG save.
"""

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from napari.qt import thread_worker
from qtpy.QtCore import QObject, Signal
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ._pipeline import CLASS_COLORS, CLASS_NAMES, get_pipeline
from ._viz import draw_result, save_png as write_png  # `save_png` is also a _run_jobs flag


def _to_gray_uint8(data):
    """Coerce napari layer data to 2D uint8 grayscale."""
    arr = np.asarray(data)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3:                       # (H,W,3) or (H,W,4)
        if arr.shape[-1] >= 3:
            # napari uses RGB; OpenCV wants BGR → swap channels so the grayscale
            # uses the same luma weights as cv2 (parity with headless runs)
            arr = cv2.cvtColor(np.ascontiguousarray(arr[..., :3][..., ::-1]),
                               cv2.COLOR_BGR2GRAY)
        else:
            arr = arr[..., 0]
    return arr


def _to_color_bgr(data):
    """napari layer data → 3-channel BGR uint8. Returns None for 2D grayscale."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        return None
    if arr.shape[-1] >= 3:
        arr = arr[..., :3]                  # drop alpha; napari RGB → BGR
        arr = arr[..., ::-1]
    else:                                   # (H,W,1) etc. → gray
        return cv2.cvtColor(_to_gray_uint8(arr), cv2.COLOR_GRAY2BGR)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _bgr_to_rgb01(bgr):
    """BGR uint8 (0..255) → RGB float (0..1) for napari Shapes edge_color."""
    r, g, b = int(bgr[2]), int(bgr[1]), int(bgr[0])
    return (r / 255.0, g / 255.0, b / 255.0, 1.0)


class _LogBridge(QObject):
    """Signal bridge: emitted from the worker thread → auto-queued to the GUI thread."""

    sig = Signal(str)


class MicroplateDockWidget(QWidget):
    """Dock widget: select one or more image layers → run the pipeline, watch per-stage logs."""

    def __init__(self, napari_viewer, parent=None):
        super().__init__(parent)
        self.viewer = napari_viewer
        self._worker = None
        self._bridge = _LogBridge()
        self._bridge.sig.connect(self._log)
        self._setup_ui()
        self.viewer.layers.events.inserted.connect(self._refresh_layers)
        self.viewer.layers.events.removed.connect(self._refresh_layers)
        self._refresh_layers()

    # ── UI ────────────────────────────────────
    def _setup_ui(self):
        lay = QVBoxLayout(self)

        lay.addWidget(QLabel("Image layers (select one or more for a batch run):"))
        self.layer_list = QListWidget()
        self.layer_list.setSelectionMode(QListWidget.ExtendedSelection)
        self.layer_list.itemSelectionChanged.connect(self._on_selection_changed)
        lay.addWidget(self.layer_list)

        self.sel_label = QLabel("Selected: 0 layers")
        lay.addWidget(self.sel_label)

        save_row = QHBoxLayout()
        self.save_png_chk = QCheckBox("Save PNG")
        self.save_dir_edit = QLineEdit(str(Path.home()))
        self.save_dir_btn = QPushButton("Browse…")
        self.save_dir_btn.clicked.connect(self._on_browse_save_dir)
        save_row.addWidget(self.save_png_chk)
        save_row.addWidget(self.save_dir_edit, 1)
        save_row.addWidget(self.save_dir_btn)
        lay.addLayout(save_row)

        self.run_btn = QPushButton("Run Pipeline")
        self.run_btn.clicked.connect(self._on_run_clicked)
        lay.addWidget(self.run_btn)

        lay.addWidget(QLabel("Logs:"))
        self.log_panel = QPlainTextEdit()
        self.log_panel.setReadOnly(True)
        self.log_panel.setMaximumBlockCount(1000)
        self.log_panel.setFont(QFont("Consolas", 9))
        lay.addWidget(self.log_panel, 1)

    # ── Layer list sync ───────────────────────
    def _refresh_layers(self, event=None):
        import napari

        selected = {i.text() for i in self.layer_list.selectedItems()}
        self.layer_list.blockSignals(True)
        self.layer_list.clear()
        for layer in self.viewer.layers:
            # Skip the plugin's own result layers (aligned_plate...) so the
            # pipeline never re-runs on an already-aligned image.
            if (isinstance(layer, napari.layers.Image)
                    and not layer.name.startswith("aligned_plate")):
                self.layer_list.addItem(QListWidgetItem(layer.name))
        for row in range(self.layer_list.count()):
            item = self.layer_list.item(row)
            item.setSelected(item.text() in selected)
        self.layer_list.blockSignals(False)
        self._on_selection_changed()

    def _on_selection_changed(self):
        n = len(self.layer_list.selectedItems())
        self.sel_label.setText(f"Selected: {n} layer(s)")

    def _on_browse_save_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Choose PNG save folder",
                                             self.save_dir_edit.text() or str(Path.home()))
        if d:
            self.save_dir_edit.setText(d)

    # ── Logging ───────────────────────────────
    def _log(self, msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        self.log_panel.appendPlainText(line)
        try:
            print(line)                      # parity with the terminal
        except UnicodeEncodeError:
            pass                             # legacy console codepage (e.g. cp1252)

    # ── Run ───────────────────────────────────
    def _on_run_clicked(self):
        from napari.utils.notifications import show_warning

        selected = [i.text() for i in self.layer_list.selectedItems()]
        if not selected:
            show_warning("Select at least one image layer holding a raw microplate image.")
            return

        # Read the arrays on the GUI thread before handing off to the worker
        jobs = []
        for name in selected:
            layer = self.viewer.layers[name]
            gray = _to_gray_uint8(layer.data)
            color = _to_color_bgr(layer.data)
            jobs.append((name, gray, color))

        self.run_btn.setEnabled(False)
        self._log(f"▶ Running pipeline on {len(jobs)} layer(s): "
                  f"{', '.join(n for n, _, _ in jobs)}")

        self._worker = thread_worker(
            self._run_jobs, start_thread=False,
        )(jobs=jobs,
          save_png=self.save_png_chk.isChecked(),
          save_dir=self.save_dir_edit.text().strip())
        self._worker.yielded.connect(self._on_yield)
        self._worker.returned.connect(self._on_returned)
        self._worker.errored.connect(self._on_errored)
        self._worker.finished.connect(self._on_finished)
        self._worker.start()

    def _run_jobs(self, jobs, save_png, save_dir):
        """Generator running in the worker thread. Yields events; the GUI thread handles them."""
        emit = self._bridge.sig.emit               # cross-thread log stream
        pipe = get_pipeline()
        multi = len(jobs) > 1
        total_wells = 0
        n_ok = 0

        for i, (name, gray, color) in enumerate(jobs, 1):
            prefix = f"[{i}/{len(jobs)}]" if multi else ""
            emit(f"{prefix} {name}: starting")
            try:
                out = pipe.run_array(gray, img_color=color, log=emit)
            except Exception as e:
                emit(f"{prefix} {name}: ❌ ERROR — {type(e).__name__}: {e}")
                continue
            total_wells += len(out['boxes'])
            n_ok += 1
            # GUI thread adds layers (viewer must only be touched from the main thread)
            yield ('image_done', name, out, multi)

            if save_png and save_dir:
                save_dir = Path(save_dir)
                save_dir.mkdir(parents=True, exist_ok=True)
                canvas, _ = draw_result(out, show_labels=True)
                out_path = save_dir / f"pipeline_{Path(name).stem or 'result'}.png"
                try:
                    write_png(canvas, out_path)
                    emit(f"{prefix} {name}: saved {out_path}")
                except OSError as e:
                    emit(f"{prefix} {name}: ❌ could not save PNG — {e}")

        return (f"✅ Done {n_ok}/{len(jobs)} image(s), {total_wells} wells total"
                if multi else
                f"✅ Done: {total_wells} wells")

    def _on_yield(self, event):
        kind = event[0]
        if kind == 'image_done':
            _, name, out, multi = event
            self._add_result_layers(name, out, multi)
        elif kind == 'log':
            self._log(event[1])

    def _on_returned(self, summary):
        from napari.utils.notifications import show_info

        self._log(summary)
        show_info(summary)

    def _on_errored(self, exc):
        import traceback

        from napari.utils.notifications import show_error

        self._log(f"❌ Pipeline error: {type(exc).__name__}: {exc}")
        # 3-arg form for Python 3.9 compatibility
        for line in traceback.format_exception(type(exc), exc, exc.__traceback__):
            for l in line.strip().splitlines():
                self._log(l)
        show_error(f"Pipeline error: {exc}")

    def _on_finished(self):
        self.run_btn.setEnabled(True)
        self._worker = None

    # ── Result layers ─────────────────────────
    def _add_result_layers(self, name, out, multi):
        """Add aligned_plate + wells for one image; hide every other layer."""
        suffix = f" ({name})" if multi else ""
        plate_name = f"aligned_plate{suffix}"
        wells_name = f"wells{suffix}"

        for nm in (plate_name, wells_name):        # re-run without stacking duplicates
            if nm in self.viewer.layers:
                del self.viewer.layers[nm]

        # Layer 1: aligned plate — original colors when available, else grayscale
        plate_color = out.get('plate_color')
        if plate_color is not None:
            self.viewer.add_image(plate_color[..., ::-1].copy(),
                                  name=plate_name, rgb=True)
        else:
            self.viewer.add_image(out['plate'], name=plate_name, colormap="gray")

        # Layer 2: well bboxes — border colored per class (no fill) + conf score
        rects, edge_colors = [], []
        for (x1, y1, x2, y2, _), cls in zip(out['boxes'], out['classes']):
            # napari coordinates are (row, col) = (y, x)
            rects.append(np.array([[y1, x1], [y1, x2], [y2, x2], [y2, x1]]))
            cname = CLASS_NAMES.get(int(cls), 'NoGrowth')
            edge_colors.append(_bgr_to_rgb01(CLASS_COLORS[cname]))

        counts = {'Growth': 0, 'NoGrowth': 0, 'NoAgar': 0}
        for cls in out['classes']:
            counts[CLASS_NAMES.get(int(cls), 'NoGrowth')] += 1

        if rects:
            confs = out.get('confs') or [''] * len(rects)
            self.viewer.add_shapes(
                rects,
                shape_type="rectangle",
                face_color="transparent",
                edge_color=edge_colors,
                edge_width=2,
                opacity=1.0,
                text={
                    'string': [f'{c:.2f}' for c in confs],
                    'color': 'black',       # high-contrast on any well color
                    'size': 12,
                },
                name=wells_name,
            )
            wells_layer = self.viewer.layers[wells_name]
            wells_layer.description = (
                "Border colored per class; black number = classification confidence (Stage 3 CNN)\n"
                "🟢 Growth (green border)\n"
                "🔴 NoGrowth (red border)\n"
                "🟣 NoAgar (purple border)")
            if confs:
                conf_arr = np.array(confs)
                self._log(f"{name}: wells={len(rects)} — "
                          f"🟢 Growth={counts['Growth']} | "
                          f"🔴 NoGrowth={counts['NoGrowth']} | "
                          f"🟣 NoAgar={counts['NoAgar']} | "
                          f"mean conf {conf_arr.mean():.2f}")
        else:
            self._log(f"{name}: no wells detected")

        # Show only this image's result, hide every other layer (incl. previous plates)
        keep = {plate_name, wells_name}
        for lyr in self.viewer.layers:
            lyr.visible = lyr.name in keep


# npe2 points to this class — napari instantiates it with the viewer injected.
MicroplateWidget = MicroplateDockWidget
