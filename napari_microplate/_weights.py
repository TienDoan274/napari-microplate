"""Resolve the model bundle: HF Hub download + cache, with an env-var override for dev.

Same pattern as cellpose/SAM: the package ships code only; weights download on
first use and cache under ~/.cache/napari_microplate/. The bundle is the ONNX
release exported by acam_asialab `pipelines/40_export_models.py` (`weights/release/`),
i.e. the exact models the mobile app ships. Override via:
  - MICROPLATE_HF_REPO      : a different repo id (e.g. "user/my-weights")
  - MICROPLATE_WEIGHTS_DIR  : folder holding the bundle files (skips download),
                              e.g. E:/projects/acam_asialab/weights/release

Version check:
  - The plugin compares the local vs HF Hub VERSION file (e.g. v2.0.0)
  - If it differs → the whole bundle is re-downloaded automatically
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG — update HF_REPO_ID once after uploading (or set env MICROPLATE_HF_REPO)
# ─────────────────────────────────────────────
DEFAULT_HF_REPO = "tiendoan/napari-microplate-weights"

# Bundle files (same names as weights/release/ and the app's assets/models/).
BUNDLE_FILES = [
    "stage1_corners.onnx",       # EfficientNet-B3, 4 plate corners
    "stage2_wells.onnx",         # YOLOv8n ch=1, wells on the warped plate
    "stage3_classifier.onnx",    # Stage 3 classifier (CNN on 64x64 well crops)
    "stage3_meta.json",          # Stage 3 family / input channels / class_prob_weights
    "grid_template.json",        # 16x24 lattice template for grid completion
]
VERSION_FILE = "VERSION"  # File holding the shared version of the bundle

CACHE_DIR = Path.home() / ".cache" / "napari_microplate" / "bundle"
VERSION_CACHE = CACHE_DIR / "version.txt"


def get_repo_id():
    return os.environ.get("MICROPLATE_HF_REPO", DEFAULT_HF_REPO)


def _download(filename):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=get_repo_id(), filename=filename, local_dir=str(CACHE_DIR))


def _get_hf_version():
    """Fetch the version string from the HF Hub. Returns None on failure (offline, no VERSION file)."""
    try:
        with open(_download(VERSION_FILE)) as f:
            return f.read().strip()
    except Exception:
        return None


def _missing(folder):
    return [f for f in BUNDLE_FILES if not (Path(folder) / f).is_file()]


def resolve_weights_dir(log=print):
    """Return a local folder holding every file of BUNDLE_FILES.

    Priority order:
      1. MICROPLATE_WEIGHTS_DIR   (dev / offline)
      2. CACHE_DIR                (downloaded earlier; refreshed when the HF VERSION changes)
      3. hf_hub_download          (first-time download)
    """
    local_dir = os.environ.get("MICROPLATE_WEIGHTS_DIR")
    if local_dir:
        miss = _missing(local_dir)
        if miss:
            raise FileNotFoundError(f"MICROPLATE_WEIGHTS_DIR='{local_dir}' is missing: {', '.join(miss)}")
        return Path(local_dir)

    try:
        import huggingface_hub  # noqa: F401
    except ImportError as e:
        raise ImportError("huggingface_hub is required to download weights: pip install huggingface_hub") from e

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hf_version = _get_hf_version()
    cached_version = VERSION_CACHE.read_text().strip() if VERSION_CACHE.is_file() else None
    refresh = hf_version is not None and hf_version != cached_version
    if refresh and cached_version is not None:
        log(f"[Init] Weights updated: {cached_version} → {hf_version}, re-downloading...")

    for f in BUNDLE_FILES:
        if refresh or not (CACHE_DIR / f).is_file():
            try:
                _download(f)
            except Exception as e:
                raise RuntimeError(
                    f"Could not download '{f}' from HF repo '{get_repo_id()}'.\n"
                    f"Check: weights uploaded? correct repo? valid network/token?\n"
                    f"Error: {e}\n"
                    f"To run offline, set MICROPLATE_WEIGHTS_DIR=<folder containing {', '.join(BUNDLE_FILES)}>."
                ) from e
    if hf_version is not None:
        VERSION_CACHE.write_text(hf_version)
    return CACHE_DIR
