"""Resolve weight paths: HF Hub download + cache, with env-var overrides for dev.

Same pattern as cellpose/SAM: the package ships code only; weights download on
first use and cache under ~/.cache/napari_microplate/. Override via:
  - MICROPLATE_HF_REPO                  : a different repo id (e.g. "user/my-weights")
  - MICROPLATE_WEIGHTS_DIR              : folder holding the canonical weights (skips download)
  - MICROPLATE_STAGE{1,2,3}_WEIGHTS     : direct path to one stage's weight file
                                          (highest priority — handy for testing a
                                          new model without touching the cache)

Version check:
  - The plugin automatically compares local vs HF Hub version
  - If the version differs → the weights are re-downloaded automatically
  - The version lives in the VERSION file on HF (e.g. v1.0.0)
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG — update HF_REPO_ID once after uploading (or set env MICROPLATE_HF_REPO)
# ─────────────────────────────────────────────
DEFAULT_HF_REPO = "tiendoan/napari-microplate-weights"

# Canonical file names on the HF repo (NO spaces — the host is not friendly to them).
WEIGHT_FILES = {
    "stage1": "stage1_efficientnet_b3.pt",
    "stage2": "stage2_yolov8n_well.pt",
    "stage3": "stage3_random_forest.joblib",
}
VERSION_FILE = "VERSION"  # File holding the shared version for all 3 weights

# Direct per-stage file overrides, checked before anything else
OVERRIDE_ENV_VARS = {
    "stage1": "MICROPLATE_STAGE1_WEIGHTS",
    "stage2": "MICROPLATE_STAGE2_WEIGHTS",
    "stage3": "MICROPLATE_STAGE3_WEIGHTS",
}

CACHE_DIR = Path.home() / ".cache" / "napari_microplate"
VERSION_CACHE = CACHE_DIR / "version.txt"


def get_repo_id():
    return os.environ.get("MICROPLATE_HF_REPO", DEFAULT_HF_REPO)


def _get_hf_version():
    """Fetch the version string from the HF Hub. Returns None on failure."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None

    try:
        version_path = hf_hub_download(
            repo_id=get_repo_id(),
            filename=VERSION_FILE,
            cache_dir=str(CACHE_DIR),
            local_dir=str(CACHE_DIR),
            local_dir_use_symlinks=False,
        )
        with open(version_path, 'r') as f:
            return f.read().strip()
    except Exception:
        return None


def _get_cached_version():
    """Read the version from the local cache. Returns None when not cached yet."""
    if VERSION_CACHE.is_file():
        with open(VERSION_CACHE, 'r') as f:
            return f.read().strip()
    return None


def _check_and_update_version():
    """Compare HF vs cached version. Returns True when a re-download is needed."""
    hf_version = _get_hf_version()
    if not hf_version:
        return False  # No version info on HF → skip the check

    cached_version = _get_cached_version()
    if cached_version is None:
        # No cache yet → fresh download
        VERSION_CACHE.parent.mkdir(parents=True, exist_ok=True)
        VERSION_CACHE.write_text(hf_version)
        return True

    if cached_version != hf_version:
        # Version differs → update the cache and flag a re-download
        VERSION_CACHE.write_text(hf_version)
        print(f"[napari-microplate] Weights updated: {cached_version} → {hf_version}")
        return True

    return False  # Same version → no download needed


def resolve_weight(stage):
    """Return the local Path to the weight file of `stage` ('stage1'|'stage2'|'stage3').

    Priority order:
      1. MICROPLATE_STAGE<n>_WEIGHTS         (direct file path override)
      2. MICROPLATE_WEIGHTS_DIR/<canonical>  (dev fallback, offline)
      3. CACHE_DIR/<canonical>               (downloaded earlier)
      4. hf_hub_download                     (first-time download + cache)

    Auto-update: if the HF version differs from the cache → re-download automatically.
    """
    if stage not in WEIGHT_FILES:
        raise ValueError(f"stage must be one of {list(WEIGHT_FILES)}, got '{stage}'")
    canonical = WEIGHT_FILES[stage]

    # 1) Direct per-stage override — useful for testing a new model
    override = os.environ.get(OVERRIDE_ENV_VARS[stage])
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(
                f"{OVERRIDE_ENV_VARS[stage]} is set to '{override}' but the file does not exist."
            )
        return p

    # 1) Dev fallback — local folder holding the canonical weights
    local_dir = os.environ.get("MICROPLATE_WEIGHTS_DIR")
    if local_dir:
        p = Path(local_dir) / canonical
        if p.is_file():
            return p

    # 2) Cached copy exists
    cached = CACHE_DIR / canonical
    if cached.is_file():
        # Check the version before using the cache
        if _check_and_update_version():
            # Version changed → remove the old cache to re-download
            print(f"[napari-microplate] New version available, re-downloading weights...")
            cached.unlink(missing_ok=True)

    # 3) Download from the HF Hub (no cache yet, or just removed)
    if not cached.is_file():
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "huggingface_hub is required to download weights: pip install huggingface_hub"
            ) from e

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            # hf_hub_download stores into cache_dir using its internal layout; we only
            # care about the returned path. Setting local-dir to {CACHE_DIR} pins the location.
            path = hf_hub_download(
                repo_id=get_repo_id(),
                filename=canonical,
                cache_dir=str(CACHE_DIR),
                local_dir=str(CACHE_DIR),
            )
        except Exception as e:
            raise RuntimeError(
                f"Could not download '{canonical}' from HF repo '{get_repo_id()}'.\n"
                f"Check: weights uploaded? correct repo? valid network/token?\n"
                f"Error: {e}\n"
                f"To run offline, set MICROPLATE_WEIGHTS_DIR=<folder containing {canonical}>."
            ) from e
        return Path(path)

    return cached
