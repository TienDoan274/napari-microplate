"""Vendor the inference part of the `acam` library (acam_asialab repo) into napari_microplate/_vendor/acam.

The plugin runs exactly the same pipeline as the Python eval and the mobile app
(`acam.inference.OnnxPipeline`: Stage 1 frame -> corners -> canonical warp ->
YOLO letterbox -> lattice completion to 384 wells -> Stage 3 CNN). Only the
torch-free inference modules are copied; re-run this script whenever acam changes:

    python scripts/sync_acam.py [--acam E:/projects/acam_asialab]
"""

import argparse
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST = REPO_ROOT / "napari_microplate" / "_vendor" / "acam"

# Modules needed by acam.inference.OnnxPipeline (no torch / sklearn / ultralytics).
FILES = [
    "__init__.py",
    "config.py",
    "geometry.py",
    "grid.py",
    "inference.py",
    "quality.py",
    "models/__init__.py",
    "models/stage3.py",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acam", default="E:/projects/acam_asialab", help="acam_asialab repo root")
    args = ap.parse_args()

    src = Path(args.acam) / "acam"
    if not (src / "inference.py").is_file():
        raise SystemExit(f"acam package not found at {src}")
    if DEST.exists():
        shutil.rmtree(DEST)
    for rel in FILES:
        (DEST / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, DEST / rel)
        print(f"  {rel}")
    print(f"[sync] {len(FILES)} files -> {DEST}")


if __name__ == "__main__":
    main()
