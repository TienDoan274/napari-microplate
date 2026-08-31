"""Push the 3 weight files to the HuggingFace Hub (renamed to canonical names).

Run (requires a prior `huggingface-cli login` or HF_TOKEN set):

    python scripts/upload_weights_to_hf.py
    python scripts/upload_weights_to_hf.py --only stage2
    python scripts/upload_weights_to_hf.py --version v1.2.0
    python scripts/upload_weights_to_hf.py --repo <user>/napari-microplate-weights --private

The plugin auto-detects the VERSION file on the repo: when it differs from the
cached version, users' weights are re-downloaded automatically.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "tiendoan/napari-microplate-weights"

# Source projects holding the trained models
ACAM = Path("E:/projects/acam_asialab")

# (stage key, local path, canonical file name on the repo)
WEIGHT_MAP = {
    "stage1": (ACAM / "stage_1_align_plate" / "best (13).pt",
               "stage1_efficientnet_b3.pt"),
    "stage2": (ACAM / "stage_2_detect_well" / "best (3).pt",
               "stage2_yolov8n_well.pt"),
    "stage3": (ACAM / "stage_3_classify_well" / "random_forest_well_classifier_aug.joblib",
               "stage3_random_forest.joblib"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help=f"HF repo id (default: {DEFAULT_REPO})")
    ap.add_argument("--private", action="store_true",
                    help="Create a private repo (default public)")
    ap.add_argument("--only", choices=sorted(WEIGHT_MAP), default=None,
                    help="Upload a single stage's weights instead of all three")
    ap.add_argument("--version", default=None,
                    help="Also upload a VERSION file (e.g. v1.2.0) — bumps every "
                         "user's cache so weights are re-downloaded")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Install huggingface_hub first: pip install huggingface_hub")
        sys.exit(1)

    api = HfApi()
    url = api.create_repo(repo_id=args.repo, repo_type="model",
                          private=args.private, exist_ok=True)
    print(f"[HF] repo: {url}")

    stages = [args.only] if args.only else sorted(WEIGHT_MAP)
    for key in stages:
        local, canonical = WEIGHT_MAP[key]
        if not local.is_file():
            print(f"  [SKIP] local file not found: {local}")
            continue
        size_mb = local.stat().st_size / (1024 * 1024)
        print(f"  [UPLOAD] {key}: {local.name} ({size_mb:.1f} MB) -> {canonical}")
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=canonical,
            repo_id=args.repo,
            repo_type="model",
        )
        print(f"          done: {canonical}")

    if args.version:
        version = args.version if args.version.startswith("v") else f"v{args.version}"
        api.upload_file(
            path_or_fileobj=version.encode("utf-8"),
            path_in_repo="VERSION",
            repo_id=args.repo,
            repo_type="model",
        )
        print(f"  [UPLOAD] VERSION -> {version}")

    print(f"\nDone. Verify: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
