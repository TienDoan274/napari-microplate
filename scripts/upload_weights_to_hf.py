"""Push the ONNX model bundle to the HuggingFace Hub.

The bundle is the release exported by acam_asialab `pipelines/40_export_models.py`
(`weights/release/` — the same models the mobile app ships). Run (requires a prior
`huggingface-cli login` or HF_TOKEN set):

    python scripts/upload_weights_to_hf.py --version v2.0.0
    python scripts/upload_weights_to_hf.py --release E:/projects/acam_asialab/weights/release --version v2.0.1
    python scripts/upload_weights_to_hf.py --repo <user>/napari-microplate-weights --private

The plugin auto-detects the VERSION file on the repo: when it differs from the
cached version, users' bundles are re-downloaded automatically — always pass
--version when uploading new models.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from napari_microplate._weights import BUNDLE_FILES, DEFAULT_HF_REPO  # noqa: E402

DEFAULT_RELEASE = Path("E:/projects/acam_asialab/weights/release")
# Provenance files uploaded alongside the bundle (not needed at runtime)
EXTRA_FILES = ["model_manifest.json", "pipeline_config.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_HF_REPO,
                    help=f"HF repo id (default: {DEFAULT_HF_REPO})")
    ap.add_argument("--release", default=str(DEFAULT_RELEASE),
                    help=f"folder holding the exported bundle (default: {DEFAULT_RELEASE})")
    ap.add_argument("--private", action="store_true",
                    help="Create a private repo (default public)")
    ap.add_argument("--version", default=None,
                    help="Also upload a VERSION file (e.g. v2.0.0) — bumps every "
                         "user's cache so the bundle is re-downloaded")
    args = ap.parse_args()

    release = Path(args.release)
    missing = [f for f in BUNDLE_FILES if not (release / f).is_file()]
    if missing:
        sys.exit(f"Bundle incomplete in {release}: missing {', '.join(missing)} "
                 f"(run acam_asialab pipelines/40_export_models.py first)")

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("Install huggingface_hub first: pip install huggingface_hub")
        sys.exit(1)

    api = HfApi()
    url = api.create_repo(repo_id=args.repo, repo_type="model",
                          private=args.private, exist_ok=True)
    print(f"[HF] repo: {url}")

    for name in BUNDLE_FILES + [f for f in EXTRA_FILES if (release / f).is_file()]:
        local = release / name
        print(f"  [UPLOAD] {name} ({local.stat().st_size / (1024 * 1024):.1f} MB)")
        api.upload_file(path_or_fileobj=str(local), path_in_repo=name,
                        repo_id=args.repo, repo_type="model")

    if args.version:
        version = args.version if args.version.startswith("v") else f"v{args.version}"
        api.upload_file(path_or_fileobj=version.encode("utf-8"), path_in_repo="VERSION",
                        repo_id=args.repo, repo_type="model")
        print(f"  [UPLOAD] VERSION -> {version}")

    print(f"\nDone. Verify: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
