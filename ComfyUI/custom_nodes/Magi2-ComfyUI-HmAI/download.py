# Modified from mesmerlord/ComfyUI-MAGI2Wrapper (download.py) for Magi2-ComfyUI-HmAI, 2026: INT4-ConvRot only.
"""Download MAGI-2 INT4-ConvRot, its text encoder and decoders into ComfyUI/models/magi2."""
import argparse
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

# repository, target folder, file patterns, optional new name for a single file
FILES = [
    ("mesmertech/MAGI-2-INT4-ConvRot", "MAGI-2-INT4-ConvRot",
     ["*.safetensors", "*.json", "LICENSE", "NOTICE", "README.md", "SHA256SUMS"], None),
    ("Qwen/Qwen3.5-27B", "text_encoder", ["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"], None),
    ("sand-ai/MAGI-2-TurboVAED", "turbo_vae", ["*"], None),
    ("earlab/EAR_VAE", "", ["pretrained_weight/ear_vae_44k.pyt"], "ear_vae.pyt"),
]
WAN = ("Wan-AI/Wan2.2-TI2V-5B", "", ["Wan2.2_VAE.pth"], None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).absolute().parents[2] / "models/magi2")
    parser.add_argument("--no-image", action="store_true", help="Skip the Wan 2.2 VAE (first frame and references)")
    parser.add_argument("--dry-run", action="store_true", help="Show sizes without downloading")
    args = parser.parse_args()
    root = args.models_dir.resolve()
    api = HfApi()
    plan, total, existing = [], 0, 0
    for repo, folder, patterns, rename in FILES + ([] if args.no_image else [WAN]):
        info = api.model_info(repo, files_metadata=True)
        files = {f.rfilename: f.size for f in info.siblings if any(fnmatchcase(f.rfilename, p) for p in patterns)}
        if not files:
            raise SystemExit(f"Cannot find {patterns} in {repo}.")
        for name, size in files.items():
            target = root / folder / (rename or name)
            total += size
            if target.is_file() and target.stat().st_size == size:
                existing += size
        print(f"{repo}  {sum(files.values())/1e9:,.2f} GB")
        plan.append((repo, root / folder, patterns, rename, info.sha))
    missing = total - existing
    free = shutil.disk_usage(next(p for p in (root, *root.parents) if p.is_dir())).free
    print(f"To download: {missing/1e9:,.2f} of {total/1e9:,.2f} GB into {root}. Free: {free/1e9:,.2f} GB.")
    if args.dry_run:
        return
    if missing > free:
        raise SystemExit("Not enough disk space. Choose another --models-dir.")
    for repo, dest, patterns, rename, sha in plan:
        if not rename:
            snapshot_download(repo, revision=sha, local_dir=dest, allow_patterns=patterns)
        elif not (dest / rename).is_file():
            Path(hf_hub_download(repo, patterns[0], revision=sha, local_dir=dest)).replace(dest / rename)
    print("Done. Refresh the model list in ComfyUI.")


if __name__ == "__main__":
    main()
