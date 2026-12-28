"""Install one full MAGI-2 quantization and its auxiliary models."""
import argparse
from fnmatch import fnmatchcase
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

VARIANTS = {
    "int4": "MAGI-2-INT4-ConvRot",
    "nvfp4": "MAGI-2-NVFP4",
    "w4a8": "MAGI-2-W4A8-ConvRot",
    "int8": "MAGI-2-INT8-ConvRot",
    "bf16": "MAGI-2",
}


def components(args):
    """Repository, target subdirectory, file patterns, optional single-file rename."""
    if not args.components_only:
        name = VARIANTS[args.format]
        repo = ("sand-ai/" if args.format == "bf16" else "mesmertech/") + name
        yield repo, name, ["*.safetensors", "*.json", "LICENSE", "NOTICE", "README.md"], None
    yield "Qwen/Qwen3.5-27B", "text_encoder", ["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"], None
    yield "sand-ai/MAGI-2-TurboVAED", "turbo_vae", ["*"], None
    yield "earlab/EAR_VAE", "", ["pretrained_weight/ear_vae_44k.pyt"], "ear_vae.pyt"
    if args.i2v:
        yield "Wan-AI/Wan2.2-TI2V-5B", "", ["Wan2.2_VAE.pth"], None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=VARIANTS, default="int4")
    parser.add_argument("--i2v", action="store_true", help="Also download the Wan first-frame encoder")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models/magi2")
    parser.add_argument("--components-only", action="store_true", help="Skip the transformer")
    parser.add_argument("--dry-run", action="store_true", help="Report sizes from Hub metadata without downloading weights")
    args = parser.parse_args()
    root = args.models_dir.resolve()
    total = existing = 0
    api = HfApi()
    for repo, folder, patterns, rename in components(args):
        dest = root / folder
        info = api.model_info(repo, files_metadata=True)
        files = {f.rfilename: f.size for f in info.siblings
                 if any(fnmatchcase(f.rfilename, p) for p in patterns)}
        if folder in VARIANTS.values():
            required = {"model.safetensors.index.json", "audio_latent_stats.safetensors"}
            required.update(f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42))
            if not required.issubset(files):
                raise SystemExit(f"{repo} is incomplete. You can run --components-only in the meantime.")
        if not files:
            raise SystemExit(f"Cannot find {patterns} in {repo}.")
        size = sum(files.values())
        total += size
        print(f"{repo}  {size/1e9:,.2f} GB")
        if args.dry_run:
            for name, length in files.items():
                target = dest / (rename or name)
                if target.is_file() and target.stat().st_size == length:
                    existing += length
        elif rename:
            target = dest / rename
            if not target.is_file() or target.stat().st_size != size:
                source = hf_hub_download(repo, patterns[0], revision=info.sha, local_dir=dest)
                Path(source).replace(target)
        else:
            snapshot_download(repo, revision=info.sha, local_dir=dest, allow_patterns=patterns)
    if args.dry_run:
        print(f"Total {total/1e9:,.2f} GB ({total/2**30:,.2f} GiB) under {root}")
        print(f"Missing or different size: {(total-existing)/1e9:,.2f} GB. No model files downloaded.")
    else:
        print(f"Installed under {root}. Refresh the model list in ComfyUI.")


if __name__ == "__main__":
    main()
