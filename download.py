"""Install one full MAGI-2 quantization and its auxiliary models."""
import argparse
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

VARIANTS = {
    "int4": "MAGI-2-INT4-ConvRot",
    "nvfp4": "MAGI-2-NVFP4",
    "w4a8": "MAGI-2-W4A8-ConvRot",
    "int8": "MAGI-2-INT8-ConvRot",
    "bf16": "MAGI-2",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=VARIANTS, default="int4")
    parser.add_argument("--i2v", action="store_true", help="Also download the Wan first-frame encoder")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models/magi2")
    parser.add_argument("--components-only", action="store_true", help="Skip the transformer")
    args = parser.parse_args()
    root = args.models_dir.resolve()
    name = VARIANTS[args.format]
    if not args.components_only:
        repo = ("sand-ai/" if args.format == "bf16" else "mesmertech/") + name
        info = HfApi().model_info(repo)
        files = {f.rfilename for f in info.siblings}
        if "model.safetensors.index.json" not in files or sum(f.startswith("model-") for f in files) != 41:
            raise SystemExit(f"{repo} has not finished uploading. You can run --components-only in the meantime.")
        snapshot_download(repo, revision=info.sha, local_dir=root / name,
                          allow_patterns=["*.safetensors", "*.json", "LICENSE", "NOTICE", "README.md"])
    snapshot_download("Qwen/Qwen3.5-27B", local_dir=root / "text_encoder",
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"])
    snapshot_download("sand-ai/MAGI-2-TurboVAED", local_dir=root / "turbo_vae")
    audio = root / "ear_vae.pyt"
    if not audio.exists():
        downloaded = hf_hub_download("earlab/EAR_VAE", "pretrained_weight/ear_vae_44k.pyt", local_dir=root)
        Path(downloaded).rename(audio)
    if args.i2v:
        hf_hub_download("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", local_dir=root)
    print(f"Installed under {root}. Refresh the model list in ComfyUI.")


if __name__ == "__main__":
    main()
