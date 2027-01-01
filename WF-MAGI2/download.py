"""Install one full MAGI-2 quantization and its auxiliary models."""
import argparse
import os
import re
import shutil
import time
from fnmatch import fnmatchcase
from pathlib import Path
import sys

if __name__ == "__main__":
    # Portable and isolated Python builds may omit the script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.encoders import TOKENIZER_FILES, QWEN_REPO, QWEN_REVISION, VISION_FOLDER

# All 333 model.visual tensors are in this shard at QWEN_REVISION.
VISION_FILES = [*TOKENIZER_FILES, "preprocessor_config.json", "video_preprocessor_config.json",
                "model.safetensors.index.json", "model.safetensors-00011-of-00011.safetensors"]
WAN = ("Wan-AI/Wan2.2-TI2V-5B", "", ["Wan2.2_VAE.pth"], None)

TEXT_REPOS = {
    "bf16": QWEN_REPO,
    "fp8": "Qwen/Qwen3.5-27B-FP8",
    "gptq": "Qwen/Qwen3.5-27B-GPTQ-Int4",
    "awq": "QuantTrio/Qwen3.5-27B-AWQ",
}
GGUF = ("q4_k_m", "q5_k_m", "q6_k", "q8_0")


VARIANTS = {
    "int4": "MAGI-2-INT4-ConvRot",
    "nvfp4": "MAGI-2-NVFP4",
    "w4a8": "MAGI-2-W4A8-ConvRot",
    "int8": "MAGI-2-INT8-ConvRot",
    "bf16": "MAGI-2",
}


def components(args):
    """Repository, target subdirectory, file patterns, optional single-file rename."""
    if args.r2v_only:
        yield WAN
        yield QWEN_REPO, VISION_FOLDER, VISION_FILES, None
        return
    if args.tokenizer_only:
        yield QWEN_REPO, "qwen35-tokenizer", TOKENIZER_FILES, None
        return
    if not args.components_only and not args.text_only:
        name = VARIANTS[args.format]
        repo = ("sand-ai/" if args.format == "bf16" else "mesmertech/") + name
        yield repo, name, ["*.safetensors", "*.json", "LICENSE", "NOTICE", "README.md", "SHA256SUMS"], None
    text = args.text_encoder
    if text in GGUF:
        if not args.r2v:  # The reference processor includes these same files.
            yield QWEN_REPO, "qwen35-tokenizer", TOKENIZER_FILES, None
        yield "unsloth/Qwen3.5-27B-GGUF", "", [f"Qwen3.5-27B-{text.upper()}.gguf"], None
    elif text in TEXT_REPOS:
        repo = TEXT_REPOS[text]
        folder = "text_encoder" if text == "bf16" else repo.split("/")[-1]
        yield repo, folder, ["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"], None
    if args.text_only:
        return
    yield "sand-ai/MAGI-2-TurboVAED", "turbo_vae", ["*"], None
    yield "earlab/EAR_VAE", "", ["pretrained_weight/ear_vae_44k.pyt"], "ear_vae.pyt"
    if args.i2v or args.r2v:
        yield WAN
    if args.r2v and text != "bf16":
        yield QWEN_REPO, VISION_FOLDER, VISION_FILES, None


MAX_RETRIES = 20


def _transient(error):
    """Support the requests and httpx Hub clients, including wrapped Xet errors."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        name = type(error).__name__
        if status is not None:
            return status in (408, 425, 429) or 500 <= status < 600
        if isinstance(error, (PermissionError, FileNotFoundError)) or name in {
                "OfflineModeIsEnabled", "SSLError", "GatedRepoError", "RepositoryNotFoundError"}:
            return False
        if isinstance(error, (ConnectionError, TimeoutError)) or name in {
                "ConnectionError", "ConnectError", "ConnectTimeout", "ReadError", "ReadTimeout",
                "Timeout", "ChunkedEncodingError", "RemoteProtocolError", "IncompleteRead"}:
            return True
        if isinstance(error, RuntimeError):
            message = str(error).lower()
            if "cas service error" in message or "cas client error" in message:
                if re.search(r"\b4\d\d\b", message) and not re.search(r"\b(408|425|429)\b", message):
                    return False
                return not any(s in message for s in ("permission denied", "no space", "disk full",
                                                       "unauthorized", "forbidden", "os error 28", "os error 112"))
        error = error.__cause__ or error.__context__
    return False


def _retry(operation, repo, *args, **kwargs):
    # Reuse the same local_dir, file list and pinned revision on every attempt.
    for retry in range(MAX_RETRIES + 1):
        try:
            return operation(repo, *args, **kwargs)
        except Exception as exc:
            if retry == MAX_RETRIES or not _transient(exc):
                raise
            headers = getattr(getattr(exc, "response", None), "headers", {})
            wait = min(2 ** (retry + 1), 120)
            hint = headers.get("Retry-After", "")
            if hint.isdecimal():
                wait = max(wait, int(hint))
            print(f"{repo} 网络暂时不可用（{type(exc).__name__}），{wait} 秒后重试 "
                  f"{retry + 1}/{MAX_RETRIES}。按 Ctrl+C 可停止。", flush=True)
            time.sleep(wait)


def _setup_source(choice):
    """Explicit alternate sources never receive a cached or newly entered HF token."""
    if choice == "T":
        from getpass import getpass
        if not sys.stdin.isatty():
            raise SystemExit("请在交互式终端输入令牌，或提前设置 HF_TOKEN。")
        token = getpass("仅本次用于 Hugging Face 官方站的只读令牌（输入不显示） ").strip()
        return {"endpoint": "https://huggingface.co", "token": token or None}
    if choice == "M":
        from urllib.parse import urlsplit
        endpoint = input("输入可信的 HTTPS 镜像地址，镜像仅匿名下载 ").strip().rstrip("/")
        parsed = urlsplit(endpoint)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment):
            raise SystemExit("请使用不含账号、密码或参数的 HTTPS 镜像地址。")
        return {"endpoint": endpoint, "token": False}
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=VARIANTS, default="int4")
    parser.add_argument("--i2v", action="store_true", help="Also download the Wan first-frame encoder")
    parser.add_argument("--r2v", action="store_true", help="Include the Wan and Qwen vision encoders for references")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).absolute().parents[2] / "models/magi2")
    parser.add_argument("--text-encoder", type=str.lower, choices=[*TEXT_REPOS, *GGUF, "skip"], default="bf16",
                        help="Qwen3.5-27B checkpoint. Use skip to keep a local installation.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--components-only", action="store_true", help="Skip the transformer")
    scope.add_argument("--text-only", action="store_true", help="Only install the selected text encoder")
    scope.add_argument("--tokenizer-only", action="store_true", help="For a GGUF you already own")
    scope.add_argument("--r2v-only", action="store_true", help="Add reference encoders to an existing installation")
    parser.add_argument("--dry-run", action="store_true", help="Report sizes from Hub metadata without downloading weights")
    parser.add_argument("--setup", action="store_true", help="Interactive Windows setup for the bundled workflow")
    args = parser.parse_args()
    source_options = {}
    if args.setup:
        if len(sys.argv) != 2:
            parser.error("Use --setup on its own")
        print("WF-MAGI2  |  初次准备模型，已有完整模型可直接关闭窗口。")
        print("使用前请阅读随附 LICENSE 和 NOTICE。商业使用需要授权。")
        print("1  全套模型，INT4 + Q4_K_M + 参考组件，约 268 GB")
        print("2  只补参考组件，已有基础模型时使用，最多约 5 GB")
        print("可先按 T 输入本次 HF_TOKEN，或按 M 选择匿名镜像。直接输入数字沿用现有设置。")
        selection = input("输入 1 或 2 查看下载大小，直接回车退出。").strip().upper()
        if selection in ("T", "M"):
            source_options = _setup_source(selection)
            selection = input("输入 1 或 2 查看下载大小，直接回车退出。").strip()
        if selection not in ("1", "2"):
            return
        args.r2v_only = selection == "2"
        args.r2v = selection == "1"
        args.text_encoder = "q4_k_m"
    if args.text_only and args.text_encoder == "skip":
        parser.error("--text-only needs a text encoder")
    if (args.text_only or args.tokenizer_only) and args.r2v:
        parser.error("Use --r2v-only for reference encoders or omit the text-only option")
    # Configure only the standalone downloader, before the Hub/Xet import.
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if source_options:
        os.environ["HF_ENDPOINT"] = source_options["endpoint"]
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    root = args.models_dir.resolve()
    total = existing = 0
    api = HfApi(**source_options)
    plan = []
    for repo, folder, patterns, rename in components(args):
        dest = root / folder
        rev = {"revision": QWEN_REVISION} if folder in ("qwen35-tokenizer", VISION_FOLDER) else {}
        info = _retry(api.model_info, repo, files_metadata=True, **rev)
        files = {f.rfilename: f.size for f in info.siblings
                 if any(fnmatchcase(f.rfilename, p) for p in patterns)}
        if folder == VISION_FOLDER:
            if not set(VISION_FILES).issubset(files):
                raise SystemExit(f"Missing Qwen vision assets at {QWEN_REVISION}.")
            # A full BF16 installation already has the vision tower.
            full = root / "text_encoder"
            if all((full / name).is_file() and (full / name).stat().st_size == length
                   for name, length in files.items()):
                print("Using Qwen vision weights in text_encoder/")
                continue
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
        needed = []
        for name, length in files.items():
            target = dest / (rename or name)
            if target.is_file() and target.stat().st_size == length:
                existing += length
            else:
                needed.append(name)
        if needed:
            plan.append((repo, dest, needed, rename, info.sha, size))

    missing = total - existing
    disk = next(p for p in (root, *root.parents) if p.is_dir())
    free = shutil.disk_usage(disk).free
    print(f"Total {total/1e9:,.2f} GB ({total/2**30:,.2f} GiB) under {root}")
    print(f"Missing or different size: {missing/1e9:,.2f} GB. Available: {free/1e9:,.2f} GB.")
    if args.dry_run:
        print("No model files downloaded.")
        return
    if not missing:
        print("All selected files already match the expected sizes.")
        return
    if missing > free:
        raise SystemExit("Insufficient space for this download. Choose another --models-dir or a smaller format.")
    if args.setup and input("确认已阅读许可，输入 Y 开始从 Hugging Face 下载，其余键退出。").strip().upper() != "Y":
        print("已取消，没有下载模型。")
        return
    for repo, dest, patterns, rename, sha, size in plan:
        if rename:
            target = dest / rename
            if not target.is_file() or target.stat().st_size != size:
                source = _retry(hf_hub_download, repo, patterns[0], revision=sha, local_dir=dest,
                                **source_options)
                Path(source).replace(target)
        else:
            _retry(snapshot_download, repo, revision=sha, local_dir=dest, allow_patterns=patterns,
                   **source_options)
    print(f"Installed under {root}. Refresh the model list in ComfyUI.")


if __name__ == "__main__":
    main()
