#!/usr/bin/env python3
"""Safe optional installer for EntroPack runtime dependencies (never modifies torch).

Automatically detects the active PyTorch CUDA major version (12.x vs 13.x),
installs ``numpy``, ``dahuffman``, and the matching ``cupy-cuda*`` package,
then installs ``entropack`` with ``--no-deps`` so PyTorch is never upgraded or
downgraded.

Usage:
    python install_entropack.py            # install into the active Python/venv
    python install_entropack.py --dry-run  # print exact commands without running
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def detect_packages() -> tuple[str | None, str | None, list[list[str]]]:
    """Return ``(torch_version, cuda_version, pip_commands)`` for this Python env."""
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in this Python environment. "
            "Run this script using your ComfyUI Python executable."
        ) from exc

    torch_ver = str(torch.__version__)
    cuda_ver = torch.version.cuda
    if not cuda_ver:
        raise RuntimeError(
            f"PyTorch {torch_ver} has no CUDA support (torch.version.cuda is None). "
            "EntroPack GPU decoding requires a CUDA-enabled PyTorch build."
        )

    major = int(str(cuda_ver).split(".", 1)[0])
    if major >= 13:
        cupy_pkg = "cupy-cuda13x>=14"
    elif major == 12:
        # Pin <14 to avoid cudaMemAdvise ABI mismatch when cuda-bindings>=13 is present.
        cupy_pkg = "cupy-cuda12x<14"
    else:
        raise RuntimeError(
            f"Unsupported CUDA version {cuda_ver} (PyTorch {torch_ver}). "
            "EntroPack requires CUDA 12.x or 13.x."
        )

    py = sys.executable
    cmds = [
        [py, "-m", "pip", "install", "numpy>=1.23", "dahuffman>=0.4", cupy_pkg],
        [py, "-m", "pip", "install", "--no-deps", "entropack"],
    ]
    return torch_ver, str(cuda_ver), cmds


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely install optional EntroPack deps without touching torch.")
    parser.add_argument("--dry-run", action="store_true", help="Show the exact pip commands without installing.")
    args = parser.parse_args()

    torch_ver, cuda_ver, cmds = detect_packages()
    print(f"[EntroPack-Install] Python: {sys.executable}")
    print(f"[EntroPack-Install] Detected PyTorch {torch_ver} (CUDA {cuda_ver}) — torch will NOT be modified.")
    for cmd in cmds:
        print("  +", " ".join(cmd))

    if args.dry_run:
        print("[EntroPack-Install] Dry run complete (nothing installed).")
        return

    for cmd in cmds:
        subprocess.run(cmd, check=True)

    # Verify torch stayed untouched and entropack + cupy import cleanly
    verify = (
        "import torch, cupy, dahuffman, entropack; "
        f"assert torch.__version__ == {torch_ver!r}, f'torch changed: {{torch.__version__}}'; "
        "print(f'OK: torch={torch.__version__} cupy={cupy.__version__} entropack={entropack.__version__}')"
    )
    subprocess.run([sys.executable, "-c", verify], check=True)
    print("[EntroPack-Install] Done! Restart ComfyUI to use EntroPack models.")


if __name__ == "__main__":
    main()
