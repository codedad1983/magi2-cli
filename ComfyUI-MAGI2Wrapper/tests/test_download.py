"""No-network checks for the MAGI-2 installer."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import download


def metadata(self, repo, **kwargs):
    names = {
        "Qwen/Qwen3.5-27B": ["model.safetensors-00001-of-00011.safetensors", "README.md", *download.VISION_FILES],
        "unsloth/Qwen3.5-27B-GGUF": ["Qwen3.5-27B-Q4_K_M.gguf"],
        "sand-ai/MAGI-2-TurboVAED": ["model.safetensors"],
        "earlab/EAR_VAE": ["pretrained_weight/ear_vae_44k.pyt", "ignore.pyt"],
        "Wan-AI/Wan2.2-TI2V-5B": ["Wan2.2_VAE.pth", "ignore.pth"],
    }.get(repo, ["audio_latent_stats.safetensors", "model.safetensors.index.json"] +
          [f"model-{i:05d}-of-00041.safetensors" for i in range(1, 42)])
    return SimpleNamespace(sha="commit", siblings=[SimpleNamespace(rfilename=k, size=10**9) for k in names])


class DownloadTests(unittest.TestCase):
    def test_metadata_only(self):
        with (TemporaryDirectory() as tmp, patch.object(download.HfApi, "model_info", metadata),
              patch.object(download, "hf_hub_download") as single,
              patch.object(download, "snapshot_download") as snapshot):
            dest = Path(tmp) / "models"
            for fmt in download.VARIANTS:
                args = ["download.py", "--models-dir", str(dest), "--format", fmt, "--dry-run", "--i2v"]
                with patch("sys.argv", args), redirect_stdout(StringIO()) as out:
                    download.main()
                self.assertIn(f"Total {47 + len(download.VISION_FILES)}.00 GB", out.getvalue())
                self.assertFalse(dest.exists())
            snapshot.assert_not_called()
            single.assert_not_called()

    def test_reference_downloads(self):
        with (TemporaryDirectory() as tmp, patch.object(download.HfApi, "model_info", metadata),
              patch.object(download, "hf_hub_download") as single,
              patch.object(download, "snapshot_download") as snapshot):
            root = Path(tmp)
            for options, parts in (
                (["--r2v-only"], ("Wan-AI/Wan2.2-TI2V-5B", download.QWEN_REPO)),
                (["--components-only", "--text-encoder", "q4_k_m", "--r2v"],
                 ("unsloth/Qwen3.5-27B-GGUF", "sand-ai/MAGI-2-TurboVAED", "earlab/EAR_VAE",
                  "Wan-AI/Wan2.2-TI2V-5B", download.QWEN_REPO)),
                (["--components-only", "--r2v"], (download.QWEN_REPO, "sand-ai/MAGI-2-TurboVAED",
                                                   "earlab/EAR_VAE", "Wan-AI/Wan2.2-TI2V-5B")),
            ):
                argv = ["download.py", "--models-dir", str(root), "--dry-run", *options]
                with patch("sys.argv", argv), redirect_stdout(StringIO()) as out:
                    download.main()
                lines = [line.split()[0] for line in out.getvalue().splitlines() if "/" in line.split()[0]]
                self.assertEqual(lines, list(parts))
            single.assert_not_called()
            snapshot.assert_not_called()

            argv = ["download.py", "--models-dir", str(root), "--r2v-only"]
            with (patch("sys.argv", argv), redirect_stdout(StringIO()),
                  patch("download.shutil.disk_usage", return_value=SimpleNamespace(free=100 * 10**9))):
                download.main()
                calls = snapshot.call_args_list
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0].kwargs["allow_patterns"], ["Wan2.2_VAE.pth"])
                self.assertEqual(calls[1].kwargs["local_dir"], root.resolve() / download.VISION_FOLDER)
                allowed = calls[1].kwargs["allow_patterns"]
                self.assertEqual([p for p in allowed if p.endswith(".safetensors")],
                                 ["model.safetensors-00011-of-00011.safetensors"])
                self.assertIn("video_preprocessor_config.json", allowed)

    def test_incomplete(self):
        with patch.object(download.HfApi, "model_info", return_value=SimpleNamespace(siblings=[])), \
                patch("sys.argv", ["download.py"]):
            with self.assertRaisesRegex(SystemExit, "incomplete"):
                download.main()

    def test_help_highlights_ldlq258_and_sizes(self):
        with patch("sys.argv", ["download.py", "--help"]), redirect_stdout(StringIO()) as out:
            with self.assertRaises(SystemExit) as exc:
                download.main()
        self.assertEqual(exc.exception.code, 0)
        text = out.getvalue()
        self.assertIn("ldlq258", text)
        self.assertIn("144.8 GiB", text)
        self.assertIn("swiglu535", text)
        self.assertIn("256.8 GiB", text)
        self.assertIn("qtip282", text)
        self.assertIn("177.2 GiB", text)
