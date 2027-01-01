"""Asset discovery, actual directory layout and the missing-file manifest."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cli_alisson import (  # noqa: E402
    QWEN_TOKENIZER_FILES, TURBO_VAED_FILES, check_assets, discover_loras, manifest_dict,
)


def _touch(p: Path, text: str = "x") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class AssetTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory(dir=str(Path(__file__).resolve().parent))
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def _add_core(self):
        # Matches the layout now present in models/magi-2.
        _touch(self.root / "magi2_qtip_2bit.safetensors")
        _touch(self.root / "qwen3.5_27b_int8_convrot.safetensors")
        _touch(self.root / "wan2.2_vae.safetensors")
        _touch(self.root / "ear_vae" / "ear_vae_44k.pyt")
        _touch(self.root / "audio_latent_stats.safetensors")
        _touch(self.root / "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors")

    def test_missing_manifest_lists_tokenizer_and_turbo_vaed_in_new_targets(self):
        self._add_core()
        chk = check_assets(self.root)
        self.assertFalse(chk.ok)
        ids = {m.id for m in chk.missing}
        self.assertEqual(ids, {"qwen3.5-27b-tokenizer", "turbo-vaed"})
        tokenizer = next(m for m in chk.missing if m.id == "qwen3.5-27b-tokenizer")
        self.assertEqual(set(tokenizer.files), set(QWEN_TOKENIZER_FILES))
        self.assertEqual(tokenizer.approx_bytes, sum(QWEN_TOKENIZER_FILES.values()))
        self.assertTrue(tokenizer.target_dir.endswith("qwen_tokenizer"))
        turbo = next(m for m in chk.missing if m.id == "turbo-vaed")
        self.assertEqual(set(turbo.files), set(TURBO_VAED_FILES))
        self.assertEqual(turbo.approx_bytes, 428501876)
        self.assertTrue(turbo.target_dir.endswith("turbo_vae"))

        manifest = manifest_dict(chk)
        self.assertFalse(manifest["ready_to_generate"])
        self.assertEqual(len(manifest["missing"]), 2)
        first = manifest["missing"][0]
        self.assertTrue(first["files"][0]["url_hf_mirror"].startswith("https://hf-mirror.com/Qwen/Qwen3.5-27B/resolve/main/"))
        self.assertEqual(first["one_click"], "./python/python.exe tools/download_missing.py --only qwen3.5-27b-tokenizer")
        self.assertEqual([Path(x).name for x in manifest["optional_loras"]], ["magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"])

    def test_partial_tokenizer_reports_only_absent_files(self):
        self._add_core()
        tok = self.root / "qwen_tokenizer"
        for name in QWEN_TOKENIZER_FILES:
            _touch(tok / name)
        (tok / "vocab.json").unlink()
        chk = check_assets(self.root)
        tokenizer = next(m for m in chk.missing if m.id == "qwen3.5-27b-tokenizer")
        self.assertEqual(tokenizer.files, ("vocab.json",))
        self.assertEqual(tokenizer.approx_bytes, QWEN_TOKENIZER_FILES["vocab.json"])

    def test_ready_when_all_files_exist(self):
        self._add_core()
        for name in QWEN_TOKENIZER_FILES:
            _touch(self.root / "qwen_tokenizer" / name)
        for name in TURBO_VAED_FILES:
            _touch(self.root / "turbo_vae" / name)
        chk = check_assets(self.root)
        self.assertTrue(chk.ok, chk.missing)
        self.assertEqual(chk.paths.qwen_tokenizer, (self.root / "qwen_tokenizer").resolve())
        self.assertEqual(chk.paths.turbo_vae, (self.root / "turbo_vae").resolve())
        self.assertEqual(chk.paths.ear_vae, (self.root / "ear_vae" / "ear_vae_44k.pyt").resolve())
        self.assertEqual(chk.loras, [(self.root / "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors").resolve()])
        manifest = manifest_dict(chk)
        self.assertTrue(manifest["ready_to_generate"])
        self.assertEqual(manifest["missing"], [])

    def test_alternate_legacy_layouts_are_still_found(self):
        self._add_core()
        for name in QWEN_TOKENIZER_FILES:
            _touch(self.root / "Qwen3.5-27B" / name)
        # Move audio weights into the upstream release directory layout.
        (self.root / "ear_vae" / "ear_vae_44k.pyt").unlink()
        _touch(self.root / "pretrained_weight" / "ear_vae_44k.pyt")
        for name in TURBO_VAED_FILES:
            _touch(self.root / "vae" / "turbo_vae" / name)
        (self.root / "turbo_vae").mkdir(exist_ok=True)
        (self.root / "turbo_vae" / "config.json").write_text("stale", encoding="utf-8")  # incomplete -> fallback
        chk = check_assets(self.root)
        self.assertTrue(chk.ok, chk.missing)
        self.assertEqual(chk.paths.qwen_tokenizer, (self.root / "Qwen3.5-27B").resolve())
        self.assertEqual(chk.paths.ear_vae, (self.root / "pretrained_weight" / "ear_vae_44k.pyt").resolve())
        self.assertEqual(chk.paths.turbo_vae, (self.root / "vae" / "turbo_vae").resolve())

    def test_lora_discovery_ignores_base_weights(self):
        self._add_core()
        (self.root / "style.safetensors").write_bytes(b"x")
        _touch(self.root / "loras" / "extra.safetensors")
        names = sorted(p.name for p in discover_loras(self.root))
        self.assertEqual(names, ["extra.safetensors", "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors", "style.safetensors"])

    def test_check_does_not_create_files(self):
        missing_root = self.root / "does-not-exist"
        chk = check_assets(missing_root)
        self.assertFalse(chk.ok)
        self.assertFalse(missing_root.exists())

    def test_real_model_directory_is_complete(self):
        real = ROOT / "models" / "magi-2"
        if not (real / "magi2_qtip_2bit.safetensors").is_file():
            self.skipTest("real model directory not present")
        chk = check_assets(real)
        self.assertTrue(chk.ok, [m.id for m in chk.missing])
        self.assertTrue(chk.paths.qwen_tokenizer.name == "qwen_tokenizer" or chk.paths.qwen_tokenizer.is_dir())
        self.assertTrue(chk.paths.turbo_vae.is_dir())
        self.assertTrue(chk.paths.ear_vae.is_file())
        self.assertTrue(any("dmd2" in p.name.lower() for p in chk.loras), chk.loras)


if __name__ == "__main__":
    unittest.main()
