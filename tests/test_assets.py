"""Asset discovery and actual directory layout used by the generate command."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import assets  # noqa: E402
import cli_alisson  # noqa: E402
import cli_atomic  # noqa: E402
import cli_feihou  # noqa: E402
import cli_mamad  # noqa: E402
import assets  # noqa: E402
import cli_alisson  # noqa: E402
import cli_atomic  # noqa: E402
import cli_feihou  # noqa: E402
import cli_mamad  # noqa: E402
from cli_alisson import (  # noqa: E402
    QWEN_TOKENIZER_FILES, TURBO_VAED_FILES, check_assets, discover_loras,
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

    def test_incomplete_when_tokenizer_and_turbo_vaed_absent(self):
        self._add_core()
        chk = check_assets(self.root)
        self.assertFalse(chk.ok)
        self.assertIsNone(chk.paths.qwen_tokenizer)
        self.assertIsNone(chk.paths.turbo_vae)

    def test_partial_tokenizer_is_not_resolved(self):
        self._add_core()
        tok = self.root / "qwen_tokenizer"
        for name in QWEN_TOKENIZER_FILES:
            _touch(tok / name)
        (tok / "vocab.json").unlink()
        chk = check_assets(self.root)
        self.assertFalse(chk.ok)
        self.assertIsNone(chk.paths.qwen_tokenizer)

    def test_ready_when_all_files_exist(self):
        self._add_core()
        for name in QWEN_TOKENIZER_FILES:
            _touch(self.root / "qwen_tokenizer" / name)
        for name in TURBO_VAED_FILES:
            _touch(self.root / "turbo_vae" / name)
        chk = check_assets(self.root)
        self.assertTrue(chk.ok)
        self.assertEqual(chk.paths.qwen_tokenizer, (self.root / "qwen_tokenizer").resolve())
        self.assertEqual(chk.paths.turbo_vae, (self.root / "turbo_vae").resolve())
        self.assertEqual(chk.paths.ear_vae, (self.root / "ear_vae" / "ear_vae_44k.pyt").resolve())
        self.assertEqual(chk.loras, [(self.root / "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors").resolve()])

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
        self.assertTrue(chk.ok)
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
        self.assertTrue(chk.ok)
        self.assertTrue(chk.paths.qwen_tokenizer.name == "qwen_tokenizer" or chk.paths.qwen_tokenizer.is_dir())
        self.assertTrue(chk.paths.turbo_vae.is_dir())
        self.assertTrue(chk.paths.ear_vae.is_file())
        self.assertTrue(any("dmd2" in p.name.lower() for p in chk.loras), chk.loras)

    def test_shared_assets_module_feeds_every_cli(self):
        ad = assets.asset_defaults()
        self.assertEqual(cli_atomic.DEFAULTS["main_model"], ad["main_model"])
        self.assertEqual(cli_atomic.DEFAULTS["tokenizer"], ad["tokenizer"])
        self.assertEqual(cli_feihou.DEFAULTS["wan_vae"], ad["wan_vae"])
        self.assertEqual(cli_mamad.DEFAULTS["ear_vae"], ad["ear_vae"])
        self.assertIs(cli_alisson.check_assets, assets.check_assets)
        self.assertIs(cli_alisson.discover_loras, assets.discover_loras)

    def test_shared_assets_module_feeds_every_cli(self):
        ad = assets.asset_defaults()
        self.assertEqual(cli_atomic.DEFAULTS["main_model"], ad["main_model"])
        self.assertEqual(cli_atomic.DEFAULTS["tokenizer"], ad["tokenizer"])
        self.assertEqual(cli_feihou.DEFAULTS["wan_vae"], ad["wan_vae"])
        self.assertEqual(cli_mamad.DEFAULTS["ear_vae"], ad["ear_vae"])
        self.assertIs(cli_alisson.check_assets, assets.check_assets)
        self.assertIs(cli_alisson.discover_loras, assets.discover_loras)


if __name__ == "__main__":
    unittest.main()
