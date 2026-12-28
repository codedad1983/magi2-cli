"""Model discovery, offline tokenizers and workflow preflight."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import encoders


def folder(path, method=None, width=5120):
    path.mkdir(parents=True, exist_ok=True)
    data = {"text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "hidden_size": width}}
    if method:
        data["quantization_config"] = {"quant_method": method}
    for name in encoders.TOKENIZER_FILES:
        (path / name).write_text(json.dumps(data))
    (path / "model.safetensors").touch()
    return path


class EncoderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shared = self.root / "text_encoders"
        self.magi = self.root / "magi2"
        self.shared.mkdir()
        self.magi.mkdir()
        pkg = "_magi2_test"
        spec = importlib.util.spec_from_file_location(pkg, Path(__file__).resolve().parents[1] / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        paths = SimpleNamespace(models_dir=str(self.root), get_folder_paths=lambda key: [])
        mods = patch.dict(sys.modules, {pkg: module, "folder_paths": paths})
        mods.start()
        self.addCleanup(mods.stop)
        spec.loader.exec_module(module)
        self.nodes = module.nodes

    def test_auto_and_legacy(self):
        self.assertIn("Install Qwen3.5", self.nodes.MAGI2TextEncode.VALIDATE_INPUTS("auto"))
        raw = folder(self.magi / "text_encoder")
        (raw / "model.safetensors").unlink()
        folder(self.shared / "9B", width=4096)
        folder(self.shared / "unknown", method="unsupported")
        gguf = self.shared / "Qwen3.5-27B-Q4_K_M.gguf"
        gguf.write_bytes(b"GGUF")
        (self.shared / "Qwen3.5-27B-mmproj.gguf").touch()
        self.assertEqual(self.nodes._models("text_encoder"), {gguf.name: gguf})
        for choice in ["auto", "text_encoder", gguf.name]:
            self.assertEqual(self.nodes._path("text_encoder", choice), gguf)
        self.assertEqual(encoders.tokenizer_directory(gguf, [self.magi]), raw)
        (raw / "model.safetensors").touch()
        self.assertEqual(self.nodes._path("text_encoder", "auto"), raw)
        self.assertEqual(self.nodes._path("text_encoder", gguf.name), gguf)

    def test_shards_and_quant_config(self):
        for kind in ("awq", "gptq", "fp8"):
            path = folder(self.magi / kind, kind)
            self.assertEqual(encoders.config_for(path)["quant_method"], kind)
            self.assertIs(self.nodes.MAGI2TextEncode.VALIDATE_INPUTS(kind), True)
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"layer": "lost.safetensors"}}))
            self.assertIn("lost.safetensors", self.nodes.MAGI2TextEncode.VALIDATE_INPUTS(kind))

    def test_early_errors(self):
        sampler = self.nodes.MAGI2Sampler
        self.assertIs(sampler.VALIDATE_INPUTS(640, 352, 12.5), True)
        self.assertIn("height", sampler.VALIDATE_INPUTS(640, 360, 12.5))
        self.assertIn("fps", sampler.VALIDATE_INPUTS(640, 352, 24))
        self.assertIn("video_decoder", self.nodes.MAGI2Decode.VALIDATE_INPUTS("missing", "missing", 512))
        self.assertIn("multiple", self.nodes.MAGI2Decode.VALIDATE_INPUTS(tile_size=37))
        self.assertIn("not found", self.nodes.MAGI2ModelLoader.VALIDATE_INPUTS("../../etc/passwd"))
