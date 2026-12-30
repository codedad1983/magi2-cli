"""Synthetic ConvRot format and trunk checks. Run with python tests/test_convrot.py."""
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine import files, one_size, settings


GATE = "block.layers.2.mlp.moe_mlp.W_gate_up"
DOWN = "block.layers.2.mlp.moe_mlp.W_down"
TRUNK = "block.layers.0.attention.linear_qkv"
TAG = b'{"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256}'


def marker(data=TAG, dtype="U8", shape=None):
    return dtype, (len(data),) if shape is None else shape, data


def matrix(name, shape, packed=None, scales=None):
    return {
        name + ".weight": ("I8", shape, bytes(math.prod(shape)) if packed is None else packed),
        name + ".weight_scale": ("F32", shape[:-1], bytes(4 * math.prod(shape[:-1])) if scales is None else scales),
        name + ".comfy_quant": marker(),
    }


def write(path, tensors):
    """Use raw bytes so tests can also describe deliberately invalid tensor headers."""
    header, offset = {}, 0
    for key, (dtype, shape, data) in tensors.items():
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + len(data)])
        offset += len(data)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for _, _, data in tensors.values():
            f.write(data)
    return path


class ConvRot(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_signed_nibbles(self):
        # All byte patterns, followed by a distinct value in the next row chunk.
        values = list(range(256)) * 16 + [0x8F]
        packed = torch.tensor(values, dtype=torch.uint8).unsqueeze(1)
        expected = []
        for byte in values:
            high, low = divmod(byte, 16)
            expected.append([(low + 8) % 16 - 8, (high + 8) % 16 - 8])
        expected = torch.tensor(expected, dtype=torch.int8)
        for raw in (packed, packed.view(torch.int8)):
            torch.testing.assert_close(one_size.signed_int4(raw), expected, rtol=0, atol=0)

    def test_trunk_exposes_unpacked_weights_and_original_scales(self):
        packed = b"\x78\x8f" * 64 + b"\x10\xfe" * 64
        tensors = {GATE + ".comfy_quant": marker(), **matrix(TRUNK, (2, 128), packed, struct.pack("<2f", 0.25, 0.75))}
        path = write(self.folder / "trunk.safetensors", tensors)
        trunk = settings.check_trunk(path)
        weight, scale = TRUNK + ".weight", TRUNK + ".weight_scale"
        self.assertEqual(set(trunk.at), {weight, scale})
        self.assertEqual(trunk.at[weight][:2], ("I8", [2, 256]))
        self.assertEqual(trunk.at[weight][3], 512)
        expected = torch.tensor([[-8, 7, -1, -8] * 64, [0, 1, -2, -1] * 64], dtype=torch.int8)
        torch.testing.assert_close(trunk.tensor(weight), expected, rtol=0, atol=0)
        torch.testing.assert_close(trunk.tensor(scale), torch.tensor([0.25, 0.75]), rtol=0, atol=0)

    def test_recognizes_only_the_convrot_tag(self):
        tag_key = GATE + ".comfy_quant"
        tensors = matrix(GATE, (1, 1, 128))
        path = self.folder / "experts.safetensors"
        path.write_bytes(b"bad")
        self.assertFalse(one_size.is_one(path))
        self.assertTrue(one_size.is_one(write(path, tensors)))
        tag = tensors.pop(tag_key)
        self.assertFalse(one_size.is_one(write(path, {**tensors, GATE + ".quant": tag})))
        tags = {
            "other format": marker(b'{"format":"int8"}'),
            "rotation disabled": marker(b'{"format":"convrot_w4a4","convrot":false}'),
            "rotation width": marker(b'{"format":"convrot_w4a4","convrot_groupsize":128}'),
            "malformed JSON": marker(b"{"),
            "JSON array": marker(b"[]"),
            "signed dtype": marker(dtype="I8"),
            "null shape": ("U8", None, TAG),
            "wrong rank": marker(shape=(1, len(TAG))),
            "wrong length": marker(shape=(len(TAG) - 1,)),
        }
        for reason, tag in tags.items():
            with self.subTest(reason=reason):
                self.assertFalse(one_size.is_one(write(path, {**tensors, tag_key: tag})))

    def test_trunk_rejects_invalid_weight_and_scale_entries(self):
        tensors = {GATE + ".comfy_quant": marker(), **matrix(TRUNK, (2, 128))}
        weight, scale = TRUNK + ".weight", TRUNK + ".weight_scale"
        invalid = {
            "unsigned weights": (weight, ("U8", (2, 128), bytes(256))),
            "missing dimensions": (weight, ("I8", None, bytes(256))),
            "wrong dimension type": (weight, ("I8", ("2", 128), bytes(256))),
            "null scale shape": (scale, ("F32", None, bytes(8))),
            "unaligned packed width": (weight, ("I8", (2, 192), bytes(384))),
            "wrong weight byte count": (weight, ("I8", (2, 128), bytes(255))),
            "non-FP32 scales": (scale, ("F16", (2,), bytes(4))),
            "scale needs one entry per row": (scale, ("F32", (2, 1), bytes(8))),
            "wrong scale byte count": (scale, ("F32", (2,), bytes(4))),
        }
        for reason, (key, tensor) in invalid.items():
            with self.subTest(reason=reason):
                path = write(self.folder / "trunk.safetensors", {**tensors, key: tensor})
                with self.assertRaisesRegex(settings.SetupError, "needs INT4 ConvRot weights"):
                    settings.check_trunk(path)

    def test_codebook_gate_still_checks_the_last_sixth(self):
        # A codebook stores the same unused rows as 0x33. A zero page there
        # means an interrupted download, even though its dtype is I8 too.
        gate = "block.layers.39.mlp.gate_up_proj"
        with patch.multiple(files, LARGE=768, SAMPLE=128, SAMPLES=6):
            for tail in (b"\x33", b"\x00"):
                tensors = {
                    GATE + ".weight_s_rel": ("U8", (1,), b"\x01"),
                    gate + ".weight": ("I8", (6, 128), b"\x59" * 640 + tail * 128),
                    gate + ".weight_s_rel": ("U8", (6, 16), b"\x01" * 96),
                    gate + ".weight_codebook": ("F32", (16,), bytes(64)),
                    gate + ".weight_s_channel": ("F32", (6,), bytes(24)),
                }
                path = write(self.folder / f"codebook-{tail.hex()}.safetensors", tensors)
                if tail == b"\x33":
                    self.assertIn(gate, settings.check_trunk(path).quantised)
                else:
                    with self.assertRaisesRegex(settings.SetupError, "has empty parts:.*layer 39, weight"):
                        settings.check_trunk(path)

    def test_only_the_last_sixth_of_the_final_gate_may_be_empty(self):
        final_gate = "block.layers.39.mlp.gate_up_proj"
        width = 128
        cases = (
            ("text padding", final_gate, 5, None),
            ("damaged final gate", final_gate, 4, 39),
            ("damaged earlier gate", "block.layers.38.mlp.gate_up_proj", 5, 38),
        )
        # Exercise the real completeness scan with one packed row per sample.
        with patch.multiple(files, LARGE=width, SAMPLE=width, SAMPLES=6):
            for i, (reason, stem, active_rows, damaged_layer) in enumerate(cases):
                with self.subTest(reason=reason):
                    packed = b"\x78" * (active_rows * width) + bytes((6 - active_rows) * width)
                    tensors = {GATE + ".comfy_quant": marker(), **matrix(stem, (6, width), packed)}
                    path = write(self.folder / f"gate-{i}.safetensors", tensors)
                    if damaged_layer is None:
                        unpacked = settings.check_trunk(path).tensor(stem + ".weight")
                        self.assertEqual(unpacked.shape, (6, 2 * width))
                        self.assertEqual(torch.count_nonzero(unpacked[-1]).item(), 0)
                    else:
                        with self.assertRaisesRegex(settings.SetupError, f"has empty parts:.*layer {damaged_layer}, weight"):
                            settings.check_trunk(path)

    def test_expert_index_validates_both_matrices(self):
        path = self.folder / "experts.safetensors"
        tensors = {**matrix(GATE, (4096, 2, 256)), **matrix(DOWN, (4096, 1, 1024))}
        # Retain all heads and both packed widths in a single layer with fewer rows.
        with patch.multiple(one_size, LAYERS_WITH=range(2, 3), MATRICES=(("W_gate_up", 2, 512), ("W_down", 1, 2048))):
            index = settings.check_experts(write(path, tensors))
            self.assertEqual(index["bits"], 4.0)
            self.assertEqual(index["forms"], [[(4.0, 512, None), (4.0, 2048, None)]] * 16)
            self.assertEqual(
                [piece[-1] for piece in index["segments"][-1]],
                [256 * 2 * 256, 256 * 2 * 4, 256 * 1024, 256 * 4],
            )
            for missing in (".comfy_quant", ".weight_scale"):
                with self.subTest(missing=missing):
                    broken = {key: value for key, value in tensors.items() if key != DOWN + missing}
                    with self.assertRaisesRegex(settings.SetupError, "W_down needs INT4 ConvRot weights"):
                        settings.check_experts(write(path, broken))
            _, _, data = tensors[DOWN + ".weight"]
            wrong_shape = {**tensors, DOWN + ".weight": ("I8", (4096, 2, 512), data)}
            with self.assertRaisesRegex(settings.SetupError, "W_down needs INT4 ConvRot weights"):
                settings.check_experts(write(path, wrong_shape))


if __name__ == "__main__":
    unittest.main()
