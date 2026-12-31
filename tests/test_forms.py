"""The further public weights of engine/forms.py on made-up bytes, on the processor. Against the real files: forms_real.py. Run with python tests/test_forms.py."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests.fake_card  # noqa: F401
from engine import experts, forms, loader as L, one_size, pieces, settings
from engine.entropack_trunk import _rotation, rotate_int8
from tests.test_fixed_reuse import write_safetensors

HEADS, STEM, GATE = 16, "block.layers.2.mlp.moe_mlp.", "block.layers.0.attention.linear_qkv"
SN = {"tier_widths": [1024, 512], "convrot_groupsize": 256}
LM = [{**SN, "tier_bits": [[5, 4], [4, 3]], "bytes_per_expert": 819200}, {**SN, "tier_bits": [5, 4], "bytes_per_expert": 458752}]
TRELLIS = [{**SN, "L": 12, "block_size": 256, "tail_biting": True, "tier_rates_gate": [3., 2.5], "tier_rates_up": [2.5, 2.], "tier_offsets_gate": [0, 196608], "tier_offsets_up": [278528, 442368],
            "row_bytes_gate": [192, 160], "row_bytes_up": [160, 128], "bytes_per_expert": 507904},
           {**SN, "L": 12, "block_size": 256, "tail_biting": True, "tier_rates_down": [3., 2.5], "tier_offsets_down": [0, 196608], "row_bytes_down": [384, 160], "bytes_per_expert": 278528}]
SHAPES = {"weight_codebook": ("F32", [8]), "weight_codebook_e8p": ("F32", [256, 8]), "weight_codebook_qtip": ("F32", [1024, 2]), "weight_lut5": ("I8", [32]), "weight_lut3": ("I8", [8]),
          "weight_luts": ("I8", [64]), "weight_lut_v1": ("I8", [4096]), "weight_lut_v2": ("I8", [4096, 2])}


def raw(dtype, shape, seed):
    """Numbers that make sense in this type: around 1 for the scales and tables."""
    g = torch.Generator().manual_seed(seed)
    if dtype in ("U8", "I8"):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g).view({"U8": torch.uint8, "I8": torch.int8}[dtype])
    return (torch.rand(shape, generator=g) + .5).to({"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn}[dtype])


def data(t):
    return t.contiguous().view(-1).view(torch.uint8).numpy().tobytes()


class Names:
    """A file of which only names, types and shapes are asked, and its tags."""
    path = "test"

    def __init__(self):
        self.at, self.tags = {}, {}

    def tensor(self, key):
        return self.tags[key]


def model(kind):
    """The tensors of one layer in this form: name -> (type, shape, tensor)."""
    n, result = 16 * forms.EXPERTS, {}
    for down, w in enumerate(("W_gate_up", "W_down")):
        rows, width, stem = forms.ROWS[down], forms.WIDTH[down], STEM + w
        if kind == "NVFP4 parts":
            for p in range(8):
                for name, last in (("qweight", width // 2), ("scales_swizzled", width // 16)):
                    result[f"{stem}.part_{p}.{name}"] = "U8", [n // 8, rows, last], raw("U8", [n // 8, rows, last], p) & 0x77
            continue
        file = Names()
        info = {"SN-LM": LM[down], "SN-QTIP": TRELLIS[down], "INT8": {"format": "int8_tensorwise"}}.get(kind)
        if info:
            tag = torch.tensor(list(json.dumps(info).encode()), dtype=torch.uint8)
            file.tags[stem + ".comfy_quant"] = tag
            file.at[stem + ".comfy_quant"] = "U8", [len(tag)], 0, len(tag)
            result[stem + ".comfy_quant"] = "U8", [len(tag)], tag
        marks = {"BF16": {"": "BF16"}, "INT8": {".weight": "I8", ".weight_scale": "F32"}, "NVFP4": {".weight_scale_2": "F32"}, "W3A8": {".weight": "I8", ".weight_codebook": "F32"},
                 "E8P": {".weight_idx": "U8"}, "QTIP": {".weight": "U8", ".weight_codebook_qtip": "F32", ".weight_s_channel": "F16"}, "SwiGLU-535": {".weight_lut5": "I8"},
                 "SN-LM": {".weight_luts": "I8"}, "SN-QTIP": {".weight_lut_v1": "I8"}}[kind]
        file.at.update({stem + end: (dtype, [8], 0, 8) for end, dtype in marks.items()})
        form = forms._form(file, stem, down)
        assert form.kind == kind, (kind, form.kind)
        for i, (name, dtype, shape) in enumerate(form.parts):
            result[f"{stem}.{name}" if name else stem] = dtype, [n, *shape], raw(dtype, [n, *shape], i + 7)
        for name in form.tables:
            result[f"{stem}.{name}"] = *SHAPES[name], raw(*SHAPES[name], 5)
    return result


def through_the_loader(kind, folder):
    """The experts as the loader brings them are those that the file's tensors give directly."""
    path, tensors = folder / "model.safetensors", model(kind)
    write_safetensors(path, {key: (dtype, shape, data(t)) for key, (dtype, shape, t) in tensors.items()})
    assert one_size.is_one(path)
    index = pieces.read_index(path)
    assert index["source"] == forms.NAMES.get(kind, kind), index["source"]
    loader = one_size.OneSizeLoader(index, 0, device="cpu", threads=2, heads=HEADS)
    try:
        loader.start(L.Plan([index["bits"]], torch.ones(1, HEADS), torch.ones(1, 3), [index["bits"]]), 1, 0.)
        for h in range(HEADS):
            got = loader.get((2, h))["decode"]()
            if h in (0, 7, 15):
                E = forms.EXPERTS
                for down, w in enumerate(("W_gate_up", "W_down")):
                    form, stem = index["others"][h][down], STEM + w
                    if kind == "NVFP4 parts":
                        given = [tensors[f"{stem}.part_{h // 2}.{name}"][2][h % 2 * E:][:E] for name, *_ in form.parts]
                    else:
                        given = [tensors[f"{stem}.{name}" if name else stem][2][h * E:][:E] for name, *_ in form.parts]
                    codes, row = forms.DECODE[kind](form, given, [tensors[key][2] for key in form.keys], down)
                    assert codes.any() and torch.equal(forms.bank_order(codes, down), got[2 * down]) and torch.equal(row, got[2 * down + 1]), (kind, h, w)
            loader.release()
    finally:
        loader.stop()
        loader.close()


def test_every_form_through_the_loader():
    with patch.object(one_size, "LAYERS_WITH", [2]), patch.object(L, "unused_ram", return_value=0), patch.object(forms, "EXPERTS", 2):
        for kind in forms.DECODE:
            with tempfile.TemporaryDirectory() as folder:
                through_the_loader(kind, Path(folder))
                print("  ", kind)


def test_order_of_the_bank():
    given = [torch.randint(-127, 128, (2, *shape), dtype=torch.int8) for shape in ((4096, 512), (512, 2048))]
    got = experts.plain([forms.bank_order(given[0], 0), None, forms.bank_order(given[1], 1), None])
    assert all(torch.equal(a, b) for a, b in zip(got, given))


def test_three_bits_as_four():
    """What the card's 4-bit decoder gets is what the slow way reads."""
    codes, rel, table = raw("I8", (1, 512, 192), 1), raw("F8_E4M3", (1, 512, 32), 2), torch.linspace(-120, 120, 8)
    want, _ = forms._w3(None, [codes, rel, None], [table], 0)
    assert torch.equal(one_size.int8(forms.four_bits(codes)[0], rel[0], torch.cat((table, table))), want[0])


def test_closed_paths():
    """Against walking along the path, symbol by symbol."""
    tables = raw("I8", (4096,), 1), raw("I8", (4096, 2), 2)
    for rate in (1.5, 2., 2.5, 3., 3.5):
        block = raw("U8", (int(32 * rate),), 3)
        bits = [int(b) >> i & 1 for b in block for i in range(8)]
        k, two = (int(2 * rate), 1) if rate % 1 else (int(rate), 0)
        state, want = sum(b << i for i, b in enumerate(bits[-12:])), []
        for t in range(0, len(bits), k):
            state = state >> k | sum(b << i for i, b in enumerate(bits[t:t + k])) << 12 - k
            want.append(tables[two][state].view(-1))
        assert torch.equal(forms._circle(block[None], rate, tables)[0], torch.cat(want)), rate


def test_trunk():
    w = torch.randn(256, 512)
    w[:, 0] *= 20
    turn = lambda m: (m.reshape(-1, 256) @ _rotation(torch.device("cpu"))).view(256, 512)
    codes, scale = rotate_int8(w)
    packed, rel = raw("U8", (256, 256), 1), raw("F8_E4M3", (256, 32), 2)
    cases = {
        "BF16": {"weight": ("BF16", w.bfloat16())},
        "INT8": {"weight": ("I8", codes), "weight_scale": ("F32", scale[:, None]), "comfy_quant": ("U8", torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8))},
        "NVFP4": {"weight": ("U8", packed), "weight_scale": ("F8_E4M3", rel), "weight_scale_2": ("F32", torch.tensor(.5))},
        "W3A8": {"weight": ("I8", raw("I8", (256, 192), 3)), "weight_s_rel": ("F8_E4M3", rel), "weight_s_channel": ("F32", scale), "weight_codebook": ("F32", torch.linspace(-100, 100, 8))}}
    want = {"BF16": turn(w), "INT8": turn(w), "NVFP4": turn(forms.nvfp4(packed[None], rel.view(torch.uint8)[None], .5)[0])}
    with tempfile.TemporaryDirectory() as folder:
        for kind, parts in cases.items():
            path = Path(folder) / f"{kind}.safetensors"
            write_safetensors(path, {STEM + "W_gate_up.weight_scale_2": ("F32", [1], bytes(4)), **{f"{GATE}.{name}": (dtype, list(t.shape), data(t)) for name, (dtype, t) in parts.items()}})
            trunk = settings.check_trunk(path)
            got, row = trunk.tensor(GATE + ".weight"), trunk.tensor(GATE + ".weight_scale")
            assert set(trunk.at) == {GATE + ".weight", GATE + ".weight_scale"} and trunk.at[GATE + ".weight"][:2] == ("I8", [256, 512]), (kind, trunk.at)
            assert got.shape == (256, 512) and got.dtype == torch.int8 and row.shape == (256,), kind
            if kind in want:
                assert (got * row[:, None] - want[kind]).abs().max() < .02 * want[kind].abs().max(), kind
            else:
                assert torch.equal(row, scale) and got.unique().numel() > 8, kind


def test_the_older_model_is_named():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "magi2_preview_nvfp4_comfy.safetensors"
        write_safetensors(path, {STEM + "W_gate": ("U8", [16], bytes(16))})
        assert not one_size.is_one(path)
        try:
            pieces.read_index(path)
        except ValueError as e:
            assert "MAGI-2-preview" in str(e)
        else:
            raise AssertionError("it was taken for MAGI-2")


if __name__ == "__main__":
    torch.set_num_threads(4)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(name)
