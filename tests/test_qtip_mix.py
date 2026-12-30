"""Fixed-rate and mixed QTIP. Only tensor shapes, no model files or GPU."""
import gc
import math
import sys
import weakref
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine import estimate, one_size as O, qtip


def layout(rates):
    at, pos = {}, 1512
    for layer, rate in zip(O.LAYERS_WITH, rates):
        for matrix, rows, width in O.MATRICES:
            for name, kind, shape, item in (
                ("weight", "U8", (4096, rows, int(width * rate / 8)), 1),
                ("weight_s_rel", "F8_E4M3", (4096, rows, width // 64), 1),
                ("weight_s_channel", "F32", (4096, rows), 4),
                ("weight_codebook_qtip", "F32", (1024, 2), 4),
            ):
                size = math.prod(shape) * item
                at[O._name(layer, matrix, name)] = kind, shape, pos, size
                pos += size
    return at


def read(at):
    with patch.object(O, "Files") as files:
        files.return_value.at = at
        files.return_value.parts = []
        return O.read_index("fixture")


def rejected(at, message):
    try:
        read(at)
    except ValueError as e:
        assert message.lower() in str(e).lower(), e
    else:
        raise AssertionError("bad layer accepted")


mix = [2]*3 + [1.5]*30 + [2]*3
for rates, preset in [(mix, "qtip15"), ([2]*36, "qtip")]:
    index = read(layout(rates))
    spec = estimate.ONE[preset]
    assert [f[0][0] for f in index["forms"]] == [rate for rate in rates for _ in range(16)]
    assert index["bits"] == spec["bits"] and index["slot"] == spec["slot"]
    assert abs(index["gb"] - spec["gb"]) < .005
    card = torch.empty(index["slot"], dtype=torch.uint8, device="meta")
    tables = torch.empty(2 * O.TABLE, dtype=torch.uint8, device="meta")
    for head in [0, 47, 48, 527, 528, 575]:
        with patch.object(qtip, "decode_qtip") as decode:
            O.decode(card, 0, index["segments"][head], index["forms"][head], tables)
            rate = rates[head // 16]
            assert decode.call_args.kwargs == {"rate": rate}
            for data, (_, rows, width) in zip(decode.call_args.args, O.MATRICES):
                assert data[0].shape == (256, rows, int(width * rate / 8))
                assert data[1].shape == (256, rows, width // 64)
                assert data[2].shape == (256, rows) and data[3].shape == (1024, 2)

bad = layout(mix)
key = O._name(5, "W_down", "weight")
bad[key] = layout([2]*36)[key]
rejected(bad, "layer 5")
for dtype, delta in [("F32", 0), ("U8", -256)]:
    bad = layout(mix)
    _, shape, offset, size = bad[key]
    bad[key] = dtype, shape, offset, size + delta
    rejected(bad, "layer 5")
for bad_part in ("weight_codebook_qtip", "weight_s_rel", "weight_s_channel"):
    bad = layout(mix)
    del bad[O._name(34, "W_gate_up", bad_part)]
    rejected(bad, "layer 34")
# When the loader stops, the card's memory is free at once: Small Steps then starts it again with the same share.
gc.disable()
loader, data = O.OneSizeLoader.__new__(O.OneSizeLoader), torch.empty(1)
loader.regions, loader.held, loader.index = {}, 0, index
with patch.object(O.Loader, "get", lambda self, key, check=None: dict(data=data, side=None)):
    bank = loader.get((2, 0))
alive = weakref.ref(data)
del bank, data
assert alive() is None, "a head keeps itself alive"
gc.enable()
print("QTIP Mix and QTIP 2-bit shapes, layer boundaries, decoder selection, invalid layers and the card's memory passed")
