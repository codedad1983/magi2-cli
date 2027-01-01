"""Checks engine/forms.py against the original weights: fetches a few experts of each public file and of sand-ai/MAGI-2 from Hugging Face, with byte ranges
(about 20 MB per file), decodes both, and prints the noise in dB. Sorted neurons are found again by their likeness. Needs the internet and no card.
    python tests/forms_real.py [part of a name]"""
import json
import os
import re
import struct
import sys
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import experts, forms, one_size
from engine.files import TYPES

PUBLIC = {"mesmertech/MAGI-2-INT8-ConvRot": 38, "AtomicChat/MAGI-2-W3A8": 14, "hletrd/MAGI-2-W3A8": 14, "mesmertech/MAGI-2-NVFP4": 19, "hletrd/MAGI-2-NVFP4": 19, "DAGroup-PKU/RBA-MAGI-2-NVFP4": 19,
          "huangserva/MAGI-2-Q2": 8, "AtomicChat/MAGI-2-E8P-2bit": 8, "mesmertech/MAGI-2-SwiGLU-535": 14, "mesmertech/MAGI-2-SN-LM-367": 14, "mesmertech/MAGI-2-SN-QTIP-282": 12,
          "mesmertech/MAGI-2-SN-QTIP-LDLQ-258": 11}                         # the noise in dB that each must stay under
LAYERS, SOME = (2, 20), (0, 1733, 4095)


class Far:
    """The tensors of a model on Hugging Face, as one_size.Files gives them."""
    def __init__(self, name):
        self.path, self.at, self.links, self.root = name, {}, {}, f"https://huggingface.co/{name}/resolve/main/"
        try:
            self.map = json.loads(self.get("model.safetensors.index.json"))["weight_map"]
        except urllib.error.HTTPError:
            tree = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/{name}/tree/main").read())
            self.map = None
            self.open(next(f["path"] for f in tree if re.search(r"magi2.*\.safetensors$", f["path"])))

    def get(self, file, a=0, b=None):
        ask = urllib.request.Request(self.root + file, headers={"User-Agent": "python", **({"Range": f"bytes={a}-{b - 1}"} if b else {})})
        with urllib.request.urlopen(ask, timeout=60) as answer:
            return answer.read()

    def open(self, file):
        if file not in self.links:
            n = struct.unpack("<Q", self.get(file, 0, 8))[0]
            self.links[file] = len(self.links)
            for key, v in json.loads(self.get(file, 8, 8 + n)).items():
                if key != "__metadata__":
                    a, b = v["data_offsets"]
                    self.at[key] = v["dtype"], v["shape"], (self.links[file] << 40) + 8 + n + a, b - a

    def layer(self, number):
        for file in sorted({f for key, f in (self.map or {}).items() if f"layers.{number}." in key}):
            self.open(file)
        return self

    def read(self, at, size):
        file = next(f for f, i in self.links.items() if i == at >> 40)
        at &= (1 << 40) - 1
        return torch.frombuffer(bytearray(self.get(file, at, at + size)), dtype=torch.uint8)

    def tensor(self, key):
        dtype, shape, at, size = self.at[key]
        return self.read(at, size).view(TYPES[dtype]).view(shape)


def matrices(far, number):
    """[(INT8, scales)] of SOME experts, for gate/up and down."""
    pair, heads = forms.layer(far.layer(number), number, one_size._name)
    result, used = [], 0
    for down, form in enumerate(pair):
        data = [torch.cat([far.read(at + e % 256 * (size // 256), size // 256) for e in SOME for at, size in [heads[e // 256][used + i]]]) for i in range(len(form.parts))]
        used += len(form.parts)
        if form.kind == "BF16":
            result.append(turn(data[0].view(torch.bfloat16).view(len(SOME), forms.ROWS[down], forms.WIDTH[down]).float()))
            continue
        result.append(forms.DECODE[form.kind](form, forms.cut(form, data), [far.tensor(key) for key in form.keys], down))
        whole = forms.bank_order(result[-1][0], down)
        result[-1] = *result[-1], whole
    if pair[0].kind == "BF16":
        return "BF16", result
    order = experts.plain([result[0][2], None, result[1][2], None])
    assert all(torch.equal(a, b[0]) for a, b in zip(order, result)), "the bank's order is wrong"
    return pair[0].kind, [codes.float() * row[..., None] for codes, row, _ in result]


def noise(got, want):
    return 10 * torch.log10(want.square().sum() / (got - want).square().sum()).item()


def turn(w):
    from engine.entropack_trunk import _rotation
    return (w.reshape(-1, 256) @ _rotation(w.device)).view(w.shape)


def compare(got, want):
    """dB of gate, up, down. Where the neurons are sorted, the likeness of the gates tells the order; up and down must follow it."""
    (gu, down), (gu0, down0) = got, want
    result = []
    for e in range(len(gu)):
        g, u, g0, u0 = gu[e, :2048], gu[e, 2048:], gu0[e, :2048], gu0[e, 2048:]
        d, d0 = down[e], down0[e]
        if noise(g, g0) < 3:
            like = torch.nn.functional.normalize(g, dim=1) @ torch.nn.functional.normalize(g0, dim=1).T
            there = g.abs().amax(1) > 0
            order = like.argmax(1)[there]
            assert len(order.unique()) == len(order), "two neurons became one"
            print(f"      sorted, {int(there.sum())} of 2048 neurons are in the file")
            g, u, d = g[there], u[there], turn(turn(d)[:, there])
            g0, u0, d0 = g0[order], u0[order], turn(turn(d0)[:, order])
        result.append([noise(g, g0), noise(u, u0), noise(d, d0)])
    return torch.tensor(result).mean(0).tolist()


def main(some=""):
    original, bad = Far("sand-ai/MAGI-2"), []
    want = {n: matrices(original, n)[1] for n in LAYERS}
    for name, least in PUBLIC.items():
        if some.lower() not in name.lower():
            continue
        try:
            far = Far(name)
            for n in LAYERS:
                kind, got = matrices(far, n)
                gate, up, down = compare(got, want[n])
                print(f"{name:42} layer {n:2}  {kind:12} gate {gate:5.1f}  up {up:5.1f}  down {down:5.1f} dB", flush=True)
                if min(gate, up, down) < least:
                    bad.append(name)
        except Exception as e:
            print(f"{name}: {e!r}", flush=True)
            bad.append(name)
    print("all fine" if not bad else f"NOT RIGHT: {sorted(set(bad))}")
    return bool(bad)


if __name__ == "__main__":
    with torch.inference_mode():
        sys.exit(main(*sys.argv[1:]))
