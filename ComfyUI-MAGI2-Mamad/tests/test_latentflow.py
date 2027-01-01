"""LatentFlow planes without a card: which mix, the way from the file to the card, the decoding, the trunk in 6 bits and BF16, and where Load Model finds them.
python tests/test_latentflow.py FOLDER_FOR_MADE_UP_FILES"""
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
import tests.fake_card  # noqa
from engine import entropack, estimate, experts, latentflow as F, one_size as O, pieces, qtip, settings
from engine.loader import make_plan

ITEM = {"U8": 1, "I8": 1, "F8_E4M3": 1, "F32": 4, "BF16": 2}


def qtip_on_cpu(gate, down, rate=2):
    """What kernels/qtip.cu does with 2 bits, step by step."""
    bank = []
    assert rate == 2
    for codes, rel, channel, table in (gate, down):
        b = codes.int()
        half = torch.stack((b & 15, b >> 4), -1).flatten(-2)                          # low half first
        before = torch.nn.functional.pad(half, (2, 0))
        t = table[((before[..., :-2] & 3) << 8 | before[..., 1:-1] << 4 | half).long()].flatten(-2)
        v = t * rel.float().repeat_interleave(64, -1)
        m = v.abs().amax(-1).clamp_min(1e-30)
        out = torch.empty(v.shape, dtype=torch.int8)
        entropack.store_codes(out, (v * (127 / m)[..., None]).round().clamp(-127, 127).to(torch.int8))
        bank += [out, channel * m / 127]
    return bank


def by_hand(plane, codes, rel, channel):
    """The format in its plainest form, without anything of engine/latentflow.py: one weight position after the other."""
    width = rel.shape[-1] * 64
    codes, rel = codes.movedim(-1, 0).contiguous().int(), rel.float().movedim(-1, 0).contiguous()
    out = torch.empty(width, *channel.shape)
    for k in range(width):
        if plane == "ternary":
            level = (codes[k // 5] // 3 ** (k % 5) % 3 - 1).float() * 1.224
        elif plane == "1bit":
            level = (codes[k // 8] >> k % 8 & 1).float() * 2 * .7978845608028654 - .7978845608028654
        else:
            level = torch.tensor([-1.5104176, -.45278, .45278, 1.5104176])[(codes[k // 4] >> 2 * (k % 4) & 3).long()]
        out[k] = level * (channel * rel[k // 64])
    return out.movedim(0, -1)


def make(plane, n, seed=0):
    """Random parts of n experts for both matrices."""
    torch.manual_seed(seed)
    given = []
    for w, rows, k in O.MATRICES:
        size = F._shapes(plane)[f"{w}.codes_{plane}"][1][-1]
        given.append([torch.randint(0, 243 if plane == "ternary" else 256, (n, rows, size), dtype=torch.uint8), (torch.rand(n, rows, k // 64) + .5).to(torch.float8_e4m3fn), torch.rand(n, rows) * (.2 if plane == "res2bit" else 1) + .1])
    return given


ROWS = 7                                                                              # every seventh row by hand is enough: 16 rows share a place in the bank's order


def compare(plane, parts, more=None, bank=None, at=None):
    """Our weights against by_hand() in BF16, and the bank for the card against ours, within half a step of INT8."""
    for m, (_, rows, width) in enumerate(O.MATRICES):
        codes, rel, channel = parts[m]
        ours, plain = F.weights([F.two_bits(codes, plane, width), rel, channel], plane), by_hand(plane, *(t[:, ::ROWS] for t in parts[m]))
        if more:
            ours, plain = ours + F.weights(more[m]), plain + by_hand("res2bit", *(t[:, ::ROWS] for t in more[m]))
        assert torch.equal(plain.bfloat16(), ours[:, ::ROWS].bfloat16()), (plane, bool(more), m)
        if bank:
            made, scale = experts.plain(bank)[m][at], bank[2 * m + 1][at]
            off = (made.float() * scale[..., None] - ours).abs().amax(-1) / scale
            assert off.max() < .501, (plane, bool(more), off.max())


def check_decoding(given, n):
    """given: plane -> parts of n experts."""
    copy = lambda parts: [list(p) for p in parts]
    with patch.object(qtip, "decode_qtip", qtip_on_cpu):
        for plane in F.RATE:
            if plane in given:
                tables = torch.cat([F.table(p).view(-1).view(torch.uint8) for p in (plane, "2bit")])
                compare(plane, given[plane], bank=F.bank_of(copy(given[plane]), {}, (), dict(base=plane, two=0, four=0), tables), at=slice(None))
        ids = torch.randperm(n)
        some = lambda plane, ids: [[t[ids] for t in p] for p in given[plane]]
        a, b = ids[:2], ids[2:5]
        table = torch.cat([F.table(p).view(-1).view(torch.uint8) for p in ("ternary", "2bit")])
        bank = F.bank_of(copy(given["2bit"]), {"res2bit": some("res2bit", a)}, a, dict(base="2bit", two=0, four=2), torch.cat([table[8192:]] * 2))
        compare("2bit", some("2bit", a), some("res2bit", a), bank, a)
        compare("2bit", some("2bit", ids[2:]), None, bank, ids[2:])
        bank = F.bank_of(copy(given["ternary"]), {"2bit": some("2bit", ids[:5]), "res2bit": some("res2bit", a)}, ids[:5], dict(base="ternary", two=3, four=2), table)
        compare("2bit", some("2bit", a), some("res2bit", a), bank, a)
        compare("2bit", some("2bit", b), None, bank, b)
        compare("ternary", some("ternary", ids[5:]), None, bank, ids[5:])


if __name__ == "__main__":
    # ---- which mix
    all_ = list(F.FOLDERS)
    for there, bits, folder, want in ((all_, None, None, ("2bit", 0, 32)), (["ternary"], None, None, ("ternary", 0, 0)), (["2bit"], None, None, ("2bit", 0, 0)), (["2bit"], 1.6, None, ("2bit", 0, 0)),
                                      (all_, None, F.FOLDERS["ternary"], ("ternary", 0, 0)), (all_, None, F.FOLDERS["2bit"], ("2bit", 0, 0)), (all_, 1.6, None, ("ternary", 0, 0)), (all_, 1., None, ("ternary", 0, 0)),
                                      (all_, 4., None, ("2bit", 0, 256)), (["1bit", "2bit"], 1.5, None, ("1bit", 128, 0)), (["ternary", "2bit"], 4., None, ("2bit", 0, 0))):
        assert F.choose(there, bits, folder) == want, (there, bits, folder, F.choose(there, bits, folder))
    base, two, four = F.choose(all_, 1.8)
    assert base == "ternary" and abs((256 - two - four) * 1.6 + 2 * two + 4 * four - 1.8 * 256) < 1

    check_decoding({plane: make(plane, 6, i) for i, plane in enumerate(F.FOLDERS)}, 6)
    print("decoding right")

    # ---- the way to the card, with files full of holes
    root = Path(tempfile.mkdtemp(dir=sys.argv[1])) / "lf_progressive"
    layers, marked = range(2, 4), (0, 9, 15)

    def write(path, tensors, meta, fill):
        """tensors: name -> (type, shape). fill(file, place, name, type, shape) writes what is not a hole."""
        header, at = {"__metadata__": meta}, 0
        for name, (kind, shape) in tensors.items():
            size = math.prod(shape) * ITEM[kind]
            header[name], at = dict(dtype=kind, shape=shape, data_offsets=[at, at + size]), at + size
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(text)) + text)
            f.truncate(8 + len(text) + at)
            for name, (kind, shape) in tensors.items():
                fill(f, 8 + len(text) + header[name]["data_offsets"][0], name, kind, shape)

    def marks(f, place, name, kind, shape):
        one = math.prod(shape[1:]) * ITEM[kind]
        for h in marked:
            for e in range(256):
                for a in (0, one - 32):
                    f.seek(place + (h * 256 + e) * one + a)
                    f.write(os.urandom(32))

    try:
        for plane in ("ternary", "2bit", "res2bit"):
            folder, names = root / F.FOLDERS[plane], {}
            for layer in layers:
                order = sorted(F._shapes(plane).items(), key=lambda t: t[1][2])
                tensors = {O._name(layer, *rest.split(".", 1)): (kind, shape) for rest, (kind, shape, _) in order}
                write(folder / f"layer_{layer:02d}.safetensors", tensors, {"plane": plane}, marks)
                names.update(dict.fromkeys(tensors, f"layer_{layer:02d}.safetensors"))
            (folder / F.INDEX).write_text(json.dumps({"weight_map": names}))

        with patch.object(O, "LAYERS_WITH", layers), patch.object(F, "check_full"):
            assert F.is_latentflow(root) and F.is_latentflow(root / F.FOLDERS["2bit"]) and not F.is_latentflow(root / F.FOLDERS["res2bit"]) and not F.is_latentflow(root.parent)
            assert settings.check_experts([str(root)] * 3)["bits"] == 2.25 and pieces.read_index(root / F.FOLDERS["ternary"])["bits"] == 1.6
            assert F.at_bits(pieces.read_index(root), [1., 1.6, 1.6])["base"] == "ternary" and estimate.one_size(str(root))["bits"] == 2.25 and estimate.one_size(str(root), [1.8])["bits"] < 1.81
            for bits, ram, card in ((2.25, .5, .5), (1.8, 1., 0.), (1.6, 0., .4), (4., 0., 0.)):
                index = F.read_index(root, bits)
                files = [torch.from_file(p, size=os.path.getsize(p), dtype=torch.uint8) for p in index["files"]]
                loader = F.Loader(index, ram, device="cpu", heads=32, ring_gb=0.)
                plan = make_plan(index, [index["bits"]] * 2)
                plan.weight, plan.harm, plan.score, plan.level = plan.weight[:2], plan.harm[:2], plan.score[:2], plan.level[:2]
                energy = torch.rand(2, 2, 16, 3, 256)
                n, seen = max([n for _, n, _ in index["more"]], default=0), 0
                loader.start(plan, 2, card)
                try:
                    for r in range(2):
                        for k in range(32):
                            bank = loader.get((2 + k // 16, k % 16))
                            ids = -2 - bank["where"][:-1]
                            assert len(ids) == (n if r or n == 256 else 0), (bits, r, k, len(ids))
                            if k % 16 in marked:
                                region = loader.regions.get(k)
                                plain, finer = F.find(bank["data"], region.start if region and region.on_card else loader.held, loader.held, index, k, ids)
                                for t, part in enumerate([*plain[0], *plain[1]]):
                                    at, _, skip, _, _, size = index["segments"][k][t]
                                    file, at = divmod(at + skip, pieces.FILE)
                                    assert torch.equal(part.contiguous().view(-1).view(torch.uint8), files[file][at:at + size]), (bits, r, k, t)
                                if len(ids) and n < 256:
                                    share = energy[r - 1, k // 16, k % 16].double()
                                    score = (share / share.sum(-1, keepdim=True) * plan.weight[k // 16][:, None]).sum(0)
                                    assert set(ids.tolist()) == set(score.topk(n).indices.tolist()), "not the busiest"
                                for plane, many, places in index["more"] if len(ids) else ():
                                    for t, (file, at, one) in enumerate(places[k // 16]):
                                        part = finer[plane][t // 3][t % 3]
                                        for i in range(many):
                                            a = at + (k % 16 * 256 + int(ids[i])) * one
                                            assert torch.equal(part[i].contiguous().view(-1).view(torch.uint8), files[file][a:a + one]), (bits, r, k, plane, t, i)
                                            seen += 1
                            loader.release()
                            if k % 16 == 15:
                                plan.saw(k // 16, energy[r, k // 16])
                    per = loader.per_step
                finally:
                    loader.stop()
                    loader.close()
                full = index["gb"]
                print(f"{F.line(index)} GB read per step {[round(p / 1e9, 2) for p in per]} of {full:.2f}, {seen} finer parts right")
                assert ram + card == 0 or per[1] < full * 1e9

        # ---- the rest of the model
        torch.manual_seed(1)
        name, rows, width = "block.layers.3.attention.linear_qkv", 40, 512
        codes, rel, channel = torch.randint(1, 64, (rows, width)), (torch.rand(rows, width // 16) * 3 + 1).to(torch.float8_e4m3fn), torch.rand(rows) + .1
        low, high = codes & 15, codes >> 4
        packed = torch.cat((low[:, ::2] | low[:, 1::2] << 4, sum(high[:, i::4] << 2 * i for i in range(4))), 1).to(torch.uint8)
        dense, tag = torch.randn(rows, width).bfloat16(), torch.frombuffer(bytearray(b'{"format": "w6a8_int8", "group_size": 16, "convrot_groupsize": 256}'), dtype=torch.uint8)
        plain = {"block.layers.3.mlp.merge_linear.weight": torch.randn(8, 16).bfloat16(), "block.layers.3.attention.sinks": torch.randn(64)}
        kinds = {torch.int8: "I8", torch.uint8: "U8", torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32", torch.bfloat16: "BF16"}
        for form, tensors in (("w6a8", {name + ".weight": packed.view(torch.int8), name + ".weight_s_rel": rel, name + ".weight_s_channel": channel, name + ".comfy_quant": tag, **plain}), ("bf16", {name + ".weight": dense, **plain})):
            def fill(f, place, key, kind, shape):
                f.seek(place)
                f.write(tensors[key].contiguous().view(-1).view(torch.uint8).numpy().tobytes())
            path = root / f"magi2_lf_non_moe_{form}.safetensors"
            write(path, {k: (kinds[v.dtype], list(v.shape)) for k, v in tensors.items()}, {"format": f"lf_non_moe_{form}"}, fill)
            assert F.is_latentflow(path) and F.trunk_of(path) == str(path) and F.trunk_of(root) == str(path)
            trunk = settings.check_trunk(str(path))
            assert set(trunk.at) == {name + ".weight", name + ".weight_scale", *plain}
            w, s = trunk.tensor(name + ".weight"), trunk.tensor(name + ".weight_scale")
            assert w.dtype == torch.int8 and list(w.shape) == trunk.at[name + ".weight"][1] == [rows, width] and len(s) == rows
            loaded = trunk.load("cpu")
            assert torch.equal(loaded.tensor(name + ".weight"), w) and torch.equal(loaded.tensor(name + ".weight_scale"), s) and torch.equal(loaded.tensor("block.layers.3.attention.sinks"), plain["block.layers.3.attention.sinks"])
            if form == "w6a8":
                assert torch.equal(w, ((codes - 32).float() * rel.float().repeat_interleave(16, 1)).round().clamp(-127, 127).to(torch.int8)) and torch.equal(s, channel)
        assert F._format(root / F.FOLDERS["2bit"] / "layer_02.safetensors") == ""
        print("trunk right in 6 bits and BF16")
    finally:
        shutil.rmtree(root.parent, ignore_errors=True)
