"""The experts of further public MAGI-2 files, besides those of one_size.py. Each becomes INT8 with one scale per row on the card, in plain PyTorch.

    BF16         the original of Sand.ai: rotated and rounded to INT8 while it is read
    INT8         mesmertech/MAGI-2-INT8-ConvRot
    NVFP4        mesmertech, hletrd (scales in cuBLAS order, one more per expert) and DAGroup-PKU (8 parts per layer): rotated here
    W3A8         AtomicChat, hletrd: 3 bits, a scale per 16 weights, a table of 8 values. Its codes get a zero bit and go through the 4-bit decoder
    E8P          AtomicChat/MAGI-2-E8P-2bit: 8 weights share a byte for the size and a byte for the signs, a scale per 64 weights
    QTIP         huangserva/MAGI-2-Q2: as Alisson's, with row scales in 16 bits
    SwiGLU-535   mesmertech: 5 bits for gate, 3 for up, 5 for down
    SN-LM        mesmertech: neurons sorted by weight, in 2 or 3 tiers with 2 to 5 bits
    SN-QTIP      mesmertech: the same tiers, each block of 256 weights a closed trellis path with 1.5 to 3.5 bits per weight

Sorted neurons change nothing in what an expert calculates: gate, up and down have the same order. Written from the files' descriptions and
checked against the original weights: tests/forms_real.py."""
import json
import math
from functools import lru_cache

import torch

ROWS, WIDTH, EXPERTS = (4096, 512), (512, 2048), 256
CHUNK = 16 << 20                                                          # weights decoded at once
SIZES = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "I8": 1, "U8": 1}


NAMES = {"BF16": "The original in 16 bits", "INT8": "INT8 ConvRot", "NVFP4 parts": "NVFP4", "E8P": "QuIP E8P"}
CODES = ("", "weight", "weight_idx", "weight_signs", "weight_hi", "qweight")


class Form:
    """How one matrix of a layer lies in the file. parts: [name, type, shape per expert] of what is read for every step, tables: the names of what is the same for all its experts."""
    def __init__(self, kind, parts, tables=(), info=None, keys=None):
        self.kind, self.parts, self.tables, self.info, self.keys = kind, parts, tables, info or {}, keys
        self.codes = sum(SIZES[dtype] * math.prod(shape) for name, dtype, shape in parts if name in CODES)       # bytes per expert, without scales


def _tag(file, stem):
    key = stem + ".comfy_quant"
    if key not in file.at or file.at[key][1] != [file.at[key][3]] or not 0 < file.at[key][3] <= 4096:
        return {}
    try:
        info = json.loads(bytes(file.tensor(key).tolist()))
    except (ValueError, UnicodeError):
        return {}
    return info if isinstance(info, dict) else {}


def _kind(file, stem):
    """Which of these forms a matrix has, by the names beside it. None: another one."""
    at = file.at
    has = lambda name: f"{stem}.{name}" in at
    if has("part_0.qweight"):
        return "NVFP4 parts"
    for name, kind in (("weight_idx", "E8P"), ("weight_lut_v1", "SN-QTIP"), ("weight_luts", "SN-LM"), ("weight_scale_2", "NVFP4"), ("weight_lut5", "SwiGLU-535")):
        if has(name):
            return kind
    if stem in at and at[stem][0] == "BF16":                                  # the original has no ".weight" here
        return "BF16"
    if not has("weight"):
        return None
    dtype = at[stem + ".weight"][0]
    if has("weight_codebook") and at[stem + ".weight_codebook"][1] == [8]:
        return "W3A8"
    if has("weight_codebook_qtip") and has("weight_s_channel") and at[stem + ".weight_s_channel"][0] == "F16":
        return "QTIP"
    if dtype == "I8" and has("weight_scale") and not has("weight_s_rel") and _tag(file, stem).get("format") == "int8_tensorwise":
        return "INT8"
    return None


OLDER = "is for MAGI-2-preview, an older and smaller network that these nodes don't run. Choose weights of MAGI-2: 'Download' in 'Load Model' has them."


def is_older(file):
    """True for the weights of MAGI-2-preview: gate and up apart, 3072 experts per layer."""
    return any(key.endswith(("mlp.moe_mlp.W_gate", "mlp.moe_mlp.W_up")) for key in file.at)


def is_form(file):
    """True for a file (files.SafeFile or one_size.Files) that holds layer 2 of such a model."""
    return _kind(file, "block.layers.2.mlp.moe_mlp.W_gate_up") is not None


def _form(file, stem, down):
    rows, width = ROWS[down], WIDTH[down]
    kind = _kind(file, stem)
    if kind in ("SN-LM", "SN-QTIP"):
        info = _tag(file, stem)
        tiers = len(info["tier_widths"])
        scales = [tiers, rows] if down else [2 * sum(info["tier_widths"])]
        if (info.get("convrot_groupsize") != 256 or any(w % 256 for w in info["tier_widths"]) or sum(info["tier_widths"]) > 2048
                or kind == "SN-QTIP" and (info.get("L"), info.get("block_size"), info.get("tail_biting")) != (12, 256, True)):
            raise ValueError
        form = Form(kind, [("weight", "U8", [info["bytes_per_expert"]]), ("weight_scale", "F16" if kind == "SN-LM" else "F32", scales)],
                    ("weight_luts",) if kind == "SN-LM" else ("weight_lut_v1", "weight_lut_v2"), info)
        return form
    return {
        "BF16": lambda: Form(kind, [("", "BF16", [rows, width])]),
        "INT8": lambda: Form(kind, [("weight", "I8", [rows, width]), ("weight_scale", "F32", [rows, 1])]),
        "NVFP4": lambda: Form(kind, [("weight", "U8", [rows, width // 2]), ("weight_scale", "F8_E4M3", [rows, width // 16]), ("weight_scale_2", "F32", [])]),
        "W3A8": lambda: Form(kind, [("weight", "I8", [rows, width * 3 // 8]), ("weight_s_rel", "F8_E4M3", [rows, width // 16]), ("weight_s_channel", "F32", [rows])], ("weight_codebook",)),
        "E8P": lambda: Form(kind, [("weight_idx", "U8", [rows, width // 8]), ("weight_signs", "U8", [rows, width // 8]), ("weight_s_rel", "F8_E4M3", [rows, width // 64]),
                                   ("weight_s_channel", "F32", [rows])], ("weight_codebook_e8p",)),
        "QTIP": lambda: Form(kind, [("weight", "U8", [rows, width // 4]), ("weight_s_rel", "F8_E4M3", [rows, width // 64]), ("weight_s_channel", "F16", [rows])], ("weight_codebook_qtip",)),
        "SwiGLU-535": lambda: Form(kind, [("weight", "U8", [rows, width // 2]), ("weight_hi", "U8", [rows, width // 8]), ("weight_scale", "F32", [rows])], ("weight_lut5",)) if down else
        Form(kind, [("weight", "U8", [rows // 2, width]), ("weight_scale", "F32", [rows])], ("weight_lut5", "weight_lut3")),
    }[kind]()


def layer(file, number, name):
    """The forms of a layer's two matrices, and for each of its 16 heads the places [(place in the file, bytes)] of their parts. Raises ValueError for anything unknown."""
    forms, heads = [], [[] for _ in range(16)]
    for down, w in enumerate(("W_gate_up", "W_down")):
        stem = name(number, w, "weight").removesuffix(".weight")
        try:
            form = _nvfp4_parts(file, stem, down, heads) if _kind(file, stem) == "NVFP4 parts" else _form(file, stem, down)
            for part, dtype, shape in form.parts if form.kind != "NVFP4 parts" else ():
                found = file.at[f"{stem}.{part}" if part else stem]
                size = SIZES[dtype] * math.prod(shape)
                if found[0] != dtype or list(found[1]) != [16 * EXPERTS, *shape] and [*found[1], 1] != [16 * EXPERTS, *shape] or found[3] != 16 * EXPERTS * size:
                    raise KeyError(part)
                for h in range(16):
                    heads[h].append((found[2] + h * EXPERTS * size, EXPERTS * size))
            form.keys = [f"{stem}.{table}" for table in form.tables]
            for key in form.keys:
                file.at[key]
        except (KeyError, ValueError, TypeError):
            raise ValueError(f"{file.path} holds experts in a form that this version cannot read (layer {number}, {w}). Update these nodes, or choose another model in 'Load Model'.") from None
        forms.append(form)
    return forms, heads


def _nvfp4_parts(file, stem, down, heads):
    rows, width = ROWS[down], WIDTH[down]
    form = Form("NVFP4 parts", [("qweight", "U8", [rows, width // 2]), ("scales_swizzled", "U8", [rows, width // 16])])
    for h in range(16):
        for part, dtype, shape in form.parts:
            found = file.at[f"{stem}.part_{h // 2}.{part}"]
            size = SIZES[dtype] * math.prod(shape)
            if found[0] != dtype or math.prod(found[1]) != 2 * EXPERTS * math.prod(shape):
                raise KeyError(part)
            heads[h].append((found[2] + h % 2 * EXPERTS * size, EXPERTS * size))
    return form


# ---- into INT8, on any device. Each takes the parts of some experts and gives INT8 [E, rows, width] in the usual order and scales [E, rows]

def _nibbles(x):
    return torch.stack((x & 15, x >> 4), -1).flatten(-2)


def _pairs(x):
    return torch.stack((x & 3, x >> 2 & 3, x >> 4 & 3, x >> 6), -1).flatten(-2)


def _bits(x):
    return torch.stack([x >> i & 1 for i in range(8)], -1).flatten(-2)


def _look(table, codes):
    return table.index_select(0, codes.reshape(-1).int()).view(*codes.shape, *table.shape[1:])


def _fit(values, row=1.):
    """Values [E, rows, width] -> INT8 and scales. Changes them."""
    scale = values.abs().amax(-1).clamp_min_(1e-30).div_(127)
    return values.div_(scale[..., None]).round_().clamp_(-127, 127).to(torch.int8), scale * row


def _bf16(form, parts, tables, down):
    from .entropack_trunk import rotate_int8
    return rotate_int8(parts[0])


def _int8(form, parts, tables, down):
    return parts[0], parts[1].flatten(1)


LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def nvfp4(codes, scales, whole, high=True):
    """NVFP4 [E, rows, width / 2], its scales [E, rows, width / 16] as cuBLAS lays them, one scale per expert -> the weights in FP32, not rotated.
    high: the upper half of a byte comes first."""
    E, rows, half = codes.shape
    s = scales.reshape(E, rows // 128, half // 32, 32, 4, 4).permute(0, 1, 4, 3, 2, 5).reshape(E, rows, half // 8)
    table = torch.tensor(LEVELS, device=codes.device)
    pairs = torch.stack((table.repeat_interleave(16), table.repeat(16)), 1)
    pairs = pairs if high else pairs.flip(1)
    return (_look(pairs, codes).view(E, rows, -1, 16) * (s.view(torch.float8_e4m3fn).float() * whole)[..., None]).flatten(2)


def _nvfp4(form, parts, tables, down):
    from .entropack_trunk import rotate_int8
    whole = parts[2].view(-1, 1, 1) if form.kind == "NVFP4" else 1 / 1024
    return rotate_int8(nvfp4(parts[0], parts[1].view(torch.uint8), whole, form.kind == "NVFP4"))


def _w3(form, parts, tables, down):
    """As the 4-bit decoder does it. On the card that one is used: see decode()."""
    codes, rel, row = parts
    low = codes.shape[-1] * 2 // 3
    codes = codes.view(torch.uint8)
    codes = _pairs(codes[..., :low]) | _bits(codes[..., low:]) << 2
    values = _look(tables[0], codes).view(*rel.shape, 16) * rel.float()[..., None]
    return values.round_().clamp_(-127, 127).to(torch.int8).flatten(2), row


def _e8p(form, parts, tables, down):
    which, signs, rel, row = parts
    values = _look(tables[0], which)                                                                  # [E, rows, width / 8, 8]
    flip = torch.tensor([[1. - 2 * (b >> i & 1) for i in range(8)] for b in range(256)], device=which.device)
    values.mul_(_look(flip, signs))
    return _fit(values.view(*rel.shape, 64).mul_(rel.float()[..., None]).flatten(2), row)


def _qtip(form, parts, tables, down):
    codes, rel, row = parts
    edges = _nibbles(codes).int()
    before = torch.nn.functional.pad(edges, (2, 0))
    values = _look(tables[0], (before[..., :-2] & 3) << 8 | before[..., 1:-1] << 4 | edges)
    return _fit(values.view(*rel.shape, 64).mul_(rel.float()[..., None]).flatten(2), row.float())


def _swiglu(form, parts, tables, down):
    if down:
        return _look(tables[0], _nibbles(parts[0]) | _bits(parts[1]) << 4), parts[2]
    return torch.cat((_look(tables[0], parts[0] & 31), _look(tables[1], parts[0] >> 5)), 1), parts[1]


def _tiered(made, scales, down):
    """[(gate or down, up)] in INT8 for each tier -> both matrices whole. Down has scales for each tier, and gets the largest of them. Neurons that the file leaves out stay zero."""
    E, dev = len(scales), scales.device
    out = torch.zeros((E, ROWS[down], WIDTH[down]), dtype=torch.int8, device=dev)
    if down:
        row, at = scales.amax(1), 0
        for t, (codes, _) in enumerate(made):
            n = codes.shape[-1]
            out[..., at:at + n] = (codes * (scales[:, t] / row.clamp_min(1e-30))[..., None]).round_()
            at += n
        return out, row
    n, at = scales.shape[1] // 2, 0
    row = torch.zeros((E, ROWS[0]), device=dev)
    row[:, :n], row[:, 2048:2048 + n] = scales[:, :n], scales[:, n:]
    for gate, up in made:
        out[:, at:at + gate.shape[1]], out[:, 2048 + at:2048 + at + gate.shape[1]] = gate, up
        at += gate.shape[1]
    return out, row


def _sn_lm(form, parts, tables, down):
    data, scales = parts[0], parts[1].float()
    E, info, place, made = len(data), form.info, 0, []
    table = {5: tables[0][:32], 4: tables[0][32:48], 3: tables[0][48:56], 2: tables[0][56:60]}

    def take(rows, width):
        nonlocal place
        place += rows * width
        return data[:, place - rows * width:place].view(E, rows, width)
    for width, bits in zip(info["tier_widths"], info["tier_bits"]):
        if down:
            codes = {5: lambda: _nibbles(take(512, width // 2)) | _bits(take(512, width // 8)) << 4, 4: lambda: _nibbles(take(512, width // 2)),
                     3: lambda: _pairs(take(512, width // 4)) | _bits(take(512, width // 8)) << 2}[bits]()
            made.append((_look(table[bits], codes), None))
            continue
        if tuple(bits) == (5, 4):
            both = take(width, 512)
            gate, up = both & 15 | _bits(take(width, 64)) << 4, both >> 4
        elif tuple(bits) == (4, 3):
            gate = _nibbles(take(width, 256))
            up = _pairs(take(width, 128)) | _bits(take(width, 64)) << 2
        elif tuple(bits) == (3, 2):
            both = _nibbles(take(width, 256))
            gate, up = both & 3 | _bits(take(width, 64)) << 2, both >> 2
        elif tuple(bits) == (5, 3):
            both = take(width, 512)
            gate, up = both & 31, both >> 5
        else:
            raise ValueError(f"SN-LM with {bits} bits is not known")
        made.append((_look(table[bits[0]], gate), _look(table[bits[1]], up)))
    return _tiered(made, scales, down)


def _circle(data, rate, tables):
    """Closed trellis paths of 256 weights, 12 bits of state: every weight, or pair at half rates, looks up the 12 bits that end with its own."""
    two = rate % 1 > 0
    k, total = int(rate * (2 if two else 1)), int(256 * rate)
    blocks = data.reshape(-1, total // 8)
    start = ((torch.arange(128 if two else 256, device=data.device) + 1) * k - 12) % total
    byte, n = start >> 3, total // 8
    state = blocks[:, byte].int() | blocks[:, (byte + 1) % n].int() << 8 | blocks[:, (byte + 2) % n].int() << 16
    return _look(tables[1 if two else 0], state >> (start & 7) & 4095).reshape(*data.shape[:-1], -1)


def _sn_qtip(form, parts, tables, down):
    (data, scales), info = parts, form.info

    def tier(which, t, rows):
        a, n = info["tier_offsets_" + which][t], info["row_bytes_" + which][t]
        return _circle(data[:, a:a + rows * n].view(len(data), rows, n), info["tier_rates_" + which][t], tables)
    widths = info["tier_widths"]
    return _tiered([(tier("down", t, 512), None) if down else (tier("gate", t, w), tier("up", t, w)) for t, w in enumerate(widths)], scales, down)


DECODE = {"BF16": _bf16, "INT8": _int8, "NVFP4": _nvfp4, "NVFP4 parts": _nvfp4, "W3A8": _w3, "E8P": _e8p, "QTIP": _qtip, "SwiGLU-535": _swiglu, "SN-LM": _sn_lm, "SN-QTIP": _sn_qtip}


# ---- into the order of the card's own code

@lru_cache(None)
def _order(down, device):
    """Where 16 weights of a row come from, for each place in a bank. The other way round: experts.plain."""
    rows, pieces = ROWS[down], WIDTH[down] // 64
    r = torch.arange(rows)
    low, wc, q = r & 1, r >> 6 & 3, r >> 4 & 3
    if down:
        z, group = wc * 64 + (q * 2 + (r >> 1 & 1)) * 8 + (r >> 2 & 3) * 2 + low, r >> 8
    else:
        z, group = (r >> 11) * 128 + wc * 32 + (r >> 1 & 3) * 8 + q * 2 + low, (r >> 8 & 7) * 2 + (r >> 3 & 1)
    piece, h = torch.arange(pieces)[None, :, None], torch.arange(4)[None, None]
    to = ((group[:, None, None] * pieces + piece) * 256 + z[:, None, None]) * 4 + (h ^ (z[:, None, None] >> 1 & 3))
    order = torch.empty(rows * pieces * 4, dtype=torch.int32)
    order[to.flatten()] = torch.arange(rows * pieces * 4, dtype=torch.int32)
    return order.to(device)


def bank_order(codes, down):
    """INT8 [E, rows, width] in the usual order -> as experts.apply reads it."""
    E = len(codes)
    flat = codes.contiguous().view(torch.complex128).view(E, -1)                                       # 16 weights move together
    return flat.index_select(1, _order(down, codes.device)).view(torch.int8).view(codes.shape)


# ---- a head

def cut(form, data):
    """The pieces of a head as they lie on the card -> tensors [256, ...]."""
    types = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn, "I8": torch.int8, "U8": torch.uint8}
    return [piece.view(types[dtype]).view(len(piece) // (SIZES[dtype] * math.prod(shape)), *shape) for piece, (_, dtype, shape) in zip(data, form.parts)]


def four_bits(codes):
    """The 3-bit codes [..., 3 * K / 8] as 4-bit ones [..., K / 2], which the 4-bit decoder reads."""
    low = codes.shape[-1] * 2 // 3
    codes = codes.contiguous().view(torch.uint8)
    a, b = codes[..., :low].contiguous(), codes[..., low:].contiguous()
    n = torch.arange(256, device=codes.device, dtype=torch.int32)
    pairs = n & 3 | (n & 12) << 2 | (n & 48) << 4 | (n & 192) << 6                                        # 4 codes of 2 bits -> 4 of 4 bits
    single = sum((n >> i & 1) << (4 * i + 2) for i in range(4))
    a = _look(pairs.to(torch.int16), a)
    b = _look(torch.stack((single[n & 15], single[n >> 4]), 1).to(torch.int16), b).flatten(-2)
    return (a | b).view(torch.uint8)


@torch.inference_mode()
def decode(card, start, segments, forms, side, places):
    """The weights of one head in INT8, as experts.decode gives them. places: [(begin, end, type, shape)] of each table in `side`."""
    from .files import TYPES
    bank, used, given = [], 0, []
    for down, form in enumerate(forms):
        data = [card[start + p[4]:start + p[4] + p[5]] for p in segments[used:used + len(form.parts)]]
        used += len(form.parts)
        given.append((form, cut(form, data), [side[a:b].view(TYPES[dtype]).view(shape) for a, b, dtype, shape in places[down]]))
    kinds = {form.kind for form in forms}
    if card.is_cuda and kinds == {"W3A8"}:
        from .experts import decode as unpack
        return unpack(*([four_bits(codes), rel, row, torch.cat((table[0], table[0]))] for _, (codes, rel, row), table in given))
    if card.is_cuda and kinds == {"QTIP"}:
        from .qtip import decode_qtip
        return decode_qtip(*([codes, rel, row.float(), table[0]] for _, (codes, rel, row), table in given))
    for down, (form, parts, tables) in enumerate(given):
        E, step = len(parts[0]), max(1, CHUNK // (ROWS[down] * WIDTH[down]))
        out = torch.empty((E, ROWS[down], WIDTH[down]), dtype=torch.int8, device=card.device)
        rows = torch.empty((E, ROWS[down]), device=card.device)
        for e in range(0, E, step):
            codes, row = DECODE[form.kind](form, [p[e:e + step] for p in parts], tables, down)
            out[e:e + step], rows[e:e + step] = bank_order(codes, down), row
        bank += [out, rows]
    return bank


# ---- the matrices outside the experts

def trunk_form(file, name):
    """The Form of a matrix [rows, columns] in one of these forms, with its `shape` and the `keys` to read, or None."""
    at, key = file.at, name + ".weight"
    if key not in at or not isinstance(at[key][1], list) or len(at[key][1]) != 2:
        return None
    dtype, (rows, width), has = at[key][0], at[key][1], lambda rest: f"{name}.{rest}" in at
    if has("weight_scale_2"):
        form = Form("NVFP4", [("weight", "U8", [rows, width]), ("weight_scale", "F8_E4M3", [rows, width // 8]), ("weight_scale_2", "F32", [])])
        shape = [rows, 2 * width]
    elif has("weight_codebook") and at[name + ".weight_codebook"][1] == [8]:
        width = width * 8 // 3
        form, shape = Form("W3A8", [("weight", "I8", [rows, width * 3 // 8]), ("weight_s_rel", "F8_E4M3", [rows, width // 16]), ("weight_s_channel", "F32", [rows]), ("weight_codebook", "F32", [8])]), [rows, width]
    elif dtype == "BF16":
        form, shape = Form("BF16", [("weight", "BF16", [rows, width])]), [rows, width]
    elif dtype == "I8" and has("weight_scale") and at[name + ".weight_scale"][1] == [rows, 1] and _tag(file, name).get("format") == "int8_tensorwise":
        form, shape = Form("INT8", [("weight", "I8", [rows, width]), ("weight_scale", "F32", [rows, 1])]), [rows, width]
    else:
        return None
    form.keys, form.shape = [f"{name}.{part}" for part, *_ in form.parts], shape
    for key, (_, dtype, want) in zip(form.keys, form.parts):
        if key not in at or at[key][0] != dtype or math.prod(at[key][1]) != math.prod(want) or shape[1] % 256 or form.kind == "NVFP4" and rows % 128:
            raise ValueError(f"{file.path} holds {name} in a form that this version cannot read. Update these nodes, or choose another model in 'Load Model'.")
    return form


def trunk_matrix(form, parts):
    """-> INT8 [rows, columns], scales [rows]. In pieces, because the largest has 600 million weights."""
    if form.kind == "INT8":
        return parts[0], parts[1].flatten()
    rows, width = form.shape
    out, scales = torch.empty((rows, width), dtype=torch.int8, device=parts[0].device), torch.empty(rows, device=parts[0].device)
    step = max(128, CHUNK // width // 128 * 128)                                                    # NVFP4 keeps its scales in blocks of 128 rows
    for i in range(0, rows, step):
        given = [part.view(want)[i:i + step][None] if len(want) and want[0] == rows else part for part, (_, _, want) in zip(parts, form.parts)]
        codes, row = DECODE[form.kind](form, given[:3], given[3:], 0)
        out[i:i + step], scales[i:i + step] = codes[0], row[0]
    return out, scales
