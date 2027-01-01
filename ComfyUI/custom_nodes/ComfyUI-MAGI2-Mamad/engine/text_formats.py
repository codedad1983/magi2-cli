"""Qwen3.5-27B in the forms in which people already have it, for engine/text.py. What the file holds decides, not its name.

    BF16         the original parts, or one file: Qwen/Qwen3.5-27B
    FP8          one scale per block of 128 x 128: Qwen/Qwen3.5-27B-FP8
    AWQ, GPTQ    a scale and a zero per group: qweight, qzeros, scales
    packed       compressed-tensors: weight_packed or whole numbers, with a scale per row or group
    MLX          whole numbers with scales and biases
    GGUF         llama.cpp's files, also in parts
    ComfyUI      with comfy_quant, passed on as it is

Only headers are read at first. Then one matrix after the other goes to the card and is unpacked there to BF16, so about 400 MB of RAM and one layer (0.9 GB)
on the card are in use at a time. How GGUF's blocks are laid out follows ggml (MIT License, Copyright (c) 2023-2026 The ggml authors)."""
import functools
import json
import math
import mmap
import os
import re
import struct

import torch

from .files import TYPES, SafeFile, Tensors, check_full

ROOT, EYES = "model.language_model.", "model.visual."
TABLE, WIDTH, LAST = ROOT + "embed_tokens.weight", 5120, 61
KINDS = {**TYPES, "I32": torch.int32, "U32": torch.int32, "I64": torch.int64}
FULL = ("linear_attn.A_log", "linear_attn.norm.weight")                          # stay in 32 bits, as in the original
UNIT, CHUNK = 192 << 20, 8 << 20                                                 # bytes that are read at once; weights that are unpacked at once
SHARD = re.compile(r"-(\d{5})-of-(\d{5})(?=\.\w+$)")
PACKED = (".qweight", ".weight_scale_inv", ".weight_packed", ".biases")          # what ComfyUI cannot read by itself
OTHERS = "These work: ComfyUI's W4A8 file, the original BF16 folder, FP8, AWQ, GPTQ and GGUF."


class FormatError(RuntimeError):
    pass


# ---- which file

def files_of(path):
    """The files that belong to this file, folder or index."""
    path = str(path)
    if path.endswith(".json"):
        path = os.path.dirname(path)
    if os.path.isdir(path):
        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding="utf-8") as f:
                return [os.path.join(path, os.path.basename(n)) for n in sorted(set(json.load(f)["weight_map"].values()))]
        names = sorted(n for n in os.listdir(path) if n.endswith((".safetensors", ".gguf")) and not n.lower().startswith("mmproj"))
        if not names:
            raise FormatError(f"{path} holds no weights. Choose the folder with model.safetensors.index.json, a .safetensors or a .gguf file.")
        if len(names) > 1 and not all(SHARD.search(n) for n in names):
            raise FormatError(f"{path} holds several models. Choose one of its files.")
        return files_of(os.path.join(path, names[0]))
    part = SHARD.search(path)
    if part:
        return [f"{path[:part.start()]}-{i:05}-of-{part[2]}{path[part.end():]}" for i in range(1, int(part[2]) + 1)]
    return [path]


def plain(path):
    """True for one file that engine/text.py reads by itself, as ComfyUI does."""
    if os.path.isdir(path) or not str(path).endswith(".safetensors") or SHARD.search(str(path)):
        return False
    try:
        keys = SafeFile(path).at
    except (OSError, ValueError, MemoryError):                                   # broken: whoever opens it says so
        return True
    return TABLE in keys and not any(k.endswith(PACKED) for k in keys)


def special(path):
    """True for what only this file can read."""
    try:
        return not plain(path)
    except (OSError, ValueError):                                                # broken, or no weights at all: whoever opens it says so
        return False


def known(path):
    """The name of the format if this file, folder or index is a Qwen3.5-27B that can be read, otherwise "". Reads headers, and never raises."""
    try:
        path = str(path)
        return _known(path, tuple((p, os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in files_of(path)))
    except Exception:
        return ""


@functools.lru_cache(maxsize=256)
def _known(path, stat):
    first = stat[0][0]
    if first.endswith(".gguf"):
        meta = gguf_header(first, short=True)[0]
        fits = meta.get("general.architecture") == "qwen35" and meta.get("qwen35.embedding_length") == WIDTH and meta.get("qwen35.block_count", 0) > LAST
        name = re.search(r"(?i)(?<![a-z0-9])(i?q\d\w*|bf16|f16|f32)(?=[.-])", os.path.basename(SHARD.sub("", first)))
        return ("GGUF " + name[1].upper() if name else "GGUF") if fits else ""
    file = Encoder(path)
    return file.format if file.fits() else ""


def found(folders):
    """{name: path} of the .gguf files and folders below each of these folders, up to two levels down. A folder's name ends with "/"."""
    out = {}

    def look(folder, before, depth):
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            name, part = before + e.name, SHARD.search(e.name)
            if e.name.startswith(".") or name in out:
                continue
            if e.name.lower().endswith(".gguf") and not e.name.lower().startswith("mmproj") and not (part and int(part[1]) > 1) and known(e.path):
                out[name] = e.path
            elif e.is_dir():
                if any(os.path.isfile(os.path.join(e.path, n)) for n in ("model.safetensors.index.json", "model.safetensors")) and known(e.path):
                    out[name + "/"] = e.path
                elif depth:
                    look(e.path, name + "/", depth - 1)
    for folder in folders:
        look(str(folder), "", 1)
    return out


def with_eyes(path):
    """The part that looks at reference pictures, from a file beside one that has none: llama.cpp keeps it in mmproj-….gguf. None if there is none."""
    path = str(path)
    here = path if os.path.isdir(path) else os.path.dirname(path)
    for folder in dict.fromkeys((here, os.path.dirname(here))):
        try:
            names = sorted(os.listdir(folder), key=lambda n: (not n.lower().startswith("mmproj"), n))
        except OSError:
            continue
        for name in names:
            other, low = os.path.join(folder, name), name.lower()
            if other == path or not (low.endswith(".gguf") and "mmproj" in low or low.endswith(".safetensors") and "27b" in low and not SHARD.search(name)
                                     or os.path.isfile(os.path.join(other, "model.safetensors.index.json"))):
                continue
            try:
                file = SafeFile(other) if plain(other) else Encoder(other)
                if file.at.get(EYES + "merger.linear_fc2.bias", ("", [0]))[1][0] == WIDTH:
                    return file
            except Exception:
                continue
    return None


# ---- reading

def stream(paths, groups, device, check=lambda: None, part=2 << 20, gap=1 << 20):
    """SafeFile.each() for several files. groups: lists of (name, number of the file, place, bytes). Gives {name: bytes on the card} for one group after the other, while the next is read."""
    from . import loader as L
    sizes, plans = [os.path.getsize(p) for p in paths], []
    whole = [s // L.PAGE * L.PAGE for s in sizes]                                # direct reads end at a whole page
    for group in groups:
        runs, places, at = [], [], 0                                             # [file, first byte, end, place in the buffer]
        for name, n, offset, length in sorted(group, key=lambda g: g[1:3]):
            begin, end = offset // L.PAGE * L.PAGE, -(-(offset + length) // L.PAGE) * L.PAGE
            if runs and runs[-1][0] == n and begin <= runs[-1][2] + gap:
                runs[-1][2] = max(runs[-1][2], end)
            else:
                at += runs[-1][2] - runs[-1][1] if runs else 0
                runs.append([n, begin, end, at])
            places.append((name, runs[-1][3] + offset - runs[-1][1], length))
        plans.append((runs, places, at + (runs[-1][2] - runs[-1][1] if runs else 0)))
    half, lib, fds = max((n for *_, n in plans), default=0), L.library(), []
    memory = reads = None

    def ask(turn):
        reads.submit([(n * L.FILE + at, min(part, min(end, whole[n]) - at), memory.address + turn % 2 * half + place + at - begin)
                      for n, begin, end, place in plans[turn][0] for at in range(begin, min(end, whole[n]), part)])
    try:
        for p in paths:
            fds.append(L.open_direct(p)[0])
        reads, memory = L.Reads(lib, fds, L.THREADS), L.Memory(2 * half, device)
        if plans:
            ask(0)
        for turn, (runs, places, _) in enumerate(plans):
            check()
            if turn + 1 < len(plans):
                ask(turn + 1)
            reads.wait()
            start = turn % 2 * half
            for n, begin, end, place in runs:
                if end > whole[n] and whole[n] < sizes[n]:                       # the few bytes after the last whole page
                    with open(paths[n], "rb") as f:
                        f.seek(whole[n])
                        rest, to = f.read(), start + place + whole[n] - begin
                        memory.data[to:to + len(rest)] = torch.frombuffer(bytearray(rest), dtype=torch.uint8)
            yield {name: memory.data[start + place:start + place + length].to(device, copy=True) for name, place, length in places}
    finally:
        if reads is not None:
            reads.drain()                                                        # the threads write into the memory until then
        if memory is not None:
            memory.close()
        for fd in fds:
            L.forget(fd)
            L.close_file(fd)


class Encoder:
    """The tensors of an encoder under the names that ComfyUI gives them. Used like SafeFile.
    parts: name -> (what is stored: slot -> (number of the file, type, shape, place, bytes), what makes the weight of it, its shape)"""
    def __init__(self, path):
        self.path, self.paths, self.complete = str(path), files_of(path), True
        for p in self.paths:
            if not os.path.isfile(p):
                raise FormatError(f"{p} is missing. Download the missing part of the text encoder.")
        self.parts, self.quant, self.format = {}, {}, ""
        (self._gguf if self.paths[0].endswith(".gguf") else self._safe)()
        self.at = {name: ("BF16", shape, 0, 0) for name, (_, _, shape) in self.parts.items()}

    def fits(self):
        return self.at.get(TABLE, (0, [0, 0]))[1][1] == WIDTH and f"{ROOT}layers.{LAST}.input_layernorm.weight" in self.at

    def check_full(self):
        """Raises if a file is cut off or has parts that were never written."""
        for n, p in enumerate(self.paths):
            here = {f"{name}.{slot}": s[3:] for name, (slots, *_) in self.parts.items() for slot, s in slots.items() if s[0] == n}
            if os.path.getsize(p) < max((at + size for at, size in here.values()), default=0):
                raise FormatError(f"{p} is incomplete. Download it again.")
            check_full(p, here)

    def _typed(self, slot, raw):
        _, kind, shape, *_ = slot
        return raw if isinstance(kind, int) else raw.view(KINDS[kind]).view(shape)

    def _read(self, slot):
        n, _, _, at, size = slot
        with open(self.paths[n], "rb") as f:
            f.seek(at)
            data = f.read(size)
        if len(data) < size:
            raise FormatError(f"{self.paths[n]} is incomplete. Download it again.")
        return self._typed(slot, torch.frombuffer(bytearray(data), dtype=torch.uint8))

    def _made(self, name, raw):
        x = self.parts[name][1](raw)
        return x if self.format == "ComfyUI" else x.to(torch.float32 if name.endswith(FULL) else torch.bfloat16).contiguous()

    def tensor(self, name):
        return self._made(name, {k: self._read(s) for k, s in self.parts[name][0].items()})

    def row(self, name, i):
        """Row i of a table. All its parts have one row for it."""
        slots, make, _ = self.parts[name]
        rows = {}
        for k, (n, kind, shape, at, size) in slots.items():
            step = size // shape[0]
            rows[k] = self._read((n, kind, [1, *shape[1:]], at + i * step, step))
        return make(rows)[0]

    def each(self, groups, device, check=lambda: None):
        """Tensors of one group of names after the other, on the card."""
        units, ends = [], []                                                     # what is read at once, and after how many of them each group is complete
        for names in groups:
            size, unit = 0, []
            for name in names:
                more = sum(s[4] for s in self.parts[name][0].values())
                if unit and size + more > UNIT:
                    units.append(unit)
                    size, unit = 0, []
                size, unit = size + more, unit + [name]
            units.append(unit)
            ends.append(len(units))
        wanted = [[((name, k), s[0], s[3], s[4]) for name in unit for k, s in self.parts[name][0].items()] for unit in units]
        got, reading, done = {}, stream(self.paths, wanted, device, check), set(ends)
        try:
            for i, (unit, raw) in enumerate(zip(units, reading), 1):
                for name in unit:
                    got[name] = self._made(name, {k: self._typed(s, raw.pop((name, k))) for k, s in self.parts[name][0].items()})
                if i in done:
                    yield Tensors(got)
                    got = {}
        finally:
            reading.close()

    def load(self, device, check=lambda: None, block=None, keys=None):
        reading = self.each([list(self.at if keys is None else keys)], device, check)
        try:
            return next(reading)
        finally:
            reading.close()

    # ---- safetensors
    def _safe(self):
        every = {}
        for n, p in enumerate(self.paths):
            file = SafeFile(p)
            self.complete &= file.complete
            for key, (kind, shape, at, size) in file.at.items():
                name = _name(key)
                if name:
                    every[name] = (n, kind, list(shape), at, size)
        config = os.path.join(os.path.dirname(self.paths[0]), "config.json")
        if len(self.paths) > 1 or os.path.isdir(self.path):
            if os.path.isfile(config):
                with open(config, encoding="utf-8") as f:
                    c = json.load(f)
                self.quant = next((q for d in (c, c.get("text_config") or {}) for k in ("quantization_config", "compression_config", "quantization") if isinstance(q := d.get(k), dict)), {})
        ends = lambda *end: any(k.endswith(end) for k in every)
        if ends(".comfy_quant"):
            self.format = "ComfyUI"
            self.parts = {k: ({"x": s}, _same, s[2]) for k, s in every.items()}
            return
        method = str(self.quant.get("quant_method", "")).lower()
        if "bitsandbytes" in method or ends(".quant_state.bitsandbytes__nf4", ".quant_state.bitsandbytes__fp4"):
            raise FormatError(f"{self.path} is packed with bitsandbytes, which we cannot read. {OTHERS}")
        self.format = "FP8" if ends(".weight_scale_inv") else "MLX" if ends(".biases") else "packed" if ends(".weight_packed", ".weight_scale") else "BF16"
        if ends(".qweight"):
            stem, shape = next((k[:-7], s[2]) for k, s in every.items() if k.endswith(".qweight"))
            outputs = every[stem + "scales"][2][-1] if stem + "scales" in every else 0
            self.format = "AWQ" if shape[1] != outputs else "GPTQ"               # AWQ packs the outputs, GPTQ the inputs
        for key, s in every.items():
            stem, _, last = key.rpartition(".")
            pick = lambda *names: {k: every[f"{stem}.{k}"] for k in names if f"{stem}.{k}" in every}
            if last == "qweight":
                slots, bits = pick("qweight", "qzeros", "scales", "g_idx"), int(self.quant.get("bits") or 4)
                n = slots["scales"][2][-1] if "scales" in slots else 0
                if self.format == "AWQ":
                    if bits != 4 or s[2][1] * 8 != n or "qzeros" not in slots:
                        raise FormatError(f"{self.path} is an AWQ file of another kind than GEMM with 4 bits, which we cannot read. {OTHERS}")
                    self.parts[stem + ".weight"] = slots, _awq, [n, s[2][0]]
                else:
                    if 32 % bits or s[2][1] != n:
                        raise FormatError(f"{self.path} is a GPTQ file with {bits} bits, which we cannot read. {OTHERS}")
                    form = str(self.quant.get("checkpoint_format") or self.quant.get("format") or "gptq")
                    self.parts[stem + ".weight"] = slots, functools.partial(_gptq, bits=bits, before="v2" not in form), [n, s[2][0] * 32 // bits]
            elif last == "weight_packed":
                slots, bits = pick("weight_packed", "weight_scale", "weight_zero_point", "weight_g_idx"), self._bits(stem)
                if s[1] not in ("I32", "U32") or 32 % bits or "weight_scale" not in slots:
                    raise FormatError(f"{self.path} is packed as {self.quant.get('format') or s[1]}, which we cannot read. {OTHERS}")
                self.parts[stem + ".weight"] = slots, functools.partial(_packed, bits=bits), [s[2][0], s[2][1] * 32 // bits]
            elif last == "weight" and s[1] == "U32":
                bits = _mlx_bits(self.quant, stem)
                self.parts[key] = pick("weight", "scales", "biases"), functools.partial(_mlx, bits=bits), [s[2][0], s[2][1] * 32 // bits]
            elif last == "weight":
                slots = pick("weight", "weight_scale_inv", "weight_scale", "weight_zero_point")
                shape, make = s[2], _scaled if len(slots) > 1 else _float
                if self.format == "MLX" and key.endswith("conv1d.weight"):
                    shape, make = [shape[0], shape[2], shape[1]], lambda raw: raw["weight"].transpose(1, 2)
                elif self.format == "MLX" and key.endswith("patch_embed.proj.weight"):
                    shape, make = [shape[0], shape[4], *shape[1:4]], lambda raw: raw["weight"].permute(0, 4, 1, 2, 3)
                elif self.format == "MLX" and key.startswith(ROOT) and key.endswith("norm.weight") and not key.endswith(FULL):
                    make = lambda raw: raw["weight"].float() - 1                 # MLX stores 1 + the weight
                self.parts[key] = slots, make, shape
            elif last in ("bias", "A_log", "dt_bias"):
                self.parts[key] = {"weight": s}, _float, s[2]

    def _bits(self, stem):
        """Bits of one matrix in a file of compressed-tensors. Its config names the matrices of every group."""
        groups = [g for g in (self.quant.get("config_groups") or {}).values() if isinstance(g, dict) and g.get("weights")]
        hit = lambda t: re.match(t[3:], stem) if t.startswith("re:") else stem.endswith(t)
        group = next((g for g in groups if any(t != "Linear" and hit(t) for t in g.get("targets") or ())), groups[0] if groups else {})
        return int((group.get("weights") or {}).get("num_bits") or 4)

    # ---- GGUF
    def _gguf(self):
        every, meta = {}, {}
        for n, p in enumerate(self.paths):
            here, tensors = gguf_header(p)
            meta = {**here, **meta}
            every.update({name: (n, *place) for name, place in tensors.items()})
        self.format, arch = "GGUF", meta.get("general.architecture")
        if arch not in ("qwen35", "clip"):
            raise FormatError(f"{self.path} is a GGUF file of {arch or 'an unknown model'}, not of Qwen3.5-27B.")
        for name, s in every.items():
            if s[1] not in GGML:
                raise FormatError(f"{self.path}: {name} has a type of GGUF that we do not know ({s[1]}). {OTHERS}")
        whole = lambda s: ({"x": s}, functools.partial(_ggml, kind=s[1], shape=s[2]), s[2])
        if arch == "clip":
            self.parts = {new: whole(s) for name, s in every.items() if (new := _eye(name))}
            first, second = every.get("v.patch_embd.weight"), every.get("v.patch_embd.weight.1")
            if first and second:                                                 # one for each of two frames
                a, b = whole(first)[1], whole(second)[1]
                self.parts[EYES + "patch_embed.proj.weight"] = {"a": first, "b": second}, lambda raw: torch.stack((a({"x": raw["a"]}).float(), b({"x": raw["b"]}).float()), 2), [*first[2][:2], 2, *first[2][2:]]
            return
        if "token_embd.weight" in every:
            s = every["token_embd.weight"]
            self.parts[TABLE] = {"x": s}, functools.partial(_ggml, kind=s[1]), s[2]
        get = lambda key, other: meta.get(f"{arch}.{key}", other)
        keys, values = get("ssm.group_count", 16), get("ssm.time_step_rank", 48)
        qk = 2 * keys * get("ssm.state_size", 128)
        for name, s in every.items():
            m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
            for theirs, rows, first in _split(m[2], s[2][0], values, qk) if m else ():
                if theirs not in NAMES:
                    continue
                n, kind, shape, at, size = s
                step = size // shape[0]
                slots, make, shape = whole((n, kind, [rows, *shape[1:]], at + first * step, rows * step))
                self.parts[f"{ROOT}layers.{m[1]}.{NAMES[theirs]}"] = slots, functools.partial(_restored, make=make, name=theirs, keys=keys, values=values, qk=qk), \
                    [shape[0], 1, shape[1]] if theirs == "ssm_conv1d.weight" else shape


def _name(key):
    """A tensor's name in this file -> its name in ComfyUI's. None for what the prompt does not need."""
    m = re.match(r"(?:model\.)?(?:visual|vision_tower)\.", key)
    if m:
        return EYES + key[m.end():]
    m = re.match(r"(?:model\.language_model\.|language_model\.model\.|model\.model\.|model\.)?(?=layers\.\d|embed_tokens\.)", key)
    return ROOT + key[m.end():] if m else None


# ---- unpacking. Every function takes {slot: tensor} on the card and gives the weight.

def _same(raw):
    return raw["x"]


def _float(raw):
    return raw["weight"]


def _scaled(raw):
    """FP8 or INT8 with a scale for all, per row, per group or per block."""
    w, inverse = raw["weight"], raw.get("weight_scale_inv")
    scale = raw["weight_scale"] if inverse is None else inverse                  # in Qwen's files, scale_inv is what one multiplies by
    zero = raw.get("weight_zero_point")
    if w.ndim != 2:
        return w.float() * scale.float().view(-1, *[1] * (w.ndim - 1))
    out = torch.empty(w.shape, dtype=torch.bfloat16, device=w.device)
    scale = scale.view(-1, 1) if scale.ndim < 2 else scale
    rows, columns = len(w) // len(scale), w.shape[1] // scale.shape[1]
    step = max(1, CHUNK // (rows * w.shape[1]))
    for i in range(0, len(scale), step):
        s = scale[i:i + step].float().repeat_interleave(rows, 0)
        x = w[i * rows:(i + step) * rows].float().view(len(s), -1, columns)
        if zero is not None:
            x -= zero.view(scale.shape)[i:i + step].float().repeat_interleave(rows, 0)[..., None]
        out[i * rows:(i + step) * rows] = x.mul_(s[..., None]).view(len(s), -1)
    return out


def _fields(words, bits, order=None):
    """[..., n] words of 32 bits -> [..., n * 32 / bits] whole numbers, the lowest bits first."""
    shifts = torch.tensor(order or list(range(0, 32, bits)), dtype=torch.int32, device=words.device)
    return (words[..., None] >> shifts).bitwise_and_((1 << bits) - 1).flatten(-2)


AWQ_ORDER = [0, 16, 4, 20, 8, 24, 12, 28]                                        # a word holds the outputs 0, 2, 4, 6, 1, 3, 5, 7


def _groups(q, zeros, scales, group):
    """q(a, b): the whole numbers of the inputs a to b, [b - a, outputs]. group: which row of scales an input has -> [outputs, inputs] in BF16."""
    k, n = len(group), scales.shape[1]
    out, step = torch.empty((n, k), dtype=torch.bfloat16, device=scales.device), max(1, CHUNK // n // 32) * 32
    for a in range(0, k, step):
        g = group[a:a + step]
        x = q(a, min(k, a + step)).float()
        out[:, a:a + step] = ((x - (zeros[g] if torch.is_tensor(zeros) else zeros)) * scales[g]).T
    return out


def _awq(raw):
    q, scales = raw["qweight"], raw["scales"].float()
    group = torch.arange(len(q), device=q.device) // -(-len(q) // len(scales))
    return _groups(lambda a, b: _fields(q[a:b], 4, AWQ_ORDER), _fields(raw["qzeros"], 4, AWQ_ORDER).float(), scales, group)


def _gptq(raw, bits, before):
    """before: the older layout, which stores the zeros minus 1."""
    q, scales, each = raw["qweight"], raw["scales"].float(), 32 // bits
    k = len(q) * each
    group, zeros = torch.arange(k, device=q.device) // -(-k // len(scales)), 1 << bits - 1
    if raw.get("g_idx") is not None and raw["g_idx"].numel() == k:
        group = raw["g_idx"].long()
    if raw.get("qzeros") is not None and raw["qzeros"].numel():
        z = _fields(raw["qzeros"], bits)[:, :scales.shape[1]]
        if not (z.min() == z.max() and int(z.max()) in (zeros, zeros - 1)):      # the same middle everywhere is a symmetric file, whichever way it was written: Qwen's own does not say
            zeros = z.float() + before
    shifts = torch.arange(0, 32, bits, dtype=torch.int32, device=q.device)[:, None]
    return _groups(lambda a, b: (q[a // each:b // each, None] >> shifts).bitwise_and_((1 << bits) - 1).flatten(0, 1), zeros, scales, group)


def _packed(raw, bits):
    """compressed-tensors stores the number plus 2 ** (bits - 1), and the zeros the same way or as whole numbers."""
    q, scale, zero, half = raw["weight_packed"], raw["weight_scale"].float(), raw.get("weight_zero_point"), 1 << bits - 1
    scale, k = scale.view(-1, 1) if scale.ndim < 2 else scale, q.shape[1] * 32 // bits
    if zero is not None:
        if zero.dtype == torch.int32:                                            # packed along the rows
            shifts = torch.arange(0, 32, bits, dtype=torch.int32, device=q.device)[:, None]
            zero = (zero.view(-1, 1, scale.shape[1]) >> shifts).bitwise_and_((1 << bits) - 1).flatten(0, 1)[:len(scale)] - half
        zero = zero.view(scale.shape).float()
    group = raw["weight_g_idx"].long() if raw.get("weight_g_idx") is not None else torch.arange(k, device=q.device) // -(-k // scale.shape[1])
    out, step = torch.empty((len(q), k), dtype=torch.bfloat16, device=q.device), max(1, CHUNK // k)
    for a in range(0, len(q), step):
        pick = lambda x: (x[a:a + step] if len(x) > 1 else x)[:, group]
        x = (_fields(q[a:a + step], bits) - half).float()
        out[a:a + step] = (x if zero is None else x - pick(zero)) * pick(scale)
    return out


def _mlx_bits(quant, stem):
    own = next((v for k, v in quant.items() if isinstance(v, dict) and _name(k + ".weight") == stem + ".weight"), quant)
    return int(own.get("bits") or 4)


def _mlx(raw, bits):
    q, scales, biases = raw["weight"], raw["scales"].float(), raw["biases"].float()
    k = q.shape[1] * 32 // bits
    out, step = torch.empty((len(q), k), dtype=torch.bfloat16, device=q.device), max(1, CHUNK // k)
    for a in range(0, len(q), step):
        x = _fields(q[a:a + step], bits).float().unflatten(1, (scales.shape[1], -1))
        out[a:a + step] = (x * scales[a:a + step, :, None] + biases[a:a + step, :, None]).flatten(1)
    return out


# ---- GGUF

# number of the type -> name, weights per block, bytes per block
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
        11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 20: ("IQ4_NL", 32, 18), 23: ("IQ4_XS", 256, 136), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
        18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 29: ("IQ1_M", 256, 56), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66)}
NAMES = {"attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight", "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
         "ffn_down.weight": "mlp.down_proj.weight", "attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight", "attn_v.weight": "self_attn.v_proj.weight",
         "attn_output.weight": "self_attn.o_proj.weight", "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight", "ssm_a": "linear_attn.A_log",
         "ssm_dt.bias": "linear_attn.dt_bias", "ssm_alpha.weight": "linear_attn.in_proj_a.weight", "ssm_beta.weight": "linear_attn.in_proj_b.weight", "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
         "attn_gate.weight": "linear_attn.in_proj_z.weight", "ssm_out.weight": "linear_attn.out_proj.weight", "ssm_conv1d.weight": "linear_attn.conv1d.weight", "ssm_norm.weight": "linear_attn.norm.weight"}
EYE_NAMES = {"v.patch_embd.bias": "patch_embed.proj.bias", "v.position_embd.weight": "pos_embed.weight", "v.post_ln": "merger.norm", "mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2",
             "attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2", "ln1": "norm1", "ln2": "norm2"}
VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def gguf_header(path, short=False):
    """(values, tensors: name -> (type, shape, place, bytes)). short: only the values before the list of words."""
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        at = 4

        def take(form):
            nonlocal at
            value, = struct.unpack_from("<" + form, m, at)
            at += struct.calcsize("<" + form)
            return value

        def text():
            nonlocal at
            n = take("Q")
            at += n
            return m[at - n:at].decode("utf-8", "replace")

        def value(kind):
            nonlocal at
            if kind == 8:
                return text()
            if kind != 9:
                return take(sizes[kind])
            kind, n = take("I"), take("Q")
            if kind == 8:                                                        # words, which ComfyUI has itself
                for _ in range(n):
                    at += 8 + struct.unpack_from("<Q", m, at)[0]
            elif kind == 9:
                for _ in range(n):
                    value(9)
            else:
                at += n * struct.calcsize("<" + sizes[kind])
        if m[:4] != b"GGUF":
            raise FormatError(f"{path} is not a GGUF file.")
        if not 2 <= take("I") <= 3:
            raise FormatError(f"{path} has a version of GGUF that we do not know.")
        count, values, meta, tensors = take("Q"), take("Q"), {}, {}
        for _ in range(values):
            key = text()
            if short and key.startswith("tokenizer."):
                return meta, {}
            meta[key] = value(take("I"))
        if short:
            return meta, {}
        for _ in range(count):
            name = text()
            shape = [take("Q") for _ in range(take("I"))][::-1]
            tensors[name] = take("I"), shape, take("Q")
        line = meta.get("general.alignment") or 32
        start = -(-at // line) * line
    size = lambda kind, shape: math.prod(shape) // GGML[kind][1] * GGML[kind][2] if kind in GGML else 0
    return meta, {name: (kind, shape, start + place, size(kind, shape)) for name, (kind, shape, place) in tensors.items()}


def _split(name, rows, values, qk):
    """Newer files keep matrices with the same input in one -> (name, rows, first row) of each."""
    if name == "attn_qkv_gate.weight":                                           # queries, keys and values, then as many rows as values
        v = (rows - qk) // 2
        return ("attn_qkv.weight", qk + v, 0), ("attn_gate.weight", v, qk + v)
    if name == "ssm_beta_alpha.weight":
        return ("ssm_beta.weight", values, 0), ("ssm_alpha.weight", values, values)
    return (name, rows, 0),


def _eye(name):
    if name in EYE_NAMES:
        return EYES + EYE_NAMES[name]
    m = re.fullmatch(r"(?:v\.blk\.(\d+)\.)?(.+)\.(weight|bias)", name)
    return EYES + (f"blocks.{m[1]}." if m[1] else "") + f"{EYE_NAMES[m[2]]}.{m[3]}" if m and m[2] in EYE_NAMES else None


def _ggml(raw, kind, shape=None):
    """Blocks of GGUF -> weights. shape None: one row of a table."""
    x, (name, weights, size) = raw["x"], GGML[kind]
    if shape is None:
        shape = [1, x.numel() // size * weights]
    if weights == 1:
        return x.view(KINDS[name]).view(shape)
    x = x.view(-1, size)
    out, step = torch.empty(len(x), weights, dtype=torch.bfloat16, device=x.device), CHUNK // weights
    for a in range(0, len(x), step):
        out[a:a + step] = blocks(name, x[a:a + step]).reshape(-1, weights)
    return out.view(shape)


def blocks(name, b):
    """[blocks, bytes] -> the weights in 32 bits."""
    half = lambda a: b[:, a:a + 2].contiguous().view(torch.float16).float()
    shifts = lambda *s: torch.tensor(s, dtype=torch.uint8, device=b.device)[:, None]
    nibbles = lambda x: ((x[..., None, :] >> shifts(0, 4)) & 15).flatten(-2)     # all low halves, then all high ones
    if name == "Q8_0":
        return half(0) * b[:, 2:].contiguous().view(torch.int8).float()
    if name == "Q4_0":
        return half(0) * (nibbles(b[:, 2:]).float() - 8)
    if name == "Q4_1":
        return half(0) * nibbles(b[:, 4:]).float() + half(2)
    if name in ("Q5_0", "Q5_1"):
        at = 2 if name == "Q5_0" else 4
        high = ((b[:, at:at + 4, None] >> torch.arange(8, dtype=torch.uint8, device=b.device)) & 1).flatten(1)
        q = (nibbles(b[:, at + 4:]) | high << 4).float()
        return half(0) * (q - 16) if at == 2 else half(0) * q + half(2)
    if name == "Q2_K":
        q = ((b[:, 16:80].reshape(-1, 2, 1, 32) >> shifts(0, 2, 4, 6)) & 3).reshape(-1, 16, 16).float()
        return (half(80) * (b[:, :16] & 15).float())[..., None] * q - (half(82) * (b[:, :16] >> 4).float())[..., None]
    if name == "Q3_K":
        low = ((b[:, 32:96].reshape(-1, 2, 1, 32) >> shifts(0, 2, 4, 6)) & 3).reshape(-1, 256)
        high = ((b[:, None, :32] >> shifts(*range(8))) & 1).reshape(-1, 256)
        scale = (nibbles(b[:, 96:104]) | ((b[:, None, 104:108] >> shifts(0, 2, 4, 6)) & 3).flatten(1) << 4).float() - 32
        return (half(108) * scale)[..., None] * ((low | high << 2).float() - 4).view(-1, 16, 16)
    if name in ("Q4_K", "Q5_K"):
        s = b[:, 4:16]
        scale = torch.cat((s[:, :4] & 63, s[:, 8:] & 15 | s[:, :4] >> 6 << 4), 1).float()
        least = torch.cat((s[:, 4:8] & 63, s[:, 8:] >> 4 | s[:, 4:8] >> 6 << 4), 1).float()
        q = nibbles(b[:, -128:].reshape(-1, 4, 32)).view(-1, 8, 32)
        if name == "Q5_K":
            q = q | ((b[:, None, 16:48] >> shifts(*range(8))) & 1) << 4
        return (half(0) * scale)[..., None] * q.float() - (half(2) * least)[..., None]
    if name == "Q6_K":
        low = nibbles(b[:, :128].reshape(-1, 2, 64)).view(-1, 2, 4, 32)
        high = (b[:, 128:192].reshape(-1, 2, 1, 32) >> shifts(0, 2, 4, 6)) & 3
        return (half(208) * b[:, 192:208].contiguous().view(torch.int8).float())[..., None] * ((low | high << 4).float() - 32).reshape(-1, 16, 16)
    if name in ("IQ4_NL", "IQ4_XS"):
        value = torch.tensor(VALUES, dtype=torch.float32, device=b.device)
        if name == "IQ4_NL":
            return half(0) * value[nibbles(b[:, 2:]).long()]
        low = ((b[:, 4:8, None] >> torch.tensor([0, 4], dtype=torch.uint8, device=b.device)) & 15).flatten(1)
        high = ((b[:, 2:4, None] >> torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=b.device)) & 3).flatten(1)
        return (half(0) * ((low | high << 4).float() - 32))[..., None] * value[nibbles(b[:, 8:].reshape(-1, 8, 16)).long()]
    try:
        import gguf
        return torch.from_numpy(gguf.dequantize(b.cpu().numpy(), gguf.GGMLQuantizationType[name]).copy()).to(b.device)
    except ImportError as e:
        raise FormatError(f"This GGUF file has {name} parts. For them, install the package gguf in ComfyUI's Python: pip install gguf. "
                          "Files named Q2 to Q8 and IQ4 need nothing.") from e


def _restored(raw, make, name, keys, values, qk):
    """Undoes what llama.cpp's converter changes: the order of the value heads, 1 added to the norms, and -exp of A."""
    x = make(raw)

    def grouped(x, dim=0):                                                       # stored by turns, one head of every key, and wanted key by key
        return x.unflatten(dim, (values // keys, keys, -1)).transpose(dim, dim + 1).flatten(dim, dim + 2)
    if name == "ssm_a":
        return grouped((-x.float()).log())
    if name in ("ssm_dt.bias", "ssm_alpha.weight", "ssm_beta.weight", "attn_gate.weight"):
        return grouped(x)
    if name in ("attn_qkv.weight", "ssm_conv1d.weight"):
        x = torch.cat((x[:qk], grouped(x[qk:])))
        return x[:, None] if name == "ssm_conv1d.weight" else x
    if name == "ssm_out.weight":
        return grouped(x, 1)
    return x.float() - 1 if name.endswith("norm.weight") and name != "ssm_norm.weight" else x
