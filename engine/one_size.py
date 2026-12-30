"""Model files with fixed bits per layer from Alisson's MAGI-2-ComfyUI and mesmertech/MAGI-2-INT4-ConvRot.

    ConvRot      signed nibbles [E, R, K / 2], one scale per row
    4 bits       codes [E, R, K / 2], a scale per 16 weights, a scale per row, a table of 16 values
    QTIP         codes [E, R, K / 4], 2 bits, a scale per 64 weights, a scale per row, a trellis table [1024, 2]
    QTIP Mix     the same scales and table, with codes [E, R, 3 * K / 16] for the layers in 1.5 bits

One file or a folder with parts. Both hold the whole model, with the trunk in 4 bits. The weights are rotated as ours are, so the card makes
INT8 weights of them while it reads, and nothing is written. Every step reads every expert: there is nothing to choose, and no 1-bit first step.
An expert's pieces need not start at whole pages of the SSD. The loader reads the pages around them, and the copies to the card leave the rest behind."""
import json
import math
import os
import threading

import torch

from .files import SafeFile, Tensors, check_full
from .loader import CARD_SLOTS, UNIT, Loader
from .pieces import FILE, PAGE

LAYERS_WITH = range(2, 38)
MATRICES = (("W_gate_up", 4096, 512), ("W_down", 512, 2048))
PART, TABLE = 1 << 20, 8192                                              # one read; room for a table
# Bytes per weight -> bits, weights per scale, table name and shape.
FORMS = {(1, 2): (4., 16, "weight_codebook", [16]),
         (1, 4): (2., 64, "weight_codebook_qtip", [1024, 2]),
         (3, 16): (1.5, 64, "weight_codebook_qtip", [1024, 2])}


def _name(layer, w, rest):
    return f"block.layers.{layer}.mlp.moe_mlp.{w}.{rest}"


def parts(path):
    """The files of a model: itself, or those that the folder's index names."""
    path = str(path)
    if not os.path.isdir(path):
        return [path]
    with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as f:
        names = sorted(set(json.load(f)["weight_map"].values()))
    return [os.path.join(path, os.path.basename(name)) for name in names]


class Files:
    """The tensors of all parts. In `at`, the number of the part stands above the 40 bits of the place in it."""
    def __init__(self, path):
        self.path, self.at, self.parts = str(path), {}, []
        for i, part in enumerate(parts(path)):
            if not os.path.isfile(part):
                raise ValueError(f"{part} is missing. Download the missing part of the model.")
            file = SafeFile(part)
            if not file.complete:
                raise ValueError(f"{part} is incomplete: {os.path.getsize(part) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
            self.parts.append(file)
            self.at.update({key: (dtype, shape, i * FILE + at, size) for key, (dtype, shape, at, size) in file.at.items()})

    def tensor(self, key):
        return self.parts[self.at[key][2] // FILE].tensor(key)

    def load(self, device, check, keys):
        result = {}
        for i, file in enumerate(self.parts):
            here = [key for key in keys if self.at[key][2] // FILE == i]
            if here:
                got = file.load(device, check, keys=here)
                result.update({key: got.tensor(key) for key in here})
        return result


def _convrot(file, name):
    """ConvRot INT4 shares the 256-column rotation of the engine. Check the actual tag, since INT8 also uses weight_scale."""
    key = name + ".comfy_quant"
    if key not in file.at:
        return False
    dtype, shape, _, size = file.at[key]
    if dtype != "U8" or shape != [size] or not 0 < size <= 4096:
        return False
    try:
        info = json.loads(bytes(file.tensor(key).tolist()))
    except (ValueError, UnicodeError):
        return False
    return (isinstance(info, dict) and info.get("format") == "convrot_w4a4"
            and info.get("convrot", True) is True and info.get("convrot_groupsize", 256) == 256)


def _check_convrot(file, name, packed):
    weight, scale = file.at.get(name + ".weight"), file.at.get(name + ".weight_scale")
    if not (isinstance(packed, list) and len(packed) in (2, 3) and all(type(n) is int and n > 0 for n in packed) and packed[-1] % 128 == 0
            and weight and weight[0] == "I8" and weight[1] == packed and weight[3] == math.prod(packed)
            and scale and scale[0] == "F32" and scale[1] == packed[:-1] and scale[3] == 4 * math.prod(packed[:-1])
            and _convrot(file, name)):
        raise ValueError(f"{name} needs INT4 ConvRot weights with one scale per row, and this file has others. Choose another model in 'Load Model'.")


def is_one(path):
    """True for such a file or folder. Reads headers and at most one small tag per part."""
    try:
        name = _name(2, "W_gate_up", "weight").removesuffix(".weight")
        for p in parts(path):
            if os.path.isfile(p):
                f = SafeFile(p)
                if name + ".weight_s_rel" in f.at or _convrot(f, name):
                    return True
        return False
    except (OSError, ValueError, KeyError):
        return False


# ---- the experts

def read_index(path):
    """Where the pieces of every head lie. The keys that pieces.read_index gives, and besides
        segments   [head] -> (place in the file, place in RAM, bytes before the piece, bytes to read, place on the card, bytes of the piece) of each piece
        forms      [head] -> (bits, weights per scale, name of the table) of its two matrices
        gb, bits   what a step reads, and the bits per weight"""
    file = Files(path)
    for part in file.parts:
        check_full(part.path, {key: part.at[key][2:] for key in (_name(layer, w, "weight") for layer in LAYERS_WITH for w, *_ in MATRICES) if key in part.at})
    segments, forms, codes, weights = [], [], 0, 0
    convrot = _name(2, "W_gate_up", "weight_scale") in file.at and _name(2, "W_gate_up", "weight_s_rel") not in file.at
    for layer in LAYERS_WITH:
        places, form = [], []
        for w, rows, width in MATRICES:
            if convrot:
                stem = _name(layer, w, "weight").removesuffix(".weight")
                _check_convrot(file, stem, [4096, rows, width // 2])
                places.extend(file.at[stem + suffix][2:] for suffix in (".weight", ".weight_scale"))
                form.append((4., width, None))
                codes, weights = codes + places[-2][1], weights + 4096 * rows * width
                continue
            try:
                dtype, shape, at, size = file.at[_name(layer, w, "weight")]
                bits, group, table, table_shape = next(f for (a, b), f in FORMS.items() if list(shape) == [4096, rows, width * a // b])
                if bits < 4 and (dtype != "U8" or size != 4096 * rows * shape[-1]):
                    raise KeyError
                want = {"weight_s_rel": ("F8_E4M3", [4096, rows, width // group]), "weight_s_channel": ("F32", [4096, rows]), table: ("F32", table_shape)}
                if any((file.at[_name(layer, w, k)][0], list(file.at[_name(layer, w, k)][1])) != v for k, v in want.items()):
                    raise KeyError
            except (KeyError, StopIteration):
                raise ValueError(f"{path} holds experts in a form that this version cannot read (layer {layer}, {w}). Update these nodes, or choose another model in Load Model.") from None
            places += [(at, size), *(file.at[_name(layer, w, k)][2:] for k in ("weight_s_rel", "weight_s_channel"))]
            form.append((bits, group, table))
            codes, weights = codes + size, weights + 4096 * rows * width
        if form[0][0] != form[1][0]:
            raise ValueError(f"Layer {layer} has different bit widths for gate/up and down. These nodes cannot read that: choose another model in 'Load Model'.")
        for h in range(16):
            ram, card, pieces = 0, 0, []
            for at, size in places:
                size //= 16
                start = at + h * size
                skip = start % PAGE                                         # FILE is a multiple of a page
                span = -(-(skip + size) // PAGE) * PAGE
                pieces.append((start - skip, ram, skip, span, card, size))
                ram, card = ram + span, -(-(card + size) // 256) * 256
            segments.append(pieces)
            forms.append(form)
    slot = -(-max(max(p[-1][1] + p[-1][3], p[-1][4] + p[-1][5]) for p in segments) // UNIT) * UNIT
    bits = round(codes * 8 / weights, 3)
    files = [f.path for f in file.parts]
    return dict(name=str(path), files=files, pieces=[slot], slot=slot, side_bytes=2 * TABLE, side=None, folder=None, error={}, levels={f"{bits:g}": [0]}, bits=bits, segments=segments, forms=forms,
                file=file, convrot=convrot, gb=sum(p[5] for s in segments for p in s) / 1e9, id=str([(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in files]))


class Region:
    """What stays of one head: the first bytes of it in RAM, or all of it on the card."""
    def __init__(self, start, size, on_card):
        self.start, self.size, self.on_card, self.there, self.idle = start, size, on_card, False, threading.Event()
        self.idle.set()

    def clear(self):
        self.there = False


class OneSizeLoader(Loader):
    """Nothing changes from step to step: some heads stay on the card, of all others the same part stays in RAM, and the rest is read again."""
    def _fill_side(self):
        self.side.zero_()
        for k in range(0, self.N, 16):                                      # a broken download can be zeros in the middle
            for m in (0, len(self.index["segments"][k]) // 2):
                at, _, skip, _, _, size = self.index["segments"][k][m]
                with open(self.index["files"][at // FILE], "rb") as f:
                    f.seek(at % FILE + skip + size // 2)
                    if not any(f.read(PAGE)):
                        raise ValueError(f"{self.index['files'][at // FILE]}: the experts of layer {k // 16 + 2} are missing. Download the file again.")
        for k in range(self.N):
            for m, (w, *_) in enumerate(MATRICES):
                if k % 16 == 0 and self.index["forms"][k][m][2] is not None:
                    table = self.index["file"].tensor(_name(k // 16 + 2, w, self.index["forms"][k][m][2])).contiguous().view(-1).view(torch.uint8)
                    self.side[k:k + 16, m * TABLE:m * TABLE + len(table)] = table
        self._file_tails()

    def _file_tails(self):
        self.ends = [os.path.getsize(p) // PAGE * PAGE for p in self.index["files"]]
        tails = sorted((k, i) for k in range(self.N) for i, (at, _, _, span, _, _) in enumerate(self.index["segments"][k]) if at % FILE + span > self.ends[at // FILE])
        self.tails = {}                                                     # the last bytes of a file, less than a page: direct reads cannot bring them
        if tails:
            room = self._memory(len(tails) * PAGE)
            for n, (k, i) in enumerate(tails):
                at, _, skip, _, card, size = self.index["segments"][k][i]
                place, end = at % FILE + skip, self.ends[at // FILE]
                first = max(place, end)
                with open(self.index["files"][at // FILE], "rb") as f:
                    f.seek(first)
                    data = f.read(place + size - first)
                    if len(data) != place + size - first:
                        raise OSError("The experts file ends too early. Press Download in 'Load Model': it completes the file.")
                room[n * PAGE:n * PAGE + len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                self.tails.setdefault(k, []).append((room, n * PAGE, len(data), card + first - place))

    def _share_for(self):
        if self.shared_for == self.card_bytes:
            return
        for region in self.regions.values():
            region.idle.wait()
        self.regions, n = {}, min(self.N, self.card_bytes // self.slot_bytes)
        chosen = [k for k in range(self.N) if (k + 1) * n // self.N > k * n // self.N]
        for i, k in enumerate(chosen):
            self.regions[k] = Region(self.card_start + i * self.slot_bytes, self.slot_bytes, True)
        left = [k for k in range(self.N) if k not in self.regions]
        if self.arena is not None and left:
            units = len(self.arena) // UNIT
            for i, k in enumerate(left):
                a, b = units * i // len(left), units * (i + 1) // len(left)
                if b > a:
                    self.regions[k] = Region(a * UNIT, min(b - a, self.slot_bytes // UNIT) * UNIT, False)
        self.shared_for = self.card_bytes

    def _reads(self, k, a, b, address):
        """Brings the bytes from a to b of head k to `address`."""
        result = []
        for at, ram, _, span, _, _ in self.index["segments"][k]:
            low, high = max(a, ram), min(b, ram + span, ram + self.ends[at // FILE] - at % FILE)
            result += [(at + p - ram, min(PART, high - p), address + p - a) for p in range(low, high, PART)]
        return result

    def _copies(self, k, a, b, source, start, to=0):
        """Takes the pieces in the bytes from a to b, which lie at `start` in `source`, to their places on the card."""
        result = []
        for at, ram, skip, _, card, size in self.index["segments"][k]:
            first = ram + skip
            low, high = max(a, first), min(b, first + size, ram + self.ends[at // FILE] - at % FILE)
            if low < high:
                result.append((source, start + low - a, high - low, to + card + low - first))
        return result

    def warm(self, plan, card_gb, go_on):
        if self.running or self.arena is None:
            return 0
        self.card_bytes, self.card_start, total = int(card_gb * 1e9) // UNIT * UNIT, CARD_SLOTS * self.slot_bytes, 0
        try:
            self._share_for()
            for k, region in sorted(self.regions.items()):
                if not go_on():
                    break
                if not region.on_card and not region.there:
                    total += self.reads.submit(self._reads(k, 0, region.size, self.arena.data_ptr() + region.start))
                    region.there = True
                    if len(self.reads.flying) > 4:
                        self.reads.wait()
            while self.reads.flying:
                self.reads.wait()
        except BaseException:
            self.reads.drain()
            self.regions, self.shared_for = {}, None                        # a read may have failed halfway
            raise
        return total

    def _request(self, r, k):
        if k == 0:
            self.plan.begin(r)
            self._share_for()
        if k % 16 == 0:
            self.plan.layer(k // 16)
        region = self.regions.get(k)
        size = self.index["slots"][k] if "slots" in self.index else self.slot_bytes
        on_card, reads, copies = region is not None and region.on_card, [], []
        kept = region.size if region and (not on_card or region.there) else 0           # of the first bytes, nothing passes through the ring
        at, back = self.ring.take(size - kept)
        if self.stopping:
            return None
        if region and not on_card:
            region.idle.wait()
            if not region.there:
                reads += self._reads(k, 0, kept, self.arena.data_ptr() + region.start)
            copies += self._copies(k, 0, kept, self.arena, region.start)
            region.idle.clear()
        to = region.start if on_card else 0
        if kept < size:
            reads += self._reads(k, kept, size, self.ring.data.data_ptr() + at)
            copies += self._copies(k, kept, size, self.ring.data, at, to)
        if not (on_card and region.there):
            copies += [(room, a, n, to + p) for room, a, n, p in self.tails.get(k, ())]
        if region:
            region.there = True
        if k == self.N - 1:
            self.plan.end()
            if hasattr(self.plan, "rows_of"):                                 # several generations: one choice for all of them
                self.plan.means[-1] = self.index["bits"]
        return torch.zeros(256, dtype=torch.int64), torch.full((1,), -1, dtype=torch.int64), reads, copies, region, back

    def get(self, key, check=lambda: None):
        bank = super().get(key, check)
        k = (key[0] - 2) * 16 + key[1]
        region = self.regions.get(k)
        start = region.start if region and region.on_card else self.held
        data, side, segments, forms = bank["data"], bank["side"], self.index["segments"][k], self.index["forms"][k]
        bank["decode"] = lambda: decode(data, start, segments, forms, side)                # must not name `bank`: it would keep itself, and the card's memory, alive
        return bank


def decode_convrot(gate, gate_scale, down, down_scale):
    """Reuse the card's INT4 unpacker and its row layout. Each nibble is signed, with no group scaling."""
    from .experts import decode as unpack
    table = torch.arange(-8, 8, device=gate.device, dtype=torch.float32).roll(8)
    one = torch.ones(1, device=gate.device).to(torch.float8_e4m3fn)

    def parts(codes, scale):
        return codes, one.expand(*codes.shape[:-1], codes.shape[-1] // 8), scale, table
    return unpack(parts(gate, gate_scale), parts(down, down_scale))


def decode(card, start, segments, forms, tables):
    """The weights of one head in INT8, as experts.decode_planes gives them."""
    given = []
    if forms[0][2] is None:
        for m, (_, rows, _) in enumerate(MATRICES):
            codes, row = (card[start + p[4]:start + p[4] + p[5]] for p in segments[2 * m:2 * m + 2])
            given.extend((codes.view(256, rows, -1), row.view(torch.float32).view(256, rows)))
        return decode_convrot(*given)
    for m, ((_, rows, _), (bits, _, _)) in enumerate(zip(MATRICES, forms)):
        codes, scales, row = (card[start + p[4]:start + p[4] + p[5]] for p in segments[3 * m:3 * m + 3])
        table = tables[m * TABLE:(m + 1) * TABLE].view(torch.float32)
        given.append([codes.view(256, rows, -1), scales.view(torch.float8_e4m3fn).view(256, rows, -1), row.view(torch.float32).view(256, rows), table[:16] if bits == 4 else table.view(1024, 2)])
    gate, down = (f[0] for f in forms)
    if gate != down:
        raise ValueError("The two matrices of an expert have different numbers of bits. This version cannot read that: choose another model in Load Model.")
    if gate == 4:
        from .experts import decode as unpack
        return unpack(*given)
    from .qtip import decode_qtip
    return decode_qtip(*given, rate=gate)


# ---- the trunk

def int8(codes, scales, table):
    """4-bit codes [R, K / 2] -> the INT8 weights [R, K], which the row scales belong to."""
    out = torch.empty((len(codes), 2 * codes.shape[1]), dtype=torch.int8, device=codes.device)
    for i in range(0, len(codes), 4096):
        c, s = codes[i:i + 4096].view(torch.uint8).int(), scales[i:i + 4096].float()
        w = table.float()[torch.stack((c & 15, c >> 4), -1).flatten(1)]
        out[i:i + 4096] = (w.unflatten(1, (s.shape[1], -1)) * s[:, :, None]).flatten(1).round_().clamp_(-127, 127)
    return out


def signed_int4(packed):
    """Two signed values per byte, even column first. The row scales apply unchanged."""
    packed = packed.view(torch.int8)
    out = torch.empty((len(packed), 2 * packed.shape[1]), dtype=torch.int8, device=packed.device)
    for i in range(0, len(packed), 4096):
        rows = packed[i:i + 4096]
        out[i:i + 4096, 0::2] = (rows << 4) >> 4
        out[i:i + 4096, 1::2] = rows >> 4
    return out


class OneSizeTrunk:
    """The trunk of such a file under the names and in the form of ours: INT8 matrices with a scale per row."""
    PARTS = ("weight", "weight_s_rel", "weight_codebook")

    def __init__(self, path):
        from .settings import ZEROS
        self.path, self.file, self.complete, self.at, self.quantised = str(path), Files(path), True, {}, set()
        self.convrot = set()
        given = {key: place for key, place in self.file.at.items() if ".moe_mlp.W_" not in key and not key.endswith("comfy_quant")}
        for key, (dtype, shape, at, size) in given.items():
            name, _, rest = key.rpartition(".")
            if rest == "weight" and f"{name}.weight_scale" in given and f"{name}.weight_s_rel" not in given:
                _check_convrot(self.file, name, shape)
                if len(shape) != 2:
                    raise ValueError(f"{name} needs a matrix.")
                self.convrot.add(name)
                self.at[key] = "I8", [shape[0], 2 * shape[1]], at, 2 * size
            elif f"{name}.weight_s_rel" not in given:
                self.at[key] = dtype, shape, at, size
            elif rest == "weight":
                if f"{name}.weight_codebook" not in given or given[f"{name}.weight_s_rel"][1][1] * 8 != shape[1]:
                    raise ValueError(f"{path} holds {name} in a form that this version cannot read. Update these nodes, or choose another model in Load Model.")
                self.quantised.add(name)
                self.at[key] = "I8", [shape[0], 2 * shape[1]], at, 2 * size
                self.at[key + "_scale"] = "F32", [shape[0]], at, 4 * shape[0]

        for part in self.file.parts:
            places = {key: place[2:] for key, place in part.at.items() if key in given}
            # Only signed ConvRot stores the unused text rows as zero bytes.
            # QTIP and W4A8 also use I8, but their codebook stores zeros as 0x33.
            if ZEROS in places and ZEROS.removesuffix(".weight") in self.convrot:
                at, size = places[ZEROS]
                places[ZEROS] = at, size * 5 // 6
            check_full(part.path, places)

    def _sources(self, key):
        name, _, rest = key.rpartition(".")
        if name not in self.quantised:
            return [key]
        return [f"{name}.{p}" for p in self.PARTS] if rest == "weight" else [f"{name}.weight_s_channel"]

    def _make(self, key, got):
        if key.endswith(".weight") and key[:-7] in self.convrot:
            return signed_int4(got[key])
        found = [got[s] for s in self._sources(key)]
        return int8(*found) if len(found) > 1 else found[0]

    def tensor(self, key):
        return self._make(key, {s: self.file.tensor(s) for s in self._sources(key)})

    def load(self, device, check=lambda: None, keys=None, place=None, most=2 << 30):
        """As SafeFile.load: on the card, or where place(key) says. The INT8 weights are always made on the card."""
        order, tensors, size, group = sorted(self.at if keys is None else keys, key=lambda key: self.at[key][2]), {}, 0, []
        worker = "cuda" if place is not None and torch.cuda.is_available() else device
        for i, key in enumerate(order):
            group.append(key)
            size += sum(self.file.at[s][3] for s in self._sources(key))
            if size < most and i + 1 < len(order):
                continue
            got = self.file.load(worker, check, dict.fromkeys(s for g in group for s in self._sources(g)))
            for g in group:
                made = self._make(g, got)
                if place is None:
                    tensors[g] = made
                else:
                    place(g).copy_(made.contiguous().view(-1).view(torch.uint8))
                    tensors[g] = place(g)
            del got, made
            size, group = 0, []
        return Tensors(tensors)
