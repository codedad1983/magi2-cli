"""QTIP Mix in three files: cut out of the whole one while it is downloaded, and read as if it were whole.

python tests/test_partial.py            a made-up file, no card
python tests/test_partial.py FILE DIR   also the real file, against its three parts in DIR"""
import http.server, json, os, struct, sys, tempfile, threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from engine import download as D, fewer, one_size, partial
from engine.files import SafeFile

# ---- the order is that of 'experts'. The downloads before 2.9.7 were cut by an earlier list: of those, the best of what is there
listed = {name: torch.tensor([list(r) for r in partial.order(name)]).view(36, 16, 256) for name in ("order_2", partial.EARLIER)}
first = lambda n, name="order_2": torch.zeros(36, 16, 256, dtype=torch.bool).scatter_(-1, listed[name][..., :n], True)
assert partial.order() == partial.order("order_2") and all(torch.equal(x.sort(-1).values, torch.arange(256).expand_as(x)) for x in listed.values())
for n, choice in ((128, "50%"), (192, "75%")):
    assert torch.equal(first(n), fewer.active(choice))
    for name in listed:
        index = {"held": n / 256, "stock": [[[("", listed[name].view(576, 256)[k, :n].sort().values)]] for k in range(576)]}
        assert torch.equal(fewer.active(choice, index), first(n, name)) and bool(fewer.earlier(index)) == (name == partial.EARLIER), (name, choice)
assert not fewer.earlier({}) and not fewer.earlier({"held": 1.}) and "25 GB" in fewer.earlier({**index, "held": .75}) and "51 GB" in fewer.earlier({"held": .5, "stock": [[[("", listed[partial.EARLIER].view(576, 256)[k, :128])]] for k in range(576)]})
assert partial.added("x/magi2_qtip_15_mix_50_to_75.safetensors") and not partial.added("magi2_qtip_15_mix_50.safetensors") and not partial.added("magi2_qtip_15_mix.safetensors")

if len(sys.argv) > 2:                                                # ---- the real file
    from engine import pieces

    def bank(index, k, mask):
        """The experts of head k as the card decodes them."""
        card = torch.zeros(index["card_sizes"][k], dtype=torch.uint8)
        for at, ram, skip, span, to, size, *where in one_size._stocked(index, k, mask) if "stock" in index else index["segments"][k]:
            with open(index["files"][at // one_size.FILE], "rb") as f:
                f.seek(at % one_size.FILE + skip)
                data = torch.frombuffer(bytearray(f.read(size)), dtype=torch.uint8)
            for a, b, n in where[0] if where else [(0, to, size)]:
                card[b:b + n] = data[a:a + n]
        side = torch.zeros(2 * one_size.TABLE, dtype=torch.uint8)
        given = []
        with patch.object(one_size, "FORMS", one_size.FORMS), patch("engine.qtip.decode_qtip", lambda *x, rate: given.extend(x)), patch("engine.experts.decode", lambda *x: given.extend(x)):
            one_size.decode(card, 0, index["segments"][k], index["forms"][k], side, index["rows"][k] if "rows" in index else None)
        return [x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x for matrix in given for x in matrix[:3]]
    full = pieces.read_index(sys.argv[1])
    for there in (1, 2, 3):
        with tempfile.TemporaryDirectory() as d:
            for name in sorted(os.listdir(sys.argv[2]), key=lambda n: partial.ENDS.index(n.removeprefix("magi2_qtip_15_mix").removesuffix(".safetensors")))[:there]:
                os.symlink(os.path.join(sys.argv[2], name), os.path.join(d, name))
            path = os.path.join(d, "magi2_qtip_15_mix_50.safetensors")
            index, trunk, same = pieces.read_index(path), one_size.OneSizeTrunk(path), one_size.OneSizeTrunk(sys.argv[1])
            assert index["held"] == (.5, .75, 1.)[there - 1] and max(a - b for a, b in zip(index["slots"], full["slots"])) <= one_size.UNIT and abs(index["gb"] - full["gb"]) < 1e-6
            assert {k: v[:2] for k, v in trunk.at.items()} == {k: v[:2] for k, v in same.at.items()}
            held = torch.ones(36, 16, 256, dtype=torch.bool) if there == 3 else first((128, 192)[there - 1])
            assert torch.equal(fewer.active(("50%", "75%", "75%")[there - 1], index), held if there < 3 else fewer.active("75%"))
            assert fewer.fitting("auto", index)[0] == ("50%", "75%", "auto")[there - 1] and fewer.fitting("50%", index) == ("50%", "")
            for k in (0, 37, 300, 575):
                want = bank(full, k, None)
                for mask in (None, held[k // 16, k % 16] & fewer.active("50%")[k // 16, k % 16]):
                    some = held[k // 16, k % 16] if mask is None else mask
                    assert all(torch.equal(x[some], y[some]) for x, y in zip(bank(index, k, mask), want)), (there, k)
            for key in ("block.layers.5.mlp.moe_mlp.router.weight", "block.layers.20.attention.linear_qkv.weight"):
                assert torch.equal(torch.as_tensor(trunk.file.tensor(key)), torch.as_tensor(same.file.tensor(key)))
        print(f"{there} of the 3 real files: the same weights as in the whole one")
    sys.exit()

# ---- cutting and downloading: two layers with two heads
partial.HEADS, partial.LAYERS = 2, 2
ranking = [bytes(torch.randperm(256, generator=torch.Generator().manual_seed(i)).tolist()) for i in range(4)]
partial.order = lambda *_: ranking
folder = tempfile.TemporaryDirectory()
names, blobs, at = {}, [], 0
EACH = {"W_down.weight": 70_000, "W_down.weight_s_rel": 640, "W_gate_up.weight": 90_000, "W_gate_up.weight_s_rel": 1280}
for layer in (2, 3):
    for name, each in EACH.items():
        x = torch.randint(0, 256, (512, each), dtype=torch.uint8)
        names[f"block.layers.{layer}.mlp.moe_mlp.{name}"] = x
    names[f"block.layers.{layer}.mlp.moe_mlp.W_down.codebook"] = torch.randint(0, 256, (1024, 2), dtype=torch.uint8)
    names[f"block.layers.{layer}.mlp.split.weight"] = torch.randint(0, 256, (333, 100), dtype=torch.uint8)
    names[f"block.layers.{layer}.mlp.moe_mlp.router.weight"] = torch.randint(0, 256, (512, 100), dtype=torch.uint8)
header = {"__metadata__": {"format": "pt"}}
for name, x in names.items():
    header[name] = dict(dtype="U8", shape=list(x.shape), data_offsets=[at, at + x.numel()])
    at += x.numel()
text = json.dumps(header).encode()
whole = struct.pack("<Q", len(text)) + text + b"".join(x.numpy().tobytes() for x in names.values())


def made(step):
    head, runs = partial.cut(whole, step)
    out = bytearray(head)
    for to, source, size in runs:
        assert to == len(out)
        out += source if isinstance(source, bytes) else whole[source:source + size]
    return bytes(out)


class Server(http.server.BaseHTTPRequestHandler):
    protocol_version, asked, bad = "HTTP/1.1", [], 0

    def log_message(self, *_):
        pass

    def do_GET(self):
        a, b = (int(x) for x in self.headers["Range"].removeprefix("bytes=").split("-"))
        Server.asked.append((a, b + 1))
        n = len(Server.asked)
        if n % 41 == 40:                                             # too busy now and then
            self.send_response(503); self.send_header("Content-Length", "0"); self.end_headers()
            return
        data = whole[a:b + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(data))); self.send_header("Content-Range", f"bytes {a}-{b}/{len(whole)}"); self.end_headers()
        if n % 37 == 36 and len(data) > 1000:                        # and a line that breaks
            self.wfile.write(data[:len(data) // 2]); self.close_connection = True
            return
        if n == Server.bad:
            data = bytes(len(data))
        self.wfile.write(data)


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
server.handle_error = lambda *_: None                                # the other side hung up: part of the test
threading.Thread(target=server.serve_forever, daemon=True).start()
import hashlib
with patch.object(D, "PIECE", 3_000_000), patch.object(D, "NEAR", 80_000), patch.object(D, "MOST", 1_000_000), patch.dict(os.environ, HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}", no_proxy="*"):
    for step, end in enumerate(partial.ENDS):
        want = made(step)
        file = D.File(f"magi2_qtip_15_mix{end}.safetensors", "diffusion_models", len(want), hashlib.sha256(want).hexdigest(), ("a/b", "c"), "x", "", cut=(step, len(whole)))
        stop, ticks = threading.Event(), [0]

        def tick():
            ticks[0] += 1
            if part.done > len(want) // 3:
                stop.set()
        Server.asked = []
        part = D.Cut(file, folder.name, stop)
        try:                                                         # stopped after a third, then on
            part.get(tick)
            assert step or not stop.is_set()
        except D.Stopped:
            assert 0 < D._begun(file, folder.name) < len(want)
        D.Cut(file, folder.name, threading.Event()).get()
        assert Path(folder.name, file.name).read_bytes() == want and D.whole(os.path.join(folder.name, file.name), len(want))
        got = sum(b - a for a, b in Server.asked)
        print(f"part {step + 1}: {len(want) / 1e6:.1f} of {len(whole) / 1e6:.1f} MB, fetched {got / 1e6:.1f} MB in {len(Server.asked)} requests")
first = os.path.join(folder.name, "magi2_qtip_15_mix_50.safetensors")
assert len(partial.files(first)) == 3 and partial.files("/x/y.safetensors") == ["/x/y.safetensors"]
together = {k: torch.zeros_like(x) for k, x in names.items()}
for step, path in enumerate(partial.files(first)):
    f, end = SafeFile(path), f"{partial.MORE}{step + 1}" if step else ""
    held = f.tensor(partial.HELD + end)
    for name, x in names.items():
        if f"{name}{end}" in f.at:
            y = f.tensor(name + end)
            if len(x) == 512 and "W_" in name:
                rows = (held[int(name.split(".")[2]) - 2].long() + torch.arange(2)[:, None] * 256).reshape(-1)
                together[name][rows] = y
            else:
                together[name] = y
assert all(torch.equal(together[k], x) for k, x in names.items())
print("the three parts hold every byte of the whole file once")

# ---- the loader's pieces of a head
files = one_size.Files(first)
here = one_size._held(files)
stems = [f"block.layers.2.mlp.moe_mlp.{name}" for name in EACH]
for h in range(2):
    segments = one_size._segments([(0, 256 * each) for each in EACH.values()])
    stock = [[(files.at[s + end][2] + h * (files.at[s + end][3] // 2), ids[0, h]) for end, ids in here] for s in stems]
    order = torch.zeros(256, dtype=torch.long).scatter_(0, torch.cat([ids[0, h] for _, ids in here]), torch.arange(256))
    for n in (256, 192, 128, 8):
        mask = None if n == 256 else torch.zeros(256, dtype=torch.bool).scatter_(0, torch.randperm(256)[:n], True)
        card = torch.zeros(segments[-1][4] + segments[-1][5], dtype=torch.uint8)
        length = 0
        for at, ram, skip, span, _, size, where in one_size._stocked({"segments": [segments], "stock": [stock]}, 0, mask):
            assert at % 4096 == 0 and span % 4096 == 0 and ram == length and skip + size <= span
            length += span
            path, inside = files.parts[at // one_size.FILE].path, at % one_size.FILE
            with open(path, "rb") as f:
                f.seek(inside + skip)
                data = torch.frombuffer(bytearray(f.read(size)), dtype=torch.uint8)
            for a, to, m in where:
                card[to:to + m] = data[a:a + m]
        for (*_, to, size), s, each in zip(segments, stems, EACH.values()):
            x, want = card[to:to + size].view(256, each), names[s].view(2, 256, each)[h]
            x = x[order] if each <= one_size.SMALL else x
            some = torch.ones(256, dtype=torch.bool) if mask is None else mask
            assert torch.equal(x[some], want[some]), (h, n, s)
print("the loader finds every expert in them")
server.shutdown()
folder.cleanup()
print("ok")
