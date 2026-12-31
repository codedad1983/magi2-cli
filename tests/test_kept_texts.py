"""Encoded prompts on the disk: the same bits, and never those of another prompt, reference or file. python tests/test_kept_texts.py COMFYUI (a folder), without a card"""
import os, sys, tempfile, time
from types import SimpleNamespace as N
sys.path[:0] = [sys.argv[1], os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import numpy as np, torch
from engine import kept_texts as K, references as R

home = tempfile.mkdtemp(); where, encoder = os.path.join(home, "texts"), os.path.join(home, "qwen.safetensors")
head = b'{"a":{"dtype":"U8","shape":[92],"data_offsets":[0,92]}}'; open(encoder, "wb").write(len(head).to_bytes(8, "little") + head + b"a" * 92)          # the usual kind of file
asked = []


def make(prompts):
    asked.append(list(prompts))
    return [torch.randn(5 + len(p), 16).bfloat16() for p in prompts]


get = lambda prompts, groups=(), **more: K.encode(make, encoder, prompts, groups, "cpu", where=where, **more)
same = lambda a, b: len(a) == len(b) and all(torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))
first, made = get(["a secret fox", "rain"]); assert made == 2 and len(os.listdir(where)) == 2
again, made = get(["a secret fox", "rain"]); assert made == 0 and same(first, again) and len(asked) == 1
both, made = get(["snow", "rain"]); assert made == 1 and asked[-1] == ["snow"] and same(both[1:], first[1:]), "only what is missing"
assert not any(b"secret" in open(os.path.join(where, f), "rb").read() or "secret" in f for f in os.listdir(where)), "the words are nowhere"

# everything that shapes the result makes another file
picture = lambda v: R.Group("image", image=np.full((8, 8, 3), v, np.uint8))
film = lambda fps: R.Group("video", video_frames=np.zeros((4, 8, 8, 3), np.uint8), video_fps=fps)
ways = [((), ["rain"]), ((picture(1),), ["rain"]), ((picture(2),), ["rain"]), ((film(24.),), ["rain"]), ((film(25.),), ["rain"]), ((picture(1), film(24.)), ["rain"]), ((film(24.), picture(1)), ["rain"]), ((), ["rain "]), ((), [[1, 2]]), ((), [[1, 3]]), ((), [""])]
names = [K.paths(encoder, p, g, "cpu", where)[0] for g, p in ways]
assert len(set(names)) == len(names) and names == [K.paths(encoder, p, g, "cpu", where)[0] for g, p in ways]
open(encoder, "ab").write(b"b"); assert K.paths(encoder, ["rain"], (), "cpu", where)[0] not in names, "another file of the encoder"
real, K._maker = K._maker, lambda device: "another ComfyUI"; assert K.paths(encoder, ["rain"], (), "cpu", where)[0] not in names; K._maker = real

# a broken file, no file, no room, switched off
text, _ = get(["wind"]); path = K.paths(encoder, ["wind"], (), "cpu", where)[0]
for broken in (b"", open(path, "rb").read()[:-7], b"x" * 4000):
    open(path, "wb").write(broken); new, made = get(["wind"]); assert made == 1 and same(new, get(["wind"])[0])
K.write(path, torch.full((3, 16), float("nan")).bfloat16()); assert get(["wind"])[1] == 1
count = len(os.listdir(where)); assert get(["off"], keep=False)[1] == 1 and get(["wind"], keep=False)[1] == 1 and len(os.listdir(where)) == count
keep, K.write = K.write, lambda *a: (_ for _ in ()).throw(OSError("disk full")); assert get(["full"])[1] == 1; K.write = keep
keep, K.stamp = K.stamp, lambda p: (_ for _ in ()).throw(OSError("gone")); assert get(["gone"])[1] == 1; K.stamp = keep
def stopped(prompts): raise KeyboardInterrupt
try: K.encode(stopped, encoder, ["stop"], (), "cpu", where=where); raise SystemExit("went on")
except KeyboardInterrupt: pass

# the ones used last stay, and nothing else in the folder is touched
for f in os.listdir(where): os.remove(os.path.join(where, f))
open(os.path.join(where, "mine.safetensors"), "wb").write(b"m" * 9000)
K.MOST = 1000
paths = [K.paths(encoder, [str(i)], (), "cpu", where)[0] for i in range(6)]
for i, p in enumerate(paths):
    K.write(p, torch.zeros(8, 16).bfloat16()); os.utime(p, (time.time() - 100 + i,) * 2)
K.read(paths[0]); K.clean(where)
assert os.path.exists(paths[0]) and os.path.exists(paths[5]) and not os.path.exists(paths[1]) and sum(os.path.getsize(p) for p in paths if os.path.exists(p)) <= 1000 and os.path.exists(os.path.join(where, "mine.safetensors"))
print("kept prompts: the same bits, other files for other prompts, broken ones are made again, the oldest go")
