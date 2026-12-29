"""Layers that wait in RAM, without a card: a made-up trunk file, and a card whose two streams run in any order that their events allow.
python tests/test_trunk.py FOLDER"""
import contextlib, json, os, random, struct, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import files, trunk as T

random.seed(1)
path, at, blobs, header = os.path.join(sys.argv[1], "trunk.safetensors"), 0, [], {}
for i in range(40):
    big = 13 if i in (0, 1, 38, 39) else 4
    for name, n in (("a", big * 100_000 + random.randrange(99)), ("b", 4 * random.randrange(1, 9000)), ("c", 4)):
        shape = [n] if name == "a" else [n // 4]
        header[f"block.layers.{i}.{name}"] = dict(dtype="I8" if name == "a" else "F32", shape=shape, data_offsets=[at, at + n])
        blobs.append(torch.randint(0, 100, (n,), dtype=torch.uint8)); at += n
header["final.weight"] = dict(dtype="F32", shape=[3], data_offsets=[at, at + 12]); blobs.append(torch.zeros(12, dtype=torch.uint8))
head = json.dumps(header).encode()
with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head + b"".join(b.numpy().tobytes() for b in blobs))
want = dict(zip(header, blobs))


class Event:
    done = False


class Stream:
    def __init__(self, device=None):
        self.jobs = []
        streams.append(self)

    def wait_event(self, e):
        self.jobs.append(("wait", e))

    def record_event(self):
        e = Event()
        self.jobs.append(("record", e))
        return e


streams, now = [], [None]
main = Stream()


@contextlib.contextmanager
def on(stream):
    now[0] = stream
    yield
    now[0] = None


torch.cuda.Stream, torch.cuda.stream, torch.cuda.current_stream = Stream, on, lambda d=None: main
torch.Tensor.record_stream = lambda self, s: None
copy = torch.Tensor.copy_
torch.Tensor.copy_ = lambda self, src, **k: copy(self, src) if now[0] is None else now[0].jobs.append(("copy", self, src))


def play():
    """Runs what was handed in, the streams in a random order."""
    while any(s.jobs for s in streams):
        ready = [s for s in streams if s.jobs and not (s.jobs[0][0] == "wait" and not s.jobs[0][1].done)]
        assert ready, "both streams wait for each other"
        job = random.choice(ready).jobs.pop(0)
        if job[0] == "record":
            job[1].done = True
        elif job[0] == "copy":
            copy(job[1], job[2])
        elif job[0] == "check":
            for key, x in job[1]:
                assert torch.equal(x.reshape(-1).view(torch.uint8), want[key]), key


file, device = files.SafeFile(path), torch.device("cpu")
sizes, (keys, rest) = T.layer_sizes(file), T.layer_keys(file)
assert rest == ["final.weight"]
for away in ([*range(40)], [5], [0], [0, 39], [*range(2, 38)], [*range(0, 40, 3)], [1, 2, 3, 38], [7, 8], sorted(random.sample(range(40), 17))):
    t = T.Trunk(file, away, device)
    assert t.size == sum(sizes[i] for i in away)
    stay = file.load(device, keys=rest + [k for i in range(40) if i not in away for k in keys[i]])
    for i in range(40):
        if i not in away:
            assert all(torch.equal(stay.tensor(k).view(torch.uint8), want[k]) for k in keys[i])
    for turn in range(30):
        s, tail = T.Shuttle(t, sizes, device), random.random() < .5
        for step in range(3):
            for i in away:
                v = s.get(i)
                views = [(k, v.tensor(k)) for k in keys[i]]
                assert all(x.dtype == files.TYPES[file.at[k][0]] and x.shape == torch.Size(file.at[k][1]) for k, x in views)
                main.jobs.append(("check", views))
                s.done(i)
                if tail and random.random() < .1:
                    play()
        play()
        streams[1:] = []
    t.close()
    print(len(away), "layers in RAM, room on the card", round(len(s.room) / 1e6, 2), "MB: every layer right in every order")
os.remove(path)
