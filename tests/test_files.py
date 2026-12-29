"""The quick way to load the trunk against the simple one, on a made-up file, with tensors across blocks. python tests/test_files.py FOLDER"""
import json, os, struct, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L
from engine.files import SafeFile, TYPES

path = sys.argv[1] + "/files_test.safetensors"
for case, tail in enumerate((0, 1, 4095, 2048)):
    torch.manual_seed(case)
    want, header, at = {}, {}, 0
    for i in range(300):
        dtype = ["F32", "I8", "U8", "BF16"][i % 4]
        shape = [int(n) for n in torch.randint(1, 900, (2,))] if i % 7 else [1]
        size = shape[0] * (shape[1] if len(shape) > 1 else 1) * torch.empty(0, dtype=TYPES[dtype]).element_size()
        want[f"t{i}"], header[f"t{i}"], at = torch.randint(0, 256, (size,), dtype=torch.uint8), dict(dtype=dtype, shape=shape, data_offsets=[at, at + size]), at + size
    names = json.dumps(header).encode()
    names += b" " * (-(8 + len(names)) % 4)
    while (8 + len(names) + at) % 4096 != tail and tail != 2048:                                    # the end of the file at, before and after a page
        want["pad"] = torch.randint(0, 256, ((tail - 8 - len(names) - at) % 4096,), dtype=torch.uint8) if "pad" not in want else want["pad"]
        header["pad"] = dict(dtype="U8", shape=[len(want["pad"])], data_offsets=[at, at + len(want["pad"])])
        names = json.dumps(header).encode()
        names += b" " * (-(8 + len(names)) % 4)
        size = (tail - 8 - len(names) - at) % 4096
        want["pad"] = torch.randint(0, 256, (size,), dtype=torch.uint8)
        header["pad"] = dict(dtype="U8", shape=[size], data_offsets=[at, at + size])
        again = json.dumps(header).encode()
        again += b" " * (-(8 + len(again)) % 4)
        if len(again) == len(names):
            names, at = again, at + size
            break
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(names)) + names + b"".join(v.numpy().tobytes() for v in want.values()))
    for block, part in ((1 << 20, 1 << 16), (256 << 20, 2 << 20), (8192, 4096)):
        file = SafeFile(path)
        assert file.complete
        got = file.load("cpu", block=block, part=part)
        for key, data in want.items():
            t = got.tensor(key)
            assert list(t.shape) == header[key]["shape"] and t.dtype == TYPES[header[key]["dtype"]]
            assert torch.equal(t.contiguous().view(-1).view(torch.uint8), data), (case, block, key)
    for groups, part in (([list(want)], 1 << 16), ([list(want)[i::7] for i in range(7)], 4096), ([[key] for key in list(want)[::9]] + [list(want)[-3:]], 2 << 20)):
        for gap in (0, 1 << 20):
            for keys, got in zip(groups, file.each(groups, "cpu", part=part, gap=gap), strict=True):
                for key in keys:
                    t = got.tensor(key)
                    assert list(t.shape) == header[key]["shape"] and t.dtype == TYPES[header[key]["dtype"]] and torch.equal(t.contiguous().view(-1).view(torch.uint8), want[key]), (case, gap, key)
    print(f"file of {os.path.getsize(path)} bytes ({os.path.getsize(path) % 4096} after the last page): every tensor right")


class Stop(BaseException):
    pass


calls = iter(range(3))


def check():
    if next(calls, None) is None:
        raise Stop


try:
    SafeFile(path).load("cpu", check, block=1 << 20, part=1 << 16)
    raise SystemExit("did not stop")
except Stop:
    print("stopped halfway: clean")
calls = iter(range(3))
try:
    list(SafeFile(path).each([[key] for key in want], "cpu", check))
    raise SystemExit("did not stop")
except Stop:
    print("stopped between two groups: clean")
os.remove(path)

# the SSD's speed, remembered from one session to the next
import tempfile
from types import SimpleNamespace
from engine import settings as S
with tempfile.TemporaryDirectory() as folder:
    with open(folder + "/experts.bin", "wb") as f:
        f.truncate(300 << 20)
    index, S.speeds_file, again = dict(files=[None, folder + "/experts.bin"]), folder + "/user/ssd.json", lambda: (S._speeds.clear(), S._days.clear())
    assert not S.speed_known(index) and S.speed_day(index) is None
    first = S.disk_speed(index, .05)
    assert S.speed_day(index) is None and S.doubt_speed(index, 10., 9., 1e6, 1e6) is None               # measured now: not in doubt
    assert "experts" not in open(S.speeds_file).read()
    again()
    assert S.speed_known(index) and abs(S.disk_speed(index, .05) - first) < 1e-3 and S.speed_day(index)
    speed = S._speeds[S._experts_file(index)[0]]
    assert S.doubt_speed(index, 10., 9., .9e10 * speed, .97e10 * speed) is None and S.speed_known(index)     # nearly as fast
    assert S.doubt_speed(index, 10., 1., .5e10 * speed, .5e10 * speed) is None                                 # the card was the slower one: says nothing about the SSD
    assert "The next clip measures it again" in S.doubt_speed(index, 10., 9., .7e10 * speed, .8e10 * speed)
    assert not S.speed_known(index)
    S.disk_speed(index, .05); again(); S.disk_speed(index, .05); speed = S._speeds[S._experts_file(index)[0]]
    assert S.doubt_speed(index, 10., 0., 1.3e10 * speed, 1.4e10 * speed) and not S.speed_known(index)      # quicker than remembered
    for text in ("", "[1]", '{"a": 1}', "{"):
        open(S.speeds_file, "w").write(text); assert not S.speed_known(index)
    S.speeds_file = folder + "/experts.bin/not a folder/ssd.json"; again(); assert S.disk_speed(index, .05) > 0
print("the SSD's speed: remembered, doubted, measured again")
