"""Every chip gets its own kernels for the experts, and an H100 or H200 those that its driver can load. python tests/test_chips.py, without a card"""
import base64, contextlib, os, sys, zlib
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import cu, experts as X

got, chip, driver = [], None, None
X._Module = lambda code, new: got.append((code, new))
torch.cuda.device, torch.cuda.get_device_capability, torch.cuda.get_device_name = lambda i: contextlib.nullcontext(), lambda *a: chip, lambda *a: "a card"
cu.driver_version = lambda: driver
unpack = lambda text: zlib.decompress(base64.b85decode(text))
for chip, driver, text in (((12, 0), 13000, X.PTX120), ((12, 0), 13020, X.PTX120), ((8, 9), 13000, X.BIN86), ((8, 6), 13020, X.BIN86), ((8, 0), 13000, X.BIN80), ((8, 0), 13020, X.BIN80),
                           ((9, 0), 13000, X.BIN90), ((9, 0), 13010, X.BIN90), ((9, 0), 13020, X.PTX80), ((9, 0), 13030, X.PTX80)):
    X._modules.clear(); X._module("cuda:0")
    assert got.pop() == (unpack(text), chip[0] == 12), (chip, driver)
    said = cu.not_loaded(222, "the expert kernels", b"")
    assert ("595" in said) == (chip == (9, 0)) and ("580" in said) == (chip != (9, 0)), said
ptx = unpack(X.PTX80).decode()
assert ".version 9.2" in ptx and ".target sm_90" in ptx               # the version of 13.2: raise the number in _hopper() with it
names = {line.split("(")[0].split()[-1] for line in ptx.splitlines() if ".entry " in line}
assert names and all(unpack(text)[:4] == b"\x7fELF" and all(name.encode() in unpack(text) for name in names) for text in (X.BIN90, X.BIN86, X.BIN80))
print(f"Kernels of the experts: every chip gets its own, {len(names)} in each.")
