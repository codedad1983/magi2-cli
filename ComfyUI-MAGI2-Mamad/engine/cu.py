"""Minimal launcher: machine code, or PTX text that the driver compiles, on torch's current stream. No compiler and no extra library."""
import ctypes, sys, torch
from types import SimpleNamespace
_drv = None
def _d():
    global _drv
    if _drv is None: _drv = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    return _drv
def failed(r, what):
    """The driver's answer r as an error. 2: the card is full, and the sampler then goes on with less on it. Never the words "CUDA error": ComfyUI's page takes them for a broken driver, whatever stands behind them."""
    if r == 2: return torch.cuda.OutOfMemoryError(f"CUDA out of memory in {what}")
    return RuntimeError(f"The NVIDIA driver stopped {what} (code {r}). Restart ComfyUI. If it happens again, install the newest NVIDIA driver.")
def _ck(r, what):
    if r: raise failed(r, what)
CARDS = "RTX 30, 40 and 50 cards and for the A100, H100 and H200"
def made_for(device=None):
    """Whether this pack has kernels for this card: chips 8.0 (A100), 8.6 and 8.9 (RTX 30 and 40), 9.0 (H100 and H200), 12 (RTX 50)."""
    chip = tuple(torch.cuda.get_device_capability(device))
    return chip in ((8, 0), (8, 6), (8, 9), (9, 0)) or chip[0] == 12
def file_for(name, device=None):
    """The file of this card in place of NAME.sm86 or NAME.sm89: an A100, H100 or H200 needs its own, compiled from the same source."""
    chip = tuple(torch.cuda.get_device_capability(device))
    return name.replace(".sm86", ".sm80") if chip == (8, 0) else name.replace(".sm86", ".sm90").replace(".sm89", ".sm90") if chip == (9, 0) else name
def driver_version():
    """CUDA version of the driver, such as 13020 for 13.2."""
    v = ctypes.c_int()
    _ck(_d().cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion")
    return v.value
def not_loaded(r, what, log):
    """Why the driver refused the kernels."""
    chip = tuple(torch.cuda.get_device_capability())
    if chip == (9, 0): return f"The kernels for H100 and H200 did not load with this NVIDIA driver. Install version 595 or newer and restart. (Code {r} while loading {what}. {log.decode()})"
    if made_for(): return f"NVIDIA driver 580 or newer is needed. Install the newest one and restart the PC. (Code {r} while loading {what}. {log.decode()})"
    return f"The kernels of this version did not load on {torch.cuda.get_device_name()} (chip {chip[0]}.{chip[1]}, code {r}). They are made for {CARDS}."
class Module:
    def __init__(self, image):
        torch.cuda.init()
        torch.cuda.current_stream().synchronize()
        if isinstance(image, str): image = image.encode()
        if image[:4] != b"\x7fELF": image += b"\0"                      # PTX: text
        self.m = ctypes.c_void_p()
        log = ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 2)(5, 6)
        vals = (ctypes.c_void_p * 2)(ctypes.cast(log, ctypes.c_void_p), 8192)
        r = _d().cuModuleLoadDataEx(ctypes.byref(self.m), image, 2, opts, vals)
        if r: raise failed(r, "the kernels") if r == 2 else RuntimeError(not_loaded(r, "the kernels", log.value))
        self.f = {}
        self.sm = {}
    def fn(self, name):
        if name not in self.f:
            f = ctypes.c_void_p()
            _ck(_d().cuModuleGetFunction(ctypes.byref(f), self.m, name.encode()), name)
            self.f[name] = f
        return self.f[name]
    def attr(self, name, a):
        v = ctypes.c_int()
        _ck(_d().cuFuncGetAttribute(ctypes.byref(v), a, self.fn(name)), name)
        return v.value
    def info(self, name): return {k: self.attr(name, a) for k, a in dict(threads=0, smem=1, local=3, regs=4).items()}
    def smem(self, name, n):
        if self.sm.get(name) != n:
            _ck(_d().cuFuncSetAttribute(self.fn(name), 8, n), name)
            self.sm[name] = n
    def __call__(self, name, grid, threads, smem, *args):
        self.smem(name, smem)
        vals = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_void_p() if a is None else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
        ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        grid = (*grid, 1, 1)[:3] if isinstance(grid, tuple) else (grid, 1, 1)
        _ck(_d().cuLaunchKernel(self.fn(name), *grid, threads, 1, 1, smem, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None), name)
def moved(kept, device):
    """A copy of what an attention layer keeps for its next step, with its tensors there. Between the steps they wait in RAM: 144 small tensors between the large ones on the card, and ComfyUI's pool (cudaMallocAsync) finds no room for a large one any more."""
    there = lambda x: x.to(device) if torch.is_tensor(x) else type(x)(map(there, x)) if isinstance(x, (tuple, list)) else x
    return SimpleNamespace(**{name: there(x) for name, x in vars(kept).items()})
