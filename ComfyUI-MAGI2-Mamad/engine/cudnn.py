"""Convolutions from the cuDNN 9 that comes with PyTorch, called directly: with 8-bit numbers, or 16-bit sums, which PyTorch itself doesn't offer. No compiler, no extra library.
The numbers below are those of cudnn_graph_v9.h; they stay the same in all of cuDNN 9."""
import ctypes, os, sys, time
from ctypes import c_int, c_int64, c_void_p, byref
import torch

FLOAT, HALF, FP8 = 0, 2, 12
_HANDLE, _DTYPE, _BOOL, _INT64, _DOUBLE, _PTR, _CONV_MODE, _HEUR, _PW_MODE, _DESC = 0, 1, 2, 3, 5, 6, 7, 8, 14, 15       # cudnnBackendAttributeType_t
_lib = None


class Refused(RuntimeError):
    """cuDNN can't do this convolution on this card."""


def _open():
    """PyTorch has already loaded it, so its name alone is enough. If not: the places where PyTorch keeps it."""
    windows, places, why = sys.platform == "win32", [os.path.join(os.path.dirname(torch.__file__), "lib")], ""
    try:
        import nvidia.cudnn
        places += [os.path.join(p, "bin" if windows else "lib") for p in nvidia.cudnn.__path__]
    except ImportError:
        pass
    name = "cudnn64_9.dll" if windows else "libcudnn.so.9"
    for path in (name, *(os.path.join(p, name) for p in places)):
        try:
            return ctypes.WinDLL(path) if windows else ctypes.CDLL(path)
        except OSError as e:
            why = str(e)
    raise OSError(why)


def lib():
    global _lib
    if _lib is None:
        if not 9 <= (torch.backends.cudnn.version() or 0) // 10000 < 10:
            raise Refused(f"cuDNN {torch.backends.cudnn.version()}")
        try:
            _lib = _open()
            _lib.cudnnBackendSetAttribute.argtypes = [c_void_p, c_int, c_int, c_int64, c_void_p]
            _lib.cudnnBackendGetAttribute.argtypes = [c_void_p, c_int, c_int, c_int64, c_void_p, c_void_p]
            _lib.cudnnCreate.argtypes = [c_void_p]
            _lib.cudnnBackendCreateDescriptor.argtypes = [c_int, c_void_p]
            _lib.cudnnBackendFinalize.argtypes = _lib.cudnnBackendDestroyDescriptor.argtypes = [c_void_p]
            _lib.cudnnBackendExecute.argtypes = [c_void_p] * 3
            _lib.cudnnSetStream.argtypes = [c_void_p] * 2
        except (OSError, AttributeError) as e:
            _lib = None
            raise Refused(str(e)) from None
    return _lib


class Full(Refused, torch.cuda.OutOfMemoryError):
    """The card is full, for cuDNN itself."""


def _ok(status, what):
    if status:
        if status == 4000:
            raise Full(f"cuDNN has too little memory in {what}")
        raise Refused(f"cuDNN error {status} in {what}")


class Desc:
    def __init__(self, kind):
        self.d, self.keep = c_void_p(), []
        _ok(lib().cudnnBackendCreateDescriptor(c_int(kind), byref(self.d)), f"descriptor {kind}")

    def __del__(self):
        if self.d and _lib is not None:
            _lib.cudnnBackendDestroyDescriptor(self.d)

    def set(self, name, kind, *values):
        if kind == _DESC:
            self.keep += values                                    # a descriptor needs the ones inside it
            values = [v.d for v in values]
        make = {_HANDLE: c_void_p, _BOOL: ctypes.c_bool, _INT64: c_int64, _DOUBLE: ctypes.c_double, _PTR: c_void_p, _DESC: c_void_p}.get(kind, c_int)
        _ok(lib().cudnnBackendSetAttribute(self.d, name, kind, len(values), (make * len(values))(*[getattr(v, "value", v) for v in values])), f"attribute {name}")
        return self

    def done(self):
        _ok(lib().cudnnBackendFinalize(self.d), "finalize")
        return self


def last(dims):
    """Strides with the channels last, also where a side is 1."""
    s, all_ = [0] * len(dims), dims[1]
    s[1] = 1
    for i in range(len(dims) - 1, 1, -1):
        s[i], all_ = all_, all_ * dims[i]
    s[0] = all_
    return s


def _tensor(uid, dims, dtype, inside=False):
    t = Desc(17).set(901, _DTYPE, dtype).set(902, _INT64, *dims).set(903, _INT64, *last(dims)).set(906, _INT64, uid).set(900, _INT64, 16)
    return (t.set(907, _BOOL, True) if inside else t).done()


def _pointwise(mode, x, b, y):
    how = Desc(0).set(0, _PW_MODE, mode).set(1, _DTYPE, FLOAT).done()
    return Desc(13).set(750, _DESC, how).set(751, _DESC, x).set(752, _DESC, b).set(753, _DESC, y).done()


class Convs:
    """One per card, which has to be the current one. Remembers the plan of every shape."""
    def __init__(self, tries=2):
        self.h, self.plans, self.able, self.work, self.tries, self.spent = c_void_p(), {}, {}, None, tries, 0.
        torch.cuda.init()
        _ok(lib().cudnnCreate(byref(self.h)), "create")

    def _plans(self, x, w, y, pad, stride, how, most):
        n, eight, wide = len(pad), how == "fp8", [1, y[1]] + [1] * len(pad)
        given = FP8 if eight else HALF
        X, W, Y, C = _tensor(1, x, given), _tensor(2, w, given), _tensor(4, y, HALF), _tensor(5, y, FLOAT, True)
        conv = Desc(1).set(100, _DTYPE, HALF if how == "half" else FLOAT).set(101, _CONV_MODE, 1).set(102, _INT64, *[1] * n).set(103, _INT64, *stride).set(105, _INT64, *pad).set(104, _INT64, *pad).set(106, _INT64, n).done()
        ops = [Desc(10).set(700, _DOUBLE, 1.).set(701, _DOUBLE, 0.).set(702, _DESC, conv).set(704, _DESC, X).set(703, _DESC, W).set(705, _DESC, C).done()]
        if eight:
            M = _tensor(6, y, FLOAT, True)
            ops += [_pointwise(1, C, _tensor(3, wide, FLOAT), M), _pointwise(0, M, _tensor(7, wide, FLOAT), Y)]
        else:
            ops.append(_pointwise(0, C, _tensor(3, wide, HALF), Y))
        graph, out, why = Desc(15).set(800, _HANDLE, self.h).set(801, _DESC, *ops).done(), [], ""
        for mode in (3, 2):                                        # by cuDNN's own ranking, then whatever works
            ask, count = Desc(4).set(201, _DESC, graph).set(200, _HEUR, mode).done(), c_int64()
            _ok(lib().cudnnBackendGetAttribute(ask.d, 202, _DESC, 0, byref(count), None), "ways")
            ways = [Desc(3) for _ in range(count.value)]
            raw = (c_void_p * max(1, len(ways)))(*[v.d.value for v in ways])
            if ways:
                _ok(lib().cudnnBackendGetAttribute(ask.d, 202, _DESC, len(ways), byref(count), raw), "ways")
            for v in ways:
                if len(out) >= most:
                    return out
                try:
                    plan, need = Desc(5).set(400, _HANDLE, self.h).set(401, _DESC, v).done(), c_int64()
                    _ok(lib().cudnnBackendGetAttribute(plan.d, 402, _INT64, 1, None, byref(need)), "memory")
                except Full:
                    raise
                except Refused as e:
                    why = e
                    continue
                if need.value <= 2 ** 30:
                    plan.keep.append(graph)
                    out.append((plan, need.value))
            if out:
                break
        if not out:
            raise Refused(f"no way for {how} {x} {w}: {why}")
        return out

    def rest(self):
        """Gives the card back what the convolutions worked in. The plans stay."""
        self.work = None

    def can(self, how):
        """Whether the card has a convolution of this kind: "fp8", "half" (16-bit sums) or "float" (32-bit sums)."""
        if how not in self.able:
            try:
                self.able[how] = bool(self._plans([1, 256, 6, 64, 64], [256, 256, 3, 3, 3], [1, 256, 4, 64, 64], [0, 1, 1], [1, 1, 1], how, 1))
            except Full:                                              # only now
                return False
            except Refused:
                self.able[how] = False
        return self.able[how]

    def _run(self, plan, need, uids, pointers):
        if need and (self.work is None or self.work.numel() < need):
            self.work = None
            self.work = torch.empty(need, dtype=torch.uint8, device="cuda")
        pack = Desc(16).set(1000, _INT64, *uids).set(1001, _PTR, *pointers).set(1003, _PTR, self.work.data_ptr() if need else 0).done()
        _ok(lib().cudnnBackendExecute(self.h, plan.d, pack.d), "execute")

    def __call__(self, how, x, w, b, pad, stride, scale=None):
        """x, w: [N, C, ...], channels last. scale: only with 8 bits, a factor per channel of the result."""
        xs, ws = list(x.shape), list(w.shape)
        ys = [xs[0], ws[0]] + [(xs[2 + i] + 2 * pad[i] - ws[2 + i]) // stride[i] + 1 for i in range(len(pad))]
        y = torch.empty(ys, dtype=torch.float16, device=x.device, memory_format=torch.channels_last_3d if len(pad) == 3 else torch.channels_last)
        _ok(lib().cudnnSetStream(self.h, c_void_p(torch.cuda.current_stream().cuda_stream)), "stream")
        uids, pointers = ([1, 2, 3, 7, 4], [x, w, scale, b, y]) if how == "fp8" else ([1, 2, 3, 4], [x, w, b, y])
        pointers, key = [t.data_ptr() for t in pointers], (how, *xs, *ws, *pad, *stride)
        if key not in self.plans:
            t0, best = time.perf_counter(), None
            all_ = self._plans(xs, ws, ys, pad, stride, how, self.tries)
            for plan, need in all_ if len(all_) > 1 else ():
                try:
                    took = 1e9
                    for k in range(3):
                        torch.cuda.current_stream().synchronize()
                        t = time.perf_counter()
                        self._run(plan, need, uids, pointers)
                        torch.cuda.current_stream().synchronize()
                        took = min(took, time.perf_counter() - t) if k else 1e9
                except (Refused, torch.cuda.OutOfMemoryError):
                    self.work = None
                    continue
                if best is None or took < best[0]:
                    best = took, plan, need
            self.plans[key] = best[1:] if best else all_[0]
            if self.work is not None and self.work.numel() > self.plans[key][1]:             # of a plan that lost
                self.work = None
            self.spent += time.perf_counter() - t0
        self._run(*self.plans[key], uids, pointers)
        return y
