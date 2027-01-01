"""运行时编译并启动显卡程序：只用 PyTorch 自带的 NVRTC 和显卡驱动，不需要安装 CUDA。"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import torch

WINDOWS = sys.platform == "win32"


def _library(names: list[str]) -> ctypes.CDLL:
    folders = [Path(torch.__file__).parent / "lib"]
    folders += [p for f in map(Path, sys.path) for p in f.glob("nvidia/*/lib") if f.name in ("site-packages", "dist-packages")]
    for name in names:
        for path in (*(str(f / name) for f in folders if (f / name).is_file()), name):
            try:
                if name.startswith("libnvrtc.so"):  # 它编译时按名字找这个库，不会看自己所在的文件夹
                    for extra in Path(path).parent.glob("libnvrtc-builtins.so.*") if "/" in path else ():
                        ctypes.CDLL(str(extra), mode=ctypes.RTLD_GLOBAL)
                return ctypes.CDLL(path)
            except OSError:
                continue
    raise RuntimeError(f"找不到 {names[0]}")


def _nvrtc() -> ctypes.CDLL:
    major = torch.version.cuda.split(".")[0]
    return _library([f"nvrtc64_{major}0_0.dll"] if WINDOWS else [f"libnvrtc.so.{major}", "libnvrtc.so"])


def _compile(source: str, arch: str) -> bytes:
    rtc, program = _nvrtc(), ctypes.c_void_p()
    if rtc.nvrtcCreateProgram(ctypes.byref(program), source.encode(), b"magi2.cu", 0, None, None):
        raise RuntimeError("NVRTC 无法启动")
    try:
        options = [f"--gpu-architecture=sm_{arch}".encode(), b"-std=c++17"]
        failed = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
        size = ctypes.c_size_t()
        if failed:
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError("显卡程序编译失败：" + log.value.decode(errors="replace"))
        rtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
        binary = ctypes.create_string_buffer(size.value)
        rtc.nvrtcGetCUBIN(program, binary)
        return binary.raw
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(program))


class Program:
    """``program.run("名字", 块数, 每块线程数, 参数…)``，排进 PyTorch 当前的流。

    张量传地址，int 传 32 位整数，float 传 32 位小数。调用方要保证张量在算完之前不被改写，
    这和 PyTorch 自己的算子一样：同一条流里按顺序执行，释放后再分配也是安全的。
    """

    def __init__(self, source: str, device):
        self.driver = _library(["nvcuda.dll"] if WINDOWS else ["libcuda.so.1"])
        self.device = torch.device(device)
        about = torch.cuda.get_device_properties(self.device)
        with torch.cuda.device(self.device):
            torch.cuda.current_stream().synchronize()  # 确保驱动的上下文已就绪
            self.module, self.functions = ctypes.c_void_p(), {}
            self._check(self.driver.cuModuleLoadData(ctypes.byref(self.module), _compile(source, f"{about.major}{about.minor}")))

    def _check(self, code: int) -> None:
        if code:
            text = ctypes.c_char_p()
            self.driver.cuGetErrorString(code, ctypes.byref(text))
            raise RuntimeError(f"显卡程序出错：{(text.value or b'?').decode()}（{code}）")

    def run(self, name: str, grid: tuple[int, int], threads: int, *args) -> None:
        function = self.functions.get(name)
        if function is None:
            function = ctypes.c_void_p()
            self._check(self.driver.cuModuleGetFunction(ctypes.byref(function), self.module, name.encode()))
            self.functions[name] = function
        values = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) if isinstance(a, int) else ctypes.c_float(a) for a in args]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        self._check(self.driver.cuLaunchKernel(function, grid[0], grid[1], 1, threads, 1, 1, 0, stream, pointers, None))
