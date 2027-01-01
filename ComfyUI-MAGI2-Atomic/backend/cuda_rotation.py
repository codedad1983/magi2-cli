"""Optional direct CUDA C++ backend, compiled once per CUDA device using PyTorch NVRTC."""
from functools import lru_cache
from pathlib import Path
import torch

@lru_cache(maxsize=8)
def kernel(device):
    compile_fn = getattr(torch.cuda, 'compile_kernel', None) or getattr(torch.cuda, '_compile_kernel', None)
    if compile_fn is None:
        raise RuntimeError('The CUDA rotation requires PyTorch NVRTC. Use Resident with dense rotation.')
    with torch.cuda.device(device):
        return compile_fn(Path(__file__).with_name('rotate256.cu').read_text(), 'atomic_h256')


def rotate(x, size=256):
    if not x.is_cuda or x.dtype != torch.bfloat16 or size != 256 or x.shape[-1]%256:
        raise ValueError('This rotation requires CUDA BF16 and groups of 256')
    x=x.contiguous()
    if x.data_ptr()%8:
        x=x.clone()
    out=torch.empty_like(x)
    n=x.numel()//256
    if n>2**27:
        raise ValueError('The rotation grid is too large')
    if n:
        with torch.cuda.device(x.device):
            kernel(x.device)(grid=((n+7)//8,1,1),block=(128,1,1),args=[x,out,n])
    return out
