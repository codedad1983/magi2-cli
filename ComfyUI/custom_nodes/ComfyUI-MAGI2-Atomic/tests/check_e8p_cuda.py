"""One real expert from MAGI-2 E8P, with independent unpacking of all bits."""
import ctypes as C
import sys
import json
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import w4a8_ops as w
root=Path(sys.argv[1])
lib=C.CDLL(sys.argv[2])
decode=lib.atomic_e8p
decode.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*7
decode.restype=C.c_int
records=[]
for name,rows,k in [('W_gate_up',4096,512),('W_down',512,2048)]:
    marker=json.loads((root/(name+'.comfy_quant')).read_text())
    assert marker['format']=='quip_e8p_2bit' and marker['convrot_groupsize']==256 and marker['group_size']==64
    def read(suffix,dtype,shape):
        raw=bytearray((root/(name+'.weight_'+suffix)).read_bytes())
        return torch.frombuffer(raw,dtype=torch.uint8).view(dtype).reshape(shape).cuda()
    idx=read('idx',torch.uint8,(1,rows,k//8))
    signs=read('signs',torch.uint8,(1,rows,k//8))
    sr=read('s_rel',torch.float8_e4m3fn,(1,rows,k//64))
    sc=read('s_channel',torch.float,(1,rows))
    cb=read('codebook_e8p',torch.float,(256,8))
    sign=torch.stack([1.-2.*((signs>>b)&1).float() for b in range(8)],-1)
    ref=(cb[idx.long()]*sign).flatten(-2)
    ref=(ref*(sc[...,None]*sr.float().repeat_interleave(64,-1))).bfloat16()
    out=torch.empty_like(ref)
    rc=decode(k,rows,*[a.data_ptr() for a in (idx,signs,sr,sc,cb,out)],torch.cuda.current_stream().cuda_stream)
    assert rc==0
    tr=w._unpack_quip_e8p_rotated_triton(idx,signs,sr,sc,cb,group_size=64)
    assert not w._TRITON_FAILED_DEVICES
    info=dict(bank=name,n=ref.numel(),cuda_neq=int((ref!=out).sum()),triton_neq=int((ref!=tr).sum()),finite=bool(torch.isfinite(out).all()))
    records.append(info)
    assert info['finite'] and info['cuda_neq']==info['triton_neq']==0,info
print(json.dumps(records))
