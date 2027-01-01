"""Numerical check of one real W1 head, including GPU-only tile counts and optional rotation."""
import json
from pathlib import Path
import sys
import time
import torch
from safetensors import safe_open
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import cuda_rotation, fast_rotation, moe_blackwell as mk, moe_binary, trace

@torch.inference_mode()
def run(path, dest):
    torch.manual_seed(42)
    d='cuda'
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    h4=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],device=d,dtype=torch.float32)
    h=h4
    for _ in range(3): h=torch.kron(h,h4)
    h=(h/16).bfloat16()
    def dense(x,size):
        return (x.reshape(-1,size)@h).view_as(x)
    def err(x,y):
        return float(torch.linalg.vector_norm(x.float()-y.float())/torch.linalg.vector_norm(y.float()).clamp_min(1e-10))
    def speed(fn,x):
        for _ in range(3):fn(x,256)
        times=[]
        for _ in range(5):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):fn(x,256)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b)/10)
        return sorted(times)[2]
    result=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,source=Path(path).name)
    t=torch.eye(256,device=d,dtype=torch.bfloat16)
    assert torch.equal(fast_rotation.rotate(t),h)
    assert torch.equal(cuda_rotation.rotate(t),h)
    for count in (1,2,3,7,9,15,17):
        piece=torch.randn((count,256),dtype=torch.bfloat16,device=d)
        assert torch.equal(cuda_rotation.rotate(piece),fast_rotation.rotate(piece))
    x=torch.randn((32768,2048),dtype=torch.bfloat16,device=d)
    result.update(rotation_input=list(x.shape),rotation_l2=err(fast_rotation.rotate(x),dense(x,256)),
                  dense_ms=speed(dense,x),radix_ms=speed(fast_rotation.rotate,x),cuda_ms=speed(cuda_rotation.rotate,x))
    assert torch.equal(cuda_rotation.rotate(x),fast_rotation.rotate(x))
    assert result['rotation_l2']<0.003
    print(result,flush=True)
    del x
    with safe_open(str(path),framework='pt',device='cpu') as src:
        def read(bank):
            prefix=next(k[:-7] for k in src.keys() if k.endswith(bank+'.weight'))
            assert json.loads(bytes(src.get_tensor(prefix+'.comfy_quant').tolist()))['format']=='moe_binary1_rot256_g16'
            q,sr,sc=[src.get_tensor(prefix+'.'+s)[:256].to(d) for s in ('weight','weight_s_rel','weight_s_channel')]
            cb=src.get_tensor(prefix+'.weight_codebook').to(d)
            w=mk.decode(q,sr,sc,cb,16)
            assert torch.equal(w[[0,255]],moe_binary.reference(q[[0,255]],sr[[0,255]],sc[[0,255]]))
            return w
        gu,dn=read('W_gate_up'),read('W_down')
    checks=[]
    for lengths in [(65,), (65,66), (65,66,59,54)]:
        heads=[torch.randn((1,n,512),dtype=torch.bfloat16,device=d) for n in lengths]
        pairs=[torch.rand((1,n,256),device=d).topk(8) for n in lengths]
        ids=[t.indices for t in pairs]
        probs=[t.values.softmax(-1) for t in pairs]
        def compute(mode):
            active=trace.Trace(None,0,mode,1)
            token=trace.CURRENT.set(active)
            try:
                work=[x.clone() for x in heads]
                block=mk.BatchedExperts(work,ids,probs,256,torch.device('cuda'))
                block.run(0,gu,dn,dense)
                return torch.cat(work,dim=1)
            finally:trace.CURRENT.reset(token)
        old=compute('Benchmark v1')
        new=compute('Resident')
        alt=compute('Resident + radix-4')
        record=dict(lengths=lengths, exact_mismatch=int((old!=new).sum()),radix_l2=err(alt,old))
        assert torch.isfinite(old).all() and old.norm()>0 and record['exact_mismatch']==0 and record['radix_l2']<0.015
        checks.append(record)
    result['head_checks']=checks
    result['description']='Real binary expert weights, synthetic activation and routing inputs. Timings are rotation microbenchmarks only.'
    Path(dest).write_text(json.dumps(result,indent=2)+'\n')
    print(checks, flush=True)

if __name__=='__main__':run(sys.argv[1],sys.argv[2])
