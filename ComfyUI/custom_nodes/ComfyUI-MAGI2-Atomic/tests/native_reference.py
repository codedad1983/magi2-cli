"""Independent validation only. The native runner never invokes this script."""
import sys,json
import torch
from pathlib import Path
from safetensors import safe_open
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import moe_binary

@torch.inference_mode()
def run(shard,dest,report):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    def load(s,dtype,n):
        f=Path(dest+s)
        return torch.from_file(str(f),dtype=dtype,size=f.stat().st_size//dtype.itemsize).reshape(-1,n).cuda()
    x=load('.x',torch.bfloat16,512)
    y=load('',torch.bfloat16,512)
    ids=load('.ids',torch.long,8)
    prob=load('.prob',torch.float32,8)
    h4=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],device='cuda',dtype=torch.float32)
    h=torch.kron(h4,h4); h=(torch.kron(h,h)/16).bfloat16()
    def rotate(x):return (x.reshape(-1,256)@h).view_as(x)
    pref='block.layers.20.mlp.moe_mlp.'
    with safe_open(shard,framework='pt',device='cpu') as src:
        def read(k):return src.get_tensor(pref+k)[:256].cuda()
        gate,bias=read('router.weight'),read('router.expert_bias')
        s=torch.sigmoid(x.float()@gate.T)
        idx=(s+bias).topk(8,dim=-1).indices
        pr=torch.nn.functional.normalize(s.gather(-1,ids),p=1,dim=-1)*5.16
        def weight(b):
            q,s,c=[read(b+'.'+tag) for tag in ['weight','weight_s_rel','weight_s_channel']]
            return torch.cat([moe_binary.reference(q[a:a+8],s[a:a+8],c[a:a+8]) for a in range(0,256,8)])
        gu=weight('W_gate_up');dn=weight('W_down')
        xr=rotate(x)
        ref=torch.zeros_like(xr,dtype=torch.float32)
        for e in range(256):
            row,k=(ids==e).nonzero(as_tuple=True)
            if not len(row):continue
            g,u=(xr[row]@gu[e].T).float().chunk(2,-1)
            g=g.clamp(max=7.0)
            z=(g*torch.sigmoid(1.702*g)*(u.clamp(-7,7)+1)).bfloat16()
            ref[row]+=(rotate(z)@dn[e].T).float()*pr[row,k,None]
        rel=float((y.float()-ref.bfloat16().float()).norm()/ref.norm())
        result=dict(tokens=len(x),top8_ids_differ=int((idx!=ids).sum()),prob_max_abs=float((pr-prob).abs().max()),relative_l2=rel)
        print(result)
        assert result['top8_ids_differ']==0 and result['prob_max_abs']<1e-4 and rel<0.005
        Path(report).write_text(json.dumps(result,indent=2)+'\n')
run(*sys.argv[1:])
