"""Atomic MAGI-2 binary/W3/W4 LUT decode into BF16 in the rotated basis.

A program owns a contiguous K stripe. Downstream grouped tensor-core MM
reuses the decoded expert block for every prompt in the current batch.
"""
from collections import Counter
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from . import trace, moe_binary, fast_rotation

stats = Counter()

@triton.jit
def _decode_stripe(Q, SRel, SRow, CB, W,
                   K: tl.constexpr, BITS: tl.constexpr, GS: tl.constexpr,
                   WIDTH: tl.constexpr):
    # All actual MAGI-2 expert widths are exact multiples. No padded tail.
    pid = tl.program_id(0)
    row = (pid // (K // WIDTH)).to(tl.int64)
    col = (pid % (K // WIDTH)) * WIDTH + tl.arange(0, WIDTH)
    base = Q + row * (K * BITS // 8)
    if BITS == 3:
        # Row-local split planes: 4 low fields per byte, then 8 high flags.
        lo = tl.load(base + col // 4).to(tl.uint32)
        hi = tl.load(base + K // 4 + col // 8).to(tl.uint32)
        code = ((lo >> ((col & 3) * 2)) & 3) | (((hi >> (col & 7)) & 1) << 2)
    else:
        byte = tl.load(base + col // 2).to(tl.uint32)
        code = (byte >> ((col & 1) * 4)) & 15
    rel = tl.load(SRel + row * (K // GS) + col // GS).to(tl.float32)
    scale = tl.load(SRow + row).to(tl.float32)
    level = tl.load(CB + code.to(tl.int32)).to(tl.float32)
    # Match the trained integer grid, including round-to-nearest-even.
    restored = tl.clamp(libdevice.rint(level * rel), -127.0, 127.0) * scale
    tl.store(W + row * K + col, restored.to(tl.bfloat16))


def decode(q, sr, sc, cb, group_size):
    k = sr.shape[-1] * group_size
    bits = 8 * q.shape[-1] // k
    if (q.ndim != 3 or bits not in (1,3,4) or k not in (512,2048)
            or group_size != 16 or cb.numel() != 1 << bits
            or q.shape[-1] * 8 != k * bits or q.element_size()!=1
            or sr.shape[:-1] != q.shape[:-1] or sc.shape != q.shape[:-1]):
        raise ValueError(f'Unsupported expert layout {q.shape} {sr.shape} {sc.shape} {cb.shape}')
    if bits==1:
        out = moe_binary.decode(q, sr, sc)
        stats[f'q1_k{k}_calls']+=1
        stats[f'q1_k{k}_experts']+=q.shape[0]
        return out
    if sr.dtype==torch.float8_e4m3fn and torch.cuda.get_device_capability(q.device)<(8,9):
        sr=sr.half()
    out = torch.empty((*q.shape[:-1],k), device=q.device,dtype=torch.bfloat16)
    width=min(1024,k)
    _decode_stripe[(out.numel()//width,)](
        q.contiguous().view(torch.uint8),sr.contiguous(),sc.contiguous(),cb.contiguous(),out,
        K=k,BITS=bits,GS=group_size,WIDTH=width,num_warps=4)
    stats[f'q{bits}_k{k}_calls']+=1
    stats[f'q{bits}_k{k}_experts']+=q.shape[0]
    return out


def check_block(q, sr, sc, cb, bits):
    """Check all elements of the supplied real experts against the independent eager decoder."""
    from comfy_kitchen.tensor.w4a8_packed import _unpack_codes
    from comfy_kitchen.backends.eager.w4a8_int8 import _grid_levels
    k=sr.shape[-1]*16
    actual=decode(q,sr,sc,cb,16)
    indices=_unpack_codes(q.flatten(0,1),k,bits).reshape(-1,k//16,16)
    reference=(_grid_levels(cb,sr.flatten(0,1)).gather(-1,indices.long()).reshape(-1,k)*sc.reshape(-1,1)).bfloat16()
    mismatch=int((actual.view(-1,k)!=reference).sum())
    if mismatch or not bool(torch.isfinite(actual).all()):
        raise RuntimeError(f'Q{bits} K{k} decode mismatch ({mismatch})')
    return dict(bits=bits,k=k,values=actual.numel(),mismatches=mismatch)


@triton.jit
def _tile_ranges(Ends, Offsets, Table, E:tl.constexpr, BM:tl.constexpr, MAX:tl.constexpr):
    # One CTA per (head,expert). Tile ranges may differ across prompts.
    h=tl.program_id(0)
    e=tl.program_id(1)
    idx=h*E+e
    start=tl.load(Ends+idx-1,mask=e>0,other=0)
    end=tl.load(Ends+idx)
    offset=tl.load(Offsets+idx-1,mask=e>0,other=0)
    count=tl.load(Offsets+idx)-offset
    for b in range(0,count,64):
        t=b+tl.arange(0,64)
        base=Table+(h*MAX+offset+t)*3
        tl.store(base,start+t*BM,mask=t<count)
        tl.store(base+1,end,mask=t<count)
        tl.store(base+2,e,mask=t<count)


@triton.jit
def _gate_up_swiglu7(X, GU, Order, Table, Y, Count, BOUNDED:tl.constexpr,
                     D:tl.constexpr,F:tl.constexpr,TOP:tl.constexpr,
                     BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    # Rows are sorted by expert, X is stored just once per input token.
    pid=tl.program_id(0)
    tile=pid//(F//BN)
    if BOUNDED:
        if tile >= tl.load(Count):
            return
    cols=(pid%(F//BN))*BN+tl.arange(0,BN)
    base=tl.load(Table+tile*3)
    end=tl.load(Table+tile*3+1)
    e=tl.load(Table+tile*3+2)
    row=base+tl.arange(0,BM)
    toks=tl.load(Order+row,mask=row<end,other=0)//TOP
    g=tl.zeros((BM,BN),dtype=tl.float32)
    u=tl.zeros((BM,BN),dtype=tl.float32)
    for it in range(0,D//BK):
        k=it*BK+tl.arange(0,BK)
        xx=tl.load(X+toks[:,None]*D+k[None,:])
        w=GU+e*(2*F*D)+cols[:,None]*D+k[None,:]
        g=tl.dot(xx,tl.trans(tl.load(w)),g)
        u=tl.dot(xx,tl.trans(tl.load(w+F*D)),u)
    # The source kernels store the GEMM output in BF16 before the activation.
    gate=tl.minimum(g.to(tl.bfloat16).to(tl.float32),7.0)
    up=tl.clamp(u.to(tl.bfloat16).to(tl.float32),-7.0,7.0)
    y=gate*tl.sigmoid(1.702*gate)*(up+1.0)
    tl.store(Y+row[:,None]*F+cols[None,:],y.to(tl.bfloat16),mask=row[:,None]<end)


@triton.jit
def _project_down(X, W, Order, Table, Y, Count, BOUNDED:tl.constexpr,
                  D:tl.constexpr,F:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    pid=tl.program_id(0)
    tile=pid//(D//BN)
    if BOUNDED:
        if tile >= tl.load(Count):
            return
    cols=(pid%(D//BN))*BN+tl.arange(0,BN)
    row=tl.load(Table+tile*3)+tl.arange(0,BM)
    end=tl.load(Table+tile*3+1)
    e=tl.load(Table+tile*3+2)
    dest=tl.load(Order+row,mask=row<end,other=0)
    acc=tl.zeros((BM,BN),dtype=tl.float32)
    for it in range(0,F//BK):
        k=it*BK+tl.arange(0,BK)
        x=tl.load(X+row[:,None]*F+k[None,:],mask=row[:,None]<end,other=0.)
        w=tl.load(W+e*(D*F)+cols[:,None]*F+k[None,:])
        acc=tl.dot(x,tl.trans(w),acc)
    # Each destination slot is written once. No atomics or cross-clip reduction.
    tl.store(Y+dest[:,None]*D+cols[None,:],acc.to(tl.bfloat16),mask=row[:,None]<end)


@triton.jit
def _combine(Y, Prob, Out, D:tl.constexpr, TOP:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,D)
    acc=tl.zeros((D,),tl.float32)
    for r in tl.static_range(TOP):
        v=tl.load(Y+(row*TOP+r)*D+col).to(tl.float32)
        prob=tl.load(Prob+row*TOP+r).to(tl.float32)
        acc+=v*prob
    tl.store(Out+row*D+col,acc.to(tl.bfloat16))


class BatchedExperts:
    """A stable permutation per head across the four independent routed token sets."""
    BM=64
    def __init__(self,heads,ids,probs,experts,device):
        self.heads=heads
        self.lengths=[x.shape[1] for x in heads]
        self.top=ids[0].shape[-1]
        assert self.top==8 and heads[0].shape[-1]==512
        self.prob=torch.cat(probs,dim=1).to(device,non_blocking=True).contiguous()
        idx=torch.cat(ids,dim=1).flatten(1).to(device,non_blocking=True).contiguous()
        nh,n=idx.shape
        self.order=torch.argsort(idx,dim=1,stable=True).int()
        counts=torch.zeros((nh,experts),dtype=torch.int32,device=device)
        counts.scatter_add_(1,idx,torch.ones_like(idx,dtype=torch.int32))
        ends=counts.cumsum(1,dtype=torch.int32)
        offsets=((counts+self.BM-1)//self.BM).cumsum(1,dtype=torch.int32)
        max_tiles=(n+self.BM-1)//self.BM+experts
        self.tables=torch.empty((nh,max_tiles,3),dtype=torch.int32,device=device)
        _tile_ranges[(nh,experts)](ends,offsets,self.tables,experts,self.BM,max_tiles,num_warps=1)
        trace_state = trace.CURRENT.get()
        self.bounded = trace_state is not None and trace_state.resident
        self.radix = trace_state is not None and trace_state.radix
        self.limits=offsets[:,-1].contiguous()
        self.n_tiles=[max_tiles]*nh if self.bounded else self.limits.tolist()

    def run(self,h,gu,dn,rotate):
        order=self.order[h]
        n=order.numel()
        d,f=512,2048
        nt=self.n_tiles[h]
        table=self.tables[h]
        x=torch.cat([v[h] for v in self.heads],dim=0).to(gu.device,non_blocking=True)
        assert x.dtype==torch.bfloat16 and gu.shape[1:]==(2*f,d) and dn.shape[1:]==(d,f)
        rotate_fn = fast_rotation.rotate if self.radix else rotate
        rot=trace.run('rotate_in',rotate_fn,x,256).contiguous()
        count=self.limits[h:h+1]
        mid=x.new_empty((n,f))
        with trace.span('gate_up_swiglu7'):
            _gate_up_swiglu7[(nt*(f//64),)](rot,gu,order,table,mid,count,self.bounded,d,f,self.top,self.BM,64,64,num_warps=4,num_stages=3)
        del rot
        hidden=trace.run('rotate_hidden',rotate_fn,mid,256).contiguous()
        del mid
        projected=x.new_empty((n,d))
        with trace.span('down'):
            _project_down[(nt*(d//128),)](hidden,dn,order,table,projected,count,self.bounded,d,f,self.BM,128,64,num_warps=8,num_stages=3)
        del hidden
        with trace.span('reduce'):
            _combine[(x.shape[0],)](projected,self.prob[h],x,d,self.top,num_warps=4)
        for dst,src in zip(self.heads,x.split(self.lengths)):
            dst[h].copy_(src,non_blocking=True)
        stats['joint_heads']+=1
        stats['routes']+=n
