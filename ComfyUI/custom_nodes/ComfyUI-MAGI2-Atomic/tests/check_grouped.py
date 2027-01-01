"""Compare the hand-written WMMA and the batched cuBLAS path for one identical Q3 head."""
import torch,json,sys
def read(name):return torch.from_file(name,size=60980*512,dtype=torch.bfloat16).double()
a,b=map(read,sys.argv[1:3])
ratio=float((a-b).norm()/a.norm())
print(json.dumps(dict(output_values=a.numel(),relative_l2=ratio,finite=bool(b.isfinite().all()),cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)))))
assert ratio<0.003
