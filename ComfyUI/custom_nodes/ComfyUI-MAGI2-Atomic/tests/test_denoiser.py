"""Small cross-language numerical test. No Python modules are needed inside the C++ process."""
import sys
import json
from pathlib import Path
import tempfile
import subprocess
import torch
from safetensors.torch import save_file, load_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.native import transformer as tr, sequence as seq, config, sampling

def attention(q,k,v,sinks,valid):
    k=k.repeat_interleave(q.shape[1]//k.shape[1],1)
    v=v.repeat_interleave(q.shape[1]//v.shape[1],1)
    a=torch.einsum('shd,thd->hst',q.float(),k.float())/q.shape[-1]**.5
    scale=(torch.logsumexp(a,-1)-sinks[:,None]).sigmoid()
    return torch.einsum('hst,thd->shd',a.softmax(-1)*scale[...,None],v.float()).bfloat16()

@torch.inference_mode()
def run(exe):
    torch.manual_seed(12)
    torch.set_num_threads(3)
    tr.attention_with_sinks=attention
    cfg=config.ModelConfig(num_layers=2,hidden_size=256,num_heads_q=8,num_heads_kv=2,head_dim=32,text_in_channels=32,
        intermediate_size=256,mm_layers=[0],moe_config=config.MoEConfig(num_heads=2,num_experts=8,moe_layers=[1],
            expert_intermediate_size=256, shared_expert_intermediate_size=256,modality_specific_expert_intermediate_size=256,split_merge_intermediate_size=512))
    model=tr.Magi2Transformer(cfg)
    for k,t in model.named_parameters():
        if 'norm.' in k:t.fill_(1)
        elif t.ndim>=2:t.copy_(torch.randn(t.shape)*(0.4/t.shape[-1]**.5))
        else:t.copy_(torch.randn(t.shape)*.02)
    data={k:t.clone().contiguous() for k,t in model.state_dict().items()}
    # A rotated binary bank with 256-wide groups. Set the reference module's
    # actual weights to the de-rotated reconstruction of the same serialized fields.
    h4=torch.ones(4,4)-torch.eye(4).flip(1)*2
    h=torch.kron(torch.kron(h4,h4),torch.kron(h4,h4))/16
    for name in ('W_gate_up','W_down'):
        key='block.layers.1.mlp.moe_mlp.'+name
        t=data.pop(key)
        sign=torch.randint(2,t.shape)
        code=((sign.reshape(*t.shape[:-1],-1,8)<<torch.arange(8)).sum(-1)).byte().view(torch.int8)
        sr=torch.randint(1,100,(*t.shape[:-1],16),dtype=torch.uint8)
        sc=torch.full(t.shape[:-1],1/4096.)
        data.update({key+'.weight':code,key+'.weight_s_rel':sr,key+'.weight_s_channel':sc,key+'.weight_codebook':torch.tensor([-1.,1.])})
        wt=(2*sign-1)*sr.float().repeat_interleave(16,-1)*sc[...,None]
        getattr(model.block.layers[1].mlp.moe_mlp,name).copy_(wt@h)
    # Exercise non-expert packed Q3 and Q4, with neutral projections so any
    # difference from the full reference below can be assigned to the MoE path.
    for name,bits in [('shared_down_proj',3),('shared_gate_up_proj',4)]:
        key='block.layers.1.mlp.'+name
        w=data[key+'.weight']
        getattr(model.block.layers[1].mlp,name).weight.zero_()
        data.update({key+'.weight':torch.zeros(w.shape[0],w.shape[1]*bits//8,dtype=torch.int8),
            key+'.weight_s_rel':torch.ones(w.shape[0],w.shape[1]//16).to(torch.float8_e4m3fn),
            key+'.weight_s_channel':torch.ones(w.shape[0]),key+'.weight_codebook':torch.arange(2**bits,dtype=torch.float32)})
    feats={str(i):torch.randn(5+i,32).bfloat16() for i in range(2)}
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'config.json').write_text(cfg.model_dump_json())
        save_file(data,str(root/'tiny.safetensors'))
        (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'tiny.safetensors' for k in data}}))
        save_file(feats,str(root/'features.safetensors'))
        subprocess.run([exe,td,str(root/'features.safetensors'),str(root/'result.safetensors'),'64','64','12.5','0.32','2','42','0','0'],check=True)
        got=load_file(str(root/'result.safetensors'))
        probe_file=root/'probe.safetensors'
        args=[exe,td,str(root/'features.safetensors'),str(probe_file),'64','64','12.5','0.32','16','42','0','0','--probe-steps']
        probe=subprocess.run(args+['2'],check=True,capture_output=True,text=True)
        events=[json.loads(line) for line in probe.stdout.splitlines()]
        assert [e['step'] for e in events if e['event']=='step']==[1,2]
        assert any(e.get('schedule_steps')==16 for e in events)
        assert events[-1]['event']=='probe_done'
        assert (load_file(str(probe_file))['video_lats0']!=got['video_lats0']).any()
        assert subprocess.run(args+['3'],capture_output=True).returncode!=0
        print('Two-step probe preserves schedule and rejects a third step')
        assert len(got)==4
        for i in range(2):
            ts,a=sampling.latent_lengths(.32,12.5,4)
            obj=seq.Sequence(config.DataProxyConfig(audio_latent_fps=43.066),grid=(ts,4,4),fps=12.5,stride=4,audio_len=a,
                text=feats[str(i)],refs=seq.References(audios=[],images=[],videos=[],audio_parents=[]),device=torch.device('cpu'))
            vid=sampling.sample_noise((1,48,ts,4,4),seed=42+i,stream='base_video',device='cpu')[0]
            aud=sampling.sample_noise((1,a,64),seed=42+i,stream='base_audio',device='cpu')[0]
            result=sampling.denoise(model,obj,video=vid,audio=aud,first_frame=None,steps=2,video_shift=7,audio_shift=3)
            for tag,ref in zip(('video','audio'),result):
                val=got[tag+'_lats'+str(i)]
                ratio=float((val-ref).norm()/ref.norm())
                print(tag,i,'relative L2 vs BF16 reference',ratio)
                assert ratio<.01 and val.shape==ref.shape

if __name__=='__main__':run(sys.argv[1])
