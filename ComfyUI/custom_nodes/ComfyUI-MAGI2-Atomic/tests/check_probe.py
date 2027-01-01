"""Run the ComfyUI sampler adapter for exactly two steps with an existing conditioning file."""
import json
from pathlib import Path
import sys
import torch
from types import SimpleNamespace
from safetensors.torch import load_file

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import runner

def main():
    model, embeddings, reference, output = map(Path, sys.argv[1:5])
    src=load_file(str(embeddings))
    texts=[src[str(i)] for i in range(len(src))]
    config={"width":640,"height":352,"fps":12.5,"seconds":5.,"steps":16,"seed":42}
    bundle={"model_path":model,"code_dir":root/"backend"/"native",
            "swap":SimpleNamespace(ram_cache_gb=6,vram_cache_gb=.35)}
    observed=[]
    samples,events=runner.sample_native(bundle,{"texts":texts},config,torch.device("cuda:0"),
                                      "mma",observed.append,lambda:None,probe_steps=2)
    assert observed==[1,2] and events[-1]["event"]=="probe_done"
    assert any(event.get("schedule_steps")==16 for event in events)
    ref=load_file(str(reference))
    values={k+str(i):t for k in ("video_lats","audio_lats") for i,t in enumerate(samples[k])}
    assert set(values)==set(ref)
    assert all(torch.equal(value,ref[key]) for key,value in values.items())
    output.write_text(json.dumps({"identical": True, "steps":observed,"events":events},indent=2))
    print("Both steps match the reference")
if __name__=="__main__":
    main()
