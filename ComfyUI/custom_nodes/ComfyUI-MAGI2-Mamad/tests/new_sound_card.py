"""One synthetic 2 s clip on a configured card. python tests/new_sound_card.py COMFYUI [new.wav] [steps] [experts] [trunk]"""
import asyncio
import os
import sys
import time
import wave
from pathlib import Path

root = Path(__file__).resolve().parents[1]
comfy = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 16
experts = sys.argv[4] if len(sys.argv) > 4 else "auto"
trunk = sys.argv[5] if len(sys.argv) > 5 else "auto"
sys.path.insert(0, str(comfy))
os.chdir(comfy)
sys.argv = ["main.py"]

import torch
import nodes
import folder_paths

assert asyncio.run(nodes.load_custom_node(str(root)))
classes = nodes.NODE_CLASS_MAPPINGS
text = classes["MAGI2HomeTextEncode"]()
encoder = text.INPUT_TYPES()["required"]["text_encoder"][0][0]
wan = next(name for name in folder_paths.get_filename_list("vae") if "wan22" in name.lower().replace(".", "").replace("_", "").replace("-", ""))
frames = torch.full((25, 144, 256, 3), .65)
frames[:, 120:] = .35
y, x = torch.meshgrid(torch.arange(144), torch.arange(256), indexing="ij")
for i in range(len(frames)):
    height = 28 + 80 * (min(i % 12, 12 - i % 12) / 6) ** 2
    frames[i][(x - 128).square() + (y - height).square() <= 144] = torch.tensor([.95, .18, .04])
before = frames.clone()
start = time.monotonic()
with torch.inference_mode():
    model, = classes["MAGI2HomeLoadModel"]().load(experts, trunk, 0, -1, keep_timings=False, resume=False)
    vae, = nodes.VAELoader().load_vae(wan)
    prompt, = text.encode(encoder, "A rubber ball bounces twice on a hard floor in an empty room. A short hollow thump at each impact, with faint room noise. No voices or music.")
    tracks, report = classes["MAGI2HomeNewSound"]().make(model, prompt, vae, frames, seed=42, steps=steps, fps=12.5)
track, = tracks
audio = track["waveform"]
assert torch.equal(frames, before) and audio.shape == (1, 2, 88200) and track["sample_rate"] == 44100
assert torch.isfinite(audio).all() and 0 < audio.abs().max() <= 1
print(f"New Sound: {steps} steps, {time.monotonic() - start:.1f} s, peak {audio.abs().max():.4f}, RMS {audio.square().mean().sqrt():.4f}, unchanged source")
if out:
    with out.open("xb") as file, wave.open(file, "wb") as target:
        target.setparams((2, 2, 44100, 0, "NONE", ""))
        target.writeframes((audio[0].T.clamp(-1, 1) * 32767).short().numpy().tobytes())
