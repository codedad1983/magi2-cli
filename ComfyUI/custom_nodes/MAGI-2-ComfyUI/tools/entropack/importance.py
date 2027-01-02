#!/usr/bin/env python3
"""Measures how much every expert of MAGI-2 matters for the picture, the sound and the text.

make.py gives more bits to the experts that matter more. Our measurement comes with this tool (importance.safetensors),
so you only need this for your own kind of videos:

    python tools/entropack/importance.py --model /path/to/entropack_perexpert_3.4b_sharded --prompts my_prompts.txt --output mine.safetensors

It makes the videos of the prompts and, in every step, calculates how much the result of each expert would change if its
weights were a little wrong. Guide: docs/MAKE_ENTROPACK.md
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
HEADS, EXPERTS, KINDS = 16, 256, 3  # kinds: picture, sound, text
ROWS = 16384
FORMAT = "magi2_expert_importance_v1"
# Different subjects, looks and sounds: an expert that none of them uses gets the fewest bits.
PROMPTS = [
    "A close-up of an old fisherman on a small boat at dawn. He looks at the camera and says in a low, calm voice: \"The sea gives, and the sea takes.\" Waves, gulls and a creaking hull.",
    "A woman plays a fast violin solo on a city square at night, neon signs behind her, people clapping in rhythm. The camera moves around her in one shot.",
    "Anime style. Two swordsmen run at each other across a wet rooftop in heavy rain, the blades meet with sparks and a ringing sound, then both slide past each other. Thunder.",
    "A red rally car slides through a muddy forest curve and throws water at the camera. Loud engine, gravel and a cheering crowd. Fast tracking shot.",
    "A documentary shot of a fox that walks through deep snow, stops, listens and jumps head first into the snow. Wind and soft steps, no music.",
    "A teacher in a bright classroom points at a board with the words \"GOOD MORNING\" and two children answer together: \"Good morning!\" Laughter and chairs on a wooden floor.",
]


class ImportanceRecorder:
    """Looks at the routed experts while the model works. Changes nothing.

    An error in the weights of an expert is like noise, as large as a share r of the weights. The squared change of the
    result is then r times what is added up here, once for W_gate_up and once for W_down."""

    label, clean, order = "importance", None, None

    def __init__(self, clips: int = 1, picture_share: float = 0.25) -> None:
        self.picture_share = picture_share  # a video has very many picture tokens; other ones are looked at in every layer
        self.groups = [0] * clips  # tells the model that something is being measured: 16 bit, and W_down is given to hidden()
        self.sums: dict[int, torch.Tensor] = {}  # layer -> [(gate_up, down, work), heads, experts, kinds]

    def summary(self) -> str:
        return "measuring the experts"

    def works_in(self, step: int) -> bool:
        return True

    def watch(self, reader, sizes: list[int]) -> None:
        """Called before every layer. Keeps what goes into the experts, which hidden() does not get."""
        self._ends = torch.tensor([sizes[0], sizes[0] + sizes[1]], device=reader.device)
        self._use = torch.rand(sum(sizes), device=reader.device) < self.picture_share
        self._use[sizes[0]:] = True  # all of the sound and the text
        multiply = reader._grouped_mm
        if multiply is None:
            raise RuntimeError("This needs Triton, as the model itself does: python -m pip install triton")
        if getattr(multiply, "recorder", None) is self:
            return

        def watched(x, w, *table):
            out = multiply(x, w, *table)
            if self._rows is None:
                self._into = x, w, out
            else:
                self._add(w, out)
            return out

        watched.recorder = self
        reader._grouped_mm = watched

    def begin_layer(self, li: int, device, num_experts: int, d_expert: int) -> None:
        self._li, self._rows, self._into = li, None, None
        self._sum = torch.zeros(3, HEADS, num_experts, KINDS, dtype=torch.float64, device=device)

    def end_layer(self) -> None:
        self.sums[self._li] = self.sums.get(self._li, 0) + self._sum.cpu()
        self._rows = self._into = self._sum = None

    def hidden(self, hid, head, first, counts, tokens, weights, w_down, **_) -> None:
        """Between the two multiplications of some experts of one head."""
        experts = torch.repeat_interleave(torch.arange(len(counts), device=hid.device), torch.tensor(counts, device=hid.device))
        self._rows = hid, head, first, experts, tokens, weights

    def _add(self, w_down, out) -> None:
        (x, w_up, pair), (hid, head, first, experts, tokens, weights) = self._into, self._rows
        self._into = self._rows = None
        up = torch.stack([w.float().square().mean() for w in w_up])  # squared size of one weight, per expert
        down = torch.stack([w.float().square().mean() for w in w_down])
        columns = torch.stack([w.float().square().sum(0) for w in w_down])  # how much each neuron adds to the result
        for part in self._use[tokens].nonzero().flatten().split(ROWS):
            who, share = experts[part], weights[part].float().square()
            gate, line = pair[part].float().chunk(2, dim=-1)
            open_, line_ = gate.clamp(max=7.0), line.clamp(-7.0, 7.0) + 1.0
            s = torch.sigmoid(1.702 * open_)
            slope = (s + 1.702 * open_ * s * (1 - s)) * line_ * (gate < 7)  # change of the neuron when the gate changes
            other = open_ * s * (line.abs() < 7)  # and when the other half changes
            felt = ((slope.square() + other.square()) * columns[who]).sum(1)
            values = torch.stack([
                share * x[part].float().square().sum(1) * up[who] * felt,
                share * hid[part].float().square().sum(1) * down[who] * out.shape[1],
                share * out[part].float().square().sum(1)])
            kind = torch.bucketize(tokens[part], self._ends, right=True)
            at = (first + who) * KINDS + kind
            self._sum[:, head].view(3, -1).index_add_(1, at, values.double())

    def save(self, path: Path, info: dict) -> None:
        from safetensors.torch import save_file

        data = {"gate_up": [], "down": []}
        for li in sorted(self.sums):
            total = self.sums[li]
            if self.order is not None:  # a Per-Expert model keeps its experts in another order
                places = self.order[li][None, :, :, None].expand_as(total)
                total = torch.zeros_like(total).scatter_(2, places, total)
            work = total[2].sum((0, 1)).clamp_min(1e-30)
            data["gate_up"].append(total[0] / work)
            data["down"].append(total[1] / work)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({name: torch.stack(rows).float() for name, rows in data.items()}, str(path),
                  metadata={"format": FORMAT, "info": json.dumps(info)})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="An EntroPack folder of MAGI-2. The more bits, the better the measurement.")
    ap.add_argument("--output", required=True, help="The .safetensors file to write.")
    ap.add_argument("--prompts", default="", help="Text file with one prompt per line. Empty: our six.")
    ap.add_argument("--text-encoder", default="", help="Empty: search the ComfyUI models folders.")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--steps", type=int, default=16, help="16 is what the original model uses.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    prompts = PROMPTS
    if args.prompts:
        prompts = [line.strip() for line in Path(args.prompts).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not prompts:
        ap.error(f"{args.prompts} has no prompts")
    model = Path(args.model).expanduser().resolve()
    if not model.name.startswith("entropack") or not (model / "model.safetensors.index.json").is_file():
        ap.error(f"{model} is not an EntroPack folder")

    sys.path.insert(0, str(REPO.parent))
    if (REPO.parents[1] / "folder_paths.py").is_file():  # in ComfyUI/custom_nodes: use the models folders of ComfyUI
        sys.path.insert(0, str(REPO.parents[1]))
        sys.argv = sys.argv[:1]
        importlib.import_module("folder_paths")
    importlib.import_module(REPO.name)
    paths, pipeline = (importlib.import_module(f"{REPO.name}.backend.{name}") for name in ("paths", "pipeline"))
    code = paths.find_magi2_code_dir()
    encoder = paths.resolve_asset("text_encoder", "auto", args.text_encoder)
    recorder, output = ImportanceRecorder(), Path(args.output).expanduser()
    begin = time.time()
    for n, prompt in enumerate(prompts, 1):
        cond = pipeline.encode_text(encoder, prompt, code)
        pipeline.sample_latents(
            {"model_path": model, "code_dir": code, "swap": pipeline.SwapConfig(), "experts_profile": recorder}, cond,
            args.width, args.height, args.seconds, args.fps, args.steps, 8, args.seed + n)
        # after every prompt, so that nothing is lost
        recorder.save(output, {"model": model.name, "prompts": prompts[:n], "width": args.width, "height": args.height,
                               "seconds": args.seconds, "fps": args.fps, "steps": args.steps, "seed": args.seed})
        print(f"[{n}/{len(prompts)}] {(time.time() - begin) / 60:.1f} min, saved {output}", flush=True)
    print(f"Done. Use it: python tools/entropack/make.py --importance {output} ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
