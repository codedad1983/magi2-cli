"""Schedule generation by its step and embed given frames with their own noise. CPU only."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import model as M, parts as P, sparse, steps, together, when
from engine.layout import FPS, SHIFT, lengths, time_features
from engine.references import Latents


torch.set_num_threads(1)
CPU = torch.device("cpu")
M.LAYERS, M.WIDTH, M.STREAMS = 0, 64, 1
P.WIDTH, P.STREAMS = 64, 1
model = object.__new__(M.Model)
model.device = CPU
model.project = lambda text: text
model.embed = {"video": (torch.zeros(64, 48), None), "audio": (torch.zeros(64, 64), None)}


def given_clip(soft, levels, hold_video=False, given=1):
    duration = .64
    given = lengths(duration, FPS)[0] if hold_video else given
    frames = {i: torch.full((48, 1, 1, 2), float(i + 1)) for i in range(given)}
    refs, sound = None, None
    if not hold_video:
        refs = Latents(videos=[torch.ones(48, 2, 1, 1)], video_fps=[FPS])
        refs.before, refs.soft = .32, soft
        sound = torch.ones(2, 64)
    clip = M.Clip(model, torch.zeros(1, 64), 32, 16, duration, 42, refs=refs, frames=frames, sound=sound)
    clip.stages = when.timed([(1, "off"), (2, "on"), (3, "off")], levels[0])
    clip.sparse = sparse.Sparse(sparse.Choice(first=2), levels[0], SHIFT, clip.rope, sum(clip.sizes[1:]))
    clip.levels, clip.seen = levels, []
    return clip


def check_embedding(clip, state):
    index = len(clip.seen)
    video, audio = (levels[index] for levels in clip.levels)
    times = torch.zeros(clip.T)
    times[:clip.V] = video
    frame_tokens = clip.grid[1] * clip.grid[2]
    for frame in clip.frames:
        times[frame * frame_tokens:(frame + 1) * frame_tokens] = clip.soft if len(clip.frames) == 1 else 0        # frames in a row are seen without noise
    times[clip.S - clip.past:clip.S] = clip.soft
    times[clip.S:clip.S + clip.A] = audio
    if clip.sound is not None:
        times[clip.S:clip.S + len(clip.sound)] = 0
    assert torch.equal(state[:, :64], time_features(64, times).bfloat16())
    clip.seen.append((clip.loras, clip.sparse.step))
    return torch.zeros_like(clip.video), torch.zeros_like(clip.audio)


def embed_in_pieces(model, clips, states, tv, ta, *rest):
    found = []
    for clip, state in zip(clips, states):
        middle = clip.S - 1
        pieces = [SimpleNamespace(a=a, b=b, n=b - a) for a, b in ((0, middle), (middle, clip.T))]
        saved = []
        store = SimpleNamespace(device=CPU, store=lambda piece, value: saved.append(value), safe=lambda make, piece: make())
        P.Parts.embed(store, model, clip, pieces, *state, tv, ta)
        found.append(check_embedding(clip, torch.cat(saved)))
    return found


def check_finished(clip, result):
    assert clip.seen == [("off", 1), ("on", 2), ("off", 3)]
    video, audio = result
    for i, frame in clip.frames.items():
        assert torch.equal(video[:, i:i + 1], frame)
    if clip.sound is not None:
        assert torch.equal(audio[:len(clip.sound)], clip.sound)


levels = ((1., .4, .1, 0.), (1., .3, .05, 0.))
model.velocities = check_embedding
for part in (None, SimpleNamespace(step=embed_in_pieces)):
    model.parts = part
    for soft, hold_video, given in ((1., False, 1), (1., False, 2), (0., True, 0)):
        clip = given_clip(soft, levels, hold_video, given)
        result, = steps.sample(model, None, None, [clip], levels)
        check_finished(clip, result)

# Worker rounds can mix clips with independent schedules. The clean continuation
# still has generated frames, so it can derive the step from its own token levels.
model.parts = None
clean_levels = ((1., .6, .2, 0.), levels[1])
sound_levels = ((1., .7, .3, 0.), levels[1])
clips = [given_clip(1., levels), given_clip(0., clean_levels), given_clip(0., sound_levels, hold_video=True)]


def generate(worker, clip):
    return steps.sample(together.Seat(worker), None, None, [clip], clip.levels)[0]


workers = [together.Worker(lambda worker, clip=clip: generate(worker, clip), CPU) for clip in clips]
try:
    answers = [None] * len(workers)
    for step in range(3):
        calls = [worker.resume(value) for worker, value in zip(workers, answers)]
        assert all(kind == "call" for kind, _ in calls)
        round_clips, states, tv, ta, schedule_levels = map(list, zip(*(call for _, call in calls)))
        assert schedule_levels == [levels[0][step], None, sound_levels[0][step]]
        out = model.step(round_clips, states, tv, ta, None, None, lambda: None, schedule_levels)
        answers = [(value, (step + 1, 3)) for value in out]
    for clip, worker, value in zip(clips, workers, answers):
        kind, result = worker.resume(value)
        assert kind == "done", result
        check_finished(clip, result)
finally:
    for worker in workers:
        worker.stop()

print("Continuation and sound scheduling follow generation steps in both model paths and worker rounds.")
