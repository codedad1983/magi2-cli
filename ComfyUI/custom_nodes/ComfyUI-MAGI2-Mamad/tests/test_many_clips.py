"""An evening of ComfyUI without a card: 54 runs in one process with other sizes, prompts, steps, LoRAs, files, stops, errors, full cards, freed memory, and nothing may grow.
python tests/test_many_clips.py FOLDER (as for test_session.py)"""
import os, sys
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_resume.py")).read().split("\na = session.Session()")[0]
exec(compile(source, "test_resume.py", "exec"))                     # the made-up card, weights and model
import psutil
from engine import give_back

second = tempfile.mkdtemp()                                          # the same experts as another file
for name in os.listdir(root):
    os.symlink(os.path.join(os.path.abspath(root), name), os.path.join(second, name))
folders = {root: index, second: L.read_index(second)}
S.check_experts = lambda f: folders[f]
lora = os.path.join(second, "made_up.txt"); open(lora, "w").write("x")
session.lora.stages, session.lora.size_gb = lambda *k: [(None, None)], lambda *k: 0.
session.when.timed, session.when.lines = lambda stages, levels: stages, lambda *k: []
usual_root = root


def tiny(n):
    t, m = lengths(SECONDS, 12.5)
    choices = [X.Choice(2, .5, None, enlarge=lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)) * 1.1)]
    return X.for_clips(choices, noise((48, t, H // 16, W // 16), 1, "base_video", "cpu")[None], None, steps.schedule(n), [noise((m, 64), 1, "base_audio", "cpu")], {}, (7., 3.), torch.device("cpu"))


def error(): raise RuntimeError("made up")
def full_card(): raise torch.cuda.OutOfMemoryError("made up")


session.share_out = lambda *k, **more: 2
KINDS = [("plain", {}), ("larger", dict(w=W * 2)), ("stopped", dict(at=3)), ("goes on", {}), ("other text", dict(text=2.)), ("LoRA", dict(loras=[dict(path=lora, strength=.8, skip=())])), ("card full", dict(act=full_card)),
         ("small steps", dict(small=True, fps=12.5)), ("other file", dict(file=second)), ("error", dict(act=error)), ("several clips", dict(seed=[1, 2, 3])), ("experts on the card", dict(card_gb=.05)),
         ("less RAM", dict(ram_gb=.04)), ("more steps", dict(n=8)), ("read ahead", dict(ahead=True)), ("reference", dict(refs=SimpleNamespace(audios=[torch.ones(9, 64)], images=[], videos=[], audio_parents=[-1], audio_normalized=True))),
         ("unload models", dict(free=True)), ("another node", dict(new=True))]


def values():
    gc.collect()
    p, objects = psutil.Process(), gc.get_objects()
    big = {x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in objects if type(x) is torch.Tensor and x.device.type == "cpu"}
    disk = [e.stat().st_size for e in os.scandir(where)]
    return dict(ram_mb=round(p.memory_info().rss / 1e6), files=p.num_fds() if hasattr(p, "num_fds") else p.num_handles(), threads=p.num_threads(), python_threads=threading.active_count(), objects=len(objects),
                tensors_mb=round(sum(big.values()) / 1e6, 1), kept=len(disk), kept_mb=round(sum(disk) / 1e6, 1))


a, first, rounds = session.Session(), {}, []
total, start = 3 * len(KINDS), time.time()
for i in range(total):
    name, how = KINDS[i % len(KINDS)]
    how = dict(how)
    root = how.pop("file", usual_root)
    act, small, ahead, free, new, at = (how.pop(k, None) for k in ("act", "small", "ahead", "free", "new", "at"))
    if new:
        a = session.Session()
    if small:
        how["small"] = tiny(6)
    if ahead:
        a.prepare(root, None, W, H, SECONDS, ram_gb=.06, levels=steps.schedule(6), options=dict(resume=where), device=torch.device("cpu"), say=lines.append)
    acts.clear()
    if act:
        acts[3] = act
    try:
        v = go(a, at, **how)
    except RuntimeError as e:
        v = None if str(e) == "made up" else 1 / 0
    acts.clear()
    assert (v is None) == (name in ("stopped", "error")), name
    if v is not None:
        flat = [x for one in (v if isinstance(v, list) else [v]) for x in one]
        assert name not in first or same(first[name], flat), f"{name}: another clip than the first time"
        first.setdefault(name, flat)
    del v
    if free:
        give_back.give_back(a)
        assert a.loader is None
    now = values()
    print(f"{i + 1:3} {name:20}", now, flush=True)
    if i % len(KINDS) == len(KINDS) - 1:
        rounds.append(now)
print(f"{total} runs in {time.time() - start:.0f} s")
b, c = rounds[-2], rounds[-1]                                         # after the same settings, a round later
for key, more in dict(files=0, python_threads=0, threads=0, kept=0, tensors_mb=1, objects=300, ram_mb=40).items():
    assert c[key] <= b[key] + more, f"{key} grows: {[r[key] for r in rounds]}"
a.close(); shutil.rmtree(where); shutil.rmtree(second)
print("all fine")
