"""'Take it now': a clip that nobody touches stays the same bit for bit, one that is ended early comes out as the model's idea of it at that step, and goes on from there in the next run. Without a card.
python tests/test_early.py FOLDER (as for test_session.py)"""
import os, sys
source = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_resume.py")).read().split("\na = session.Session()\nwhole = go(a)")[0]
exec(compile(source, "test_resume.py", "exec"))                     # the made-up card, weights and model
from engine import early, shown

ideas, real_heard = [], early.Offer.heard
def heard(self, step, clean):
    ideas.append([[y.cpu().clone() for y in x] for x in clean])
    real_heard(self, step, clean)
early.Offer.heard = heard


def run(s, press=None, steps_=6, **k):
    """press: in which step the button is pressed"""
    ideas.clear(); acts.clear()
    with early.offer(steps_) as one:
        assert early.take(one.run_id + "x")[0] == 404 and early.take(5)[0] == 404
        if press:
            acts[press] = lambda: early.take(one.run_id if press % 2 else None)
        out = go(s, **k)
    acts.clear()
    assert early.active() is None and early.take(one.run_id)[0] == 404
    return out, one


a = session.Session()
whole = go(a); bits = list(steps_seen)
again, one = run(a)
assert same(again, whole) and steps_seen == bits and one.taken is None and not files() and not any("early" in l for l in lines)
print("nobody pressed the button: the same clip and the same bits, with and without it")
for k in range(1, 6):
    out, one = run(a, k)
    assert one.taken == k == count[0] and same(out, ideas[k - 1][0]) and not same(out, whole) and one.kept and len(files()) == 1, (k, one.taken, count, files())
    assert f"Ended early, after step {k} of 6. 'Make the full clip' in the sampler goes on from the finished steps." in lines and len(a.report["rows"]) == k, (lines, a.report)
    if k % 2: a.close(); a = session.Session()
    full, one = run(a)
    assert same(full, whole) and count[0] == 6 - k and steps_seen == bits[k:] and not files(), (k, count)
out, one = run(a, 6); assert same(out, whole) and one.taken is None and not files()
out, one = run(a, 2, options=dict(resume=False)); assert one.taken == 2 and not one.kept and not files() and lines.count("Ended early, after step 2 of 6.") == 1
print("ended after steps 1 to 5: the model's idea of the clip. Then the full clip from there, bit for bit")

seeds = [1, 2, 3]
for together in (3, 2, 1):
    session.share_out = lambda *k, **more: together
    several = go(a, seed=seeds)
    for k in (2, 5, 8):
        out, one = run(a, k, seed=seeds)
        n, first = min(3, -(-k // 6) * together), (k - 1) // 6 * together
        if together == 3 and k == 8: assert all(same(x, y) for x, y in zip(out, several)) and one.taken is None; continue
        assert len(out) == n and one.taken == (k - 1) % 6 + 1 and all(same(x, y) for x, y in zip(out[:first], several)) and all(same(x, y) for x, y in zip(out[first:], ideas[-1])), (together, k, len(out), n, one.taken)
        assert (a.numbers or [0, 1, 2]) == list(range(n))
        back, _ = run(a, seed=seeds)
        assert len(back) == 3 and all(same(x, y) for x, y in zip(back, several)) and not files() and count[0] == (-(-3 // together)) * 6 - k, (together, k, count)
with C.ClipCancel(3) as ctl:
    session.share_out = lambda *k, **more: 3
    with early.offer(6) as one:
        ideas.clear(); acts[3] = lambda: (ctl.request(1), early.take(one.run_id))
        out = go(a, seed=seeds); acts.clear()
    assert len(out) == 2 and a.numbers == [0, 2] and one.taken == 3 and same(out[0], ideas[2][0]) and same(out[1], ideas[2][2])
for f in files(): os.remove(os.path.join(where, f))
print("several clips, at once and one after the other, also when one of them is stopped in the same step")

def tiny(sizes_):
    t, n = lengths(SECONDS, 12.5)
    choices = [X.Choice(2 * i + 2, s, None, enlarge=lambda x, h, w: torch.nn.functional.interpolate(x, size=(h, w)) * 1.1) for i, s in enumerate(sizes_)]
    return X.for_clips(choices, noise((48, t, H // 16, W // 16), 1, "base_video", "cpu")[None], None, steps.schedule(6), [noise((n, 64), 1, "base_audio", "cpu")], {}, (7., 3.), torch.device("cpu"))
for sizes_ in ((.5,), (.5, .75)):
    full_run = go(a, small=tiny(sizes_), fps=12.5)
    assert same(run(a, small=tiny(sizes_), fps=12.5)[0], full_run)
    for k in range(1, 6):
        out, one = run(a, k, small=tiny(sizes_), fps=12.5)
        assert one.taken == k == count[0] and out[0].shape == full_run[0].shape and torch.equal(out[1], ideas[k - 1][0][1]) and one.kept, (sizes_, k, out[0].shape)
        x = ideas[k - 1][0][0]
        for size in [s for s in tiny(sizes_).chain() if s.steps >= k]: x = size.finish(x)
        assert torch.equal(out[0], x), (sizes_, k)
        lost = k in [2 * i + 2 for i in range(len(sizes_))]
        assert same(run(a, small=tiny(sizes_), fps=12.5)[0], full_run) and count[0] == 6 - k + lost and not files(), (sizes_, k, count)
print("during and after the small steps: at the clip's own size")

# the names
graph = {"1": {"class_type": "KSampler", "inputs": {"seed": 1}}, "2": {"class_type": "Decode", "inputs": {"samples": ["1", 0]}}, "3": {"class_type": "SaveVideo", "inputs": {"video": ["2", 0], "filename_prefix": "video/a"}},
         "4": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "b"}}, "5": {"class_type": "LoadImage", "inputs": {}}}
import copy
new = lambda: copy.deepcopy(graph)
g = new(); shown._run.update(id="r", graph=g); early.begin(g); assert g == graph
early.remember("1", "r", 5, 8); assert g["3"]["inputs"]["filename_prefix"] == "video/a_ended_early_step_5_of_8" and g["4"] == graph["4"] and early.before(g, ["2", 0]) == (5, 8) and early.before(g, ["5", 0]) is None
g = new(); shown._run.update(id="s", graph=g); early.begin(g); assert g["3"]["inputs"]["filename_prefix"].endswith("5_of_8")      # from the cache
early.remember("1", "s", 6, 8); assert g["3"]["inputs"]["filename_prefix"] == "video/a_ended_early_step_6_of_8"
early.remember("1", "s", None, 8); assert g == graph and early.before(g, ["2", 0]) is None
early.remember("1", "other", 5, 8); assert not early._ended
print("the word in the names of the files, only behind this sampler")
a.close(); shutil.rmtree(where)
print("all fine")
