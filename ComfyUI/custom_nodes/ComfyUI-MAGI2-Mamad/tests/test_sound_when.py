"""The sound's own steps after the picture, in whole clips without a card: with Small Steps, a first picture and a given sound as Scenes passes them on, several clips, and a full card. The picture must stay the same to the bit.
python tests/test_sound_when.py FOLDER, as for test_session.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(HERE, "test_small.py"), encoding="utf-8").read().split("\nwant, given = ")[0]                 # its stand-ins
exec(compile(code.replace("os.path.abspath(__file__)", repr(os.path.join(HERE, "test_small.py"))), "test_small.py", "exec"))
from engine import sound_steps as Y

looks = []


class Look:
    """Counts what it is shown."""
    each, gb = 2, 0.

    def __init__(self, clip, level=None, most_gb=1.2):
        self.clip, self.level, self.on, self.rows = clip, level, False, []
        looks.append(self)

    begin = Y.Look.begin

    def see(self, layer, x, first=0):
        self.rows.append((layer.i, first, len(x)))

    def ready(self, device):
        assert [i for i, first, _ in self.rows if not first] == list(range(LAYERS)), self.rows                      # one step, every layer
        assert sum(n for i, _, n in self.rows if not i) == self.clip.T
        return self


class Pass:
    def __init__(self, model, clip, look, experts, loras, check):
        self.clip, self.lost = clip, []
        assert look.clip is clip and clip.video.shape[-2:] == (H // 16, W // 16)

    def step(self, x, times):
        assert len(x) == len(times) == self.clip.A
        return x * .5 + times[:, None]


Y.Look, Y.Pass, Y.LAYERS, Y.EXPERT_LAYERS = Look, Pass, LAYERS, range(2, LAYERS)
chosen = []


def few(loader, use, device, spare, passes, check):
    chosen.append((tuple(use.shape), int(use.sum()), passes))
    return None                                                      # as for a file that cannot be read one expert at a time


Y.few, Y.lora.load, Y.make_plan = few, lambda specs, *a: {}, session.make_plan
bits, frames_ = B(1.8, N_), {0: torch.ones(48, 1, H // 16, W // 16), t - 1: -torch.ones(48, 1, H // 16, W // 16)}
levels_, same = levels, lambda x, y: torch.equal(x[0], y[0])
three = dict(steps_=3, before=(X.Choice(1, .34, None),))
home = Home()
home.session = session.Session()
real, asked = M.Model.step, [0, ()]


def step(self, *args):
    asked[0] += 1
    if asked[0] in asked[1]:
        raise torch.cuda.OutOfMemoryError("made up")
    return real(self, *args)


M.Model.step = step


def run(wish, small=None, frames={}, sound=None, seeds=9, texts_=1):
    looks.clear(), chosen.clear()
    asked[0] = 0
    work, settings = home._begin(width=W, height=H, seconds=SEC, levels=levels_, bits=bits, options=dict(sound_again=wish) if wish else {})
    text = [texts[i] for i in texts_] if isinstance(texts_, list) else texts[texts_]
    out = work.run(text, seed=seeds, frames=frames, sound=sound, **(dict(small=small_for(seeds, frames=frames, **small)) if small is not None else {}), **settings)
    return out, [n for n in home.session.report["notes"] if n.startswith("Sound")]


wish = dict(loras=())
for spare_ in (int(32e9), int(2e9)):                                  # the clip whole on the card, or in pieces
    torch.cuda.mem_get_info = lambda d, spare_=spare_: (spare_, int(34e9))
    for name, more in dict(plain={}, small_steps=dict(small={}), two_small_steps=dict(small=three), first_picture=dict(frames={0: frames_[0]}), small_with_picture=dict(small={}, frames={0: frames_[0]}),
                           scene=dict(small={}, frames=frames_, sound=torch.ones(3, 64)), scene_alone=dict(frames=frames_, sound=torch.ones(3, 64))).items():
        asked[1] = ()
        without, none = run(None, **more)
        for full in ((), (N_,), (2, N_ + 1)):                         # passes in which the card is full, the last one too
            asked[1] = full
            got, notes = run(wish, **more)
            assert same(got, without), (name, full, "the picture changed")
            assert not none and len(notes) == 1 and "failed" not in notes[0] and "All experts were read" in notes[0], (name, full, notes)
            given = more.get("sound")
            kept = 0 if given is None else len(given)
            assert torch.equal(got[1][:kept], without[1][:kept]) and not torch.isclose(got[1][kept:], without[1][kept:]).all(), name
            assert chosen == [((LAYERS - 2, 16, 256), chosen[0][1], 4)] and 0 < chosen[0][1] < (LAYERS - 2) * 16 * 256, chosen
        print(f"{name}: the picture is the same, the sound is new", "" if given is None else "where none was given")
    asked[1] = ()
    without, _ = run(None, seeds=[9, 10], texts_=[1, 0])
    got, notes = run(wish, seeds=[9, 10], texts_=[1, 0])
    assert all(same(a, b) and not torch.equal(a[1], b[1]) for a, b in zip(got, without)) and len(got) == 2 and notes, notes
    print("two clips: the same")
good, tries = Pass.step, []


def full_once(self, x, times):
    tries.append(len(x))
    if len(tries) == 2:
        raise torch.cuda.OutOfMemoryError("made up")
    return good(self, x, times)


class Some:
    """In the place of Few: only counts."""
    count, gb, read_gb, asked_gb, again_gb, line = 3, (1., 2., 3.), 1., 2., 3., N(waited=0.)
    close = lambda self: None


rooms = []
Pass.step, Y.few = full_once, lambda loader, use, device, spare, passes, check: rooms.append(spare) or Some()
got, notes = run(wish, small={})
want, _ = run(None, small={})
assert same(got, want) and "failed" not in notes[0] and "No expert was replaced" in notes[0] and len(tries) == 2 + 4 and rooms[1] > rooms[0], (notes, tries, rooms)
print("the card was full in an extra step: once more with fewer experts on it")
Y.Pass = None                                                         # something goes wrong in the extra steps
got, notes = run(wish, small={})
want, _ = run(None, small={})
assert all(torch.equal(a, b) for a, b in zip(got, want)) and "failed" in notes[0], notes
home.session.close()
print("The sound after the picture: ok")
