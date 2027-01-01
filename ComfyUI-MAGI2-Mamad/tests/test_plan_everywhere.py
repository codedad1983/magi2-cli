"""The memory plan over thousands of PCs and clips: what it wants is never more than there is, and never negative. Only numbers. python tests/test_plan_everywhere.py [how many]"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import estimate as E, plan as P, settings as S

MANY, GB, rng = int(sys.argv[1]) if len(sys.argv) > 1 else 4000, 1.0737, random.Random(7)
BITS = [1.] + [1.58] * 15
own, bad, seen = S.lockable_gb, {}, {"fits": 0, "pieces": 0, "disk": 0, "not": 0}


def wrong(kind, case, p):
    bad.setdefault(kind, []).append((case, p))


def look(case, clip, pc, p, wish):
    """Adds up again, without the plan's own sums."""
    size, slot = lambda layers: sum(pc.sizes[i] for i in layers) / 1e9, P.L.slot_size(pc.index) / 1e9
    side = P.L.HEADS * pc.index["side_bytes"] / 1e9
    ram = side + size(p.away) + 2 * max([pc.sizes[i] for i in p.disk], default=0) / 1e9 + p.stay_gb + p.ring_gb + P.waiting_gb(p) + clip.lora_ram_gb
    off = sorted({*p.away, *p.disk})
    together = S.work_gb(clip.tokens, p.together) + .5 if not p.piece else P.data_gb(clip.tokens, p.piece, p.waiting, p.parked, pc.pool_gb)
    card = .03 + size(set(range(40)) - set(off)) + P.room_size(pc.sizes, off) / 1e9 + p.slots * slot + p.share_gb + together + clip.lora_gb + S.DRIVER + p.keep_free_gb
    if min(p.share_gb, p.stay_gb, p.piece, p.waiting, p.keep_free_gb) < 0 or p.ring_gb <= 0 or p.together < 1 or p.together > clip.clips or set(p.away) & set(p.disk): wrong("negative or nonsense", case, p)
    if p.ring_gb < P.L.HOST_SLOTS * slot - 1e-6: wrong("ring too small", case, p)
    if not p.fits:
        if "is missing" not in p.why: wrong("doesn't say what is missing", case, p)
        return
    if card > pc.card_free_gb + .01 and wish.get("card_gb") is None and wish.get("trunk_layers") is None: wrong("card", case, (round(card - pc.card_free_gb, 2), p))
    if wish.get("ram_gb") is None:                                    # what was typed runs as typed
        if ram > pc.ram_free_gb - S.RAM_RESERVE + .01: wrong("RAM", case, (round(ram - pc.ram_free_gb + S.RAM_RESERVE, 2), p))
        if ram > 1.25 * pc.lock_gb + .01: wrong("more RAM than Windows lets the card use", case, (round(ram - 1.25 * pc.lock_gb, 2), p))


for n in range(MANY):
    total = rng.choice((6, 8, 8, 10, 12, 12, 16, 16, 24, 32, 48, 96)) * GB
    whole = rng.choice((8, 16, 16, 24, 32, 32, 48, 64, 96, 128, 192, 256)) * GB
    free, ram = max(.2, total - rng.choice((.3, 1.5, 3, 6))), max(.5, whole - rng.choice((3, 6, 12, 20)))
    windows, clips, one = rng.random() < .5, rng.choice((1, 1, 1, 2, 4, 16)), rng.choice((None, None, None, *E.ONE))
    w, h, s = rng.choice(((64, 64), (640, 368), (896, 512), (960, 544), (720, 1280), (1280, 720), (1920, 1088), (2048, 1152))), None, rng.choice((0, .08, 1, 5, 10, 15, 30, 60))
    w, h = w
    fps, ssd = rng.choice((12.5, 12.5, 25)), rng.choice((.15, .5, 2, 3.5, 7, 14))
    c = E.read_clip(dict(width=w, height=h, seconds=s, fps=fps, clips=clips, min_bits=rng.choice(("auto", "auto", "2", "4"))))
    index = E.ONE[one] if one else E.INDEX
    bits = [index["bits"]] * c.calls if one else [max(b, l) for b, l in zip((BITS + BITS[1:] * 9)[:c.calls], c.least)]
    lora = rng.choice((0, 0, .2, 1.5))
    clip = P.clip_of(c.tokens, bits, clips, index.get("gb") if one else None, c.frames * w * h * 12 / 1e9 * (clips + 1) / 2, lora, lora / 2, asked=None, quality="balanced", levels=c.levels, min_bits=1 if one else max(c.least))
    pc = P.pc_of(free, total, ram, ssd, E.SIZES, index, rng.choice((6, 12.5, 25, 50)), rng.choice((1., 2., 6., 15.)), lock_gb=.4 * whole if windows else float("inf"), **({"pin_gb": .5 * whole} if windows and "pin_gb" in P.pc_of.__code__.co_varnames else {}))
    wish = rng.choice(({}, {}, {}, dict(piece=4096), dict(trunk_layers=0), dict(trunk_layers=40), dict(card_gb=4.), dict(ram_gb=8.), dict(ram_gb=60.), dict(disk=False)))
    S.lockable_gb = (lambda share=.4: share * whole) if windows else lambda share=.4: float("inf")
    case = dict(card=round(total / GB), free=round(free, 1), ram=round(ram, 1), windows=windows, size=(w, h, s, fps), clips=clips, one=one, ssd=ssd, wish=wish, tokens=c.tokens)
    try:
        p = P.choose(clip, pc, dict(wish))
    except Exception as e:
        wrong(f"stops: {type(e).__name__} {e}", case, None)
        continue
    seen["fits" if p.fits else "not"] += 1; seen["pieces"] += p.piece > 0; seen["disk"] += bool(p.disk)
    look(case, clip, pc, p, wish)
    for _ in range(3):                                                # the memory runs short during the clip
        if not p or not p.fits: break
        left = P.SimpleNamespace(**{**vars(pc), "ram_free_gb": pc.ram_free_gb - p.ram_gb})
        try:
            p = P.smaller(p, clip, left, trunk=rng.random() < .5)
        except Exception as e:
            wrong(f"smaller stops: {type(e).__name__} {e}", case, None); break
        if p: look({**case, "smaller": True}, clip, pc, p, wish)
print(f"{MANY} cases:", seen)
for kind, some in bad.items():
    print(f"{len(some)} × {kind}")
    for case, p in sorted(some, key=lambda x: x[0]["tokens"])[:3] + sorted(some, key=lambda x: x[0]["tokens"])[len(some) // 2:][:2]: print("   ", case, "\n       ", str(p)[:420])

# Windows: 'What if' asks for a PC with more RAM than this one, so its half counts, not this PC's
S.lockable_gb = own
S.system.lockable_gb, real = (lambda share=.4, ram=None: real(share, ram or 32 * GB)), S.system.lockable_gb
ask = lambda ram: E.estimate({"clip": {}, "pc": dict(card="RTX 5090", ssd_gb_s=2, ram_free_gb=ram)}, where="/nowhere")
few, more = ask(28), ask(122)
S.system.lockable_gb = real
assert getattr(S._silent, "ram", None) is None and more["plan"]["kept_in_ram_gb"] > few["plan"]["kept_in_ram_gb"] + 25 and more["per_clip_s"] < .7 * few["per_clip_s"], (few["plan"], more["plan"], few["per_clip_s"], more["per_clip_s"])
print("good" if not bad else "FAULTS")
sys.exit(bool(bad))
