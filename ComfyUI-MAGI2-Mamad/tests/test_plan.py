"""The one plan for every card, RAM and clip: only numbers, no card and no model file. python tests/test_plan.py"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import clips, estimate as E, plan as P, settings as S

GB = 1.0737                                                       # a card of 24 GB has 25.8
BITS = [1.] + [1.58] * 15


def before_2_6(index, free, held=0., pictures=0., experts=0., away_gb=0., disk=0., clips=1):
    """auto_ram() until 2.5.0: 140 GB at most, whatever the clip."""
    side = S.L.HEADS * index["side_bytes"] / 1e9
    return float(max(0, min(140, int(min(free + held - S.leave_gb(pictures, free + held), S.lockable_gb()) - side))))


def case(card, ram, width, height, seconds, clips=1, ssd=7., slow=1.6, **more):
    c = E.read_clip(dict(width=width, height=height, seconds=seconds, clips=clips, **more))
    return P.clip_of(c.tokens, (BITS + BITS[1:] * 9)[:c.calls], clips, None, c.frames * width * height * 12 / 1e9 * (clips + 1) / 2, asked=None, quality="balanced", levels=c.levels, min_bits=max(c.least)), \
        P.pc_of(card * GB - 1.5, card * GB, ram, ssd, E.SIZES, E.INDEX, 25., slow)


def old(clip, pc):
    """What session.py of 2.1.2 did, in its order. None if it did not fit."""
    card, held = (pc.card_free_gb, pc.card_total_gb), 0.
    n = 1 if clip.clips == 1 else clips.share_out(clip.clips, clip.tokens, E.TRUNK, pc.index, None, pc.ssd_gb_s, None, held, clip.pictures_gb, "balanced", None, pc.slow, clip.levels, None, spare=S.KEEP, card=card, free_ram=pc.ram_free_gb)
    try:
        share, away = S.choose_card(None, clip.tokens + 1000, E.TRUNK, pc.index, None, 0., None, None, n, S.KEEP, card)
    except S.CardFull:
        return None
    away_gb, ram = sum(E.SIZES[i] for i in away) / 1e9, before_2_6(pc.index, pc.ram_free_gb, held, clip.pictures_gb)
    if S.host_gb(ram, pc.index, away_gb) + S.RAM_RESERVE > pc.ram_free_gb:
        return None
    return (n, share, away, *S.split_ram(ram, pc.ssd_gb_s, pc.index, away_gb, n))


every = list(itertools.product((8, 12, 16, 24, 32, 48, 96), (12, 28, 60, 122, 245), ((640, 368), (896, 512), (1280, 720)), (5, 10, 30), (1, 2, 4)))
before, fits = dict(P.BUILT), {}
for name, built in (("2.1", {}), ("pieces and waiting", dict(piece=True, waiting=True)), ("all", dict.fromkeys(P.BUILT, True))):
    P.BUILT.update(built)
    slowest = same = fits[name] = 0
    for card, ram, (w, h), seconds, n in every:
        clip, pc = case(card, ram, w, h, seconds, n)
        start = time.perf_counter()
        p = P.choose(clip, pc)
        slowest, was = max(slowest, time.perf_counter() - start), old(clip, pc)
        assert p.why and p.step_s > 0 and P.choose(clip, pc) == p
        if was:                                                   # what fits today runs as today
            assert p.fits and not p.piece and (p.together, p.share_gb, p.away) == was[:3], (card, ram, w, seconds, n)
            assert (p.stay_gb, p.ring_gb) == was[3:] or ram > 122 and 99 <= p.stay_gb <= was[3], (card, ram, w, seconds, n, p.stay_gb, was[3])       # at 1.58 bits, a step needs no more
            same += 1
        assert not any(getattr(p, k) and not P.BUILT[k] for k in ("piece", "waiting", "parked", "disk", "halves")) and (p.slots == 3 or P.BUILT["slots"])
        assert p.fits or "is missing. Trying anyway." in p.why
        if p.fits:
            streams = P.waiting_gb(p)
            assert p.waiting <= clip.tokens and p.parked <= p.waiting and p.ram_gb + S.RAM_RESERVE <= ram + 1e-6 and p.card_gb <= pc.card_free_gb - S.DRIVER - p.keep_free_gb + 1e-6
            fits[name] += 1
        now = P.choose(clip, pc, now=p)
        assert (now.away, now.disk, now.piece > 0) == (p.away, p.disk, p.piece > 0)
    assert name == "2.1" and fits[name] == same or fits[name] > same
    print(f"{name}: {len(every)} cases, {same} as in 2.1.2, {fits[name]} fit; slowest choice {slowest * 1000:.0f} ms")

# Large PCs, and that small ones keep their plan. GB of RAM installed (of these, 4 are taken), and GB of experts in RAM: until 2.5.0 and now
def large(ram, wish={}, width=896, height=512, seconds=5., clips=1, card=32, lock=float("inf"), **more):
    clip, pc = case(card, ram * GB - 4, width, height, seconds, clips, 7., 1., **more)
    pc.pool_gb, pc.lock_gb = P.POOL["cudaMallocAsync"], lock
    return P.choose(clip, pc, wish), pc


real, seconds_of = S.auto_ram, {}
print("GB of RAM:         " + "".join(f"{ram:>10}" for ram in (32, 64, 96, 128, 160, 192, 256, 512)))
for name, wish, more in (("one clip", {}, {}), ("four clips", {}, dict(clips=4)), ("6 steps, LoRA", {}, dict(steps=6, loras=[{"rank": 32, "matrices": 160}])), ("min_bits 2", {}, dict(min_bits=2)), ("min_bits 4", {}, dict(min_bits=4)),
                         ("30 s at 1280x720", {}, dict(width=1280, height=720, seconds=30.)), ("the same, 4 bits", {}, dict(width=1280, height=720, seconds=30., min_bits=4)), ("ram_gb 238", dict(ram_gb=238.), {}), ("238, very large", dict(ram_gb=238.), dict(width=1280, height=720, seconds=30.))):
    row = []
    for ram in (32, 64, 96, 128, 160, 192, 256, 512):
        now, pc = large(ram, wish, **more)
        useful = P._useful
        S.auto_ram, P._useful = before_2_6, lambda *a: 140.
        was = large(ram, wish, **more)[0]
        S.auto_ram, P._useful = real, useful
        row.append((was.stay_gb, now.stay_gb))
        assert now.fits and now.ram_gb + S.RAM_RESERVE <= pc.ram_free_gb + 1e-6 or wish and now.stay_gb + now.ring_gb > 180, (name, ram, now)        # typed: as typed, whatever is free
        if ram <= 96:
            assert now == was or wish, (name, ram, now, was)
        if not wish:
            assert now.stay_gb >= min(was.stay_gb, 99), (name, ram, row)                          # never less than a step at 1.58 bits needs
            assert now.step_s <= was.step_s * 1.001 or now.stay_gb >= 99
        seconds_of[name, ram] = was.step_s, now.step_s
    print(f"{name:19}" + "".join(f"{a:>5.0f}{b:>5.0f}" for a, b in row))
    if name == "min_bits 4":
        assert row[-1][1] > 220 and row[-2][1] > 215 and row[-3][1] > 160 and row[-1][0] < 140.1
    if name == "one clip":
        assert all(b <= 110 for _, b in row)
    if name == "ram_gb 238":
        assert min(b for _, b in row) > 220
    if name == "238, very large":
        assert min(b for _, b in row) > 180
p, pc = large(192, dict(ram_gb=238.))
assert p.fits and p.stay_gb > 220 and p.ram_gb > pc.ram_free_gb, p

# set by hand: kept as it is, and said if it cannot run
clip, pc = case(32, 60, 640, 368, 5)
P.BUILT.update(before | dict(piece=True, waiting=True))
p = P.choose(clip, pc, dict(piece=4096, waiting=8192, trunk_layers=10))
assert (p.piece, p.waiting, len(p.away), p.fits) == (4096, 8192, 30, True)
p = P.choose(clip, pc, dict(piece=4096, waiting=8192, parked=8192))
assert p.parked == 8192 and "Not possible yet: parked tokens." in p.why

# Z's count of the tensors, without the pool
for tokens, piece, waiting, gb in ((342528, 43008, 0, 24.9), (342528, 43008, 172032, 16.5), (342528, 16384, 342528, 7.5), (454128, 43008, 0, 32.4), (454128, 43008, 301056, 18.6), (29328, 4096, 29328, 1.52), (29328, 2048, 29328, 1.47)):
    assert abs(P.data_gb(tokens, piece, waiting) - P.POOL["cudaMallocAsync"][waiting > 0] - gb) < .7, (tokens, piece, waiting, P.data_gb(tokens, piece, waiting))

# memory gets short: every next plan needs at least 10% less, the last one what is left to gain, and the loader keeps what it has
clip, pc = case(32, 60, 1280, 720, 10)
p, chain = P.choose(clip, pc), []
while p:
    chain.append((p.piece, p.waiting, round(P.data_gb(clip.tokens, p.piece, p.waiting, p.parked), 1)))
    after = P.smaller(p, clip, pc)
    if after:
        assert (after.away, after.share_gb, after.stay_gb, after.ring_gb, after.slots, after.together) == (p.away, p.share_gb, p.stay_gb, p.ring_gb, p.slots, p.together) and after.piece <= (p.piece or 1 << 40)
    p = after
assert len(chain) > 4 and all(b[2] <= .91 * a[2] for a, b in zip(chain, chain[1:-1])) and chain[-1][2] < chain[-2][2] and chain[-1][:2] == (2048, clip.tokens)
print("getting smaller (piece, waiting, GB):", *chain)
pc.ram_free_gb = 4.
assert all(x == 0 for x in [P.smaller(P.choose(clip, case(32, 60, 1280, 720, 10)[1]), clip, pc).waiting]), "no free RAM: nothing can wait there"
# with trunk=True layers leave the card then, one plan after the other, until none is left there
clip, pc = case(32, 60, 1280, 720, 10)
p = P.replace(P.choose(clip, pc), piece=8192, waiting=clip.tokens)
assert P.smaller(p, clip, pc).piece == 2048 and P.smaller(P.smaller(p, clip, pc), clip, pc) is None
p, many = P.replace(p, piece=2048, away=[], disk=[], ram_gb=P.waiting_gb(p)), []
while p:
    many.append(len(p.away) + len(p.disk))
    pc.ram_free_gb = 60 - p.ram_gb                                # free beside what the clip holds
    after = P.smaller(p, clip, pc, trunk=True)
    assert not after or (after.piece, after.waiting, after.share_gb, after.fits) == (2048, clip.tokens, 0., True) and after.ram_gb <= 60 and not set(after.away) & set(after.disk)
    p = after
assert many[0] == 0 and many[-1] == 40 and all(a < b for a, b in zip(many, many[1:])) and len(many) < 40, many
print("layers off the card:", *many)
# what Z measured on the card: seconds of a step (8 layers, times 5; the 30 s step) and GB of tensors
P.BUILT.update(dict.fromkeys(P.BUILT, True))
for tokens, piece, waiting, s, gb in ((116087, 43008, 0, 45.7, 9.71), (116087, 16384, 0, 47.1, 9.11), (116087, 8192, 116087, 65.9, 3.21), (116087, 4096, 116087, 70.8, 3.12), (116087, 2048, 116087, 79.8, 3.07), (343755, 43008, 0, 310.7, None)):
    n = tokens / 30814
    ours = S.gpu_seconds(tokens) - E.BITS_WORK * n * .58 + P.extra_s(tokens, P.Plan(piece=piece, waiting=waiting), 57.)
    assert abs(ours / s - 1) < .04, (piece, ours, s)
    assert gb is None or 0 < P.data_gb(tokens, piece, waiting) - P.POOL["cudaMallocAsync"][waiting > 0] - gb < .2
P.BUILT.update(before)
# how many tokens the experts take at once: never more memory than the plan keeps for the full size, and more at a smaller one
pool = P.POOL["cudaMallocAsync"]
for full, piece, waiting, ten in ((343755, 43008, 0, True), (343755, 16384, 0, True), (343755, 8192, 200000, False), (116087, 43008, 0, False), (30814, 8192, 0, False)):
    room = P.data_gb(full, piece, waiting, 0, pool, stream_int10=ten)
    for tokens in (full, full * 5 // 9, full // 4):
        still = max(0, waiting - (full - tokens))
        n = P.expert_tokens(tokens, piece, still, room, pool, ten)
        need = pool[still > 0] + ((P.STREAMS_INT10 if ten else P.STREAMS) * (tokens - still) + P.REST * tokens + 23e3 * n + 1.04e9) / 1e9
        assert n == piece or need <= room + 1e-6, (full, piece, tokens, n, need, room)
    assert n > piece, (full, piece, n)
print("good")
