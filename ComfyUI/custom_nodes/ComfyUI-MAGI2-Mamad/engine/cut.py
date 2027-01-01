"""What 'MAGI-2 Home Cut Clip' does: the good seconds of a clip, a point at which it can repeat, and another speed. Frames stay as they are; only 'blend' mixes the last ones."""
import math

import numpy as np

LOOPS = OFF, CUT, BLEND = "off", "cut", "blend"
EDGE = .005                                                          # seconds in which the sound fades where it was cut, against clicks
LOOK = 32                                                            # pixels: the longer side of the small pictures that are compared


def chosen(count, fps, start, end):
    """(first frame, the one after the last) of the seconds from start to end. end 0: to the end of the clip."""
    if start >= count / fps:
        raise ValueError(f"The clip is {count / fps:.2f} s long, so nothing begins at {start:g} s. Set 'from' to an earlier second.")
    if 0 < end <= start:
        raise ValueError(f"The part ends at {end:g} s, before it begins at {start:g} s. Set 'to' to a later second, or to 0 for the clip's end.")
    a = min(count - 1, round(start * fps))
    return a, count if end <= 0 else max(a + 1, min(count, round(end * fps)))


def small(frames):
    """[n, H, W, 3] -> [n, about 18, 32, 3]: means of blocks, so that grain doesn't count."""
    n, h, w, _ = frames.shape
    step = max(1, max(h, w) // LOOK)
    if min(h, w) < step:
        return frames
    h, w = h // step * step, w // step * step
    return frames[:, :h, :w].reshape(n, h // step, step, w // step, step, 3).mean((2, 4))


def loop_point(looks, first, stop, reach, lead=0):
    """(first frame, the one after the last, the jump) at which a clip repeats best. looks: small pictures of the whole clip. Both ends may move by `reach` frames into the part.
    The frame after the last one should look like the first one, and so should their neighbours: then the movement goes on, too. jump: that difference in units of the usual one between two frames.
    lead: so many frames must lie before the first one."""
    x = looks.reshape(len(looks), -1).astype(np.float64)
    usual = float(np.sqrt(((x[first + 1:stop] - x[first:stop - 1]) ** 2).mean())) if stop - first > 1 else 0.
    least, begin, found = max(2, (stop - first) // 2), max(first, lead), []
    for i in range(begin, min(begin + reach, stop - least) + 1):
        for j in range(max(i + least, stop - reach), min(stop, len(x) - 1) + 1):
            beside = [k for k in (-1, 0, 1) if 0 <= i + k and j + k < len(x)]
            found.append((math.sqrt(sum(float(((x[i + k] - x[j + k]) ** 2).mean()) for k in beside) / len(beside)), i, j))
    if not found:
        return first, stop, 0.
    best = min(found)[0]
    cost, i, j = max((f for f in found if f[0] <= best * 1.05 + 1e-4), key=lambda f: (f[2] - f[1], -f[0]))          # of equally good ones the longest
    return i, j, cost / usual if usual > 1e-6 else 0. if cost < 1e-6 else math.inf


def weights(n):
    """How much of the start is in each of the last n frames."""
    return (np.arange(n, dtype=np.float32) + 1) / (n + 1)


def _match(near, piece):
    """What np.correlate(near, piece, 'valid') gives, by way of the spectrum."""
    n = 1 << math.ceil(math.log2(len(near)))
    return np.fft.irfft(np.fft.rfft(near, n) * np.conj(np.fft.rfft(piece, n)), n)[:len(near) - len(piece) + 1]


def stretched(wave, speed, rate):
    """[channels, samples] played `speed` times as fast at the same pitch: short pieces, each taken where it fits the one before best (WSOLA)."""
    n = round(wave.shape[-1] / speed)
    if speed == 1 or not n:
        return wave[:, :n]
    hop, search = max(1, round(.02 * rate)), max(1, round(.01 * rate))
    window = (.5 - .5 * np.cos(np.pi * (np.arange(2 * hop) + .5) / hop)).astype(np.float32)          # two of them, half a window apart, add up to 1
    before = hop + search
    x = np.pad(wave.astype(np.float32), ((0, 0), (before, 4 * hop + 2 * search)))
    mono, last = x.mean(0), x.shape[-1] - 2 * hop
    out, place = np.zeros((len(x), n + 4 * hop), np.float32), search            # the first piece begins half a window before the sound
    for i in range(n // hop + 2):
        if i:
            goal, follow = min(search + round(i * hop * speed), last), min(place + hop, last)
            low, high = max(0, goal - search), min(goal + search, last)
            near = mono[low:high + 2 * hop]
            size = np.cumsum(np.concatenate([[0.], near.astype(np.float64) ** 2]))
            power = np.sqrt(np.maximum(size[2 * hop:] - size[:-2 * hop], 0)) + 1e-6
            piece = mono[follow:follow + 2 * hop]
            fit = _match(near, piece) / (power * (np.sqrt((piece.astype(np.float64) ** 2).sum()) + 1e-6))
            place = low + int(np.argmax(fit - .02 * np.abs(np.arange(len(fit)) + low - goal) / search))          # in silence everything fits: then the middle
        out[:, i * hop:(i + 2) * hop] += x[:, place:place + 2 * hop] * window
    return out[:, hop:hop + n]


def tape(wave, speed):
    """The same like a tape: faster is also higher."""
    n = round(wave.shape[-1] / speed)
    if speed == 1 or not n:
        return wave[:, :n]
    if speed > 1:                                                    # what would be too high to hear must not come back as another tone
        from scipy.signal import firwin, oaconvolve
        wave = oaconvolve(wave, firwin(127, .95 / speed)[None], mode="same", axes=-1)
    at = np.arange(n) * speed
    return np.stack([np.interp(at, np.arange(len(x)), x) for x in wave]).astype(np.float32)


def sound(wave, rate, fps, first, stop, count, speed=1., keep_pitch=True, loop=OFF, blend=0):
    """The sound of the frames from `first` to `stop` of a clip with `count` frames. With a loop, its last moment passes into the one before its first. blend: frames that the pictures mix."""
    at = lambda frame: round(frame * rate / fps)
    n = at(stop) - at(first)
    mix = 0 if loop == OFF else min(at(first), max(round(.02 * rate), round(blend * rate / fps)), n // 2)
    whole = np.pad(wave.astype(np.float32), ((0, 0), (0, max(0, at(stop) - wave.shape[-1]))))[:, at(first) - mix:at(stop)]
    out = stretched(whole, speed, rate) if keep_pitch else tape(whole, speed)
    head = round(mix / speed)
    lead, out = out[:, :head], np.array(out[:, head:])
    if head:
        w = (np.arange(head, dtype=np.float32) + .5) / head * np.pi / 2
        out[:, -head:] = out[:, -head:] * np.cos(w) + lead * np.sin(w)
        return out
    edge = min(round(EDGE * rate), out.shape[-1] // 2)
    if edge:
        ramp = (np.arange(edge, dtype=np.float32) + .5) / edge
        if first or loop != OFF:
            out[:, :edge] *= ramp
        if stop < count or loop != OFF:
            out[:, -edge:] *= ramp[::-1]
    return out
