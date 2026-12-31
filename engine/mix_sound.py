"""Music, noises or a voice under the sound of a finished clip. Everything runs on the CPU, with numpy and scipy."""
import math

RATE = 44100
PEAK = 10 ** (-1 / 20)                                               # 1 dB is left for peaks between the samples
UNDER = 6.                                                           # dB: how far below the voice the noises lie at most, before noises_db
ALONE = -20.                                                         # LUFS of the noises at most, if nobody speaks
EVENTS = 5., 7.                                                      # dB by which the loud moments stand out: below the first it is a room or rain, above the second there are steps, doors and the like
SILENT, LOWEST = -70., -60.                                          # LUFS: a quieter pause says nothing about the noises; no room gets quieter than the second
MOST, MOST_MUSIC = 12., 24.                                                           # dB: quiet noises are not raised further, or their hiss would be
FADE = .25                                                           # seconds, at the end of noises that are shorter than the voice
BEFORE, AFTER = .2, .2                                               # seconds around the voiced sounds, for consonants
ATTACK, RELEASE = .15, .4                                            # seconds in which the noises go down before a sentence and come back after it
HOLD = .6                                                            # seconds: music doesn't come back for a shorter breath than this, beside its two ways
WAYS = {"music": (.4, 1.), "noises": (ATTACK, RELEASE), "voice": (.3, .8)}      # the same two for each kind of sound
EDGE = .01                                                           # seconds, against a click where a sound begins or ends in the middle
OVERLAP = 1.                                                         # seconds in which the end of a repeated sound passes into its beginning
MUSIC, NOISES, VOICE = KINDS = "music", "noises", "voice"
REPEAT, ONCE = SHORTER = "repeat", "once"
ALL, SPEECH, NOTHING = KEEP = "all", "only the speech", "nothing"


def clips(audio):
    """ComfyUI's AUDIO, also a batch of them -> a list of [2, samples], float32 at 44.1 kHz. Nothing or an empty sound gives an empty list."""
    import numpy as np
    from scipy.signal import resample_poly
    from .references import stereo
    if audio is None or not audio["waveform"].numel():
        return []
    wave, rate, result = audio["waveform"].detach().float().cpu(), int(audio["sample_rate"]), []
    wave = wave[(None,) * (3 - wave.ndim)]
    for one in wave:
        one = np.nan_to_num(stereo(one).numpy(), nan=0., posinf=0., neginf=0.)
        if rate != RATE:
            same = math.gcd(rate, RATE)
            one = resample_poly(one, RATE // same, rate // same, axis=-1).astype(np.float32)
        result.append(np.broadcast_to(one, (2, one.shape[-1])))
    return result


def tensor(wave):
    """[2, samples] -> [1, 2, samples], as ComfyUI wants it"""
    import torch
    return torch.from_numpy(wave)[None]


def heard(wave):
    """The power that the ear hears, after ITU-R BS.1770, summed up to every sample"""
    import numpy as np
    from scipy.signal import lfilter
    x = wave.astype(np.float64)
    k, q, gain = math.tan(math.pi * 1681.974450955533 / RATE), .7071752369554196, 10 ** (3.999843853973347 / 20)     # more treble, as the ear hears it
    low = gain ** .4996667741545416
    d = 1 + k / q + k * k
    x = lfilter([(gain + low * k / q + k * k) / d, 2 * (k * k - gain) / d, (gain - low * k / q + k * k) / d], [1, 2 * (k * k - 1) / d, (1 - k / q + k * k) / d], x)
    k, q = math.tan(math.pi * 38.13547087602444 / RATE), .5003270373238773                                           # less rumble
    d = 1 + k / q + k * k
    x = lfilter([1, -2, 1], [1, 2 * (k * k - 1) / d, (1 - k / q + k * k) / d], x)
    return np.concatenate(([0.], np.cumsum((x ** 2).sum(0))))


def level(power):
    return -.691 + 10 * math.log10(max(power, 1e-20))


def loudness(wave):
    """LUFS with the standard's two gates: pauses don't count. -inf for silence"""
    from .join import loudness as lufs
    found = lufs(wave, RATE) if wave.shape[-1] else None
    return -math.inf if found is None else found


def speech(wave):
    """[2, samples] at 44.1 kHz -> [(from, to), ...] in seconds: where somebody speaks.
    A voice repeats itself 70 to 500 times a second, below and above 600 Hz at the same time, for more than a moment, and its pitch moves. A step, a door or rain doesn't repeat, a ringing glass and a hum keep their pitch."""
    import numpy as np
    from scipy.fft import irfft, rfft
    from scipy.signal import resample_poly
    rate, size, hop, n = RATE // 4, 512, 128, 1024
    mono = np.pad(resample_poly(wave.mean(0), 1, 4).astype(np.float32), size // 2)
    frames = np.lib.stride_tricks.sliding_window_view(mono, size)[::hop]
    window = np.hanning(size).astype(np.float32)
    own = irfft(np.abs(rfft(window, n)) ** 2)[:160]                  # the window's part in the repetition
    own /= own[0]
    hz, lags = np.arange(n // 2 + 1) * rate / n, np.arange(rate // 500, rate // 70 + 1)
    band, upper = (hz >= 100) & (hz <= 4000), (hz >= 600) & (hz <= 4000)
    parts = []
    for i in range(0, len(frames), 4096):                            # a long sound doesn't fill the RAM
        power = np.abs(rfft(frames[i:i + 4096] * window, n)) ** 2 * band
        repeats = lambda p: (lambda a: a / np.maximum(a[:, :1], 1e-12) / own)(irfft(p, n)[:, :160])
        whole, above = repeats(power), repeats(power * upper)
        row, best = np.arange(len(power)), lags[whole[:, lags].argmax(1)]
        left, top, right = whole[row, best - 1], whole[row, best], whole[row, best + 1]
        shift = np.clip(.5 * (left - right) / np.minimum(left - 2 * top + right, -1e-6), -.5, .5)
        near = np.abs(np.arange(power.shape[1]) - power.argmax(1)[:, None]) <= 6
        total = np.maximum(power.sum(1), 1e-12)
        parts.append(np.stack((10 * np.log10(total * 2 / n / (window ** 2).sum()), top, np.maximum(np.maximum(above[row, best - 1], above[row, best]), above[row, best + 1]), rate / (best + shift), (power * near).sum(1) / total)))
    level, low, high, pitch, narrow = np.concatenate(parts, 1)
    voiced = (low > .75) & (level > max(-60., np.percentile(level, 10) + 6))
    sure = voiced & (high > .5)
    if not sure.any():
        return []
    voiced &= level > level[sure].max() - 35
    edges = np.flatnonzero(np.diff(np.concatenate(([0], voiced, [0]))))
    runs = []
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 6 or sure[a:b].sum() < 4:
            continue
        loud = level[a:b] > level[a:b].max() - 10
        if level[a:b].argmax() > 1 or np.median(high[a:b][loud]) > .75:     # a step is loudest at once and only its floor rings on; a syllable swells
            runs.append((a, b))
    phrases = []
    for a, b in runs:
        if phrases and (a - phrases[-1][-1][1]) * hop / rate < BEFORE + AFTER + ATTACK + RELEASE:
            phrases[-1].append((a, b))
        else:
            phrases.append([(a, b)])
    found = []
    for phrase in phrases:
        moves = 0.
        for a, b in phrase:
            steps = np.diff(np.log(pitch[a:b][sure[a:b]]))
            steps[np.abs(steps) > .06] = 0                           # a jump to half or double the pitch is a mistake of the measurement
            moves = max(moves, np.ptp(np.cumsum(steps)))
        if moves > .012 and np.percentile(np.concatenate([narrow[a:b] for a, b in phrase]), 25) < .99:
            found.append((max(0., phrase[0][0] * hop / rate - BEFORE), min(wave.shape[-1] / RATE, phrase[-1][1] * hop / rate + AFTER)))
    return found


def curve(found, samples, attack=ATTACK, release=RELEASE, hold=0.):
    """1 while somebody speaks, 0 in the pauses, with soft ways between. A pause too short for both ways and `hold` is none."""
    import numpy as np
    if not found:
        return np.zeros(samples, np.float32)
    spans = [list(found[0])]
    for a, b in found[1:]:
        if a - spans[-1][1] < attack + release + hold:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    points = np.array([(a - attack, a, b, b + release) for a, b in spans]).ravel() * RATE
    x = np.interp(np.arange(samples), points, np.tile([0., 1., 1., 0.], len(spans)))
    return (x * x * (3 - 2 * x)).astype(np.float32)


def anchor(voice, noises, speaks):
    """dB that make the noises as loud as MAGI-2's own in the same places, those where nobody speaks. None if there is nothing to compare with.
    The quiet tenths of a second are compared with the quiet ones: steps don't raise the room, nor does a room lower the steps that MAGI-2 forgot. If both have loud moments, these must not get louder than MAGI-2's either."""
    import numpy as np
    hop = RATE // 10
    n = min(voice.shape[-1], noises.shape[-1]) // hop
    ends = np.arange(n + 1) * hop
    free = np.maximum.reduceat(speaks[:n * hop], ends[:-1]) < .01 if n else np.zeros(0, bool)
    if free.sum() < 5:
        return None
    parts = []
    for wave in voice, noises:
        power = np.sort(np.diff(heard(wave[:, :n * hop])[ends])[free] / hop)
        parts.append((level(power[int(.3 * power.size)]), level(power[-max(3, power.size // 50):].mean())))
    (own_room, own_loud), (room, loud) = parts
    both = np.clip((min(own_loud - own_room, loud - room) - EVENTS[0]) / (EVENTS[1] - EVENTS[0]), 0, 1)
    if own_room > SILENT:
        change = max(own_room, LOWEST) - room
        return change + both * min(0., own_loud - loud - change)
    return max(own_loud, LOWEST) - loud if both == 1 and own_loud > SILENT else None


def fits(voice, noises, most):
    """The share of the noises with which no sample of both together is above `most`. It moves within 20 ms, so that it isn't heard as a click."""
    import numpy as np
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    over = np.abs(voice + noises) > most
    if not over.any():
        return None
    room = np.ones(voice.shape, np.float64)
    room[over] = np.clip((most - np.sign(noises[over]) * voice[over].astype(np.float64)) / np.abs(noises[over]), 0, 1)
    size = 2 * (RATE // 100) + 1
    return np.clip(uniform_filter1d(minimum_filter1d(room.min(0), size), size), 0, 1).astype(np.float32)


def sounding(wave):
    """[(from, to), ...] in seconds, where a voice is heard that speech() doesn't know, a whisper for example: within 30 dB of its loudest moments"""
    import numpy as np
    hop = RATE // 20
    n = wave.shape[-1] // hop
    if not n:
        return []
    power = (wave[:, :n * hop].astype(np.float64) ** 2).sum(0).reshape(n, hop).mean(1)
    on = power > max(np.sort(power)[-max(1, n // 50):].mean() / 1000, 1e-6)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], on, [0]))))
    return [(a * hop / RATE, b * hop / RATE) for a, b in zip(edges[::2], edges[1::2])]


def repeated(wave, samples):
    """The sound again and again, up to `samples`. Its silent ends go. Where it starts anew, both ends overlap: at the place near the end that sounds most like the beginning, so that a beat goes on. -> the sound, how often it is heard"""
    import numpy as np
    from scipy.signal import correlate
    hop = RATE // 100
    n = wave.shape[-1] // hop
    power = (wave[:, :n * hop].astype(np.float64) ** 2).sum(0).reshape(n, hop).mean(1)
    on = np.flatnonzero(power > max(power.mean() / 1000, 1e-9)) if n else []
    if len(on):
        wave, power = wave[:, on[0] * hop:min(wave.shape[-1], (on[-1] + 1) * hop)], power[on[0]:on[-1] + 1]
    size = wave.shape[-1]
    if size >= samples:
        return wave[:, :samples], 1
    fade = min(round(OVERLAP * RATE), size // 4)
    step = size - fade
    if fade > 10 * hop:                                              # the beat: rises of the level
        level = np.log10(power + power.mean() / 1000)
        rises = np.maximum(level - np.concatenate((np.repeat(level[:1], 3), level[:-3])), 0)
        head = rises[:fade // hop]
        first = len(power) // 2
        like = correlate(rises[first:], head, "valid")
        energy = np.convolve(rises[first:] ** 2, np.ones(len(head)), "valid")
        like = like / np.sqrt(np.maximum(energy * (head ** 2).sum(), 1e-12))
        like = like[:max(1, step // hop - first + 1)]
        late = like - .8 * np.arange(len(like))[::-1] / len(power)   # as little as possible of the sound is left out
        if like[late.argmax()] > .5:
            near = first + int(late.argmax())
            some = rises - rises.mean()
            if (some * np.roll(some, -near)).sum() > .28 * (some ** 2).sum():     # it was made to go round: the beat fits from its end into its beginning
                from .join import smooth
                again = np.array(wave)
                smooth(wave, again, round(EDGE * RATE))
                times = math.ceil(samples / size)
                return np.concatenate([wave] + [again] * (times - 1), 1)[:, :samples].astype(np.float32), times
            a, mono = max(0, near * hop - hop), wave.mean(0)
            fine = correlate(mono[a:min(size, near * hop + hop + fade)], mono[:fade], "valid", method="fft")
            step = min(step, a + int(fine.argmax()))
    x = np.linspace(0, np.pi / 2, fade, dtype=np.float32) if fade else np.zeros(0, np.float32)
    over, begin = wave[:, step:step + fade], wave[:, :fade]
    same = float((over * begin).sum() / math.sqrt(max(float((over ** 2).sum()) * float((begin ** 2).sum()), 1e-20))) if fade else 0.
    even = np.sqrt(np.maximum(1 + 2 * same * np.sin(x) * np.cos(x), .25))                  # equal sounds add up to more than different ones
    seam = (over * np.cos(x) + begin * np.sin(x)) / even
    times = max(1, math.ceil((samples - step) / step)) if step < samples else 0
    parts = [wave[:, :step]] + [np.concatenate((seam, wave[:, fade:step]), 1)] * times
    return np.concatenate(parts, 1)[:, :samples].astype(np.float32), times + 1


def placed(wave, samples, kind, start=0., shorter=REPEAT, fade_in=0., fade_out=0.):
    """The added sound where it belongs in the clip: [2, samples], and how often it is heard"""
    import numpy as np
    at, times = min(samples, round(max(0., start) * RATE)), 1
    room = samples - at
    short = room - wave.shape[-1]
    if short > RATE // 2 and wave.any() and shorter == REPEAT and kind != VOICE:
        wave, times = repeated(wave, room)
    wave = np.array(wave[:, :room], np.float32)
    n = wave.shape[-1]
    if not n:
        return np.zeros((2, samples), np.float32), 0
    ends = room - n > RATE // 1000                                   # it is over before the clip is
    begin = fade_in if kind == MUSIC else EDGE if at else 0.
    end = fade_out if kind == MUSIC else FADE if ends and kind == NOISES else EDGE if ends or short < 0 else 0.
    for seconds, back in (begin, False), (end, True):
        fade = min(round(seconds * RATE), n // 2)
        if fade:
            way = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32)) ** 2
            if back:
                wave[:, -fade:] *= way[::-1]
            else:
                wave[:, :fade] *= way
    return np.pad(wave, ((0, 0), (at, room - n))), times


def mix(clip, added, kind=MUSIC, volume_db=0., lower_under_voice=10., keep=ALL, start=0., shorter=REPEAT, fade_in=.3, fade_out=1.5, lufs=None, samples=None):
    """Two sounds as from clips(), or None for one that is missing -> ([2, samples], a line about what was done). What lies under the voice gives way, never the voice itself.
    lufs: how loud the whole is in the end. None: the clip keeps its own loudness, but for peaks above 1. samples: length of the clip, if it has no sound."""
    import numpy as np
    if clip is None:
        clip = np.zeros((2, samples or added.shape[-1]), np.float32)
    samples = clip.shape[-1]
    if samples and np.abs(clip).max() > 1:                           # only the peak itself is lowered
        import torch
        from .soft_limit import limit
        clip = limit(torch.from_numpy(np.array(clip, np.float32)), RATE).numpy()
    found = speech(clip)
    speaks, given = curve(found, samples), clip
    said = loudness(clip * speaks) if found else -math.inf
    if keep != ALL:
        clip = clip * speaks if keep == SPEECH else np.zeros_like(clip)
    times = 0
    if added is not None:
        added, times = placed(added, samples, kind, start, shorter, fade_in, fade_out)
    now = loudness(added) if times else -math.inf
    spoken = found
    if times and kind == VOICE:
        spoken = speech(added) or sounding(added)
    at = " and ".join(f"{a:.1f} to {b:.1f} s" for a, b in spoken[:6]) + (" and later" if len(spoken) > 6 else "")
    line = f"Somebody speaks: {at}." if spoken else "Nobody speaks."
    if now == -math.inf:
        return finished(np.array(clip, np.float32), lufs, line + (f" Nothing is added: the sound to add starts at {start:g} s, after the end of the clip." if added is not None and not times else " The sound to add is silent."), 40. if spoken else 24.)
    ways = WAYS[kind]
    lower = lower_under_voice * curve(spoken, samples, *ways, HOLD if kind != NOISES else 0.)

    if kind == VOICE:                                                # the clip lies under the added voice
        own = loudness(clip)
        voiced = keep != NOTHING and said > -math.inf
        auto = (said if voiced else ALONE) - now
        auto, rule = min(auto, MOST_MUSIC), "as loud as the clip's own voice" if voiced else "to a usual loudness"
        less = 0. if voiced or own == -math.inf else min(0., ALONE - UNDER - own)
        front, back = added * np.float32(10 ** ((auto + volume_db) / 20)), clip * (10 ** ((less - lower) / 20)).astype(np.float32)
        most = float(np.abs(front).max())
        if most > PEAK:                                              # both go down together, so the voice stays above the clip
            front, back = front * np.float32(PEAK / most), back * np.float32(PEAK / most)
        share = fits(front, back, max(PEAK, float(np.abs(front).max())))
        back = back if share is None else back * share
        line += f" Voice: {auto + volume_db:+.1f} dB, {rule}" + (f" {volume_db:+g} dB" if volume_db else "") + (f". The clip: {lower_under_voice:g} dB less under it." if lower_under_voice else ".")
        return finished(front + back, lufs, line)

    if kind == MUSIC:
        own = loudness(clip)
        wanted, rule = (said - UNDER, "to fit the voice") if said > -math.inf and keep != NOTHING else (max(ALONE, own - 3), "to fit the clip" if own - 3 > ALONE else "to a usual loudness")
        auto = min(MOST_MUSIC, wanted - now)
    else:
        auto = min(MOST, (said - UNDER if said > -math.inf else ALONE) - now)
        rule, like = "to fit the voice" if said > -math.inf else "to a usual loudness", anchor(given, added, speaks)
        if like is not None and like < auto:
            auto, rule = like, "as loud as the clip's own" + (" in the pauses" if found else "")
    added = added * (10 ** ((auto + volume_db - lower) / 20)).astype(np.float32)
    loudest = float(np.abs(added).max())
    less = min(1., PEAK / loudest) if loudest else 1.
    added *= np.float32(less)
    share = fits(clip, added, max(PEAK, float(np.abs(clip).max())))
    if share is not None:
        added *= share
    line += f" {kind.capitalize()}: {auto + volume_db + 20 * math.log10(less):+.1f} dB, {rule}" + (f" {volume_db:+g} dB" if volume_db else "") + (f", {lower_under_voice:g} dB less under the voice" if spoken and lower_under_voice else "") + (f", heard {times} times in a row." if times > 1 else ".") + (" It can't get louder without clipping." if less < 1 else "")
    return finished(clip + added, lufs, line)


def finished(wave, lufs, line, lift=40.):
    import numpy as np
    if lufs is None:
        return np.clip(wave, -1, 1).astype(np.float32), line
    from .sound_finish import to_loudness
    wave, now = to_loudness(wave, RATE, lufs, lift=lift)
    if now is None:
        return wave, line + " The whole is silent."
    return wave, line + f" The whole: {now:.1f} LUFS." + (f" {lufs:g} would flatten its peaks or raise its hiss." if now < lufs - .5 else "")
