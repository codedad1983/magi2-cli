"""Optional treble and level changes to the sound that leaves Decode."""
import math

MAX_TREBLE_DB = 6.0
TREBLE_HZ = 4500.0
PEAK = 10 ** (-1 / 20)  # Leave 1 dB for peaks in the samples.


def _shelf(wave, rate, db):
    import numpy as np
    from scipy.signal import lfilter

    # First-order high shelf, with half the gain in dB at the middle frequency.
    gain = 10 ** (db / 20)
    middle = min(TREBLE_HZ, rate / 5)
    pole = math.tan(math.pi * middle / rate) * math.sqrt(gain)
    b = np.array([(gain + pole) / (1 + pole), (pole - gain) / (1 + pole)], dtype=wave.dtype)
    a = np.array([1, (pole - 1) / (1 + pole)], dtype=wave.dtype)
    # A constant beginning stays at its own level instead of starting with a jump.
    state = (1 - b[0]) * wave[:, :1]
    # Carry the filter state through the boundaries without allocating another full track.
    for i in range(0, wave.shape[-1], 2 * rate):
        part = wave[:, i:i + 2 * rate]
        part[:], state = lfilter(b, a, part, axis=-1, zi=state)


def _even(wave, rate):
    import numpy as np
    from scipy.ndimage import gaussian_filter1d

    channels, samples = wave.shape
    hop = max(1, round(.05 * rate))
    blocks, tail = divmod(samples, hop)
    whole = wave[:, :blocks * hop].reshape(channels, blocks, hop)
    power = np.empty(blocks + bool(tail), dtype=np.float64)
    power[:blocks] = np.einsum("cbn,cbn->b", whole, whole, dtype=np.float64) / (channels * hop)
    if tail:
        end = wave[:, -tail:]
        power[-1] = np.einsum("cn,cn->", end, end, dtype=np.float64) / (channels * tail)

    level = 10 * np.log10(np.maximum(power, 1e-12))
    gain = np.clip((-20 - level) * .5, -9, 6)
    # Fade the boost out for very quiet sound. Both channels get the same gain.
    gain *= np.clip((level + 55) / 15, 0, 1)
    gain = gaussian_filter1d(gain, sigma=2, mode="nearest")
    centers = (np.arange(gain.size) + .5) * hop
    centers[-1] = blocks * hop + tail / 2 if tail else centers[-1]
    for start in range(0, samples, rate * 2):
        stop = min(start + rate * 2, samples)
        db = np.interp(np.arange(start, stop), centers, gain)
        wave[:, start:stop] *= 10 ** (db / 20)


def _peak(wave):
    return float(max(wave.max(), -wave.min()))


def finish(wave, rate, treble_db=0., even_loudness=False, start=0):
    """A waveform with samples last. With a continuation, the first `start` samples stay as they came."""
    if not (treble_db or even_loudness) or not wave.numel() or start >= wave.shape[-1]:
        return wave

    import numpy as np
    import torch

    dtype = torch.float64 if wave.dtype == torch.float64 else torch.float32
    data = wave[..., start:].detach().to(device="cpu", dtype=dtype, copy=True, memory_format=torch.contiguous_format).numpy()
    channels = data.shape[-2] if data.ndim > 1 else 1
    fade = min(round(.05 * rate), data.shape[-1]) if start else 0
    for clip in data.reshape(-1, channels, data.shape[-1]):
        np.nan_to_num(clip, copy=False, nan=0., posinf=0., neginf=0.)
        peak = _peak(clip)
        if peak > 1:
            clip /= peak
        dry = clip[:, :fade].copy() if fade else None
        if treble_db:
            _shelf(clip, rate, treble_db)
        if even_loudness:
            _even(clip, rate)
        peak = _peak(clip)
        if peak > PEAK:
            clip *= PEAK / peak
        if fade:
            peak = _peak(dry)
            if peak > PEAK:
                dry *= PEAK / peak
            wet = np.linspace(0, 1, fade, dtype=clip.dtype)
            clip[:, :fade] = dry * (1 - wet) + clip[:, :fade] * wet

    out = torch.from_numpy(data).to(wave)
    return torch.cat((wave[..., :start], out), dim=-1) if start else out
