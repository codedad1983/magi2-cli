"""Peaks above full scale: players and 16-bit files cut them flat, which crackles. Here the gain dips softly around each of them, and every other sample stays as it is."""
CEILING, REACH = .98, .005               # a little below 1, for what AAC adds; the dip begins and ends this many seconds beside a peak


def limit(wave, rate, ceiling=CEILING):
    """wave [..., channels, samples]. All channels get the same gain. Without peaks above 1, the same tensor comes back."""
    import numpy as np
    import torch
    from scipy.ndimage import convolve1d, minimum_filter1d

    if not wave.numel() or float(wave.abs().max()) <= 1:
        return wave
    out, reach = wave.detach().to("cpu", torch.float32, copy=True).contiguous(), max(1, round(REACH * rate))
    window = np.hanning(2 * reach + 3)[1:-1]
    window /= window.sum()
    for clip in out.view(-1, *out.shape[-2:]).numpy():
        loud = np.abs(clip).max(0)
        peaks = np.flatnonzero(loud > 1)
        if not len(peaks):
            continue
        ends = np.flatnonzero(np.diff(peaks) > 4 * reach + 2)               # peaks whose dips would touch are one place
        for a, b in zip(peaks[np.r_[0, ends + 1]], peaks[np.r_[ends, -1]]):
            a, b = max(0, a - 2 * reach - 1), min(len(loud), b + 2 * reach + 2)
            part = loud[a:b]
            need = np.where(part > 1, ceiling / np.maximum(part, 1), 1.)
            # The lowest gain within reach, then smoothed over the same reach: never above what a peak needs.
            clip[:, a:b] *= convolve1d(minimum_filter1d(need, 2 * reach + 1, mode="nearest"), window, mode="nearest").astype(np.float32)
    return out.to(wave)
