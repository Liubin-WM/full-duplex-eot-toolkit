"""Pitch movement near the end of a speech segment, on the WAV source clock."""

import math
import wave

import numpy as np
from scipy.signal import correlate, find_peaks, resample_poly


def _read_tail(handle, start, end):
    """Read a bounded tail from an open mono WAV or a SoundFile-compatible stream."""
    standard_wave = isinstance(handle, wave.Wave_read)
    if standard_wave:
        rate, count, channels = handle.getframerate(), handle.getnframes(), handle.getnchannels()
    else:
        rate, count, channels = handle.samplerate, len(handle), handle.channels
    if channels != 1:
        raise ValueError("phonetic_tail requires one isolated speaker channel")
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
        raise ValueError("invalid VAD source span")
    first = max(0, math.ceil(start * rate), math.ceil((end - 0.300) * rate))
    stop = min(count, math.floor(end * rate))
    if stop <= first:
        return np.empty(0), rate
    if not standard_wave:
        handle.seek(first)
        return handle.read(stop - first, dtype="float64", always_2d=False), rate
    handle.setpos(first)
    width = handle.getsampwidth()
    raw = handle.readframes(stop - first)
    if width == 1:
        return (np.frombuffer(raw, "u1").astype(float) - 128) / 128, rate
    if width == 3:
        b = np.frombuffer(raw, "u1").reshape(-1, 3).astype(np.int32)
        pcm = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        return ((pcm ^ 0x800000) - 0x800000) / 8388608, rate
    if width not in (2, 4):
        raise ValueError("unsupported integer PCM width")
    return np.frombuffer(raw, "<i" + str(width)).astype(float) / (1 << (8 * width - 1)), rate


def _f0(frame):
    """Estimate fundamental frequency from a periodic frame by normalized autocorrelation."""
    frame = frame - np.mean(frame)
    if np.mean(frame ** 2) < 1e-8:
        return None
    ac = correlate(frame, frame, mode="full", method="direct")[len(frame)-1:]
    cumulative = np.r_[0.0, np.cumsum(frame ** 2)]
    lags = np.arange(14, 126)
    den = np.sqrt(np.maximum(cumulative[len(frame)-lags] * (cumulative[-1]-cumulative[lags]), 1e-20))
    r = ac[lags] / den
    peaks, _ = find_peaks(r, height=0.70)
    peaks = peaks[(8000 / lags[peaks] >= 65) & (8000 / lags[peaks] <= 470)]
    if not len(peaks):
        return None
    # Choose the earliest near-maximum peak to avoid subharmonic octave errors.
    idx = peaks[np.flatnonzero(r[peaks] >= 0.95 * np.max(r[peaks]))[0]]
    left, mid, right = r[idx-1:idx+2]
    curve = left - 2 * mid + right
    adjustment = np.clip((left-right)/(2*curve), -0.5, 0.5) if curve < -1e-8 else 0.0
    return 8000 / (lags[idx] + adjustment)


def tail_details(handle, start, end):
    """Return absolute semitone change, voiced fraction, and the number of usable frames."""
    x, rate = _read_tail(handle, start, end)
    missing = dict(change_st=None, voiced_fraction=None, used_voiced_frames=0)
    if len(x) < math.ceil(0.04 * rate):
        return missing
    if not np.isfinite(x).all():
        raise ValueError("non-finite WAV samples")
    gcd = math.gcd(int(rate), 8000)
    x = resample_poly(x, 8000 // gcd, int(rate) // gcd)
    frame_length, step = 320, 80
    voiced = []
    nframes = 0
    for i, pos in enumerate(range(0, len(x)-frame_length+1, step)):
        nframes += 1
        f0 = _f0(x[pos:pos+frame_length])
        if f0 is not None:
            voiced.append((i, 12 * math.log2(f0)))
    if not nframes:
        return missing
    missing["voiced_fraction"] = len(voiced)/nframes
    # Allow one missing 10 ms frame. Split contours at abrupt jumps or longer gaps.
    runs = []
    for item in voiced:
        i, semitones = item
        if not runs or i - runs[-1][-1][0] > 2 or abs(semitones - runs[-1][-1][1]) > 5:
            runs.append([])
        runs[-1].append(item)
    for group in reversed(runs):
        if (len(group) < 5 or group[-1][0] - group[0][0] < 10
                or (nframes-1)-group[-1][0] > 8):
            continue
        levels = np.array([v for _, v in group])
        delta = abs(float(np.median(levels[-3:]) - np.median(levels[:3])))
        return dict(change_st=delta, voiced_fraction=missing["voiced_fraction"],
                    used_voiced_frames=len(group))
    return missing


def phonetic_tail(handle, start, end):
    return tail_details(handle, start, end)["change_st"]


def smoke():
    """Exercise pitch contours and future-sample invariance on in-memory PCM."""
    import io

    rate = 48000
    t = np.arange(int(rate * .3)) / rate
    def measure(x, start=0.0, end=0.3):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as writer:
            writer.setparams((1, 2, rate, len(x), "NONE", "not compressed"))
            writer.writeframes(np.rint(x * 25000).astype("<i2").tobytes())
        buffer.seek(0)
        with wave.open(buffer, "rb") as reader:
            return phonetic_tail(reader, start, end)
    flat = np.sin(2*np.pi*170*t)
    sweep = np.sin(2*np.pi*np.cumsum(140*2**(t/(2*.3))) / rate)
    short_ends = np.where((t < .06) | (t > .24), flat, 0)
    a, b = measure(flat), measure(sweep)
    assert a is not None and 0 <= a < .3 and b is not None and 3.0 < b < 7.0
    assert measure(np.zeros_like(t)) is None and measure(short_ends) is None
    assert measure(flat, .26, .3) is None
    assert b == measure(np.r_[sweep, np.random.default_rng(111).uniform(-1, 1, len(t))])
    return dict(flat_st=a, glide_st=b, silence_missing=True, gap_missing=True,
                short_missing=True, identical_with_changed_future=True)
