"""Original instrumental backing, or transient-based edits to a supplied track."""

import subprocess
import wave
from pathlib import Path

import numpy as np


def peaks(bgm, fps, seconds, offset=0):
    # FFmpeg handles the actual audio decoding. Spectral flux emphasizes attacks.
    rate, hop = 16000, 160
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(offset),
            "-i",
            str(bgm),
            "-t",
            str(seconds),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    samples = np.frombuffer(audio, dtype="<f4")
    if len(samples) < (seconds - 0.055) * rate:
        raise ValueError(
            "music ends before the last frame, choose a longer track or a smaller offset"
        )
    if len(samples) < 1024:
        return []
    bands = np.lib.stride_tricks.sliding_window_view(samples, 1024)[::hop]
    win = np.hanning(1024)
    flux = []
    prev = np.zeros(513)
    for start in range(0, len(bands), 512):
        spect = np.log1p(3 * abs(np.fft.rfft(bands[start : start + 512] * win)))
        flux.extend(
            np.maximum(0, np.diff(spect, axis=0, prepend=prev[None, :])).mean(axis=1)
        )
        prev = spect[-1]
    f = np.array(flux)
    threshold = np.quantile(f, 0.82)
    result = []
    for i in range(1, len(f) - 1):
        if f[i] > max(0.005, threshold, f[i - 1]) and f[i] >= f[i + 1]:
            result.append((round((i * hop + 512) / rate * fps), float(f[i])))
    return result


def write_score(path, seconds, bpm, seed):
    """Four-chord theme with a mallet ostinato, string pad and low drum."""
    rate = 48000
    count = round(seconds * rate)
    mix = np.zeros((count, 2), np.float32)
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm

    def add(start, source, pan):
        i = round(rate * start)
        n = min(count - i, len(source))
        if n > 0:
            mix[i : i + n, 0] += source[:n] * np.sqrt(0.5 - 0.45 * pan)
            mix[i : i + n, 1] += source[:n] * np.sqrt(0.5 + 0.45 * pan)

    def ts(length):
        return np.arange(round(length * rate)) / rate

    def tone(t, midi):
        return 2 * np.pi * (440.0 * 2 ** ((midi - 69) / 12)) * t

    def instrument(start, note, pan, power):
        t = ts(1.6)
        p = tone(t, note)
        bell = (
            np.sin(p)
            + 0.37 * np.sin(2.002 * p) * np.exp(-3 * t)
            + 0.15 * np.sin(3.004 * p) * np.exp(-6 * t)
        )
        add(start, power * bell * (1 - np.exp(-280 * t)) * np.exp(-3.8 * t), pan)

    chords = [
        [50, 57, 62, 66, 69],
        [45, 52, 57, 61, 64],
        [47, 54, 59, 62, 66],
        [43, 50, 55, 59, 62],
    ]
    motif = [[74, 78, 81, 85], [81, 76, 73, 76], [78, 74, 71, 69], [71, 74, 78, 81]]
    key = seed % 4 - 2
    for j in range(int(np.ceil(seconds / beat))):
        i = j * beat
        k = (j // 4) % 4
        chord = chords[k]
        if j % 4 == 0:
            t = ts(5.7 * beat)
            env = np.minimum(1, t / 0.34) * np.clip(
                (5.7 * beat - t) / (beat * 1.7), 0, 1
            )
            for l, note in enumerate(chord):
                p = tone(t, note + key)
                a = 0.042 * env
                add(
                    i,
                    a
                    * (np.sin(p) + 0.46 * np.sin(0.997 * p) + 0.21 * np.sin(2.006 * p)),
                    (-1) ** l * 0.55,
                )
            p = tone(t, chord[0] - 12 + key)
            add(i, 0.154 * np.sin(p) * np.exp(-t * 0.98) * np.minimum(1, t / 0.025), 0)
        instrument(
            i, motif[k][j % 4] + key, (-1) ** j * 0.22, 0.102 if j % 2 else 0.165
        )
        instrument(
            i + beat * 0.5, chord[(j + 1) % 4 + 1] + 12 + key, (-1) ** j * 0.67, 0.073
        )
        t = ts(0.47)
        kick = np.sin(2 * np.pi * (56 * t + 3.6 * (1 - np.exp(-43 * t)))) * np.exp(
            -11 * t
        )
        add(i, (0.33 if j % 2 == 0 else 0.16) * kick, 0)
        hi = rng.normal(size=len(t))
        add(i + beat * 0.5, np.diff(hi, prepend=0) * np.exp(-42 * t) * 0.022, 0.29)
        if j % 4 in (1, 3):
            add(
                i,
                np.convolve(hi, np.ones(9) / 9, mode="same") * np.exp(-17 * t) * 0.179,
                -0.17,
            )
    for delay, amp in [
        (0.071, 0.136),
        (beat * 0.75, 0.145),
        (0.162, 0.1),
        (0.293, 0.084),
        (0.447, 0.068),
    ]:
        s = round(delay * rate)
        mix[s:] += mix[:-s, ::-1] * amp
    n = min(count, round(rate * 0.72))
    mix[-n:] *= np.linspace(1, 0, n)[:, None]
    mix[:480] *= np.linspace(0, 1, len(mix[:480]))[:, None]
    mix *= 0.88 / max(0.01, abs(mix).max())
    with wave.open(str(Path(path)), "wb") as f:
        f.setparams((2, 2, rate, 0, "NONE", "NONE"))
        f.writeframes((mix * 32767).astype("<i2").tobytes())
