"""The paper's Figure 4: the S of "So" on line 3, one panel per voice, plus the tone measured in it.

    python3 tools/make_figure4.py <study folder>

The panels follow the paper's own script (the study's code/fig5_raw.py): each source file decoded at
its own rate with no change in level, a 2048-point Hann STFT with a 256-sample hop, dBFS on one fixed
scale (-120 to 0, a full-scale sine reads 0) for every panel, 0 Hz up to the 16 kHz MP3 ceiling, and
the same 0.45 s of time for every panel, starting 30 ms before the S. The S start comes from the
measurement scripts' speech detector.

The tone is measured the way the study's code/make_figures.py measures it for the paper (Figure 4b
there): on the measurement copy (48 kHz mono, -23 LUFS), from the S start to the first voiced pitch
frame, the average spectrum from 2 to 12 kHz (4096-point STFT, 240-sample hop); the tone is its
strongest bin, and its height is how far that bin stands over the median of the bins 0.1 to 1 kHz
either side.

Writes spectrograms/so_<take>.png (magma, 8-bit paletted, 16 kHz at the top) and data/figure4.json:
the rule, and per panel its take, picture, sample rate, S start, the file's own loudness, and the tone.
"""
import json
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "code"))
from clone_better_measure import SR, load, pitch, speech_activity  # noqa: E402
from copy_data import local_path, write_twins  # noqa: E402
from make_players import ffmpeg, figure4_takes  # noqa: E402
from make_spectrograms import MAGMA, write_png  # noqa: E402

N_FFT, HOP, PRE_S, SPAN_S = 2048, 256, 0.03, 0.45
DB_FLOOR, DB_TOP, TOP_HZ = -120.0, 0.0, 16000
LEVELS = 256
TONE_FFT, TONE_HOP, TONE_BAND_HZ, NEAR_HZ = 4096, 240, (2000, 12000), (100, 1000)


def raw(path):
    """Decode only: the file's own rate, mono, no gain."""
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "x.wav"
        ffmpeg("-i", path, "-ac", 1, "-c:a", "pcm_f32le", w)
        x, sr = sf.read(str(w))
    return x.astype(np.float64), sr


def palette():
    stops = np.array(MAGMA, float)
    pos, t = np.linspace(0, 1, len(stops)), np.linspace(0, 1, LEVELS)
    return np.round(np.stack([np.interp(t, pos, stops[:, c]) for c in range(3)], 1)).astype(np.uint8)


def panel(x, sr, s0):
    a = int((s0 - PRE_S) * sr)
    seg = x[a:a + int(SPAN_S * sr)]
    win = np.hanning(N_FFT)
    X = np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP, window="hann", center=False))
    D = 20 * np.log10(X / (win.sum() / 2) + 1e-12)
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    D = D[f <= TOP_HZ][::-1]  # rows from 16 kHz down to 0
    return np.round((np.clip(D, DB_FLOOR, DB_TOP) - DB_FLOOR) / (DB_TOP - DB_FLOOR) * (LEVELS - 1)).astype(np.uint8)


def tone(path):
    x = load(path)
    _, _, s0, _ = speech_activity(x)
    tt, f0 = pitch(x)
    voiced = float(tt[np.where((tt > s0 + 0.05) & ~np.isnan(f0))[0][0]])
    A = np.abs(librosa.stft(x[int(s0 * SR):int(voiced * SR)], n_fft=TONE_FFT, hop_length=TONE_HOP, window="hann"))
    fr = librosa.fft_frequencies(sr=SR, n_fft=TONE_FFT)
    band = (fr >= TONE_BAND_HZ[0]) & (fr <= TONE_BAND_HZ[1])
    avg, fb = 20 * np.log10(np.mean(A[band], axis=1) + 1e-9), fr[band]
    k = int(np.argmax(avg))
    near = (np.abs(fb - fb[k]) < NEAR_HZ[1]) & (np.abs(fb - fb[k]) > NEAR_HZ[0])
    return s0, voiced, float(fb[k]), float(avg[k] - np.median(avg[near]))


def main():
    study = Path(sys.argv[1]).expanduser().resolve()
    manifest = {m["name"]: m for m in json.loads((study / "code" / "manifest.json").read_text())}
    S = json.loads((ROOT / "data" / "summary.json").read_text())
    out = ROOT / "spectrograms"
    out.mkdir(exist_ok=True)
    pal = palette()
    panels = []
    for name in figure4_takes(S):
        path = (study / "code" / local_path(manifest[name]["path"])).resolve()
        s0, voiced, peak, prom = tone(path)
        x, sr = raw(path)
        idx = panel(x, sr, s0)
        png = out / f"so_{name}.png"
        write_png(png, idx, pal)
        panels.append({"take": name, "model": manifest[name]["model"], "file": f"spectrograms/so_{name}.png", "sr": sr, "s_start_s": round(s0, 3),
                       "voiced_s": round(voiced, 3), "file_lufs": round(float(pyln.Meter(sr).integrated_loudness(x)), 3),
                       "tone_hz": round(peak), "tone_over_hiss_db": round(prom, 2)})
        print(f"{name:28s} {sr} Hz  S at {s0:.3f} s  file {panels[-1]['file_lufs']:6.2f} LUFS  "
              f"tone {peak:5.0f} Hz +{prom:.1f} dB  {idx.shape[1]}x{idx.shape[0]} px")
    rule = {"n_fft": N_FFT, "hop": HOP, "start_before_s_s": PRE_S, "span_s": SPAN_S, "db_floor": DB_FLOOR,
            "db_top": DB_TOP, "db_reference": "full scale", "top_hz": TOP_HZ, "colormap": "magma",
            "source": "the study's source files, decoded at their own rate with no change in level",
            "tone": "strongest 2-12 kHz bin from the S start to the first voiced frame, over the median 0.1-1 kHz either side"}
    (ROOT / "data" / "figure4.json").write_text(json.dumps({"rule": rule, "panels": panels}, indent=1) + "\n")
    write_twins()
    print(f"{len(panels)} panels, data/figure4.json")


if __name__ == "__main__":
    main()
