"""Good vs better: measure every take of lines 1-3 the way the October page did, plus artifact
scans. Pitch, the 3-4 kHz level and the LPC formants use the October functions unchanged
(voice-clone-eval/analysis/measure.py: pYIN 60-400 Hz on a 16 kHz copy, 10 ms hop; vowel_profile;
formant_freqs, order 14 on an 11 kHz copy). Every take is 48 kHz mono at -23 LUFS.

Word windows: my reads use the October windows (analysis/windows.json). Each other take gets
them by DTW on MFCCs (10 ms frames) against my read of the same line. The October keepers also
have hand-set windows, so the mapping is checked against those.

Artifacts:
  breath  a run of 100 ms or more of unvoiced frames at or above -55 dBFS whose spectral
          centroid is under 3.5 kHz (breath noise is low and broad; S, SH, F and TH sit higher
          or are too short), inside the spoken part of the line.
  click   a 1 ms frame in the 2-12 kHz band at least 15 dB over the median of the 20 ms around
          it that falls back by 10 dB within 2 ms on both sides (an isolated spike, not a
          consonant burst, which is followed by noise).

Usage: python3 -I clone_better_measure.py manifest.json windows.json out.json
manifest: list of {"name","line","model","stability","similarity","gen","path"}; model "me" = my read.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, lfilter, sosfiltfilt, welch

SR = 48000
F0_MIN, F0_MAX, F0_SR, F0_HOP, F0_FRAME = 60.0, 400.0, 16000, 160, 1024
NOISE_FRAME, NOISE_HOP = int(0.020 * SR), int(0.010 * SR)
SPEECH_THRESH_DBFS, MIN_PAUSE_S = -50.0, 0.120
UPPER_BAND, REF_BAND = (3000.0, 4000.0), (300.0, 1000.0)
FORMANT_BANDS = ((200, 1000), (700, 2600), (1800, 3500), (2800, 4800))
WORDS = {"L1": ["Hozier"], "L2": ["Get", "then"], "L3": ["So", "what are you in the mood for"]}


def r(v, nd=1):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def load(path):
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "x.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ac", "1", "-ar", str(SR),
                        "-c:a", "pcm_f32le", str(w)], check=True)
        x, _ = sf.read(str(w))
    x = x.astype(np.float64)
    return x * 10 ** ((-23.0 - pyln.Meter(SR).integrated_loudness(x)) / 20)


def db(v):
    return 20 * np.log10(np.maximum(v, 1e-12))


def frame_rms(x, frame, hop):
    n = 1 + max(0, (len(x) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return np.sqrt(np.mean(x[idx] ** 2, axis=1))


def speech_activity(x):
    rms = np.maximum(db(frame_rms(x, NOISE_FRAME, NOISE_HOP)), -120.0)
    t = (np.arange(len(rms)) * NOISE_HOP + NOISE_FRAME / 2) / SR
    idx = np.where(rms > SPEECH_THRESH_DBFS)[0]
    return rms, t, float(t[idx[0]]), float(t[idx[-1]])


def pitch(x):
    y = librosa.resample(x, orig_sr=SR, target_sr=F0_SR)
    f0, v, _ = librosa.pyin(y, fmin=F0_MIN, fmax=F0_MAX, sr=F0_SR, frame_length=F0_FRAME, hop_length=F0_HOP)
    return librosa.times_like(f0, sr=F0_SR, hop_length=F0_HOP), np.where(v, f0, np.nan)


# --- October functions, unchanged except for returning plain numbers ---------------------
def vowel_profile(x, t0, t1, f0_t, f0):
    L = int(0.03 * SR)
    frames = []
    for tc in np.arange(t0, t1, 0.005):
        k = np.argmin(np.abs(f0_t - tc))
        if np.isfinite(f0[k]):
            c = int(tc * SR)
            seg = x[c - L // 2:c + L // 2]
            if len(seg) == L:
                frames.append(seg)
    if not frames:
        return None
    n = 4 * L
    f = np.fft.rfftfreq(n, 1 / SR)
    P = np.mean([np.abs(np.fft.rfft(s * np.hanning(L), n)) ** 2 for s in frames], axis=0)
    band = lambda lo, hi: 10 * np.log10(P[(f >= lo) & (f < hi)].mean() + 1e-30)
    return band(*UPPER_BAND) - band(*REF_BAND)


def formant_freqs(x, t0, t1, f0_t, f0, order=14, sr2=11025):
    L = int(0.03 * SR)
    rows = []
    for tc in np.arange(t0, t1, 0.005):
        k = np.argmin(np.abs(f0_t - tc))
        if not np.isfinite(f0[k]):
            continue
        c = int(tc * SR)
        seg = x[c - L // 2:c + L // 2]
        if len(seg) < L:
            continue
        y = lfilter([1, -0.63], [1], librosa.resample(seg, orig_sr=SR, target_sr=sr2))
        y = y * np.hamming(len(y))
        a = librosa.lpc(y, order=order)
        roots = [q for q in np.roots(a) if np.imag(q) >= 0.01]
        fr = np.arctan2(np.imag(roots), np.real(roots)) * sr2 / (2 * np.pi)
        bw = -0.5 * (sr2 / (2 * np.pi)) * np.log(np.abs(roots))
        cand = sorted(f for f, b in zip(fr, bw) if 200 < f < 5000 and b < 500)
        F, last = [np.nan] * 4, 0
        for i, (lo, hi) in enumerate(FORMANT_BANDS):
            v = next((f for f in cand if lo <= f < hi and f > last + 200), None)
            if v is not None:
                F[i], last = v, v
        rows.append(F)
    med = np.nanmedian(np.array(rows), axis=0) if rows else [np.nan] * 4
    return {f"F{i + 1}_hz": r(v, 0) for i, v in enumerate(med)}


def band_db(x, lo, hi):
    f, p = welch(x, SR, nperseg=4096)
    m = (f >= lo) & (f < hi)
    return 10 * np.log10(np.sum(p[m]) + 1e-20)


# --- alignment -----------------------------------------------------------------------------
def mfcc(x):
    y = librosa.resample(x, orig_sr=SR, target_sr=16000)
    return librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20, hop_length=160, n_fft=512)[1:]


def align(ref, take, ref_span, take_span):
    """DTW path between the speech spans (10 ms frames) as absolute frame indices."""
    a0, a1 = int(ref_span[0] * 100) - 5, int(ref_span[1] * 100) + 5
    b0, b1 = int(take_span[0] * 100) - 5, int(take_span[1] * 100) + 5
    a0, b0 = max(a0, 0), max(b0, 0)
    _, wp = librosa.sequence.dtw(X=ref[:, a0:a1], Y=take[:, b0:b1], metric="euclidean")
    return wp[::-1] + [a0, b0]


def map_window(wp, w):
    i0, i1 = int(round(w[0] * 100)), int(round(w[1] * 100))
    js = [j for i, j in wp if i0 <= i <= i1]
    return [round(min(js) / 100, 2), round(max(js) / 100, 2)] if js else None


# --- artifacts -----------------------------------------------------------------------------
def breaths(x, f0_t, f0, start, end):
    fr, hop = int(0.02 * SR), int(0.01 * SR)
    rms = db(frame_rms(x, fr, hop))
    t = (np.arange(len(rms)) * hop + fr / 2) / SR
    S = np.abs(librosa.stft(x, n_fft=2048, hop_length=hop, win_length=fr, center=False)) ** 2
    cen = (np.fft.rfftfreq(2048, 1 / SR)[:, None] * S).sum(0) / (S.sum(0) + 1e-20)
    n = min(len(rms), len(cen))
    voiced = np.array([np.isfinite(f0[min(np.searchsorted(f0_t, tc), len(f0) - 1)]) for tc in t[:n]])
    cand = (~voiced) & (rms[:n] >= -55) & (cen[:n] < 3500) & (t[:n] >= start - 0.05) & (t[:n] <= end + 0.05)
    ev, i = [], 0
    while i < n:
        if cand[i]:
            j = i
            while j + 1 < n and (cand[j + 1] or (j + 2 < n and cand[j + 2])):
                j += 1
            if (j - i + 1) * 0.01 >= 0.10:
                ev.append({"t0_s": r(t[i], 2), "t1_s": r(t[j], 2), "len_ms": int((j - i + 1) * 10),
                           "peak_dbfs": r(rms[i:j + 1].max()), "centroid_hz": int(np.median(cen[i:j + 1]))})
            i = j + 1
        else:
            i += 1
    return ev


def clicks(x, start, end):
    hp = sosfiltfilt(butter(4, [2000, 12000], btype="band", fs=SR, output="sos"), x)
    fr = int(0.001 * SR)
    e = db(frame_rms(hp, fr, fr))
    t = (np.arange(len(e)) * fr + fr / 2) / SR
    out = []
    for k in range(10, len(e) - 10):
        if not (start - 0.05 <= t[k] <= end + 0.3):
            continue
        nb = np.median(np.r_[e[k - 10:k], e[k + 1:k + 11]])
        if e[k] - nb >= 15 and e[k] == e[k - 2:k + 3].max() and e[k - 2] <= e[k] - 10 and e[k + 2] <= e[k] - 10:
            out.append({"t_s": r(t[k], 3), "over_20ms_db": r(e[k] - nb), "level_dbfs": r(e[k])})
    return out


def main():
    manifest = json.loads(Path(sys.argv[1]).read_text())
    windows = json.loads(Path(sys.argv[2]).read_text())
    res, cache = {}, {}
    reads = {m["line"]: m["name"] for m in manifest if m["model"] == "me"}
    order = sorted(manifest, key=lambda m: m["model"] != "me")
    for m in order:
        x = load(Path(sys.argv[1]).parent / m["path"])
        rms, rt, start, end = speech_activity(x)
        tt, f0 = pitch(x)
        v = f0[np.isfinite(f0)]
        p10, p90 = np.percentile(v, [10, 90])
        M = mfcc(x)
        cache[m["name"]] = (M, (start, end))
        row = {k: m.get(k) for k in ("line", "model", "stability", "similarity", "gen")}
        row |= {"speech_start_s": r(start, 2), "speech_end_s": r(end, 2), "speech_dur_s": r(end - start, 2),
                "f0_median_hz": r(np.median(v)), "f0_p10_hz": r(p10), "f0_p90_hz": r(p90),
                "f0_range_st": r(12 * np.log2(p90 / p10), 2),
                "upper_rel_db": r(vowel_profile(x, start, end, tt, f0)),
                "low_vs_mid_db": r(band_db(x, 60, 250) - band_db(x, 250, 4000)),
                "formants_line": formant_freqs(x, start, end, tt, f0),
                "breaths": breaths(x, tt, f0, start, end), "clicks": clicks(x, start, end)}
        line = m["line"]
        row["words"] = {}
        if m["model"] == "me":
            wp = None
        else:
            R, rspan = cache[reads[line]]
            wp = align(R, M, rspan, (start, end))
        for word in WORDS[line]:
            wme = windows[line][word][reads[line]]
            if m["model"] == "me":
                w = wme
            else:
                w = map_window(wp, wme)
            hand = windows[line][word].get(m.get("october_name") or m["name"])
            wd = {"window_s": w, "hand_window_s": hand if m["model"] != "me" else None,
                  "formants": formant_freqs(x, *w, tt, f0), "upper_rel_db": r(vowel_profile(x, *w, tt, f0)),
                  "f0_median_hz": r(np.nanmedian(f0[(tt >= w[0]) & (tt <= w[1])]))}
            if word == "Hozier":
                seg = x[int(w[0] * SR):int(w[1] * SR)]
                wd["low_80_300_vs_300_3000_db"] = r(band_db(seg, 80, 300) - band_db(seg, 300, 3000))
            row["words"][word] = wd
        res[m["name"]] = row
        print(m["name"], row["f0_median_hz"], row["upper_rel_db"], row["formants_line"],
              f"breaths {len(row['breaths'])} clicks {len(row['clicks'])}", flush=True)
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
