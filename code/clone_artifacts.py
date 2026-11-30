"""Artifact scan for the good-vs-better takes. Every take at -23 LUFS, 48 kHz mono.

  click in silence  a 1 ms frame in the 2-12 kHz band at or above -65 dBFS and at least 20 dB
                    over the median of the 30 ms on each side (skipping 3 ms next to it), where
                    the whole-band level of that 60 ms is below -50 dBFS. A consonant burst
                    always has speech within 30 ms, so it can't qualify.
  breath            a run of 80 ms or more of 20 ms frames (10 ms hop) that are unvoiced (pYIN),
                    between -52 and -24 dBFS, spectrally flat (Wiener entropy over 0.5-6 kHz at
                    or above 0.12) with a centroid of 0.8-4 kHz: noise in the breath band. S and SH
                    sit higher; voiced sound pYIN misses is not flat.
  end burst         loudest 5 ms frame in the last 50 ms of the file minus the median 5 ms
                    level of the 200 ms before it (the S3B check from Nov 6).

Usage: python3 -I clone_artifacts.py manifest.json out.json
"""
import json, sys
from pathlib import Path
import numpy as np, librosa
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, str(Path(__file__).parent))
from clone_better_measure import load, pitch, db, frame_rms, speech_activity, r

SR = 48000


def clicks_in_silence(x):
    hp = sosfiltfilt(butter(4, [2000, 12000], btype="band", fs=SR, output="sos"), x)
    fr = int(0.001 * SR)
    e, a = db(frame_rms(hp, fr, fr)), db(frame_rms(x, fr, fr))
    out = []
    for k in range(33, len(e) - 33):
        if e[k] < -65:
            continue
        ctx = np.r_[e[k - 33:k - 3], e[k + 4:k + 34]]
        if e[k] - np.median(ctx) < 20 or e[k] < e[k - 3:k + 4].max():
            continue
        whole = np.r_[a[k - 33:k - 3], a[k + 4:k + 34]]
        if 20 * np.log10(np.sqrt(np.mean(10 ** (whole / 10))) + 1e-12) < -50:
            out.append({"t_s": r((k + 0.5) / 1000, 3), "level_dbfs": r(e[k]), "over_context_db": r(e[k] - np.median(ctx))})
    return out


def breaths(x, tt, f0):
    fr, hop = int(0.02 * SR), int(0.01 * SR)
    rms = db(frame_rms(x, fr, hop))
    S = np.abs(librosa.stft(x, n_fft=2048, hop_length=hop, win_length=fr, center=False)) ** 2
    f = np.fft.rfftfreq(2048, 1 / SR)
    b = (f >= 500) & (f <= 6000)
    Sb = S[b] + 1e-20
    flat = np.exp(np.mean(np.log(Sb), 0)) / np.mean(Sb, 0)
    cen = (f[b, None] * Sb).sum(0) / Sb.sum(0)
    n = min(len(rms), S.shape[1])
    t = (np.arange(n) * hop + fr / 2) / SR
    vo = np.array([np.isfinite(f0[min(np.searchsorted(tt, tc), len(f0) - 1)]) for tc in t])
    c = (~vo) & (rms[:n] >= -52) & (rms[:n] <= -24) & (flat[:n] >= 0.12) & (cen[:n] >= 800) & (cen[:n] <= 4000)
    ev, i = [], 0
    while i < n:
        if c[i]:
            j = i
            while j + 1 < n and (c[j + 1] or (j + 2 < n and c[j + 2])):
                j += 1
            if (j - i + 1) * 0.01 >= 0.08:
                ev.append({"t0_s": r(t[i], 2), "t1_s": r(t[j], 2), "len_ms": int((j - i + 1) * 10),
                           "level_dbfs": r(np.median(rms[i:j + 1])), "centroid_hz": int(np.median(cen[i:j + 1])),
                           "flatness": r(np.median(flat[i:j + 1]), 2)})
            i = j + 1
        else:
            i += 1
    return ev


def end_burst(x):
    fr = int(0.005 * SR)
    e = db(frame_rms(x, fr, fr))
    last, before = e[-10:], e[-50:-10]
    return r(last.max() - np.median(before))


def main():
    man = json.loads(Path(sys.argv[1]).read_text())
    out = {}
    for m in man:
        x = load(Path(sys.argv[1]).parent / m["path"])
        tt, f0 = pitch(x)
        out[m["name"]] = {"clicks": clicks_in_silence(x), "breaths": breaths(x, tt, f0), "end_burst_db": end_burst(x)}
        o = out[m["name"]]
        print(m["name"], "clicks", [(c["t_s"], c["level_dbfs"]) for c in o["clicks"]], "breaths",
              [(b["t0_s"], b["t1_s"], b["level_dbfs"]) for b in o["breaths"]], "end", o["end_burst_db"], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
