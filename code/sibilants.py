"""Sibilants: where the S energy sits and how fast it falls off above 8 kHz, per take.

Sibilant frames: 20 ms frames (10 ms hop) that pYIN calls unvoiced, at or above -45 dBFS, with a
spectral centroid over 4.5 kHz (S and SH; F and TH are too weak, breaths sit lower). Runs of
40 ms or more count. Over those frames: the average spectrum in 2 kHz bands from 2 to 16 kHz,
each band relative to the strongest band; the roll-off from the 6-8 kHz band to the 12-14 kHz
band; the sibilant level against the voiced level of the same take; and total sibilant time.
Same loading as the other scripts (48 kHz mono, -23 LUFS).

Usage: python3 -I sibilants.py manifest.json ../results/sibilants.json
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from clone_better_measure import db, frame_rms, load, pitch  # noqa: E402

SR = 48000
EDGES = np.arange(2000, 16001, 2000)

man_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads(man_path.read_text())
res = json.loads(out_path.read_text()) if out_path.exists() else {}
for m in man:
    if m["name"] in res:
        continue
    x = load(man_path.parent / m["path"])
    tt, f0 = pitch(x)
    fr, hop = int(0.02 * SR), int(0.01 * SR)
    rms = db(frame_rms(x, fr, hop))
    S = np.abs(librosa.stft(x, n_fft=2048, hop_length=hop, win_length=fr, center=False)) ** 2
    f = np.fft.rfftfreq(2048, 1 / SR)
    n = min(len(rms), S.shape[1])
    t = (np.arange(n) * hop + fr / 2) / SR
    cen = (f[:, None] * S[:, :n]).sum(0) / (S[:, :n].sum(0) + 1e-20)
    voiced = np.array([np.isfinite(f0[min(np.searchsorted(tt, tc), len(f0) - 1)]) for tc in t])
    cand = (~voiced) & (rms[:n] >= -45) & (cen > 4500)
    keep = np.zeros(n, bool)
    i = 0
    while i < n:
        if cand[i]:
            j = i
            while j + 1 < n and cand[j + 1]:
                j += 1
            if (j - i + 1) >= 4:
                keep[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    P = S[:, :n][:, keep].mean(axis=1)
    bands = np.array([10 * np.log10(P[(f >= a) & (f < b)].sum() + 1e-30) for a, b in zip(EDGES[:-1], EDGES[1:])])
    rel = bands - bands.max()
    v_lvl = 10 * np.log10(np.mean(10 ** (rms[:n][voiced & (rms[:n] > -60)] / 10)))
    s_lvl = 10 * np.log10(np.mean(10 ** (rms[:n][keep] / 10)))
    res[m["name"]] = {"line": m["line"], "model": m["model"], "sib_ms": int(keep.sum() * 10),
                      "bands_khz": [f"{a // 1000}-{b // 1000}" for a, b in zip(EDGES[:-1], EDGES[1:])],
                      "bands_rel_db": [round(float(v), 1) for v in rel],
                      "rolloff_6_8_to_12_14_db": round(float(bands[2] - bands[5]), 1),
                      "peak_band_khz": f"{EDGES[int(np.argmax(bands))] // 1000}-{EDGES[int(np.argmax(bands)) + 1] // 1000}",
                      "sib_vs_voiced_db": round(float(s_lvl - v_lvl), 1)}
    print(m["name"], res[m["name"]]["sib_ms"], res[m["name"]]["peak_band_khz"], res[m["name"]]["rolloff_6_8_to_12_14_db"],
          res[m["name"]]["sib_vs_voiced_db"], res[m["name"]]["bands_rel_db"], flush=True)
out_path.write_text(json.dumps(res, indent=1))
