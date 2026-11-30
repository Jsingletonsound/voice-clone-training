"""Voice quality and long term spectrum per take: Praat HNR, jitter and shimmer, and a third octave
long term spectrum (100 Hz to 10 kHz, level-normalized to the 80 Hz to 12 kHz total) over the
spoken span. Same loading as the other scripts (48 kHz mono, -23 LUFS). Comparisons live in
summarize.py.

Usage: python3 -I voice_quality.py manifest.json ../results/voice_quality.json
Takes already in the output file are kept and skipped.
"""
import json
import sys
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).parent))
from clone_better_measure import load, speech_activity  # noqa: E402

SR = 48000
CENTERS = 1000 * 2 ** (np.arange(-10, 11) / 3)  # 100 Hz to 10 kHz

man_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads(man_path.read_text())
res = json.loads(out_path.read_text()) if out_path.exists() else {}
for m in man:
    if m["name"] in res:
        continue
    x = load(man_path.parent / m["path"])
    _, _, s, e = speech_activity(x)
    seg = x[int(s * SR):int(e * SR)]
    snd = parselmouth.Sound(seg, SR)
    hnr = call(snd.to_harmonicity_cc(0.01, 75, 0.1, 1.0), "Get mean", 0, 0)
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    jit = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) * 100
    shim = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6) * 100
    f, p = welch(seg, SR, nperseg=4096)
    bands = np.array([10 * np.log10(p[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum() + 1e-20) for c in CENTERS])
    bands -= 10 * np.log10(p[(f >= 80) & (f < 12000)].sum())
    res[m["name"]] = dict(line=m["line"], model=m["model"], hnr_db=hnr, jitter_pct=jit, shimmer_pct=shim,
                          ltas_centers_hz=[round(float(c), 1) for c in CENTERS], ltas=bands.tolist())
    print(m["name"], round(hnr, 1), round(jit, 2), round(shim, 2), flush=True)
out_path.write_text(json.dumps(res, indent=1))
