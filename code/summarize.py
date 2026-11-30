"""Good, better, best: every number the paper and the page quote, in summary.json.
Everything is "clone minus my read" on the same line.

Design: one take per setting, the first generation (A), for every model. Lines 1 and 3 use the
October keeper for Good (picked by ear in October) and the first generation for Better and Best.
Line 2 compares the four settings all three models share (0/100, 100/0, 50/50, 100/100), first
generation only, so no take on line 2 was picked. Good's other three line 2 settings (70/30,
30/70, 0/0) appear only in the settings figure.

  pitch_st    12*log2(clone median F0 / my median F0), whole line
  upper_db    3-4 kHz vs 0.3-1 kHz (voiced frames), clone minus me
  F1..F4_pct  whole-line median LPC formant, percent off mine
  dur_pct     spoken length, percent off mine
  hnr_db, jitter_pct, shimmer_pct   clone minus me
  ltas        third octave long term spectrum, line 2, model means and my read

Usage: python3 -I summarize.py manifest.json ../results/measures.json ../results/artifacts.json
       ../results/voice_quality.json phrase_windows.json ../results/summary.json
"""
import itertools
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.stats import kruskal

sys.path.insert(0, str(Path(__file__).parent))
from clone_better_measure import (NOISE_FRAME, NOISE_HOP, SPEECH_THRESH_DBFS, db, frame_rms,  # noqa: E402
                                  load, pitch, speech_activity)

man_path, meas_path, art_path, vq_path, win_path, out_path = map(Path, sys.argv[1:7])
man = json.loads(man_path.read_text())
M, A, V = (json.loads(p.read_text()) for p in (meas_path, art_path, vq_path))
W = json.loads(win_path.read_text())
by = {m["name"]: m for m in man}
MODELS = ("good", "better", "best")
SHARED = ("0/100", "100/0", "50/50", "100/100")
st = lambda a, b: 12 * np.log2(a / b)
pct = lambda a, b: 100 * (a / b - 1)
r1 = lambda v: round(float(v), 1)
r2 = lambda v: round(float(v), 2)


def setting(n):
    r = M[n]
    return None if r["stability"] is None else f"{r['stability']}/{r['similarity']}"


def month_pause(n):
    """First pause of 120 ms or more (20 ms RMS frames under -50 dBFS) starting after 3 s, line 2."""
    x = load(man_path.parent / by[n]["path"])
    rms = db(frame_rms(x, NOISE_FRAME, NOISE_HOP))
    tt = (np.arange(len(rms)) * NOISE_HOP + NOISE_FRAME / 2) / 48000
    quiet = rms <= SPEECH_THRESH_DBFS
    i = int(np.searchsorted(tt, 3.0))
    while i < len(tt):
        if quiet[i]:
            j = i
            while j + 1 < len(tt) and quiet[j + 1]:
                j += 1
            if tt[j] - tt[i] >= 0.12:
                return [r2(tt[i]), r2(tt[j])]
            i = j + 1
        else:
            i += 1
    return None


def row(n):
    r, me = M[n], M[f"{M[n]['line']}_me"]
    v, vme = V[n], V[f"{M[n]['line']}_me"]
    out = {"name": n, "file": by[n]["path"].replace("../audio/", ""), "line": r["line"], "model": r["model"],
           "setting": setting(n), "gen": r["gen"],
           "pitch_st": r1(st(r["f0_median_hz"], me["f0_median_hz"])),
           "range_st": r1(r["f0_range_st"] - me["f0_range_st"]),
           "upper_db": r1(r["upper_rel_db"] - me["upper_rel_db"]),
           **{f"F{i}_pct": r1(pct(r["formants_line"][f"F{i}_hz"], me["formants_line"][f"F{i}_hz"])) for i in range(1, 5)},
           "dur_pct": r1(pct(r["speech_dur_s"], me["speech_dur_s"])),
           "hnr_db": r1(v["hnr_db"] - vme["hnr_db"]), "jitter_pct": r2(v["jitter_pct"] - vme["jitter_pct"]),
           "shimmer_pct": r2(v["shimmer_pct"] - vme["shimmer_pct"]),
           "clicks_in_silence": A[n]["clicks"], "breaths": A[n]["breaths"], "end_burst_db": A[n]["end_burst_db"]}
    if r["line"] == "L2":
        p = month_pause(n)
        out["month_pause_s"] = p
        out["click_after_month"] = bool(p) and any(p[0] <= c["t_s"] <= p[1] for c in A[n]["clicks"])
    return out


# the takes in the main comparison
main = {"L1": {"good": ["good_L1_clone"]}, "L3": {"good": ["good_L3_clone2"]}, "L2": {}}
for L in ("L1", "L3"):
    for m in ("better", "best"):
        main[L][m] = [n for n, r in M.items() if r["line"] == L and r["model"] == m and r["gen"] == "A"]
for m in MODELS:
    main["L2"][m] = sorted((n for n, r in M.items() if r["line"] == "L2" and r["model"] == m and r["gen"] == "A"
                            and setting(n) in SHARED), key=lambda n: SHARED.index(setting(n)))
in_main = {n for L in main.values() for ns in L.values() for n in ns}
takes = [row(n) | {"main": n in in_main} for n, r in M.items() if r["model"] in MODELS]
T = {t["name"]: t for t in takes}

KEYS = ("pitch_st", "range_st", "upper_db", "F1_pct", "F2_pct", "F3_pct", "F4_pct", "dur_pct", "hnr_db", "jitter_pct", "shimmer_pct")
by_line = {L: {m: {k: r2(np.mean([T[n][k] for n in ns])) for k in KEYS} | {"n": len(ns), "takes": ns}
               for m, ns in main[L].items()} for L in main}
l2_stats = {k: {m: [T[n][k] for n in main["L2"][m]] for m in MODELS} | {"kruskal_p": r2(kruskal(*[[T[n][k] for n in main["L2"][m]] for m in MODELS]).pvalue)}
            for k in KEYS}

# long term spectrum, line 2
ltas = {"centers_hz": V["L2_me"]["ltas_centers_hz"], "me": [r1(v) for v in V["L2_me"]["ltas"]]}
for m in MODELS:
    ltas[m] = [r1(v) for v in np.mean([V[n]["ltas"] for n in main["L2"][m]], axis=0)]
ltas["max_gap_between_models_db"] = r1(max(max(ltas[a][i] for a in MODELS) - min(ltas[a][i] for a in MODELS) for i in range(len(ltas["me"]))))

# line 3 phrase pitch
phrase = {}
for n, w in W["L3 what are you in the mood for"].items():
    if n.startswith("_"):
        continue
    x = load(man_path.parent / by[n]["path"])
    tt, f0 = pitch(x)
    v = f0[(tt >= w[0]) & (tt <= w[1])]
    v = v[np.isfinite(v)]
    phrase[n] = {"window_s": w, "f0_median_hz": r1(np.median(v)), "voiced_frames": int(len(v))}
for n in phrase:
    phrase[n]["vs_me_st"] = r1(st(phrase[n]["f0_median_hz"], phrase["L3_me"]["f0_median_hz"]))

# clicks in silence, line 2 main takes
clicks = {m: {"takes": len(main["L2"][m]), "with_click": sum(bool(T[n]["clicks_in_silence"]) for n in main["L2"][m]),
              "with_click_after_month": sum(T[n]["click_after_month"] for n in main["L2"][m])} for m in MODELS}

# DTW-MFCC distance between line 2 main takes, within and across models
F = {}
for m in MODELS:
    for n in main["L2"][m]:
        x = load(man_path.parent / by[n]["path"])
        _, _, s, e = speech_activity(x)
        y = librosa.resample(x[int(max(0, s - 0.02) * 48000):int((e + 0.02) * 48000)], orig_sr=48000, target_sr=16000)
        F[n] = (m, librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20, hop_length=160, n_fft=512)[1:])
D = {}
for a, b in itertools.combinations(F, 2):
    (ma, X), (mb, Y) = F[a], F[b]
    Dm, wp = librosa.sequence.dtw(X=X, Y=Y)
    key = "-".join(sorted([ma, mb], key=MODELS.index))
    D.setdefault(key, []).append(Dm[-1, -1] / len(wp))
dtw = {k: {"pairs": len(v), "median": r1(np.median(v))} for k, v in sorted(D.items())}

# settings figure: every first-generation line 2 take
settings = [{"name": t["name"], "model": t["model"], "setting": t["setting"], "pitch_st": t["pitch_st"],
             "upper_db": t["upper_db"], "dur_pct": t["dur_pct"]}
            for t in takes if t["line"] == "L2" and t["gen"] == "A"]

# Clone strength: Best at 0% (the 50/50 take) against Best at 50% and 100% (51/50), line 2, vs my read
cs_names = {0: "best_L2_A_s50_sim50", 50: "best_cs50_L2_A_s51_sim50", 100: "best_cs100_L2_A_s51_sim50"}
clone_strength = {}
for cs, n in cs_names.items():
    if n not in M:
        continue
    d = np.array(V[n]["ltas"]) - np.array(V["L2_me"]["ltas"])
    clone_strength[str(cs)] = row(n) | {"clone_strength_pct": cs, "ltas_minus_me_db": [r1(v) for v in d],
                                        "ltas_mean_abs_dev_db": r1(np.mean(np.abs(d)))}

# Clone strength 0% against 100% on Best: six pairs, same line and setting (line 2 50/50 pairs with the 51/50 take)
from scipy.stats import wilcoxon
SIB = json.loads((meas_path.parent / "sibilants.json").read_text())
pairs = [("best_L1_A_s50_sim75", "best_cs100_L1_A_s50_sim75"), ("best_L2_A_s0_sim100", "best_cs100_L2_A_s0_sim100"),
         ("best_L2_A_s100_sim0", "best_cs100_L2_A_s100_sim0"), ("best_L2_A_s50_sim50", "best_cs100_L2_A_s51_sim50"),
         ("best_L2_A_s100_sim100", "best_cs100_L2_A_s100_sim100"), ("best_L3_A_s51_sim50", "best_cs100_L3_A_s51_sim50")]
pairs = [p for p in pairs if p[1] in M]
paired = {"pairs": [], "abs_offsets": {}}
if pairs:
    def dev(n):
        t = row(n); L = t["line"]
        d = np.array(V[n]["ltas"]) - np.array(V[f"{L}_me"]["ltas"])
        return {"pitch_st": t["pitch_st"], "upper_db": t["upper_db"], "dur_pct": t["dur_pct"], "F3_pct": t["F3_pct"],
                "F4_pct": t["F4_pct"], "hnr_db": t["hnr_db"], "ltas_mean_abs_dev_db": r1(np.mean(np.abs(d))),
                "sib_rolloff_minus_me_db": r1(SIB[n]["rolloff_6_8_to_12_14_db"] - SIB[f"{L}_me"]["rolloff_6_8_to_12_14_db"]),
                "f0_median_hz": M[n]["f0_median_hz"], "clicks": len(A[n]["clicks"])}
    for a0, a1 in pairs:
        paired["pairs"].append({"line": M[a0]["line"], "setting": setting(a0), "cs0": a0, "cs100": a1, "cs0_dev": dev(a0), "cs100_dev": dev(a1)})
    for k in ("pitch_st", "upper_db", "dur_pct", "F3_pct", "F4_pct", "hnr_db", "ltas_mean_abs_dev_db", "sib_rolloff_minus_me_db"):
        x0 = [abs(p["cs0_dev"][k]) for p in paired["pairs"]]; x1 = [abs(p["cs100_dev"][k]) for p in paired["pairs"]]
        paired["abs_offsets"][k] = {"cs0_mean": r2(np.mean(x0)), "cs100_mean": r2(np.mean(x1)), "closer_at_100": sum(b < a for a, b in zip(x0, x1)),
                                    "n": len(x0), "wilcoxon_p": r2(wilcoxon(x0, x1).pvalue) if len(x0) >= 5 else None}

out = {"design": {"models": list(MODELS), "shared_settings": list(SHARED),
                  "rule": "first generation per setting; Good lines 1 and 3 use the October keeper"},
       "reads": {L: {"f0_median_hz": M[f"{L}_me"]["f0_median_hz"], "upper_rel_db": M[f"{L}_me"]["upper_rel_db"],
                     "formants_line": M[f"{L}_me"]["formants_line"], "speech_dur_s": M[f"{L}_me"]["speech_dur_s"],
                     "hnr_db": r1(V[f"{L}_me"]["hnr_db"])} for L in ("L1", "L2", "L3")},
       "main": main, "by_line": by_line, "l2_stats": l2_stats, "ltas_l2": ltas, "l3_phrase_pitch": phrase,
       "clicks_l2": clicks, "dtw_l2": dtw, "settings_l2": settings, "clone_strength_l2": clone_strength, "clone_strength_paired": paired, "takes": takes}
out_path.write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("by_line", "l3_phrase_pitch", "clicks_l2", "dtw_l2")}, indent=1))
print({k: v["kruskal_p"] for k, v in l2_stats.items()}, "max LTAS gap between models", ltas["max_gap_between_models_db"])
