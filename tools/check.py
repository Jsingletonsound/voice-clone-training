"""Checks before anyone sees the page.

    python3 tools/check.py [<study folder>]

1. No digit typed into index.html's visible text: every number reads from data/.
2. Every {value} in data/text.json has a definition, and each one is worked out here again, in
   Python, apart from the page's own code. The expected text of every number the page shows goes
   to tools/.expected.json, which tools/test_pages.js compares with what the browsers render.
3. Prose in text.json carries no typed result: outside {values}, the only digits in the paper's
   captions and tables are settings, line numbers, frequency bands, training amounts and figure numbers.
4. Player clips: exactly the takes the page plays, each decoded again here and within 0.5 LU of
   -22 LUFS with its true peak at or below -1 dBTP, each with its spectrogram. The data/*.js twins
   (read when the page is opened from disk) hold the same data as data/*.json.
5. data/*.json results are byte-identical to the study's (when the study folder is given).
6. Every cued player is cut the way an editor would, measured on the clip itself, with the fades the
   page uses (the same audit as the Nov 11 page): in- and out-points sit in pauses, never mid-word,
   each fade inaudible or one of the allowed editor's cuts, and no click at an edit point. Each "So"
   cue holds the stretch Figure 4 shows. Figure 4's panels are the paper's voices, each with its
   picture, and every link on the page that points into this folder finds its file.
7. The October page's repository (voice-clone-eval, next to this folder) is clean at 5b49d0c.
"""
import json
import math
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
OCTOBER_REPO, OCTOBER_HEAD = ROOT.parent / "voice-clone-eval", "5b49d0c"
fails, notes = [], []
sys.path.insert(0, str(Path(__file__).parent))


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.skip, self.out = 0, []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


# 1. No typed numbers in the HTML
p = Text()
p.feed((ROOT / "index.html").read_text())
html_digits = re.findall(r"\S*\d\S*", " ".join(p.out))
if html_digits:
    fails.append(f"index.html has typed numbers: {html_digits}")

S = json.loads((D / "summary.json").read_text())
B = json.loads((D / "sibilants.json").read_text())
T = json.loads((D / "text.json").read_text())
P = json.loads((D / "players.json").read_text())
G = json.loads((D / "spectrograms.json").read_text())
M = json.loads((D / "measures.json").read_text())
V = json.loads((D / "voice_quality.json").read_text())
F4 = json.loads((D / "figure4.json").read_text())
PJ = json.loads((D / "paper.json").read_text())
MODELS = S["design"]["models"]
SRC = {"summary": S, "sibilants": B, "players": P, "spectrograms": G, "measures": M, "voice_quality": V, "figure4": F4, "paper": PJ}

# 2. Every value worked out again
MINUS = "−"
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def main_set(seg):
    _, line, *model = seg.split(":")
    lines = list(S["main"]) if line == "*" else [line]
    return {n for L in lines for m, ns in S["main"].get(L, {}).items() if not model or m == model[0] for n in ns}


def walk(root, path):
    cur = [root]
    for seg in path.split("."):
        nxt = []
        for o in cur:
            if isinstance(o, dict):
                if seg == "*":
                    nxt += list(o.values())
                elif seg.startswith("main:"):
                    keep = main_set(seg)
                    nxt += [v for k, v in o.items() if k in keep]
                elif seg.startswith("prefix:"):
                    nxt += [v for k, v in o.items() if k.startswith(seg[7:])]
                elif seg in o:
                    nxt.append(o[seg])
            elif isinstance(o, list):
                if seg == "*":
                    nxt += o
                elif seg.startswith("main:"):
                    keep = main_set(seg)
                    nxt += [e for e in o if (e.get("name") or e.get("take")) in keep]
                elif "=" in seg:
                    k, v = seg.split("=", 1)
                    nxt += [e for e in o if str(e.get(k)) == v]
                elif seg.isdigit() and int(seg) < len(o):
                    nxt.append(o[int(seg)])
        cur = nxt
    return cur


def raw(spec):
    if "diff" in spec:
        return raw(spec["diff"][0]) - raw(spec["diff"][1])
    if "ltas_hz" in spec:
        L = S["ltas_l2"]
        i = min(range(len(L["centers_hz"])), key=lambda k: abs(L["centers_hz"][k] - spec["ltas_hz"]))
        xs = [L[m][i] - L["me"][i] for m in MODELS]
    elif "formant_hz" in spec:
        return max(abs(t[f"F{k}_pct"]) / 100 * S["reads"][t["line"]]["formants_line"][f"F{k}_hz"]
                   for t in walk(S, f"takes.{spec['formant_hz']}") for k in range(1, 5))
    else:
        root = SRC[spec.get("src", "summary")]
        xs = [v for path in spec.get("paths", [spec.get("path")]) for v in walk(root, path)]
    if "below" in spec:
        ref = raw(spec["below"])
        xs = [ref - v for v in xs]
    if spec.get("agg") == "count":
        return len(xs)
    if not xs:
        raise ValueError("no value")
    if isinstance(xs[0], (str, list)):
        return xs[0]
    if spec.get("abs"):
        xs = [abs(v) for v in xs]
    if spec.get("scale"):
        xs = [v * spec["scale"] for v in xs]
    agg = spec.get("agg")
    by_abs = sorted(xs, key=abs)
    if agg == "min":
        return min(xs)
    if agg == "max":
        return max(xs)
    if agg == "mean":
        return sum(xs) / len(xs)
    if agg == "spread":
        return max(xs) - min(xs)
    if agg == "maxabs":
        return max(abs(v) for v in xs)
    if agg == "nearest0":
        return by_abs[0]
    if agg == "farthest0":
        return by_abs[-1]
    if len(xs) != 1:
        raise ValueError(f"{len(xs)} values")
    return xs[0]


def to_fixed(v, d):
    """JavaScript's Number.prototype.toFixed: the exact double, rounded half away from zero."""
    return str(abs(Decimal(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def fixed(v, d):
    t = to_fixed(v, d)
    return (MINUS if v < 0 and float(t) != 0 else "") + t


def signed(v, d):
    t = to_fixed(v, d)
    return ("" if float(t) == 0 else MINUS if v < 0 else "+") + t


def as_data(v):
    """A table value at the precision summary.json gives it (at least one decimal), with its sign."""
    frac = repr(float(v)).split(".")[1] if "." in repr(float(v)) else ""
    return signed(v, max(1, len(frac.rstrip("0"))))


def fmt(v, f):
    if f == "1":
        return fixed(v, 1)
    if f == "2":
        return fixed(v, 2)
    if f == "int":
        r = math.floor(v + 0.5)  # Math.round
        return (MINUS if r < 0 else "") + str(abs(r))
    if f == "round10":
        return str(math.floor(v / 10 + 0.5) * 10)
    if f == "s1":
        return signed(v, 1)
    if f == "count_word":
        return WORDS[len(v)] if len(v) < len(WORDS) else str(len(v))
    if f == "list":
        return ", ".join(v)
    if f in ("word", "Word"):
        w = WORDS[v] if isinstance(v, int) and v < len(WORDS) else str(v)
        return w[0].upper() + w[1:] if f == "Word" else w
    return str(v)


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            if k != "values" and not k.startswith("_"):
                yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


used = {m for s_ in strings(T) for m in re.findall(r"\{([A-Za-z0-9_]+)\}", s_)}
if used - set(T["values"]):
    fails.append(f"text.json uses undefined values: {sorted(used - set(T['values']))}")
if set(T["values"]) - used:
    notes.append(f"defined but unused values: {sorted(set(T['values']) - used)}")
expected = {}
for name, spec in T["values"].items():
    try:
        expected[f"t:{name}"] = fmt(raw(spec), spec["fmt"])
    except (ValueError, KeyError, TypeError) as e:
        fails.append(f"value {name}: {e}")

by_name = {t["name"]: t for t in S["takes"]}
for L in S["main"]:
    for m in MODELS:
        for f in ("pitch_st", "upper_db"):
            vals = [by_name[n][f] for n in S["main"][L].get(m, [])]
            expected[f"bl-v:{L}:{m}:{f}"] = S["by_line"][L][m][f]
            if len(vals) > 1:
                expected[f"range:{L}:{m}:{f}"] = [min(vals), max(vals)]
L2 = S["ltas_l2"]
cs_l2 = [n for n in V if n.startswith("best_cs100_L2")]
curves = {k: L2[k] for k in ["me", *MODELS]}
curves["cs100"] = [sum(V[n]["ltas"][i] for n in cs_l2) / len(cs_l2) for i in range(len(L2["centers_hz"]))]
for k, c in curves.items():
    expected[f"ltas:{k}"] = c
    if k != "me":
        expected[f"ltasd:{k}"] = [v - L2["me"][i] for i, v in enumerate(c)]
for pr in S["clone_strength_paired"]["pairs"]:
    for side in ("cs0", "cs100"):
        expected[f"pair:{pr[side]}:upper_db"] = pr[f"{side}_dev"]["upper_db"]
        expected[f"pairhz:{pr[side]}"] = pr[f"{side}_dev"]["f0_median_hz"]
cs50 = S["clone_strength_l2"]["50"]
expected["cs50:upper_db"] = cs50["upper_db"]
expected["cs50:f0_median_hz"] = M[cs50["name"]]["f0_median_hz"]
for L, r in S["reads"].items():
    expected[f"read:{L}"] = r["f0_median_hz"]
expected["band"] = PJ["training_pitch_hz"]
(Path(__file__).parent / ".expected.json").write_text(json.dumps(expected, indent=1, ensure_ascii=False) + "\n")
notes.append(f"{sum(1 for k in expected if k.startswith('t:'))} values worked out again; "
             f"{len(expected)} expected numbers written to tools/.expected.json")

# 3. No typed results in the findings' prose
ALLOWED = [r"\b\d+/\d+\b", r"\b(0|50|100)%", r"\b[Ll]ines? \d( and \d)?", r"\b[Ll]ines? \d(, \d)*(,? (and )?\d)?",
           r"\d+(\.\d+)? to \d+(\.\d+)? kHz", r"125 Hz", r"16 kHz", r"0 Hz", r"0 dB", r"\bF[1-4]\b", r"Figures? \d( and \d)?",
           r"Table \d", r"\(0 (semitones|dB)\)", r"\bMP3\b", r"about 10 minutes", r"about 1 hour", r"about 2 hours", r"Eleven v4", r"\(\d+ (min|hr)\)"]
F = T
PROSE = [*F["summary"]["sentences"], *(v for st in F["summary"]["stats"] for v in st.values()),
         F["figure1"]["caption"], F["table2"]["caption"], F["table1"]["caption"], *(c for r in F["table1"]["rows"] for c in r),
         *(v for k in ("figure2", "figure3", "figure4", "figure5") for v in F[k].values() if isinstance(v, str)),
         *F["figure5"]["a_note"], *F["figure5"]["band"], *F["figure4"]["labels"].values()]
for txt in PROSE:
    rest = re.sub(r"\{[A-Za-z0-9_]+\}", "", txt)
    for pat in ALLOWED:
        rest = re.sub(pat, "", rest)
    left = re.findall(r"\S*\d\S*", rest)
    if left:
        fails.append(f"typed number(s) {left} in: {txt[:70]}")

# 4. Player clips
from make_players import TOL_LU, decode, figure4_takes, lufs, page_takes, true_peak_dbtp  # noqa: E402

wanted = set(page_takes(S, T))
if wanted != set(P["clips"]):
    fails.append(f"player clips don't match the takes the page plays: missing {sorted(wanted - set(P['clips']))}, "
                 f"extra {sorted(set(P['clips']) - wanted)}")
extra = sorted(p.stem for p in (ROOT / "audio").glob("*.mp3") if p.stem not in wanted)
if extra:
    fails.append(f"audio/ holds clips the page doesn't play: {extra}")
levels = []
for n, c in P["clips"].items():
    path = ROOT / c["file"]
    if not path.exists():
        fails.append(f"{n}: {c['file']} missing")
        continue
    x = decode(path)
    lv, tp = lufs(x), true_peak_dbtp(x)
    levels.append(lv)
    if abs(lv - P["target_lufs"]) > TOL_LU:
        fails.append(f"{n}: {lv:.2f} LUFS, outside {TOL_LU} LU of {P['target_lufs']}")
    if tp > P["true_peak_max_dbtp"]:
        fails.append(f"{n}: true peak {tp:.2f} dBTP")
    g = G["clips"].get(n)
    if not g or not (ROOT / g["file"]).exists():
        fails.append(f"{n}: no spectrogram")
    elif abs(g["duration_s"] - c["duration_s"]) > 0.002:
        fails.append(f"{n}: spectrogram is {g['duration_s']} s, clip {c['duration_s']} s")
if levels:
    notes.append(f"player clips: {len(levels)}, measured again at {min(levels):.2f} to {max(levels):.2f} LUFS")
from copy_data import TWINS  # noqa: E402
for name, var in TWINS.items():
    js = D / f"{name}.js"
    body = js.read_text().strip() if js.exists() else ""
    prefix = f"window.{var} = "
    if not body.startswith(prefix) or json.loads(body[len(prefix):].rstrip(";")) != json.loads((D / f"{name}.json").read_text()):
        fails.append(f"data/{name}.js doesn't match data/{name}.json: run tools/copy_data.py")

# 5. Data identical to the study's results
if len(sys.argv) > 1:
    study = Path(sys.argv[1]).expanduser()
    same = True
    for f in ("summary.json", "sibilants.json", "measures.json", "artifacts.json", "voice_quality.json"):
        if (study / "results" / f).read_bytes() != (D / f).read_bytes():
            fails.append(f"data/{f} differs from {study / 'results' / f}")
            same = False
    if same:
        notes.append("data/ results byte-identical to the study's")

# 6. Cued players cut the way an editor would, each holding its event
import numpy as np  # noqa: E402
from make_players import PHRASE_PAUSE_S, QUIET_DB, SO_SPAN_S, SR, Loudness, pauses, smooth_db  # noqa: E402

SAFARI_LATE_S = 0.012
A = json.loads((D / "artifacts.json").read_text())
cuts = P.get("cuts", {})
if not P.get("align_level") or any("first_sample_s" not in c for c in P["clips"].values()):
    fails.append("players.json: no align_level or first_sample_s, so Safari can't be lined up")
want = {"so": {n: ([M[n]["speech_start_s"], M[n]["speech_start_s"] + SO_SPAN_S], None) for n in figure4_takes(S)}}
if list(cuts.get("so", {})) != figure4_takes(S):
    fails.append(f"cut so: takes {list(cuts.get('so', {}))}, expected {figure4_takes(S)}")
if [p_["take"] for p_ in F4["panels"]] != figure4_takes(S):
    fails.append("figure4.json panels aren't the paper's Figure 4 voices")
for p_ in F4["panels"]:
    if not (ROOT / p_["file"]).exists():
        fails.append(f"figure 4: {p_['file']} missing")
for l_ in T["links"]:
    if not l_["href"].startswith("http") and not (ROOT / l_["href"]).exists():
        fails.append(f"link {l_['label']}: {l_['href']} isn't in this folder")
how = {"start or end": 0, "inaudible": 0, "word rising out of a breath": 0, "dip before the next sound": 0, "fade on a steady bed": 0}
for key, takes in want.items():
    for n, (span, end_s) in takes.items():
        c = cuts.get(key, {}).get(n)
        if not c or len(c) < 5 or n not in P["clips"]:
            fails.append(f"cut {key}: no full cut for {n}")
            continue
        x = decode(ROOT / P["clips"][n]["file"])
        L, dur = Loudness(x), len(x) / SR
        ps = pauses(x)
        bed = np.concatenate([L.db[L.i(a):L.i(b)] for a, b in ps] or [L.db])
        bed = bed[bed > L.peak - 90]   # leave out digital silence
        line = max(L.peak - QUIET_DB, (np.percentile(bed, 10) if len(bed) else -1e9) + 4)
        span = [dur - end_s, dur] if end_s is not None else span
        if not (c[0] <= span[0] and c[1] >= span[1]):
            fails.append(f"cut {key} {n}: {c[:2]} doesn't hold {span}")
        if key == "phrase" and not span[0] - 0.3 <= c[0] <= span[0] + 0.05:
            # A take with no dip before its phrase starts at the phrase pause before it.
            no_dip = not any(span[0] - 0.15 <= q[1] <= span[0] + 0.05 for q in ps)
            if no_dip:
                notes.append(f"cut phrase {n}: no dip before its window at {span[0]} s, so it starts at the phrase pause before it ({c[0]} s)")
            else:
                fails.append(f"cut phrase {n}: starts at {c[0]} s, not at its first word near {span[0]} s")
        clicks = [k["t_s"] for k in A.get(n, {}).get("clicks", [])]
        for t, fade, side in ((c[0], (c[0], c[0] + c[3]), "in"), (c[1], (c[1] - c[4], c[1]), "out")):
            if t <= 0 or t >= dur:
                how["start or end"] += 1
                continue
            f0, f1 = L.i(fade[0]), max(L.i(fade[1]), L.i(fade[0]) + 1)
            seg_a, seg_f = L.db[f0:f1], L.flat[f0:f1]
            where = [q for q in ps if q[0] - 0.005 <= t <= q[1] + 0.005]
            if side == "out":
                where = [q for q in where if q[1] - q[0] >= PHRASE_PAUSE_S]
            if not where or seg_f.max() > L.flat.max() - 30:
                fails.append(f"cut {key} {n}: {side} {t} s is not in a {'phrase ' if side == 'out' else ''}pause")
                continue
            near = L.flat[L.i(t - 0.04):L.i(t + 0.04)].min()
            kind = None
            if seg_a.max() <= line:
                kind = "inaudible"
            elif side == "in" and c[3] <= 0.004 and L.low[f1:f1 + L.i(0.01)].max() >= L.low[f0:f1].max() + 6:
                kind = "word rising out of a breath"
            elif side == "out" and c[4] <= 0.012 and seg_f.min() <= near + 3 \
                    and L.db[max(0, f0 - L.i(0.01)):f0].max() <= seg_a.max() + 3 \
                    and max(L.db[f1:f1 + L.i(0.04)].max() - seg_a.max(), L.hf[f1:f1 + L.i(0.04)].max() - L.hf[f0:f1].max()) >= 6:
                kind = "dip before the next sound"
            if not kind and side == "out":
                q = where[0]
                lev = smooth_db(L.db[L.i(q[0]):L.i(q[1])], L.i(0.01))
                top = smooth_db(L.hf[L.i(q[0]):L.i(q[1])], L.i(0.01))
                o = f0 - L.i(q[0])
                if lev[o:o + (f1 - f0)].max() <= lev.min() + 5 and top[o:o + (f1 - f0)].max() <= top.min() + 5:
                    kind = "fade on a steady bed"
            if kind:
                how[kind] += 1
            else:
                fails.append(f"cut {key} {n}: {side} {t} s fades over sound at {seg_a.max() - L.peak:.1f} dB A")
            edge = (fade[0] - SAFARI_LATE_S - 0.003, fade[1]) if side == "in" else (fade[0] - SAFARI_LATE_S, fade[1] + 0.003)
            for k in clicks:
                if edge[0] <= k <= edge[1]:
                    fails.append(f"cut {key} {n}: click at {k} s sits at the {side}-point {t} s")
notes.append("excerpt edit points: " + ", ".join(f"{v} {k}" for k, v in how.items()))

# 7. The October page untouched
if OCTOBER_REPO.exists():
    head = subprocess.run(["git", "-C", str(OCTOBER_REPO), "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(OCTOBER_REPO), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    if head != OCTOBER_HEAD or dirty:
        fails.append(f"voice-clone-eval: last commit {head}, {'changes: ' + dirty if dirty else 'clean'}")
    else:
        notes.append(f"voice-clone-eval clean at {head}")

for n in notes:
    print("ok   ", n)
for f in fails:
    print("FAIL ", f)
print("OK" if not fails else f"{len(fails)} problem(s)")
sys.exit(1 if fails else 0)
