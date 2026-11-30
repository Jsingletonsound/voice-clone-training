"""Player copies for the page, made the same way as the October page's.

    python3 tools/make_players.py <study folder>
    python3 tools/make_players.py <study folder> best    # copies for these models' takes only

With model names after the study folder, it makes and checks only those takes' copies and leaves
data/players.json alone (the edit points need every take, so they wait for a full run).

Every take the page plays (page_takes, chosen the way assets/js/app.js chooses them), found through <study folder>/code/manifest.json, is set to
-22 LUFS integrated with its true peak at or below -1 dBTP (4x oversampled), then encoded as
192 kbps MP3 into audio/<take>.mp3. A source that is already a 192 kbps, 48 kHz mono MP3 within 0.5 LU of -22 LUFS
and at or below -1 dBTP (my reads and the October takes, which are the October page's own player
clips) is copied as it is, so it isn't encoded one more time. Nothing is limited: a take that
can't reach -22 LUFS under -1 dBTP stops the script. The source files are only read, never
changed. Each clip is decoded again and measured; every clip must land within 0.5 LU of -22 LUFS.

Writes data/players.json (and data/players.js): each clip's file, length, loudness and true peak,
plus its speech start from <study folder>/results/measures.json (the A/B switch aligns on it) and
the time of its first sample above ALIGN_LEVEL on this decode. Safari decodes these MP3s 12 ms later
than ffmpeg and Chrome do; the page finds that sample in its own decode and shifts by the difference,
so every edit point lands on the same audio in every browser.

It also sets the edit points for the player that plays part of a take (the "So" of line 3 under
Figure 4), cut the way an editor would, so no word is cut off or cut short.
- Where an excerpt starts and ends: a pause is a stretch at least PAUSE_DB under the take's loudest
  10 ms, and a phrase ends at a pause of at least PHRASE_PAUSE_S (the file's start and end count).
  An excerpt runs from the phrase pause before its event to the first phrase pause after it. (With
  first_word, it starts instead in the dip where its first word starts, or at the phrase pause before
  it when there's no dip.)
- Where in that pause: on the stretch that can't be heard (A-weighted, QUIET_DB under the take's
  loudest 10 ms, or within FLOOR_MARGIN_DB of its own noise floor where that is higher), keeping up to HANDLE_IN_S of it before the first word and HANDLE_OUT_S after the
  last, at most half of it. A pause that holds a breath is cut before the breath when there's a
  quiet gap before it; otherwise the breath stays in and the cut goes after it. When a word follows
  straight on from a breath with no quiet gap at all, the cut is at the quietest point between
  them: the last moment at the bottom of the dip, with a TIGHT_FADE_S fade-in. A steady low bed
  that runs into the next word, with nothing quieter to cut in, is faded out over LONG_FADE_S once
  it has settled. Cuts stay CLICK_CLEAR_S clear of any click clone_artifacts.py found. An excerpt
  that runs to the end of the file plays a little past it.
These go in data/players.json under "cuts": [in, out, first word, fade-in, fade-out] in seconds
per take, on the clip's own timeline, keyed by the player ("so"), in the order the page shows them.
They read data/summary.json, data/measures.json and data/artifacts.json, so run tools/copy_data.py
first.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import bilinear, butter, lfilter, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from copy_data import local_path, write_twins  # noqa: E402

SR = 48000
TARGET_LUFS, TP_MAX, TOL_LU = -22.0, -1.0, 0.5

# Edit points
ENV_WIN_S, ENV_HOP_S = 0.010, 0.002
PAUSE_DB = 35.0              # a pause: at least this far under the take's loudest 10 ms
MIN_PAUSE_S = 0.03
PHRASE_PAUSE_S = 0.12
QUIET_DB = 50.0              # inaudible: A-weighted, at least this far under the take's loudest 10 ms
FLOOR_MARGIN_DB = 4.0        # ...or within this of the take's own noise floor, where that is higher
DIGITAL_SILENCE_DB = 90.0     # frames this far under the peak are digital silence, not a floor
MIN_QUIET_S = 0.06           # a quiet stretch long enough for a proper handle
HANDLE_IN_S, HANDLE_OUT_S = 0.2, 0.15
VALLEY_S = 0.08              # no quiet run next to the word: cut at the quietest point this close to it
NEXT_WORD_CLEAR_S = 0.03     # an out-point found by level stays this far ahead of the next sound
BREATH_RISE_DB, BREATH_RISE_S = 8.0, 0.02   # a breath starting: 3-11 kHz up this much, for this long
SETTLED_DB = 3.0             # a release has settled within this of the pause's lowest level
SETTLED_GAP_S = 0.01         # ...allowing blips this short above it
NEXT_RISE_CLEAR_S = 0.01     # a slow fade-out ends this far ahead of the next word's first rise
VOICE_RISE_DB = 6.0          # a word's voicing starting: under 500 Hz, up this much from the dip
VALLEY_DB = 3.0              # the bottom of a dip: within this of its lowest level
FADE_IN_S, FADE_OUT_S = 0.008, 0.012   # the page's usual fades (assets/js/app.js, Engine.voice)
TIGHT_FADE_S = 0.003         # fade-in where a word rises straight out of a breath
LONG_FADE_S = 0.08           # fade-out over a steady low bed that runs into the next word
MIN_LONG_FADE_S = 0.02       # ...when there's at least this much settled room for it
RISE_WITHIN_S, RISE_DB = 0.04, 6.0   # without that room, a short fade ends where the next word rises this soon
SO_SPAN_S = 0.42               # the S of "So" and the start of its vowel, as Figure 4 shows them
WORD_DB = 30.0               # a word: within this of the take's loudest 10 ms (A-weighted)
CLICK_CLEAR_S = 0.018        # more than the 12 ms later Safari decodes these MP3s
MIN_FADE_ROOM_S = 0.015      # shortest quiet stretch an in-point can use
MIN_OUT_QUIET_S = 0.03       # first quiet stretch after the last word that an out-point can use
PHRASE_ONSET_S = (0.15, 0.05)  # the phrase's first word starts within this of its hand-set window
WINDOW_SLACK_S = 0.03        # hand-set window edges can sit a few ms inside the sound
FILE_END_PAST_S = 0.05       # some browsers decode MP3s a few ms late
ALIGN_LEVEL = 0.002          # first sample this loud: the page lines each browser's decode up on it

def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def decode(path):
    with tempfile.TemporaryDirectory() as d:
        w = Path(d) / "x.wav"
        ffmpeg("-i", path, "-ac", 1, "-ar", SR, "-c:a", "pcm_f32le", w)
        x, _ = sf.read(str(w))
    return x.astype(np.float64)


def lufs(x):
    return pyln.Meter(SR).integrated_loudness(x)


def true_peak_dbtp(x):
    return 20 * np.log10(max(np.abs(resample_poly(x, 4, 1)).max(), 1e-12))


def stream_info(path):
    """Codec, sample rate, channels and bit rate of the first audio stream (from ffmpeg's banner)."""
    err = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Audio: (\w+).*?, (\d+) Hz, (\w+),.*?(\d+) kb/s", err)
    return (m.group(1), int(m.group(2)), m.group(3), int(m.group(4))) if m else None


def envelope_db(x):
    """Level in dB of a 10 ms window centred every 2 ms."""
    hop, win = int(ENV_HOP_S * SR), int(ENV_WIN_S * SR)
    c = np.cumsum(np.r_[0.0, np.pad(x, (win // 2, win // 2)) ** 2])
    i = np.arange(len(x) // hop) * hop
    return 10 * np.log10((c[i + win] - c[i]) / win + 1e-14)


def pauses(x):
    """[start, end] in seconds of every stretch at least PAUSE_DB under the take's loudest 10 ms."""
    e = envelope_db(x)
    quiet = np.r_[False, e < e.max() - PAUSE_DB, False]
    edges = np.flatnonzero(np.diff(quiet.astype(int)))
    dur = len(x) / SR
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        a_s, b_s = a * ENV_HOP_S, min(b * ENV_HOP_S, dur)
        if b == len(e):
            b_s = dur
        if b_s - a_s >= MIN_PAUSE_S or a == 0 or b == len(e):
            out.append((round(a_s, 3), round(b_s, 3)))
    return out


def a_weighted(x):
    """x through the IEC 61672 A-weighting curve."""
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    num = [(2 * np.pi * f4) ** 2 * 10 ** (1.9997 / 20), 0, 0, 0, 0]
    den = np.polymul([1, 4 * np.pi * f4, (2 * np.pi * f4) ** 2], [1, 4 * np.pi * f1, (2 * np.pi * f1) ** 2])
    den = np.polymul(np.polymul(den, [1, 2 * np.pi * f3]), [1, 2 * np.pi * f2])
    return lfilter(*bilinear(num, den, SR), x)


class Loudness:
    """Level of a 5 ms window every 1 ms: A-weighted (what can be heard) and flat (to find the
    boundary between a word and a breath, which A-weighting would pull into the word's low end),
    plus the 3-11 kHz band over 10 ms, where a breath shows as it starts, and the band under 500 Hz
    over 5 ms, where a word's voicing shows as it starts."""
    HOP = 0.001

    def __init__(self, x):
        i = np.arange(int(len(x) / SR / self.HOP)) * int(self.HOP * SR) + SR // 100

        def rms(sig, w):
            c = np.cumsum(np.r_[0.0, np.pad(sig, (SR // 100, SR // 100)) ** 2])
            return 10 * np.log10((c[i + w // 2] - c[i - w // 2]) / w + 1e-14)
        xa = a_weighted(x)
        self.db, self.peak = rms(xa, SR // 200), rms(xa, SR // 100).max()
        self.flat = rms(x, SR // 200)
        self.hf = rms(sosfilt(butter(4, [3000, 11000], "bandpass", fs=SR, output="sos"), x), SR // 100)
        self.low = rms(sosfilt(butter(4, 500, "lowpass", fs=SR, output="sos"), x), SR // 200)

    def i(self, t):
        return int(np.clip(round(t / self.HOP), 0, len(self.db)))

    def set_floor(self, ps):
        """The take's noise floor: the 10th percentile of its pauses, leaving out digital silence.
        A breath is a passing sound above it; the floor is what the pauses settle back to."""
        frames = np.concatenate([self.db[self.i(a):self.i(b)] for a, b in ps] or [self.db])
        frames = frames[frames > self.peak - DIGITAL_SILENCE_DB]
        self.floor = np.percentile(frames, 10) if len(frames) else self.peak - 1e9

    def quiet(self, a=None, b=None):
        """Frames that can't be heard: under QUIET_DB, or at the take's own floor where it's higher."""
        return self.db <= max(self.peak - QUIET_DB, self.floor + FLOOR_MARGIN_DB)


def quiet_runs(q, i0, i1, min_s=None):
    """[start, end) frame runs of q inside [i0, i1), at least min_s (MIN_QUIET_S) long."""
    m = np.r_[False, q[i0:i1], False]
    edges = np.flatnonzero(np.diff(m.astype(int)))
    n = int(round((MIN_QUIET_S if min_s is None else min_s) / Loudness.HOP))
    return [(i0 + s, i0 + t) for s, t in zip(edges[::2], edges[1::2]) if t - s >= n]


def cut_in(p, L, clicks):
    """In-point in pause p, before the next word: the file's start if nothing sounds before it.

    It goes in the last quiet stretch long enough for a handle, so a soft sound just before the
    word (an inhale, a lip) stays with the word. If a click sits between that stretch and the word,
    it goes after the click instead, when there's room for the fade; otherwise the click stays in.
    """
    a, b = p
    i0, i1 = L.i(a), L.i(b)
    q = L.quiet(a, b)
    zones = [(L.i(c - 0.003), L.i(c + CLICK_CLEAR_S)) for c in clicks if a - CLICK_CLEAR_S <= c < b]
    for z0, z1 in zones:
        q[z0:z1] = False
    runs = quiet_runs(q, i0, i1, MIN_FADE_ROOM_S)
    pick = lambda rs: ([r for r in rs if r[1] - r[0] >= MIN_QUIET_S / L.HOP] or rs)[-1]
    after_click = [r for r in runs if zones and r[0] >= max(z1 for _, z1 in zones)]
    if runs:
        s, t = pick(after_click or runs)
        if s == 0:
            return 0.0, FADE_IN_S
        return round((t - min(HANDLE_IN_S / L.HOP, (t - s) / 2)) * L.HOP, 3), FADE_IN_S
    # The word follows straight on from another sound (a breath, say): find the last moment at the
    # bottom of the dip between them, as the word rises out of it, and start there with a short
    # fade, so almost none of the breath plays before the word.
    lo = max([i0, i1 - int(VALLEY_S / L.HOP)] + [z1 for _, z1 in zones])
    if i1 <= lo:
        return round(max(0.0, b - TIGHT_FADE_S), 3), TIGHT_FADE_S
    seg = L.flat[lo:i1]
    k = lo + int(np.flatnonzero(seg <= seg.min() + VALLEY_DB)[-1])
    # The word's voicing can start under the breath's tail, before the overall level turns up:
    # start no later than the first rise below 500 Hz.
    low = L.low[lo:min(i1 + int(0.05 / L.HOP), len(L.low))]
    m = int(np.argmin(low[:k - lo + 1]))
    hold, grow = int(0.01 / L.HOP), int(0.025 / L.HOP)
    for j in range(m, len(low) - hold):
        # a rise that holds and keeps growing into the word, not a wobble in the breath
        if low[j:j + hold].min() >= low[m] + VOICE_RISE_DB and low[j:j + grow].max() >= low[m] + 2.5 * VOICE_RISE_DB:
            k = min(k, lo + j)
            break
    return round(max(0.0, k * L.HOP - TIGHT_FADE_S), 3), TIGHT_FADE_S


def cut_out(p, L, clicks, dur):
    """Out-point in pause p, after the last word: past the file's end if p closes the file."""
    a, b = p
    if b >= dur - ENV_HOP_S:
        return round(dur + FILE_END_PAST_S, 3), FADE_OUT_S
    i0, i1 = L.i(a), L.i(b)
    q = L.quiet(a, b)
    for c in clicks:
        q[L.i(c - CLICK_CLEAR_S):L.i(c + 0.003)] = False
    runs = quiet_runs(q, i0, i1, MIN_OUT_QUIET_S)
    if runs:
        s, t = runs[0]
        return round((s + min(HANDLE_OUT_S / L.HOP, (t - s) / 2)) * L.HOP, 3), FADE_OUT_S
    # Nothing in the pause gets under the line. Either a breath starts after the word has ended (its
    # noise rises in the 3-11 kHz band, after a dip): fade out over its first moment. Or the word's
    # release, or a breath that overlaps its end, fades toward the next word: cut once it has
    # settled to the pause's lowest level.
    hi = min([i1 - int(NEXT_WORD_CLEAR_S / L.HOP)] + [L.i(c - CLICK_CLEAR_S) for c in clicks if a <= c < b])
    if hi <= i0:
        return round(a + FADE_OUT_S, 3), FADE_OUT_S
    hf = smooth_db(L.hf[i0:hi], int(0.01 / L.HOP))
    n_up = int(BREATH_RISE_S / L.HOP)
    lev = smooth_db(L.db[i0:hi], int(0.01 / L.HOP))
    k = 0
    for j in range(1, len(hf) - n_up):
        if hf[j] < hf[k]:
            k = j
        elif hf[j:j + n_up].min() >= hf[k] + BREATH_RISE_DB:
            last = k + int(np.flatnonzero(hf[k:j + 1] <= hf[k] + VALLEY_DB)[-1])
            # Only where the word has ended: the fade sits in a dip between the word and the breath,
            # not on the word's last sound running into it. Otherwise the breath stays in.
            f0, f1 = i0 + last, i0 + last + int(FADE_OUT_S / L.HOP)
            near = L.flat[max(0, f1 - int(0.04 / L.HOP)):f1 + int(0.04 / L.HOP)].min()
            if L.flat[f0:f1].min() <= near + VALLEY_DB:
                return round(f1 * L.HOP, 3), FADE_OUT_S
            break
    # Settled: what's left is a steady low bed running into the next word, with nothing quieter to
    # cut in. Find where the release has died down to the bottom of the pause (A-weighted and in
    # 3-11 kHz, so a fricative's tail counts) and where the next word starts to rise out of it, and
    # fade out slowly across that stretch, the way room tone is faded.
    lev = smooth_db(L.db[i0:hi], int(0.01 / L.HOP))
    top = smooth_db(L.hf[i0:hi], int(0.01 / L.HOP))
    bottom = (lev <= lev.min() + SETTLED_DB) & (top <= top.min() + SETTLED_DB)
    if not bottom.any():
        return round(a + FADE_OUT_S, 3), FADE_OUT_S
    s0 = int(np.argmax(bottom))
    s1 = s0
    gap = int(SETTLED_GAP_S / L.HOP)
    while s1 + 1 < len(bottom) and bottom[s1 + 1:s1 + 1 + gap].any():
        s1 += 1 + int(np.argmax(bottom[s1 + 1:s1 + 1 + gap]))
    s1 -= int(NEXT_RISE_CLEAR_S / L.HOP)   # end clear of the next word's first rise
    room = max(s1 - s0, int(FADE_OUT_S / L.HOP))
    fade = min(int(LONG_FADE_S / L.HOP), room)
    out = s0 + max(fade, min(int(HANDLE_OUT_S / L.HOP), room // 2))
    if fade < int(MIN_LONG_FADE_S / L.HOP):   # too little settled room for a slow fade: the usual one, at its end,
        fade, out = int(FADE_OUT_S / L.HOP), s0 + room
        out = dip_before_next(L, i0 + out, i1, fade) - i0
    return round((i0 + out) * L.HOP, 3), round(fade * L.HOP, 3)


def dip_before_next(L, j, end, fade):
    """Move a short fade-out that ends at j on toward the next word, to the first point where it
    ends in the dip right before that word: the fade at the bottom of the dip, nothing louder just
    before it, and the word rising RISE_DB within RISE_WITHIN_S after it (A-weighted or in 3-11 kHz).
    A bed under the fade then runs straight into the word instead of stopping short of it."""
    w, back = int(RISE_WITHIN_S / L.HOP), int(0.01 / L.HOP)
    for k in range(j, end - back):
        f0 = k - fade
        rise = max(L.db[k:k + w].max() - L.db[f0:k].max(), L.hf[k:k + w].max() - L.hf[f0:k].max())
        if rise >= RISE_DB and L.flat[f0:k].min() <= L.flat[max(0, k - w):k + w].min() + VALLEY_DB \
                and L.db[max(0, f0 - back):f0].max() <= L.db[f0:k].max() + VALLEY_DB:
            return k
    return j


def smooth_db(db, n):
    """Moving average of a level trace, taken on power (the ends average fewer frames, not zeros)."""
    if n <= 1 or len(db) < 2:
        return db
    k = np.ones(min(n, len(db)))
    return 10 * np.log10(np.convolve(10 ** (db / 10), k, "same") / np.convolve(np.ones(len(db)), k, "same"))


def word_start(L, t_in):
    """Where the excerpt's first word starts: the first moment after the in-point within WORD_DB
    of the take's loudest 10 ms, so a lip noise, a click or a breath before it doesn't count."""
    loud = np.flatnonzero(L.db[L.i(t_in):] > L.peak - WORD_DB)
    return round(t_in + (loud[0] * L.HOP if len(loud) else 0.0), 3)


def excerpt(name, x, event, clicks, first_word=False):
    """[in, out, first word, fade-in, fade-out] for the stretch of take x that holds `event`."""
    dur = len(x) / SR
    L = Loudness(x)
    ps = pauses(x)
    L.set_floor(ps)
    phrase = [p for p in ps if p[1] - p[0] >= PHRASE_PAUSE_S or p[0] == 0 or p[1] >= dur - ENV_HOP_S]
    near = [p for p in ps if event[0] - PHRASE_ONSET_S[0] <= p[1] <= event[0] + PHRASE_ONSET_S[1]] if first_word else []
    if near:
        # The dip that ends where the phrase's first word starts, nearest the hand-set window start.
        before = min(near, key=lambda p: abs(p[1] - event[0]))
    else:
        if first_word:
            print(f"{name}: no dip within {PHRASE_ONSET_S} s of the phrase window start {event[0]} s; "
                  f"the excerpt starts at the phrase pause before it")
        cands = [p for p in phrase if p[1] <= event[0]]
        before = cands[-1] if cands else None
    slack = WINDOW_SLACK_S if first_word else 0.0
    after = next((p for p in phrase if p[0] >= event[1] - slack), None)
    t_in, f_in = cut_in(before, L, clicks) if before else (0.0, FADE_IN_S)
    t_out, f_out = cut_out(after, L, clicks, dur) if after else (round(dur + FILE_END_PAST_S, 3), FADE_OUT_S)
    return [t_in, t_out, word_start(L, t_in), f_in, f_out]


def main_take(S, L, m, setting=None):
    """The take that stands for model m on line L at Clone strength 0%: its first "main" take, or on a
    line with several, the one at the given setting (as assets/js/app.js picks it)."""
    by = {t["name"]: t for t in S["takes"]}
    names = S["main"].get(L, {}).get(m, [])
    return next((n for n in names if setting and by.get(n, {}).get("setting") == setting), names[0] if names else None)


def figure4_takes(S):
    """The voices in the paper's Figure 4: my line 3 read, each model at 0% and Best at 100%."""
    cs100 = next(p["cs100"] for p in S["clone_strength_paired"]["pairs"] if p["line"] == "L3")
    return ["L3_me", *(main_take(S, "L3", m) for m in S["design"]["models"]), cs100]


def page_takes(S, T):
    """Every take the page plays, chosen the way assets/js/app.js chooses them: my reads; on each line,
    each model's take at Clone strength 0% (at text.json's listen_setting for that line, if any);
    both takes of each Clone strength pair; and the Figure 4 voices."""
    pick = T.get("listen_setting", {})
    names = [f"{L}_me" for L in S["reads"]]
    names += [main_take(S, L, m, pick.get(L)) for L in S["reads"] for m in S["design"]["models"]]
    names += [p[k] for p in S["clone_strength_paired"]["pairs"] for k in ("cs0", "cs100")]
    names += figure4_takes(S)
    return list(dict.fromkeys(n for n in names if n))


def edit_points(decoded):
    """Excerpts for every player that plays part of a take: the Figure 4 player plays each voice's
    "So", from the phrase pause before its S to the first phrase pause after the SO_SPAN_S that
    Figure 4 shows."""
    S = json.loads((ROOT / "data" / "summary.json").read_text())
    M = json.loads((ROOT / "data" / "measures.json").read_text())
    A = json.loads((ROOT / "data" / "artifacts.json").read_text())
    clicks = {n: [c["t_s"] for c in A.get(n, {}).get("clicks", [])] for n in decoded}
    cuts = {"rule": {"pause_db_under_peak": PAUSE_DB, "phrase_pause_s": PHRASE_PAUSE_S,
                     "quiet_db_under_peak_a_weighted": QUIET_DB, "handle_in_s": HANDLE_IN_S,
                     "handle_out_s": HANDLE_OUT_S, "click_clear_s": CLICK_CLEAR_S,
                     "file_end_past_s": FILE_END_PAST_S, "so_span_s": SO_SPAN_S,
                     "fields": ["in_s", "out_s", "first_word_s", "fade_in_s", "fade_out_s"]}}
    cuts["so"] = {}
    for n in figure4_takes(S):
        s0 = M[n]["speech_start_s"]
        cuts["so"][n] = excerpt(n, decoded[n], [s0, s0 + SO_SPAN_S], clicks[n])
    return cuts


def main():
    study = Path(sys.argv[1]).expanduser().resolve()
    only = set(sys.argv[2:])
    manifest = json.loads((study / "code" / "manifest.json").read_text())
    measures = json.loads((study / "results" / "measures.json").read_text())
    wanted = set(page_takes(json.loads((ROOT / "data" / "summary.json").read_text()),
                            json.loads((ROOT / "data" / "text.json").read_text())))
    out_dir = ROOT / "audio"
    out_dir.mkdir(exist_ok=True)
    clips, decoded = {}, {}
    for m in manifest:
        if m["name"] not in wanted or (only and m["model"] not in only):
            continue
        name = m["name"]
        src = (study / "code" / local_path(m["path"])).resolve()
        x = decode(src)
        out = out_dir / f"{name}.mp3"
        if (stream_info(src) == ("mp3", SR, "mono", 192) and abs(lufs(x) - TARGET_LUFS) <= TOL_LU
                and true_peak_dbtp(x) <= TP_MAX):
            ffmpeg("-i", src, "-map", "0:a", "-c:a", "copy", "-map_metadata", "-1", out)
            how = "copied"
        else:
            y = x * 10 ** ((TARGET_LUFS - lufs(x)) / 20)
            tp = true_peak_dbtp(y)
            if tp > TP_MAX:
                sys.exit(f"{name}: true peak {tp:.2f} dBTP at {TARGET_LUFS} LUFS is over {TP_MAX} dBTP. "
                         f"Not limiting it: lower TARGET_LUFS for every clip instead.")
            with tempfile.TemporaryDirectory() as d:
                w = Path(d) / "y.wav"
                sf.write(str(w), y, SR, subtype="FLOAT")
                ffmpeg("-i", w, "-c:a", "libmp3lame", "-b:a", "192k", "-ar", SR, out)
            how = "encoded"
        z = decode(out)
        decoded[name] = z
        clip = {"file": f"audio/{name}.mp3", "model": m["model"], "line": m["line"], "made_by": how,
                "duration_s": round(len(z) / SR, 3),
                "speech_start_s": measures[name]["speech_start_s"],
                "first_sample_s": round(int(np.argmax(np.abs(z) >= ALIGN_LEVEL)) / SR, 5),
                "lufs": round(lufs(z), 2), "true_peak_dbtp": round(true_peak_dbtp(z), 2)}
        if clip["true_peak_dbtp"] > TP_MAX:
            sys.exit(f"{name}: the encoded clip peaks at {clip['true_peak_dbtp']} dBTP")
        if abs(clip["lufs"] - TARGET_LUFS) > TOL_LU:
            sys.exit(f"{name}: the encoded clip is {clip['lufs']} LUFS, outside {TOL_LU} LU of {TARGET_LUFS}")
        clips[name] = clip
        print(f"{name:28s} {how:8s} {clip['lufs']:7.2f} LUFS  {clip['true_peak_dbtp']:6.2f} dBTP  {clip['duration_s']:.2f} s")
    if not clips:
        sys.exit(f"no takes the page plays have model {', '.join(sorted(only))}")
    missing = wanted - set(clips) if not only else set()
    if missing:
        sys.exit(f"not in the manifest: {', '.join(sorted(missing))}")
    vals = [c["lufs"] for c in clips.values()]
    if only:
        print(f"{len(clips)} clips for {', '.join(sorted(only))}, loudness spread {max(vals) - min(vals):.2f} LU; "
              f"data/players.json not changed")
        return
    cuts = edit_points(decoded)
    players = {"target_lufs": TARGET_LUFS, "true_peak_max_dbtp": TP_MAX, "bitrate": "192 kbps MP3",
               "spread_lu": round(max(vals) - min(vals), 2), "align_level": ALIGN_LEVEL,
               "clips": clips, "cuts": cuts}
    (ROOT / "data" / "players.json").write_text(json.dumps(players, indent=1) + "\n")
    write_twins()
    print(f"{len(clips)} clips, loudness spread {players['spread_lu']} LU")
    for k, v in cuts.items():
        if k != "rule":
            print(f"cuts {k:9s}", "  ".join(f"{n} {c[0]:.3f}-{c[1]:.3f} (word {c[2]:.3f}, fades {c[3]}/{c[4]})" for n, c in v.items()))


if __name__ == "__main__":
    main()
