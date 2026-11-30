"""Spectrograms for the page's players: one PNG per player clip.

    python3 tools/make_spectrograms.py              # every clip in audio/
    python3 tools/make_spectrograms.py best_        # only clips whose name starts with these

Each picture is drawn from the player copy itself (audio/<take>.mp3, made by make_players.py), so
it shows exactly what plays. Every clip gets the same scale, so they compare honestly:
- Frequency: 0 to F_MAX_HZ on a linear axis, top of the picture is F_MAX_HZ. Each pixel row is the
  mean power of the FFT bins inside it.
- Time: the whole clip across WIDTH pixels; column i is centred at (i + 0.5) / WIDTH of the clip,
  so a playhead at x = t / duration of the width sits on the audio playing at t.
- Level: WIN_S Hann window, dB against full scale (a full-scale sine reads 0 dB), DB_FLOOR to DB_TOP
  in the same colormap for every clip. The player copies are all at -22 LUFS, so the same colour
  means the same level in every picture. Levels past either end take the end colour.
- A thin dashed line at 3 kHz and at 4 kHz marks the band the main finding is about.
Writes spectrograms/<take>.png (8-bit paletted) and data/spectrograms.json: the rule, plus each
clip's file and length (and refreshes the data/*.js twins).
"""
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from copy_data import write_twins  # noqa: E402
from make_players import SR, decode  # noqa: E402

F_MAX_HZ = 12000
WIDTH, HEIGHT = 1440, 360
WIN_S, N_FFT = 0.020, 4096
DB_FLOOR, DB_TOP = -95.0, -15.0
BAND_HZ = (3000, 4000)
BAND_LINE_PX, BAND_DASH_PX = 2, (10, 6)
BAND_RGB = (236, 236, 244)
# magma, 17 evenly spaced stops (matplotlib), interpolated to the 255 level colours
MAGMA = [(0, 0, 4), (10, 8, 34), (29, 17, 71), (54, 16, 107), (81, 18, 124), (106, 28, 129), (131, 38, 129),
         (156, 46, 127), (183, 55, 121), (208, 65, 111), (231, 82, 99), (245, 107, 92), (252, 137, 97),
         (254, 167, 114), (254, 196, 136), (253, 226, 163), (252, 253, 191)]
LEVELS = 255  # palette entries 0-254 are levels, 255 is the band line


def palette():
    stops = np.array(MAGMA, float)
    pos = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, LEVELS)
    rgb = np.stack([np.interp(t, pos, stops[:, c]) for c in range(3)], 1)
    return np.vstack([np.round(rgb), BAND_RGB]).astype(np.uint8)


def levels_db(x):
    """dB per pixel: HEIGHT rows from F_MAX_HZ down to 0, WIDTH columns across the clip."""
    win = int(round(WIN_S * SR))
    w = np.hanning(win)
    centre = (np.arange(WIDTH) + 0.5) / WIDTH * len(x)
    starts = np.round(centre).astype(int)  # in the padded signal, a window starting here is centred on centre
    xp = np.pad(x, (win // 2, win - win // 2))
    frames = xp[starts[:, None] + np.arange(win)[None, :]] * w
    power = (np.abs(np.fft.rfft(frames, N_FFT)) / (w.sum() / 2)) ** 2
    df = SR / N_FFT
    edges = np.arange(HEIGHT + 1) * F_MAX_HZ / HEIGHT
    first = np.ceil(edges / df).astype(int)
    rows = np.add.reduceat(power[:, : first[-1]], first[:-1], axis=1) / np.diff(first)
    return 10 * np.log10(rows.T[::-1] + 1e-20)


def picture(x):
    d = levels_db(x)
    idx = np.round((np.clip(d, DB_FLOOR, DB_TOP) - DB_FLOOR) / (DB_TOP - DB_FLOOR) * (LEVELS - 1)).astype(np.uint8)
    on, off = BAND_DASH_PX
    dash = (np.arange(WIDTH) % (on + off)) < on
    for f in BAND_HZ:
        y = int(round(HEIGHT - f / F_MAX_HZ * HEIGHT))
        for r in range(y - BAND_LINE_PX // 2, y - BAND_LINE_PX // 2 + BAND_LINE_PX):
            idx[r, dash] = LEVELS
    return idx


def write_png(path, idx, pal):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    h, w = idx.shape
    raw = np.hstack([np.zeros((h, 1), np.uint8), idx]).tobytes()  # filter byte 0 on every row
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
                     + chunk(b"PLTE", pal.tobytes()) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main():
    prefixes = tuple(sys.argv[1:])
    out_dir = ROOT / "spectrograms"
    out_dir.mkdir(exist_ok=True)
    index_path = ROOT / "data" / "spectrograms.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {"clips": {}}
    index["rule"] = {"f_max_hz": F_MAX_HZ, "frequency_axis": "linear", "width_px": WIDTH, "height_px": HEIGHT,
                     "window_s": WIN_S, "n_fft": N_FFT, "db_floor": DB_FLOOR, "db_top": DB_TOP,
                     "db_reference": "full scale", "colormap": "magma", "band_lines_hz": list(BAND_HZ),
                     "source": "the player copy in audio/"}
    pal = palette()
    clips = sorted(p for p in (ROOT / "audio").glob("*.mp3") if not prefixes or p.stem.startswith(prefixes))
    if not clips:
        sys.exit("no player clips match " + " ".join(prefixes))
    for p in clips:
        x = decode(p)
        out = out_dir / f"{p.stem}.png"
        write_png(out, picture(x), pal)
        index["clips"][p.stem] = {"file": f"spectrograms/{p.stem}.png", "duration_s": round(len(x) / SR, 3)}
        print(f"{p.stem:28s} {len(x) / SR:5.2f} s  {out.stat().st_size // 1024:4d} KB")
    index["clips"] = dict(sorted(index["clips"].items()))
    index_path.write_text(json.dumps(index, indent=1) + "\n")
    write_twins()
    print(f"{len(clips)} spectrograms, data/spectrograms.json lists {len(index['clips'])}")


if __name__ == "__main__":
    main()
