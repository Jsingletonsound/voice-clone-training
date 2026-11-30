# The Beauty Filter for the Voice: listening companion

The listening companion to my paper *The Beauty Filter for the Voice: A Professional Sound
Designer's Evaluation of a Voice Clone*: the paper's figures, with every take playable and shown as a
spectrogram. Served at https://jsingletonsound.github.io/voice-clone-training/. The October
evaluation it builds on is at https://jsingletonsound.github.io/voice-clone-eval/.

- `index.html`, `assets/`: the page. It reads everything it shows from `data/`.
- `paper/`: the paper as a PDF.
- `data/summary.json`, `sibilants.json`, `measures.json`, `artifacts.json`, `voice_quality.json`: the
  study's results, copied as they are. `data/figure4.json`: the paper's Figure 4 panels and the tone
  measured in each S (`tools/make_figure4.py`). `data/paper.json`: the one number the paper uses that
  isn't in the results, the pitch range of my training recordings. `data/text.json`: the page's
  wording, from the paper; each `{name}` in it is a number read from the data (defined under `values`).
- `audio/`: the clips the page plays, at -22 LUFS as 192 kbps MP3. `spectrograms/`: one picture per clip,
  and the Figure 4 panels (`so_*.png`).
- `code/`: the study's measuring scripts and their inputs. They run against the study folder's own
  `audio/` folder of source takes, which isn't in this repo.
- `tools/`: the scripts that build and check the page.

## Rebuilding

Once: `bash tools/setup.sh` (a Python environment with the pinned versions in `code/requirements.txt`
and an ffmpeg), and for the browser checks `npm install --no-save playwright@1.48.2 && npx playwright install chromium webkit`.

```
source .venv/bin/activate
python3 tools/copy_data.py <study folder>
python3 tools/make_figure4.py <study folder>
python3 tools/make_players.py <study folder>
python3 tools/make_spectrograms.py
python3 tools/check.py <study folder>
node tools/test_pages.js
```

`<study folder>` holds the study's `results/`, `code/` and `audio/`. After editing `data/text.json` or
`data/paper.json`, run `tools/copy_data.py` again so the page also reads the change when it's opened
from disk.
