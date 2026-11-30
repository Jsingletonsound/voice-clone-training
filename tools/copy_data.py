"""Copy the study's numbers and code into the page.

    python3 tools/copy_data.py <study folder>

<study folder> is the voice clone study folder that holds results/ and code/. Copies its five
results files into data/ as they are, the measuring scripts and their inputs into code/, and writes
the data/*.js twins the page reads when it is opened from disk.
The study's manifest points the Nov 6 takes at a folder on the machine that measured them
(/tmp/...). The page's copy, code/manifest.json, points them at audio/good_nov6/ like every other
take; the study's own file is never changed.
The page itself never changes: it loops over whatever models the JSON holds.
"""
import json
import shutil
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
DATA, CODE = ROOT / "data", ROOT / "code"
RESULTS = ("summary.json", "sibilants.json", "measures.json", "artifacts.json", "voice_quality.json")
CODE_FILES = ("clone_better_measure.py", "clone_artifacts.py", "voice_quality.py", "sibilants.py", "summarize.py",
              "october_windows.json", "phrase_windows.json", "requirements.txt")
TWINS = {"summary": "__SUMMARY__", "sibilants": "__SIBILANTS__", "measures": "__MEASURES__", "voice_quality": "__VOICE_QUALITY__",
         "text": "__TEXT__", "players": "__PLAYERS__", "spectrograms": "__SPECTROGRAMS__", "figure4": "__FIGURE4__",
         "paper": "__PAPER__"}


def write_twins():
    for name, var in TWINS.items():
        src = DATA / f"{name}.json"
        if src.exists():
            obj = json.loads(src.read_text())
            (DATA / f"{name}.js").write_text(f"window.{var} = {json.dumps(obj, ensure_ascii=False)};\n")


def local_path(path):
    """A manifest path from another machine (/tmp/.../audio/<folder>/<file>) as ../audio/<folder>/<file>."""
    p = PurePosixPath(path)
    return f"../audio/{p.parent.name}/{p.name}" if path.startswith("/tmp/") else path


def main():
    study = Path(sys.argv[1]).expanduser().resolve()
    DATA.mkdir(exist_ok=True)
    CODE.mkdir(exist_ok=True)
    for f in RESULTS:
        shutil.copyfile(study / "results" / f, DATA / f)
    for f in CODE_FILES:
        shutil.copyfile(study / "code" / f, CODE / f)
    manifest = json.loads((study / "code" / "manifest.json").read_text())
    fixed = 0
    for m in manifest:
        if local_path(m["path"]) != m["path"]:
            m["path"], fixed = local_path(m["path"]), fixed + 1
        if not (study / "code" / m["path"]).exists():
            sys.exit(f"{m['name']}: no audio at {m['path']} in the study folder")
    (CODE / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    write_twins()
    S = json.loads((DATA / "summary.json").read_text())
    print(f"copied results and code; {len(S['takes'])} takes, models: {', '.join(S['design']['models'])}; "
          f"{fixed} manifest paths pointed at audio/ in the page's copy")


if __name__ == "__main__":
    main()
