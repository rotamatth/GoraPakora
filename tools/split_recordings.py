#!/usr/bin/env python3
"""Split the native speaker's session recordings into per-phrase clips.

She records five long files, one per section, saying each phrase three times
with ~3s between entries. This cuts them into `audio/clips/T001-take1.wav` and
so on, which is what the reference builder expects.

The count check is the important part. If a file yields a different number of
entries than the CSV has for that section, the alignment is wrong and every
clip after the first discrepancy is mislabelled — which would silently poison
the answer key. In that case nothing is written and you get a report instead.

    python tools/split_recordings.py audio/raw
    python tools/split_recordings.py audio/raw --section TONE --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from gorapakora.audio import Clip, load, split_on_silence  # noqa: E402
from gorapakora.phrases import Section, load as load_bank  # noqa: E402

FILES = {
    Section.TONE: "01-tone.wav",
    Section.CONSONANT: "02-consonant.wav",
    Section.GRAMMAR: "03-grammar.wav",
    Section.DAILY: "04-daily.wav",
    Section.PROSODY: "05-prosody.wav",
}

ENTRY_GAP_S = 2.0   # silence between phrases
TAKE_GAP_S = 0.35   # silence between the three takes of one phrase


def split_takes(entry: Clip, expected: int = 3) -> list[Clip]:
    """Cut one entry into its individual takes.

    If we can't find the expected number, return the whole entry as a single
    clip rather than guessing — three takes averaged is better than three
    mislabelled fragments, but one correct clip beats both.
    """
    takes = split_on_silence(entry, min_gap_s=TAKE_GAP_S)
    return takes if len(takes) == expected else [entry]


def process(
    section: Section,
    raw_dir: Path,
    out_dir: Path,
    bank,
    dry_run: bool,
    top_db: float,
) -> bool:
    path = raw_dir / FILES[section]
    if not path.exists():
        print(f"  {section.value:<10} no file at {path.name} — skipped")
        return True

    phrases = bank.section(section)
    clip = load(path)
    entries = split_on_silence(clip, min_gap_s=ENTRY_GAP_S, top_db=top_db)

    print(f"  {section.value:<10} {path.name}: {clip.duration/60:.1f} min, "
          f"{len(entries)} entries detected, {len(phrases)} expected")

    if len(entries) != len(phrases):
        print(f"    MISMATCH — refusing to write, alignment would be wrong.")
        print(f"    Detected {len(entries)}, CSV has {len(phrases)}.")
        if len(entries) > len(phrases):
            print(f"    Likely cause: a pause inside a phrase read as a gap, or")
            print(f"    speech between entries. Try --top-db 30.")
        else:
            print(f"    Likely cause: gaps shorter than {ENTRY_GAP_S}s, or entries")
            print(f"    that were skipped during recording. Try --top-db 40.")
        return False

    if dry_run:
        print(f"    would write {sum(len(split_takes(e)) for e in entries)} clips")
        return True

    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for phrase, entry in zip(phrases, entries):
        takes = split_takes(entry)
        if len(takes) == 1:
            sf.write(out_dir / f"{phrase.id}.wav", takes[0].samples, takes[0].sr)
            written += 1
        else:
            for i, take in enumerate(takes, start=1):
                sf.write(out_dir / f"{phrase.id}-take{i}.wav", take.samples, take.sr)
                written += 1

    print(f"    wrote {written} clips")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", nargs="?", default="audio/raw",
                        help="directory holding the five session WAVs")
    parser.add_argument("--out", default="audio/clips")
    parser.add_argument("--section", help="only this section")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--top-db", type=float, default=35.0,
                        help="silence threshold; lower is stricter about what counts as sound")
    args = parser.parse_args()

    raw_dir = (ROOT / args.raw_dir).resolve()
    out_dir = (ROOT / args.out).resolve()
    bank = load_bank(ROOT / "data" / "phrases.csv")

    sections = [Section(args.section.upper())] if args.section else list(FILES)

    print(f"splitting from {raw_dir}")
    ok = all(process(s, raw_dir, out_dir, bank, args.dry_run, args.top_db) for s in sections)

    if ok and not args.dry_run:
        print("\nNext: rebuild the answer key —")
        print("  curl -X POST http://127.0.0.1:8000/api/references/rebuild")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
