# GoraPakora

A spoken Majhi Punjabi tutor that measures your accent instead of guessing at it.

No Gurmukhi. No writing. You listen, you speak, and it tells you — from the
acoustics, not from vibes — what your mouth actually did.

---

## Why tone is the whole thing

Punjabi is the only major Indo-Aryan language with lexical tone. The letters
romanised `gh jh dh ḍh bh` largely stopped being breathy stops; what survives of
them is a pitch contour:

| Gurmukhi | usual romanisation | here | meaning | tone |
|---|---|---|---|---|
| ਕੋੜਾ | koṛā | `koṛaa` | whip | level |
| ਘੋੜਾ | ghoṛā | `kòṛaa` | horse | low — dips, then rises |
| ਕੋਹੜਾ | kohṛā | `kóṛaa` | leprosy | high — falls |

There is no `g` in "horse". A learner who reads `ghoṛā` and produces a hard G
sounds foreign no matter how good their grammar gets, and almost no app teaches
this.

It is also the most *measurable* part of pronunciation. Pitch tracking gives an
f0 curve; comparing it to a native speaker's with DTW gives a number. That's the
core of this app.

## The spelling

You never learn the script, so the spelling has to be the pronunciation guide.

| | |
|---|---|
| `aa ii uu ee oo` | long vowels |
| `à` / `á` | low tone / high tone (unmarked = level) |
| `ṭ ḍ ṇ ṛ` | retroflex — tongue curled back |
| `kh th ph chh` | genuinely aspirated — a real puff of air |
| `kk tt nn` | held twice as long |
| `ã ĩ ũ` | nasalised |

Long vowels double rather than taking a macron so the diacritic slot is free for
tone. You can't legibly stack a macron and a grave on one letter.

## What it measures

| | how | what it catches |
|---|---|---|
| **Tone** | Praat f0 → semitones vs your median → DTW vs native | flat `ghoṛā`, inverted contours |
| **Aspiration** | voice onset time from burst to voicing | English auto-aspirating `kar` into `khar` |
| **Consonant length** | closure duration as a ratio of the word | `pakaa` when you meant `pakkaa` |
| **Words** | faster-whisper, Punjabi | wrong word, dropped postposition |

Tone scores are normalised into semitones relative to each speaker's own median,
which is what lets a male learner be scored against a female native speaker —
the octave between them cancels and only the shape is judged.

Until a phrase has a native recording there is nothing to score against, so the
drill screen draws the canonical shape of the tone instead — a dashed target
you can see before you speak. It is a teaching aid and never an answer key:
scoring only ever runs against a real recording. `client/tests/pitch.test.mjs`
asserts each schematic classifies as the tone it claims to be.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r server/requirements.txt

cp .env.example .env        # then put your Google AI Studio key in it
```

Get a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
**Do not attach a billing account to the project** — without one, free-tier
overage returns HTTP 429 rather than charging you.

## Running

```bash
./run.sh                    # http://localhost:8000
```

To reach it from your phone, or anyone's phone:

```bash
brew install cloudflared
cloudflared tunnel --url http://localhost:8000
```

That prints an HTTPS URL. Open it on the phone and Add to Home Screen. HTTPS is
not optional — Safari refuses microphone access without it.

The Mac has to be awake and running the server for chat mode. Lab mode keeps
working offline: pitch tracking runs in the browser, and the service worker
caches phrases and audio you've already heard.

## Getting the native recordings in

1. Give `data/phrases.csv` and `docs/RECORDING-GUIDE.md` to the speaker.
2. **Have her review the list before recording.** Some tone marks are
   reconstruction; rows flagged `verify` are the shaky ones.
3. She records five WAVs into `audio/raw/`.
4. Split and rebuild:

```bash
.venv/bin/python tools/split_recordings.py audio/raw
curl -X POST localhost:8000/api/references/rebuild
```

The splitter refuses to write if the detected entry count doesn't match the CSV,
because a one-entry offset would mislabel every clip after it and silently
poison the answer key. If it complains, adjust `--top-db` and retry.

### Calibrate your own voice

Open **Progress** and hold the calibrate button while you read a sentence aloud.
Tone scores need your median pitch to normalise against; without it they fall
back to each clip's own median, which works for shape but loses where the
contour sits in your range.

The measured median is mirrored to the browser, so the offline pitch track uses
it too. For a steadier figure, record ~30 phrases in the studio under **My
baseline** and `POST /api/record/calibrate-from-takes`.

## Going free

The tutor **never generates Punjabi** — it picks from the phrase bank by id and
explains in English. Every Punjabi string you see or hear was reviewed and
recorded by a native speaker.

That's a design constraint with three payoffs: the app can't teach you wrong
Punjabi, audio always exists, and swapping the model is one line:

```bash
ollama pull gemma3:4b
# .env:
TUTOR_BACKEND=ollama
```

Selecting from a shortlist and writing English is well within a 4B model.
Generating good Punjabi is not — which is exactly why it doesn't have to.

## Tests

```bash
.venv/bin/python -m pytest server/tests -q
node client/tests/pitch.test.mjs
```

Both suites check the same tone classifications, because the browser and server
run independent implementations of it and a learner should never see the offline
verdict disagree with the server's.

## Layout

```
data/phrases.csv          307 phrases — the single source of truth
docs/RECORDING-GUIDE.md   hand this to the native speaker
server/gorapakora/
  tone.py                 f0, DTW, tone classification
  vot.py                  aspiration
  timing.py               gemination
  score.py                combines them
  profile.py              error profile + drill selection
  references.py           native recordings → answer key
  tutor.py                conversation (picks phrases, never writes Punjabi)
  asr.py                  faster-whisper
client/dist/              the PWA (no build step)
  js/pitch.js             YIN — runs in the browser so lab mode works offline
tools/split_recordings.py sessions → per-phrase clips
```

`data/phrases.csv` drives everything. The app reads what each phrase *tests*
back out of the spelling — tone marks, doubled consonants, retroflex dots — so
correcting a spelling automatically corrects what gets drilled.
