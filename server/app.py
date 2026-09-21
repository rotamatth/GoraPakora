"""GoraPakora API.

Runs on the Mac. The PWA reaches it over a Cloudflare Tunnel, which is what
makes "someone else's iPhone" work without an App Store build.

Division of labour with the client is deliberate: the browser does its own
pitch tracking so tone drills work with no network at all, and only ASR and the
conversational turns come here. Losing connectivity costs you chat mode, not
the whole app.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gorapakora import asr, references, score, tutor
from gorapakora.audio import AudioTooShort, from_pcm, require_analysable
from gorapakora.audio import load as load_clip
from gorapakora.phrases import load as load_bank
from gorapakora.profile import Profile
from gorapakora.tone import extract_f0

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("gorapakora")

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "phrases.csv"
AUDIO_DIR = ROOT / "audio" / "clips"
LEARNER_DIR = ROOT / "audio" / "learner"
CACHE_DIR = ROOT / "data" / "cache"
DB_PATH = ROOT / "data" / "profile.db"
CLIENT_DIST = ROOT / "client" / "dist"

TAKES_PER_PHRASE = 3

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["bank"] = load_bank(CSV, audio_dir=AUDIO_DIR)
    state["profile"] = Profile(DB_PATH)

    cached = references.load_cache(CACHE_DIR)
    if cached and cached.available:
        state["refs"] = cached
        log.info("loaded cached references: %s", cached.summary())
    else:
        refs = references.build(state["bank"], AUDIO_DIR)
        if refs.available:
            references.save(refs, CACHE_DIR)
        state["refs"] = refs

    log.info("%d phrases, references %s", len(state["bank"]),
             "ready" if state["refs"].available else "absent (heuristic scoring)")
    yield
    state["profile"].close()


app = FastAPI(title="GoraPakora", lifespan=lifespan)

# The tunnel gives the PWA a different origin than the API during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def bank():
    return state["bank"]


def profile() -> Profile:
    return state["profile"]


def refs() -> references.ReferenceStore:
    return state["refs"]


def _phrase_json(p) -> dict:
    return {
        "id": p.id,
        "section": str(p.section),
        "gp": p.gp,
        # Carried for the recording studio, where the native speaker reads from
        # the script. The learner-facing UI must never render this field — not
        # learning Gurmukhi is the premise of the whole app.
        "gurmukhi": p.gurmukhi,
        "english": p.english,
        "tests": p.tests,
        "notes": p.notes,
        "tone": str(p.expected_tone),
        "contrasts": p.contrasts,
        "drillable": p.drillable,
        "has_audio": bool(p.audio or p.takes),
        "reference_contour": (
            [round(v, 3) for v in c.values.tolist()]
            if (c := refs().contour(p.id))
            else None
        ),
    }


# --- content -----------------------------------------------------------------


@app.get("/api/health")
def health():
    median = profile().median_f0()
    return {
        "ok": True,
        "phrases": len(bank()),
        "references": refs().summary(),
        "calibrated": median is not None,
        # Handed to the client so its own pitch tracking normalises against the
        # learner's range rather than each clip's own median. Lab mode runs
        # offline, so it cannot ask for this at scoring time.
        "median_f0": round(median, 1) if median is not None else None,
        "tutor_backend": os.getenv("TUTOR_BACKEND", "gemini"),
    }


@app.get("/api/phrases")
def phrases(section: str | None = None):
    items = bank().section(section) if section else list(bank())  # type: ignore[arg-type]
    return {"phrases": [_phrase_json(p) for p in items]}


@app.get("/api/phrases/{phrase_id}")
def phrase(phrase_id: str):
    p = bank().get(phrase_id)
    if not p:
        raise HTTPException(404, f"no phrase {phrase_id}")
    return _phrase_json(p)


@app.get("/api/audio/{phrase_id}")
def audio(phrase_id: str):
    p = bank().get(phrase_id)
    if not p or not (p.audio or p.takes):
        raise HTTPException(404, "no native recording for this phrase yet")
    return FileResponse(p.audio or p.takes[0], media_type="audio/wav")


# --- practice ----------------------------------------------------------------


@app.get("/api/session")
def session(count: int = 12):
    """Today's warm-up, chosen from the error profile."""
    drills = profile().choose_drills(bank(), count=count)
    pair = profile().choose_minimal_pair(bank())
    return {
        "drills": [_phrase_json(p) for p in drills],
        "minimal_pair": [_phrase_json(p) for p in pair] if pair else None,
        "weakest": [
            {"contrast": c.contrast, "mastery": round(c.mastery, 3), "attempts": c.attempts}
            for c in profile().weakest()
        ],
        "level": tutor.curriculum_level(profile(), bank()),
    }


@app.post("/api/attempt")
async def attempt(
    phrase_id: str = Form(...),
    sample_rate: int = Form(16000),
    transcribe: bool = Form(False),
    audio: UploadFile = File(...),
):
    p = bank().get(phrase_id)
    if not p:
        raise HTTPException(404, f"no phrase {phrase_id}")

    try:
        clip = require_analysable(from_pcm(await audio.read(), sample_rate))
    except AudioTooShort as exc:
        raise HTTPException(422, str(exc)) from exc

    transcript = None
    if transcribe:
        try:
            transcript = asr.transcribe(clip).text
        except Exception as exc:  # ASR is best-effort; never fail an attempt on it
            log.warning("transcription failed: %s", exc)

    store = refs()
    assessment = score.assess(
        clip,
        p,
        reference_contour=store.contour(p.id),
        tone_templates=store.templates if store.has_templates else None,
        reference_closure_ratio=store.closure_ratio(p.id),
        speaker_median_hz=profile().median_f0(),
        transcript=transcript,
    )

    profile().record(p.id, assessment.overall, assessment.passed, assessment.failed)
    return assessment.to_dict()


@app.post("/api/calibrate")
async def calibrate(sample_rate: int = Form(16000), audio: UploadFile = File(...)):
    """Measure the learner's own median pitch from a baseline recording.

    Every tone score depends on this. A male learner sits roughly an octave
    below a female native speaker, and without a baseline there is nothing to
    express his contour relative to.
    """
    try:
        clip = require_analysable(from_pcm(await audio.read(), sample_rate))
    except AudioTooShort as exc:
        raise HTTPException(422, str(exc)) from exc

    _, f0 = extract_f0(clip)
    voiced = f0[f0 > 0]
    if voiced.size < 20:
        raise HTTPException(422, "not enough voiced speech — read a full sentence aloud")

    median = float(np.median(voiced))
    profile().set_median_f0(median)
    return {"median_f0": round(median, 1), "calibrated": True}


# --- conversation ------------------------------------------------------------


@app.post("/api/chat")
def chat(payload: dict = Body(...)):
    scenario_key = payload.get("scenario", "greeting")
    scenario = tutor.SCENARIOS.get(scenario_key, tutor.SCENARIOS["greeting"])
    history = [
        tutor.Turn(role=t.get("role", "student"), text=t.get("text", ""), phrase_id=t.get("phrase_id"))
        for t in payload.get("history", [])
    ]

    try:
        reply = tutor.respond(
            bank(),
            profile(),
            history=history,
            scenario=scenario,
            last_assessment=payload.get("assessment"),
        )
    except Exception as exc:
        log.exception("tutor failed")
        return JSONResponse(
            status_code=503,
            content={
                "error": "tutor_unavailable",
                "detail": str(exc),
                "hint": "Lab mode still works offline — chat needs the API key.",
            },
        )

    return reply.to_dict()


@app.get("/api/scenarios")
def scenarios():
    return {"scenarios": [{"key": k, "description": v} for k, v in tutor.SCENARIOS.items()]}


# --- progress ----------------------------------------------------------------


@app.get("/api/progress")
def progress():
    return {"summary": profile().summary(), "history": profile().history(limit=200)}


@app.post("/api/references/rebuild")
def rebuild_references():
    """Re-derive the answer key. Run after adding or replacing her recordings."""
    store = references.build(bank(), AUDIO_DIR)
    if store.available:
        references.save(store, CACHE_DIR)
    state["refs"] = store
    state["bank"] = load_bank(CSV, audio_dir=AUDIO_DIR)
    return store.summary()


# --- recording studio --------------------------------------------------------
#
# Capturing takes against a known phrase id — rather than splitting one long
# session file afterwards — removes the two failure modes that would quietly
# ruin the answer key: a one-entry alignment offset mislabelling everything
# downstream, and lossy re-encoding in transit destroying the f0 data.


@app.post("/api/record")
async def record_take(
    phrase_id: str = Form(...),
    take: int = Form(1),
    role: str = Form("reference"),
    sample_rate: int = Form(16000),
    audio: UploadFile = File(...),
):
    p = bank().get(phrase_id)
    if not p:
        raise HTTPException(404, f"no phrase {phrase_id}")
    if role not in ("reference", "learner"):
        raise HTTPException(400, "role must be 'reference' or 'learner'")

    try:
        clip = require_analysable(from_pcm(await audio.read(), sample_rate))
    except AudioTooShort as exc:
        raise HTTPException(422, str(exc)) from exc

    # Reject anything unusable at the point of capture. Finding out after the
    # session that a third of the takes were silent is the whole problem with
    # recording into a file and checking later.
    _, f0 = extract_f0(clip)
    voiced = float((f0 > 0).mean()) if len(f0) else 0.0
    peak = float(np.abs(clip.samples).max())

    if peak >= 0.995:
        raise HTTPException(422, "clipped — move back from the mic and record again")
    if peak < 0.02:
        raise HTTPException(422, "too quiet — move closer to the mic")
    if voiced < 0.25:
        raise HTTPException(422, "almost no voiced speech detected — record again")

    directory = AUDIO_DIR if role == "reference" else LEARNER_DIR
    directory.mkdir(parents=True, exist_ok=True)
    take = max(1, min(int(take), TAKES_PER_PHRASE))
    path = directory / f"{p.id}-take{take}.wav"

    import soundfile as sf
    sf.write(path, clip.samples, clip.sr, subtype="PCM_16")

    return {
        "phrase_id": p.id,
        "take": take,
        "role": role,
        "duration": round(clip.duration, 3),
        "peak": round(peak, 3),
        "voiced_fraction": round(voiced, 3),
        "takes_done": len(list(directory.glob(f"{p.id}-take*.wav"))),
    }


@app.get("/api/record/status")
def record_status(role: str = "reference"):
    directory = AUDIO_DIR if role == "reference" else LEARNER_DIR
    done: dict[str, int] = {}
    if directory.exists():
        for f in directory.glob("*-take*.wav"):
            pid = f.name.split("-take")[0]
            done[pid] = done.get(pid, 0) + 1

    sections: dict[str, dict] = {}
    for p in bank():
        s = sections.setdefault(str(p.section), {"total": 0, "complete": 0, "partial": 0})
        s["total"] += 1
        n = done.get(p.id, 0)
        if n >= TAKES_PER_PHRASE:
            s["complete"] += 1
        elif n:
            s["partial"] += 1

    return {
        "role": role,
        "takes_per_phrase": TAKES_PER_PHRASE,
        "sections": sections,
        "takes": done,
        "phrases_complete": sum(1 for n in done.values() if n >= TAKES_PER_PHRASE),
        "phrases_total": len(bank()),
    }


@app.post("/api/record/calibrate-from-takes")
def calibrate_from_takes():
    """Set the learner's median pitch from everything they've recorded.

    More reliable than a single calibration clip: one utterance can sit high or
    low for reasons that have nothing to do with the speaker's habitual range.
    """
    if not LEARNER_DIR.exists():
        raise HTTPException(404, "no learner recordings yet")

    values: list[float] = []
    for f in sorted(LEARNER_DIR.glob("*.wav")):
        try:
            _, f0 = extract_f0(load_clip(f))
        except Exception:
            continue
        values.extend(f0[f0 > 0].tolist())

    if len(values) < 200:
        raise HTTPException(422, "not enough voiced speech — record a few more phrases")

    median = float(np.median(values))
    profile().set_median_f0(median)
    return {"median_f0": round(median, 1), "clips_used": len(list(LEARNER_DIR.glob('*.wav')))}


# --- PWA ---------------------------------------------------------------------

if CLIENT_DIST.exists():
    app.mount("/", StaticFiles(directory=CLIENT_DIST, html=True), name="client")
