/**
 * GoraPakora — spoken Majhi Punjabi tutor.
 *
 * Three modes over one loop: hear a native phrase, say it, see your pitch
 * against hers, get one correction. Lab drills what you're failing; Chat puts
 * it in a conversation; Progress shows whether any of it is working.
 */

import * as api from "./api.js";
import { Recorder, play, playUrl, isSupported, unlock, primeMic, micGranted } from "./audio.js";
import { contour, scoreAgainst, classify, targetContour, CONTOUR_POINTS } from "./pitch.js";

const TONE_LABEL = { low: "low tone — dips then rises", high: "high tone — falls", level: "level tone — flat" };
const TONE_SHORT = { low: "dips then rises", high: "falls", level: "flat" };

const S = {
  mode: "lab",
  phrases: [],
  session: null,
  drills: [],
  index: 0,
  /** Per-drill outcome for this session, indexed to match `drills`. */
  results: [],
  recorder: null,
  recording: false,
  micReady: false,
  busy: false,
  pairOpen: true,
  scenario: "greeting",
  scenarios: [],
  chat: [],
  chatAssessment: null,
  chatPending: false,
  chatError: null,
  calibrating: false,
  calibrateMessage: null,
};

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

/** Push a sentence to the persistent live region so a screen reader gets it. */
function announce(text) {
  const region = $("#announce");
  if (region) region.textContent = text;
}

// --- boot --------------------------------------------------------------------

async function boot() {
  if (!isSupported()) {
    $("#app").innerHTML =
      `<div class="notice error">This browser can't record audio. Use Safari on iOS, or Chrome/Safari on desktop.</div>`;
    return;
  }

  bindChrome();
  await api.health();
  S.micReady = await micGranted();

  try {
    const { phrases } = await api.getPhrases();
    S.phrases = phrases;
    api.cachePhrases(phrases);
  } catch (_) {
    S.phrases = api.cachedPhrases() || [];
  }

  try {
    S.scenarios = (await api.getScenarios()).scenarios;
  } catch (_) {
    S.scenarios = [{ key: "greeting", description: "Meeting someone for the first time." }];
  }

  await loadSession();
  render();
}

function bindChrome() {
  const tabs = Array.from(document.querySelectorAll("[data-mode]"));

  tabs.forEach((btn, i) => {
    btn.addEventListener("click", async () => {
      await unlock().catch(() => {});
      S.mode = btn.dataset.mode;
      if (S.mode === "progress") await refreshProgress();
      render();
    });

    // Arrow-key movement is what makes role="tablist" mean anything.
    btn.addEventListener("keydown", (e) => {
      const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!step) return;
      e.preventDefault();
      tabs[(i + step + tabs.length) % tabs.length].focus();
      tabs[(i + step + tabs.length) % tabs.length].click();
    });
  });
}

async function loadSession() {
  try {
    S.session = await api.getSession(12);
    S.drills = S.session.drills;
  } catch (_) {
    // Offline: drill from the cached bank instead of stopping.
    S.drills = S.phrases.filter((p) => p.drillable).sort(() => Math.random() - 0.5).slice(0, 12);
    S.session = { drills: S.drills, minimal_pair: null, weakest: [], level: 1 };
  }
  S.index = 0;
  S.results = [];
  S.pairOpen = true;
}

/** Whatever has been recorded for the drill currently on screen. */
function current() {
  return S.results[S.index] || null;
}

/** True once at least one native recording exists to compare against. */
function hasNativeAudio() {
  const counted = api.state.health?.references?.phrases_with_audio;
  if (typeof counted === "number") return counted > 0;
  return S.phrases.some((p) => p.has_audio);
}

// --- phrase notes ------------------------------------------------------------

/*
 * `notes` in phrases.csv is an authoring column, not a learner-facing one. It
 * mixes real coaching ("NO g sound, pitch dips") with bookkeeping ("triplet A",
 * "TRUE MINIMAL PAIR with T011", "verify tone with speaker"). Rendering it raw
 * put phrase ids and notes-to-self in front of the learner — and "verify tone
 * with speaker" in particular reads as an instruction when it is actually a
 * flag that the reconstruction is shaky.
 *
 * So: split on the dash the column uses as a separator, drop the bookkeeping
 * segments, and route what's left by shape — a bare noun is a topic tag, a
 * sentence is a hint, and the verify flag becomes an honest badge.
 */
const SEGMENT_INTERNAL = [
  /\b[A-Z]\d{3}\b/,      // cross-reference to another phrase id (T012, C027, G115…)
  /^(triplet|pair)\b/i,  // structural label for a group of related rows
  /\bverify\b/i,         // flagged for the native speaker to confirm
  /^same word for both$/i,
];

function noteFor(drill) {
  const raw = (drill.notes || "").trim();
  const unverified = /\bverify\b/i.test(raw);
  if (!raw) return { hint: null, topic: null, unverified };

  const kept = raw
    .split(/\s+[-—]\s+/)
    .map((part) => part.trim())
    .filter((part) => part && !SEGMENT_INTERNAL.some((re) => re.test(part)));

  if (!kept.length) return { hint: null, topic: null, unverified };

  const text = kept.join(" — ");
  // A short note that was never part of a larger line is a category label
  // ("kinship", "hard combo"), not advice. What survives a split is content:
  // "triplet A - pitch falls" loses its label and keeps its coaching.
  if (kept.length === 1 && text === raw && text.split(/\s+/).length <= 2) {
    return { hint: null, topic: text, unverified };
  }
  return { hint: text, topic: null, unverified };
}

// --- rendering ---------------------------------------------------------------

function render() {
  document.querySelectorAll("[data-mode]").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.mode === S.mode)));

  const app = $("#app");
  app.innerHTML = "";
  app.appendChild(
    S.mode === "lab" ? renderLab() : S.mode === "chat" ? renderChat() : renderProgress()
  );

  $("#status").textContent = api.state.online
    ? `${S.phrases.length} phrases`
    : "offline — lab only";
  $("#status").classList.toggle("warn", !api.state.online);
}

function renderLab() {
  const wrap = el("div", "stack");

  if (!S.drills.length) {
    wrap.appendChild(el("div", "notice", "No drills available. Is the server running?"));
    return wrap;
  }

  if (S.index >= S.drills.length) return renderSessionSummary();

  const drill = S.drills[S.index];
  const note = noteFor(drill);
  const result = current();

  // The app's own premise is "compare yourself to a native speaker". Say so
  // plainly when there is nobody to compare against yet, once, at the top —
  // rather than three separate disabled controls each implying a local fault.
  if (!hasNativeAudio()) {
    const banner = el("div", "banner");
    const body = el("div", "banner-body");
    body.appendChild(document.createTextNode(
      "No native recordings yet, so there's nothing to score against. " +
      "You'll still see your pitch against the target shape. "));
    const link = el("a", null, "Record them →");
    link.href = "/record.html";
    body.appendChild(link);
    banner.appendChild(body);
    wrap.appendChild(banner);
  }

  if (S.session?.minimal_pair?.length === 2) wrap.appendChild(renderMinimalPair());

  const bar = el("div", "progressbar");
  const fill = el("div", "progressbar-fill");
  fill.style.width = `${(S.index / S.drills.length) * 100}%`;
  bar.appendChild(fill);
  bar.setAttribute("role", "progressbar");
  bar.setAttribute("aria-valuenow", String(S.index));
  bar.setAttribute("aria-valuemin", "0");
  bar.setAttribute("aria-valuemax", String(S.drills.length));
  bar.setAttribute("aria-label", "Session progress");
  wrap.appendChild(bar);

  const meta = el("div", "row muted small");
  meta.appendChild(el("span", null, `Drill ${S.index + 1} of ${S.drills.length}`));
  if (S.session?.weakest?.length) {
    meta.appendChild(el("span", null, `working on: ${S.session.weakest[0].contrast}`));
  }
  wrap.appendChild(meta);

  // The card
  const card = el("div", "card");
  card.appendChild(el("div", "phrase", drill.gp));
  card.appendChild(el("div", "gloss", drill.english));

  const tags = el("div", "tags");
  if (drill.tone !== "level") tags.appendChild(el("span", `tag tone-${drill.tone}`, TONE_LABEL[drill.tone]));
  drill.contrasts.filter((c) => !c.startsWith("tone-")).forEach((c) =>
    tags.appendChild(el("span", "tag", c)));
  if (note.topic) tags.appendChild(el("span", "tag", note.topic));
  if (note.unverified) tags.appendChild(el("span", "tag unverified", "tone unconfirmed"));
  card.appendChild(tags);

  if (note.hint) card.appendChild(el("div", "hint", note.hint));

  wrap.appendChild(card);

  // Pitch canvas
  const canvas = el("canvas", "pitch");
  canvas.width = 640;
  canvas.height = 200;
  canvas.setAttribute("role", "img");
  wrap.appendChild(canvas);
  liveCanvas = { canvas, drill };
  requestAnimationFrame(() => drawPitch(canvas, drill));

  // Controls
  const controls = el("div", "controls");

  const listen = el("button", "btn ghost", drill.has_audio ? "Listen" : "No audio");
  listen.disabled = !drill.has_audio;
  listen.setAttribute("aria-label",
    drill.has_audio ? `Play the native recording of ${drill.gp}` : "No native recording for this phrase yet");
  listen.addEventListener("click", async () => {
    listen.disabled = true;
    try { await playUrl(api.audioUrl(drill.id)); }
    catch (_) { listen.textContent = "Unavailable"; }
    finally { listen.disabled = !drill.has_audio; }
  });
  controls.appendChild(listen);

  const mic = el("button", "btn primary big", micLabel());
  bindHold(mic, () => takeAttempt(drill, mic));
  controls.appendChild(mic);

  const replay = el("button", "btn ghost", "Hear yourself");
  replay.disabled = !result?.take;
  replay.addEventListener("click", () => play(result.take.samples, result.take.sampleRate));
  controls.appendChild(replay);

  wrap.appendChild(controls);

  const level = el("div", "level");
  level.appendChild(el("div", "level-fill"));
  wrap.appendChild(level);

  // Feedback
  if (result?.assessment || result?.local) wrap.appendChild(renderFeedback(drill, result));

  const nav = el("div", "controls");

  const back = el("button", "btn ghost", "← Back");
  back.disabled = S.index === 0;
  back.addEventListener("click", () => go(S.index - 1));
  nav.appendChild(back);

  // One button, honest label: it skips when you haven't spoken yet and moves
  // on when you have. Two buttons calling the same function was just noise.
  const attempted = !!(result?.assessment || result?.local);
  const next = el("button", attempted ? "btn primary" : "btn", attempted ? "Next →" : "Skip →");
  next.addEventListener("click", () => go(S.index + 1));
  nav.appendChild(next);

  wrap.appendChild(nav);

  return wrap;
}

function micLabel() {
  if (S.recording) return "Release to stop";
  if (S.busy) return "Scoring…";
  if (!S.micReady) return "Tap to allow mic";
  return "Hold to speak";
}

function renderFeedback(drill, result) {
  const box = el("div", "feedback");
  box.setAttribute("role", "status");
  const a = result.assessment;
  const local = result.local;

  const score = a ? a.overall : local?.score ?? 0;
  const verdict = a ? a.verdict : score >= 85 ? "good" : score >= 60 ? "close" : "again";

  const head = el("div", `verdict ${verdict}`);
  head.appendChild(el("span", "score", String(score)));
  head.appendChild(el("span", "verdict-word",
    verdict === "good" ? "Good" : verdict === "close" ? "Close" : "Again"));
  box.appendChild(head);

  box.appendChild(el("p", "note", a ? a.headline : localNote(drill, local)));

  if (a?.tone) {
    const detail = el("div", "detail small muted");
    detail.textContent =
      `tone: said ${a.tone.detected}, wanted ${a.tone.expected}` +
      (a.aspiration?.vot_ms != null ? ` · aspiration ${a.aspiration.vot_ms}ms` : "") +
      (a.timing?.closure_ms != null ? ` · hold ${a.timing.closure_ms}ms` : "");
    box.appendChild(detail);
  }

  if (!api.state.online) {
    box.appendChild(el("div", "small muted", "Scored locally — full scoring needs the server."));
  } else if (!a && local) {
    box.appendChild(el("div", "small muted", "Shape only — no native recording to score against."));
  }

  return box;
}

function localNote(drill, local) {
  if (!local?.ok) return "Didn't catch that — try again a bit louder.";
  if (drill.tone === "level") return "Recorded.";
  if (local.tone === drill.tone) return `Tone looks right on ${drill.gp}.`;
  return `Expected ${TONE_LABEL[drill.tone]}, heard ${local.tone}. Listen again and match the shape.`;
}

// --- minimal pair ------------------------------------------------------------

/**
 * Two words that differ only in tone, side by side.
 *
 * The server already picks one of these for every session — it is the sharpest
 * drill the phrase bank can produce, because it strips away every cue except
 * the one being taught. It was being fetched and discarded.
 */
function renderMinimalPair() {
  const [a, b] = S.session.minimal_pair;
  const box = el("div", "pair");

  const head = el("button", "pair-head");
  head.setAttribute("aria-expanded", String(S.pairOpen));
  head.appendChild(el("span", null, "Today's contrast — same word, different tone"));
  head.appendChild(el("span", "caret", "▾"));
  head.addEventListener("click", () => { S.pairOpen = !S.pairOpen; render(); });
  box.appendChild(head);

  if (!S.pairOpen) return box;

  const body = el("div", "pair-body");
  [a, b].forEach((p) => {
    const side = el("div", "pair-side");
    side.appendChild(el("div", "pair-word", p.gp));
    side.appendChild(el("div", "pair-gloss", p.english));

    const spark = el("canvas");
    spark.width = 200;
    spark.height = 46;
    spark.setAttribute("role", "img");
    spark.setAttribute("aria-label", `${p.gp}: ${TONE_LABEL[p.tone]}`);
    side.appendChild(spark);
    requestAnimationFrame(() => drawSparkline(spark, p));

    if (p.has_audio) {
      const listen = el("button", "btn ghost", "Listen");
      listen.setAttribute("aria-label", `Play ${p.gp}`);
      listen.addEventListener("click", () => playUrl(api.audioUrl(p.id)).catch(() => {}));
      side.appendChild(listen);
    } else {
      // No recording to play, so name the shape instead of showing a dead button.
      side.appendChild(el("div", "pair-gloss", TONE_SHORT[p.tone]));
    }

    body.appendChild(side);
  });
  box.appendChild(body);

  return box;
}

function drawSparkline(canvas, phrase) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 200, H = 46;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  ctx.scale(dpr, dpr);

  const style = getComputedStyle(document.documentElement);
  const values = phrase.reference_contour || targetContour(phrase.tone);
  const dashed = !phrase.reference_contour;
  const colour = style.getPropertyValue(
    phrase.tone === "low" ? "--tone-low-ink" : phrase.tone === "high" ? "--tone-high-ink" : "--muted").trim();

  const span = Math.max(4, Math.ceil(Math.max(...values.map(Math.abs)) + 0.5));
  const pad = 5;
  const y = (st) => H / 2 - (st / span) * (H / 2 - pad);
  const x = (i) => (i / (values.length - 1)) * W;

  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = style.getPropertyValue("--muted").trim();
  ctx.globalAlpha = 0.25;
  ctx.beginPath(); ctx.moveTo(0, y(0)); ctx.lineTo(W, y(0)); ctx.stroke();
  ctx.globalAlpha = 1;

  ctx.strokeStyle = colour;
  ctx.lineWidth = 2.5;
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.setLineDash(dashed ? [4, 3] : []);
  ctx.beginPath();
  values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
  ctx.stroke();
  ctx.setLineDash([]);
}

// --- session summary ---------------------------------------------------------

/**
 * The end of a session used to be indistinguishable from the middle of one —
 * drill 12 silently became drill 1 of a fresh twelve. Practice needs a place
 * to stop.
 */
function renderSessionSummary() {
  const wrap = el("div", "stack");
  const done = S.results.filter((r) => r && !r.skipped);
  const scores = done.map((r) => r.score).filter((n) => typeof n === "number");
  const average = scores.length ? Math.round(scores.reduce((a, b) => a + b, 0) / scores.length) : null;
  const best = scores.length ? Math.max(...scores) : null;

  const card = el("div", "card");
  card.appendChild(el("div", "phrase", average === null ? "—" : String(average)));
  card.appendChild(el("div", "gloss", "session average"));

  const grid = el("div", "summary-grid");
  const stat = (value, label) => {
    const s = el("div", "stat");
    s.appendChild(el("div", "stat-value", value));
    s.appendChild(el("div", "stat-label", label));
    return s;
  };
  grid.appendChild(stat(String(done.length), "spoken"));
  grid.appendChild(stat(String(S.drills.length - done.length), "skipped"));
  grid.appendChild(stat(best === null ? "—" : String(best), "best"));
  card.appendChild(grid);
  wrap.appendChild(card);

  wrap.appendChild(el("h3", null, "This session"));
  const list = el("div", "attempt-list");
  S.drills.forEach((drill, i) => {
    const r = S.results[i];
    const verdict = !r || r.skipped ? "skipped" : r.verdict;
    const row = el("div", `attempt-row ${verdict}`);
    const left = el("span", null, `${drill.gp} · ${drill.english}`);
    row.appendChild(left);
    row.appendChild(el("span", "attempt-score", r && !r.skipped ? String(r.score) : "—"));
    list.appendChild(row);
  });
  wrap.appendChild(list);

  const nav = el("div", "controls");
  const back = el("button", "btn ghost", "← Review");
  back.addEventListener("click", () => go(S.drills.length - 1));
  nav.appendChild(back);

  const again = el("button", "btn primary", "New session");
  again.addEventListener("click", async () => {
    await loadSession();
    announce("New session started.");
    render();
  });
  nav.appendChild(again);
  wrap.appendChild(nav);

  return wrap;
}

// --- recording ---------------------------------------------------------------

/**
 * Press-and-hold, by pointer or by keyboard.
 *
 * Pointer capture keeps the gesture attached to the button: the old
 * `pointerleave` handler ended the take the moment a finger drifted a few
 * pixels, which is exactly what happens while you're concentrating on a hard
 * word. Space and Enter give the same gesture to a keyboard, which previously
 * had no way to record at all.
 */
function bindHold(button, run) {
  let held = false;

  const down = (e) => {
    if (held || S.recording || S.busy) return;
    held = true;
    run();
  };
  const up = () => { held = false; };

  button.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    try { button.setPointerCapture(e.pointerId); } catch (_) { /* older Safari */ }
    down(e);
  });
  button.addEventListener("pointerup", up);
  button.addEventListener("pointercancel", up);
  button.addEventListener("contextmenu", (e) => e.preventDefault());

  button.addEventListener("keydown", (e) => {
    if (e.key !== " " && e.key !== "Enter") return;
    e.preventDefault();       // stop Space scrolling, and the synthetic click
    if (e.repeat) return;
    down(e);
  });
  button.addEventListener("keyup", (e) => {
    if (e.key !== " " && e.key !== "Enter") return;
    e.preventDefault();
    up();
    if (S.recording) stopRecording();
  });
}

/** Resolves the current gesture into a stop. Set by `takeAttempt`. */
let stopRecording = () => {};

async function takeAttempt(drill, button) {
  // First use: spend the gesture on the permission prompt, not on a recording
  // that will come back empty.
  if (!S.micReady) {
    button.textContent = "Allowing…";
    try {
      await primeMic();
      S.micReady = true;
      button.textContent = "Hold to speak";
      announce("Microphone ready. Hold the button and say the phrase.");
    } catch (_) {
      button.textContent = "Mic blocked — check permissions";
    }
    return;
  }

  S.recording = true;
  button.classList.add("recording");
  button.setAttribute("aria-pressed", "true");
  button.textContent = "Release to stop";

  S.recorder = new Recorder({
    onLevel: (peak) => {
      const fill = document.querySelector(".level-fill");
      if (fill) fill.style.width = `${Math.min(100, peak * 180)}%`;
    },
  });

  const startFailed = S.recorder.start().then(() => false).catch(() => true);

  let settled = false;
  stopRecording = async () => {
    if (settled) return;
    settled = true;
    S.recording = false;
    button.classList.remove("recording");
    button.setAttribute("aria-pressed", "false");
    button.textContent = "Scoring…";
    document.querySelector(".level-fill")?.style.setProperty("width", "0%");

    if (await startFailed) {
      button.textContent = "Mic blocked — check permissions";
      S.micReady = false;
      return;
    }

    const take = await S.recorder.stop();
    if (!take || take.duration < 0.15) {
      button.textContent = take ? "Too short — hold it longer" : "Didn't start — hold again";
      setTimeout(() => (button.textContent = micLabel()), 1600);
      return;
    }

    await scoreTake(drill, take);
  };

  const release = () => stopRecording();
  button.addEventListener("pointerup", release, { once: true });
  button.addEventListener("pointercancel", release, { once: true });
}

async function scoreTake(drill, take) {
  S.busy = true;

  // Score locally first so feedback is instant, then refine with the server.
  const c = contour(take.samples, take.sampleRate, api.medianF0());
  const ref = drill.reference_contour;
  const local = c.ok
    ? { ok: true, values: c.values, ...classify(c.values), score: ref ? scoreAgainst(c.values, ref) : null }
    : { ok: false };

  const fallbackScore = local.score ?? (local.ok && local.tone === drill.tone ? 80 : 45);
  setResult({
    take,
    local,
    assessment: null,
    score: fallbackScore,
    verdict: fallbackScore >= 85 ? "good" : fallbackScore >= 60 ? "close" : "again",
  });
  render();

  try {
    const assessment = await api.submitAttempt(drill.id, take.samples, take.sampleRate);
    setResult({
      take,
      local,
      assessment,
      score: assessment.overall,
      verdict: assessment.verdict,
    });
    announce(`${assessment.overall}. ${assessment.headline}`);
  } catch (_) {
    announce(`${fallbackScore}. ${localNote(drill, local)}`);
  } finally {
    S.busy = false;
    render();
  }
}

function setResult(partial) {
  S.results[S.index] = { ...(S.results[S.index] || {}), ...partial, skipped: false };
}

function go(index) {
  if (index < 0) return;
  if (index > S.index && !S.results[S.index]) {
    S.results[S.index] = { skipped: true };
  }
  S.index = Math.min(index, S.drills.length);
  if (S.index === S.drills.length) announce("Session complete.");
  render();
  $("#app").focus({ preventScroll: true });
}

// --- pitch drawing -----------------------------------------------------------

/** The canvas currently on screen, so a resize can redraw without a re-render. */
let liveCanvas = null;

function drawPitch(canvas, drill) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || 640;
  canvas.width = cssWidth * dpr;
  canvas.height = 200 * dpr;
  ctx.scale(dpr, dpr);

  const W = cssWidth, H = 200, pad = 18;
  const style = getComputedStyle(document.documentElement);
  const accent = style.getPropertyValue("--accent").trim();
  const muted = style.getPropertyValue("--muted").trim();

  ctx.clearRect(0, 0, W, H);

  const reference = drill.reference_contour;
  const result = current();
  const learner = result?.local?.ok ? result.local.values : null;
  // Until she has recorded the phrase there is no curve to chase, so draw the
  // canonical shape of the tone instead. Words like "dips then rises" describe
  // a picture; this is the picture.
  const target = reference ? null : targetContour(drill.tone);

  const all = [...(reference || []), ...(target || []), ...(learner || [])];
  const span = all.length ? Math.max(4, Math.ceil(Math.max(...all.map(Math.abs)) + 1)) : 6;
  const y = (st) => H / 2 - (st / span) * (H / 2 - pad);
  const x = (i) => pad + (i / (CONTOUR_POINTS - 1)) * (W - pad - 22);

  // Semitone gridlines, so the vertical axis is a quantity and not a vibe.
  ctx.font = "10px ui-sans-serif, system-ui, sans-serif";
  ctx.strokeStyle = muted;
  ctx.fillStyle = muted;
  const gridStep = span > 8 ? 4 : 2;
  const gutter = 22;  // room for the labels, inside the canvas
  ctx.textAlign = "right";
  for (let st = -span + (span % gridStep); st <= span; st += gridStep) {
    if (st === 0) continue;
    ctx.globalAlpha = 0.14;
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(pad, y(st)); ctx.lineTo(W - gutter, y(st)); ctx.stroke();
    ctx.globalAlpha = 0.5;
    ctx.fillText(`${st > 0 ? "+" : ""}${st}`, W - pad, y(st) + 3);
  }
  ctx.textAlign = "left";

  // Midline = the speaker's own median pitch.
  ctx.globalAlpha = 0.4;
  ctx.setLineDash([3, 4]);
  ctx.beginPath(); ctx.moveTo(pad, y(0)); ctx.lineTo(W - gutter, y(0)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;

  const line = (values, color, width, dashed) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineJoin = ctx.lineCap = "round";
    ctx.setLineDash(dashed ? [6, 5] : []);
    ctx.beginPath();
    values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
    ctx.stroke();
    ctx.setLineDash([]);
  };

  if (reference) line(reference, muted, 2.5, true);
  if (target) line(target, muted, 2.5, true);
  if (learner) line(learner, accent, 3, false);

  // Legend
  ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
  ctx.fillStyle = muted;
  const legend = reference ? "native" : `target · ${TONE_SHORT[drill.tone]}`;
  ctx.fillText(legend, pad, 14);
  if (learner) {
    ctx.fillStyle = accent;
    ctx.fillText("you", pad + ctx.measureText(legend).width + 12, 14);
  }

  if (!learner) {
    ctx.fillStyle = muted;
    ctx.globalAlpha = 0.75;
    ctx.textAlign = "center";
    ctx.fillText("hold the button and match the dashed line", W / 2, H - 10);
    ctx.textAlign = "left";
    ctx.globalAlpha = 1;
  }

  canvas.setAttribute("aria-label", describePitch(drill, reference, learner, result));
}

/** The chart in words, for anyone who can't see it. */
function describePitch(drill, reference, learner, result) {
  const aim = reference
    ? `the native speaker's recording of ${drill.gp}`
    : `the target shape for ${TONE_LABEL[drill.tone]}`;
  if (!learner) return `Pitch chart. Shows ${aim}. Nothing recorded yet.`;
  const heard = result?.local?.tone;
  return `Pitch chart comparing your attempt with ${aim}. ` +
    (heard === drill.tone
      ? `Your contour matches: ${TONE_SHORT[drill.tone]}.`
      : `Your contour reads as ${heard}, the target is ${TONE_SHORT[drill.tone]}.`);
}

// --- chat --------------------------------------------------------------------

function renderChat() {
  const wrap = el("div", "stack");

  const picker = el("div", "scenarios");
  picker.setAttribute("role", "tablist");
  picker.setAttribute("aria-label", "Scenario");
  S.scenarios.forEach((s) => {
    const b = el("button", "chip", s.key);
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(s.key === S.scenario));
    b.addEventListener("click", () => {
      S.scenario = s.key;
      S.chat = [];
      S.chatError = null;
      render();
    });
    picker.appendChild(b);
  });
  wrap.appendChild(picker);

  const description = S.scenarios.find((s) => s.key === S.scenario)?.description || "";
  wrap.appendChild(el("p", "muted small", description));

  if (!api.state.online) {
    wrap.appendChild(el("div", "notice", "Chat needs the server. Lab mode works offline."));
    return wrap;
  }

  const log = el("div", "chatlog");
  S.chat.forEach((turn) => {
    const row = el("div", `bubble ${turn.role}`);
    if (turn.gp) row.appendChild(el("div", "phrase small", turn.gp));
    if (turn.text) row.appendChild(el("div", null, turn.text));
    if (turn.grammar) row.appendChild(el("div", "grammar", turn.grammar));
    log.appendChild(row);
  });

  if (S.chatError) {
    const row = el("div", "bubble tutor error");
    row.appendChild(el("div", null, S.chatError.message));
    if (S.chatError.hint) row.appendChild(el("div", "bubble-hint", S.chatError.hint));
    log.appendChild(row);
  }

  if (!S.chat.length && !S.chatError) {
    log.appendChild(el("div", "muted small", "Press start — the tutor opens the conversation."));
  }
  wrap.appendChild(log);

  const controls = el("div", "controls");
  const target = S.chat[S.chat.length - 1]?.phraseId;
  const phrase = target ? S.phrases.find((p) => p.id === target) : null;

  if (S.chatError) {
    // The old code left "Hold to reply" on screen after a failure, wired to
    // nothing, because there was no phrase to reply to.
    const retry = el("button", "btn primary", S.chatPending ? "…" : "Try again");
    retry.disabled = S.chatPending;
    retry.addEventListener("click", () => { S.chatError = null; tutorTurn(); });
    controls.appendChild(retry);
  } else if (!S.chat.length) {
    const startBtn = el("button", "btn primary", S.chatPending ? "…" : "Start conversation");
    startBtn.disabled = S.chatPending;
    startBtn.addEventListener("click", () => tutorTurn());
    controls.appendChild(startBtn);
  } else {
    if (phrase?.has_audio) {
      const listen = el("button", "btn ghost", "Listen");
      listen.setAttribute("aria-label", `Play ${phrase.gp}`);
      listen.addEventListener("click", () => playUrl(api.audioUrl(phrase.id)).catch(() => {}));
      controls.appendChild(listen);
    }

    const mic = el("button", "btn primary big", S.chatPending ? "…" : phrase ? micLabel().replace("speak", "reply") : "Waiting…");
    mic.disabled = S.chatPending || !phrase;
    if (phrase && !S.chatPending) bindHold(mic, () => chatAttempt(phrase, mic));
    controls.appendChild(mic);
  }

  wrap.appendChild(controls);
  wrap.appendChild(el("div", "level")).appendChild(el("div", "level-fill"));
  return wrap;
}

async function chatAttempt(phrase, button) {
  if (!S.micReady) {
    button.textContent = "Allowing…";
    try {
      await primeMic();
      S.micReady = true;
      button.textContent = "Hold to reply";
    } catch (_) {
      button.textContent = "Mic blocked — check permissions";
    }
    return;
  }

  S.recording = true;
  button.classList.add("recording");
  button.setAttribute("aria-pressed", "true");
  S.recorder = new Recorder({
    onLevel: (peak) => {
      const fill = document.querySelector(".level-fill");
      if (fill) fill.style.width = `${Math.min(100, peak * 180)}%`;
    },
  });
  const startFailed = S.recorder.start().then(() => false).catch(() => true);

  let settled = false;
  stopRecording = async () => {
    if (settled) return;
    settled = true;
    S.recording = false;
    button.classList.remove("recording");
    button.setAttribute("aria-pressed", "false");
    document.querySelector(".level-fill")?.style.setProperty("width", "0%");

    if (await startFailed) {
      S.micReady = false;
      button.textContent = "Mic blocked — check permissions";
      return;
    }

    const take = await S.recorder.stop();
    if (!take || take.duration < 0.2) {
      button.textContent = "Too short — hold it longer";
      setTimeout(() => (button.textContent = "Hold to reply"), 1600);
      return;
    }

    S.chatPending = true;
    render();

    try {
      S.chatAssessment = await api.submitAttempt(phrase.id, take.samples, take.sampleRate, { transcribe: true });
      S.chat.push({ role: "student", gp: phrase.gp, text: S.chatAssessment.headline });
    } catch (_) {
      S.chat.push({ role: "student", gp: phrase.gp, text: "(couldn't score that)" });
    }
    await tutorTurn();
  };

  const release = () => stopRecording();
  button.addEventListener("pointerup", release, { once: true });
  button.addEventListener("pointercancel", release, { once: true });
}

async function tutorTurn() {
  S.chatPending = true;
  S.chatError = null;
  render();
  try {
    const reply = await api.chat({
      scenario: S.scenario,
      history: S.chat.map((t) => ({ role: t.role, text: t.text || t.gp || "", phrase_id: t.phraseId })),
      assessment: S.chatAssessment,
    });
    S.chat.push({
      role: "tutor",
      text: [reply.feedback, reply.prompt].filter(Boolean).join(" "),
      gp: reply.next_phrase.gp,
      grammar: reply.grammar_note,
      phraseId: reply.next_phrase.id,
    });
    if (reply.next_phrase.id) playUrl(api.audioUrl(reply.next_phrase.id)).catch(() => {});
  } catch (err) {
    S.chatError = describeChatError(err);
    announce(S.chatError.message);
  } finally {
    S.chatPending = false;
    S.chatAssessment = null;
    render();
  }
}

/** A sentence a learner can act on, instead of the raw response body. */
function describeChatError(err) {
  const detail = err?.detail || "";
  if (/GEMINI_API_KEY/i.test(detail)) {
    return {
      message: "The tutor has no API key yet, so it can't talk.",
      hint: "Copy .env.example to .env and put a Google AI Studio key in it. Lab mode works without one.",
    };
  }
  if (err?.status === 429) {
    return { message: "The tutor has hit its free-tier limit for now.", hint: "Try again later, or switch TUTOR_BACKEND to ollama." };
  }
  if (err?.status === 503 || !err?.status) {
    return { message: "Can't reach the tutor.", hint: err?.hint || "Check the server is still running. Lab mode works offline." };
  }
  return { message: "The tutor couldn't answer that.", hint: err?.hint || detail.slice(0, 160) || undefined };
}

// --- progress ----------------------------------------------------------------

let progressData = null;

async function refreshProgress() {
  try { progressData = await api.getProgress(); }
  catch (_) { progressData = null; }
}

function renderProgress() {
  const wrap = el("div", "stack");
  if (!progressData) {
    wrap.appendChild(el("div", "notice", "No progress data — server unreachable."));
    return wrap;
  }

  const s = progressData.summary;
  const head = el("div", "card");
  head.appendChild(el("div", "phrase", String(s.attempts)));
  head.appendChild(el("div", "gloss", `attempts · recent average ${s.recent_average ?? "—"}`));
  wrap.appendChild(head);

  wrap.appendChild(renderCalibration(s));

  const entries = Object.entries(s.contrasts);
  if (!entries.length) {
    wrap.appendChild(el("div", "muted small", "Do some drills and your weak spots appear here."));
    return wrap;
  }

  wrap.appendChild(el("h3", null, "Mastery by contrast"));
  entries.forEach(([name, c]) => {
    const row = el("div", "mastery");
    const label = el("div", "row small");
    label.appendChild(el("span", null, name));
    label.appendChild(el("span", "muted",
      `${Math.round(c.mastery * 100)}%${c.confident ? "" : " (few attempts)"}`));
    row.appendChild(label);

    const bar = el("div", "progressbar");
    const fill = el("div", `progressbar-fill ${c.mastery < 0.7 ? "weak" : ""}`);
    fill.style.width = `${Math.round(c.mastery * 100)}%`;
    bar.appendChild(fill);
    bar.setAttribute("role", "progressbar");
    bar.setAttribute("aria-label", `${name} mastery`);
    bar.setAttribute("aria-valuenow", String(Math.round(c.mastery * 100)));
    row.appendChild(bar);
    wrap.appendChild(row);
  });

  return wrap;
}

/**
 * Calibration, with a button.
 *
 * This screen has always said "not calibrated" and always been right, because
 * there was no way to do it from the app — `/api/calibrate` existed and nothing
 * ever called it.
 */
function renderCalibration(summary) {
  const card = el("div", "feedback");

  if (summary.calibrated && !S.calibrateMessage) {
    const row = el("div", "row");
    row.appendChild(el("span", "small", `Calibrated — your median pitch is ${api.medianF0()?.toFixed(0) ?? "set"} Hz.`));
    const again = el("button", "btn ghost small", "Redo");
    again.style.flex = "0 0 auto";
    again.addEventListener("click", () => startCalibration());
    row.appendChild(again);
    card.appendChild(row);
    return card;
  }

  card.appendChild(el("p", "note",
    S.calibrateMessage ||
    "Tone is measured in semitones from your own median pitch — that's what lets you be " +
    "scored against a native speaker in a different octave. Read a sentence aloud to set it."));

  const button = el("button", "btn primary",
    S.calibrating ? "Recording — release when done" : "Hold and read a sentence aloud");
  if (S.calibrating) button.classList.add("recording");
  bindHold(button, () => calibrateTake(button));
  card.appendChild(button);

  const level = el("div", "level");
  level.appendChild(el("div", "level-fill"));
  level.style.marginTop = "10px";
  card.appendChild(level);

  return card;
}

async function calibrateTake(button) {
  if (!S.micReady) {
    try { await primeMic(); S.micReady = true; S.calibrateMessage = "Microphone ready — now hold and read a sentence."; }
    catch (_) { S.calibrateMessage = "Microphone blocked — allow access in your browser settings."; }
    render();
    return;
  }

  S.calibrating = true;
  S.recording = true;
  button.classList.add("recording");
  button.textContent = "Recording — release when done";

  S.recorder = new Recorder({
    onLevel: (peak) => {
      const fill = document.querySelector(".level-fill");
      if (fill) fill.style.width = `${Math.min(100, peak * 180)}%`;
    },
  });
  const startFailed = S.recorder.start().then(() => false).catch(() => true);

  let settled = false;
  stopRecording = async () => {
    if (settled) return;
    settled = true;
    S.recording = false;
    S.calibrating = false;

    if (await startFailed) {
      S.micReady = false;
      S.calibrateMessage = "Microphone blocked — allow access in your browser settings.";
      render();
      return;
    }

    const take = await S.recorder.stop();
    if (!take || take.duration < 1.5) {
      S.calibrateMessage = "Too short — a full sentence gives a stable median. Try again.";
      render();
      return;
    }

    S.calibrateMessage = "Measuring…";
    render();
    try {
      const result = await api.calibrate(take.samples, take.sampleRate);
      S.calibrateMessage = null;
      await refreshProgress();
      announce(`Calibrated at ${Math.round(result.median_f0)} hertz.`);
    } catch (err) {
      S.calibrateMessage = err?.detail || "Couldn't measure that — try reading a longer sentence.";
    }
    render();
  };

  const release = () => stopRecording();
  button.addEventListener("pointerup", release, { once: true });
  button.addEventListener("pointercancel", release, { once: true });
}

// --- resize ------------------------------------------------------------------

/*
 * A full re-render on resize threw away focus and restarted the canvas every
 * time the mobile URL bar collapsed. The canvas is the only thing whose layout
 * actually depends on width, so redraw just that, and only after the resize
 * settles.
 */
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (S.mode === "lab" && liveCanvas?.canvas.isConnected) {
      drawPitch(liveCanvas.canvas, liveCanvas.drill);
    }
  }, 150);
});

boot();
