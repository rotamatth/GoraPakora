/**
 * Recording studio.
 *
 * Two jobs: the native speaker records the answer key, and the learner records
 * a pitch baseline. Same page, different role.
 *
 * Capturing against a known phrase id instead of splitting a long session file
 * afterwards removes the two failure modes that would quietly ruin the answer
 * key — a one-entry alignment offset mislabelling everything after it, and lossy
 * re-encoding in transit destroying the f0 data.
 *
 * Takes are written to IndexedDB first and uploaded in the background, so
 * closing the browser, losing the tunnel or the Mac going to sleep mid-session
 * costs nothing. She can record the whole thing offline and sync later.
 */

import { Recorder, play, unlock, isSupported } from "./audio.js";
import { track } from "./pitch.js";

const TAKES = 3;
const DB_NAME = "gorapakora-takes";
const STORE = "queue";

const S = {
  role: "reference",
  phrases: [],
  section: null,
  index: 0,
  take: 1,
  recorder: null,
  recording: false,
  lastTake: null,
  lastCheck: null,
  status: {},
  pending: 0,
  uploading: false,
  online: navigator.onLine,
};

const $ = (s) => document.querySelector(s);
const el = (t, c, x) => {
  const n = document.createElement(t);
  if (c) n.className = c;
  if (x !== undefined) n.textContent = x;
  return n;
};

// --- local queue -------------------------------------------------------------

let dbPromise = null;

function db() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(STORE)) {
          req.result.createObjectStore(STORE, { keyPath: "key" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbPromise;
}

async function tx(mode, fn) {
  const conn = await db();
  return new Promise((resolve, reject) => {
    const t = conn.transaction(STORE, mode);
    const result = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(result?.result ?? result);
    t.onerror = () => reject(t.error);
  });
}

async function enqueue(phraseId, take, role, samples, sampleRate) {
  const key = `${role}:${phraseId}:${take}`;
  await tx("readwrite", (store) =>
    store.put({ key, phraseId, take, role, sampleRate, pcm: samples.buffer, at: Date.now() })
  );
  await refreshPending();
}

async function queued() {
  return tx("readonly", (store) => store.getAll());
}

async function dequeue(key) {
  await tx("readwrite", (store) => store.delete(key));
}

async function refreshPending() {
  S.pending = (await queued()).length;
  const badge = $("#pending");
  if (badge) {
    badge.textContent = S.pending ? `${S.pending} to upload` : "all uploaded";
    badge.classList.toggle("warn", S.pending > 0);
  }
}

// --- upload ------------------------------------------------------------------

async function flush() {
  if (S.uploading || !navigator.onLine) return;
  S.uploading = true;

  try {
    for (const item of await queued()) {
      const form = new FormData();
      form.append("phrase_id", item.phraseId);
      form.append("take", String(item.take));
      form.append("role", item.role);
      form.append("sample_rate", String(item.sampleRate));
      form.append("audio", new Blob([item.pcm], { type: "application/octet-stream" }), "a.pcm");

      const res = await fetch("/api/record", { method: "POST", body: form });
      if (res.ok) {
        await dequeue(item.key);
      } else if (res.status === 422) {
        // Server judged the audio unusable. Dropping it is right — it would
        // pollute the answer key — but the phrase must be re-recorded, so
        // clear it from the done map rather than leaving it looking complete.
        await dequeue(item.key);
        const n = S.status.takes?.[item.phraseId];
        if (n) S.status.takes[item.phraseId] = Math.max(0, n - 1);
      } else {
        break; // server trouble — keep the rest queued and retry later
      }
    }
    await loadStatus();
  } catch (_) {
    /* offline — the queue is the point */
  } finally {
    S.uploading = false;
    await refreshPending();
    render();
  }
}

window.addEventListener("online", () => { S.online = true; flush(); });
window.addEventListener("offline", () => { S.online = false; render(); });

// --- data --------------------------------------------------------------------

const CACHE = "gorapakora.record.phrases.v1";

async function loadPhrases() {
  try {
    const { phrases } = await (await fetch("/api/phrases")).json();
    localStorage.setItem(CACHE, JSON.stringify(phrases));
    return phrases;
  } catch (_) {
    const raw = localStorage.getItem(CACHE);
    return raw ? JSON.parse(raw) : [];
  }
}

async function loadStatus() {
  try {
    S.status = await (await fetch(`/api/record/status?role=${S.role}`)).json();
  } catch (_) {
    S.status = S.status.takes ? S.status : { takes: {}, sections: {} };
  }
}

function sections() {
  return [...new Set(S.phrases.map((p) => p.section))];
}

function inSection() {
  return S.phrases.filter((p) => p.section === S.section);
}

function takesDone(phraseId) {
  return S.status.takes?.[phraseId] || 0;
}

/** First phrase in the section that still needs takes. */
function firstIncomplete() {
  const list = inSection();
  const i = list.findIndex((p) => takesDone(p.id) < TAKES);
  return i === -1 ? 0 : i;
}

// --- boot --------------------------------------------------------------------

async function boot() {
  if (!isSupported()) {
    $("#app").innerHTML = `<div class="notice error">This browser can't record audio. Use Safari on iPhone.</div>`;
    return;
  }

  S.role = new URLSearchParams(location.search).get("role") === "learner" ? "learner" : "reference";
  S.phrases = await loadPhrases();
  await loadStatus();
  await refreshPending();
  S.section = sections()[0] || null;
  S.index = firstIncomplete();
  S.take = takesDone(inSection()[S.index]?.id) + 1;
  render();
  flush();
}

// --- render ------------------------------------------------------------------

function render() {
  const app = $("#app");
  app.innerHTML = "";

  const list = inSection();
  if (!list.length) {
    app.appendChild(el("div", "notice", "No phrases loaded. Connect once to download the list."));
    return;
  }

  const wrap = el("div", "stack");
  wrap.appendChild(renderHeader());

  const phrase = list[Math.min(S.index, list.length - 1)];
  const done = takesDone(phrase.id);

  const card = el("div", "card record-card");

  if (S.role === "reference") {
    // She reads Gurmukhi. The learner never sees this screen.
    card.appendChild(el("div", "gurmukhi", phrase.gurmukhi || phrase.gp));
    card.appendChild(el("div", "gloss", phrase.english));
  } else {
    card.appendChild(el("div", "phrase", phrase.gp));
    card.appendChild(el("div", "gloss", phrase.english));
  }

  if (phrase.notes) card.appendChild(el("div", "hint", phrase.notes));

  const dots = el("div", "takes");
  for (let i = 1; i <= TAKES; i++) {
    dots.appendChild(el("span", `dot${i <= done ? " filled" : ""}${i === S.take ? " current" : ""}`));
  }
  card.appendChild(dots);
  card.appendChild(el("div", "small muted", `Take ${Math.min(S.take, TAKES)} of ${TAKES}`));
  wrap.appendChild(card);

  if (S.lastCheck) wrap.appendChild(renderCheck());

  const controls = el("div", "controls");
  const mic = el("button", "btn primary big", "Hold to record");
  bindHold(mic, phrase);
  controls.appendChild(mic);
  wrap.appendChild(controls);

  wrap.appendChild(el("div", "level")).appendChild(el("div", "level-fill"));

  const row = el("div", "controls");
  const back = el("button", "btn ghost", "← Back");
  back.disabled = S.index === 0;
  back.addEventListener("click", () => { S.index--; S.take = takesDone(list[S.index].id) + 1; S.lastCheck = null; render(); });
  row.appendChild(back);

  const replay = el("button", "btn ghost", "Play back");
  replay.disabled = !S.lastTake;
  replay.addEventListener("click", () => play(S.lastTake.samples, S.lastTake.sampleRate));
  row.appendChild(replay);

  const skip = el("button", "btn ghost", "Skip →");
  skip.addEventListener("click", () => advance(true));
  row.appendChild(skip);
  wrap.appendChild(row);

  wrap.appendChild(renderProgress(list));
  $("#app").appendChild(wrap);
}

function renderHeader() {
  const box = el("div", "stack");

  const modes = el("div", "scenarios");
  [["reference", "Native speaker"], ["learner", "My baseline"]].forEach(([key, label]) => {
    const b = el("button", `chip${S.role === key ? " active" : ""}`, label);
    b.addEventListener("click", async () => {
      S.role = key;
      history.replaceState(null, "", `?role=${key}`);
      await loadStatus();
      S.index = firstIncomplete();
      S.take = 1;
      S.lastCheck = null;
      render();
    });
    modes.appendChild(b);
  });
  box.appendChild(modes);

  const tabs = el("div", "scenarios");
  sections().forEach((name) => {
    const s = S.status.sections?.[name];
    const label = s ? `${name} ${s.complete}/${s.total}` : name;
    const b = el("button", `chip${S.section === name ? " active" : ""}`, label);
    b.addEventListener("click", () => {
      S.section = name;
      S.index = firstIncomplete();
      S.take = takesDone(inSection()[S.index]?.id) + 1;
      S.lastCheck = null;
      render();
    });
    tabs.appendChild(b);
  });
  box.appendChild(tabs);
  return box;
}

function renderCheck() {
  const c = S.lastCheck;
  const box = el("div", `feedback ${c.ok ? "" : "bad"}`);
  const head = el("div", `verdict ${c.ok ? "good" : "again"}`);
  head.appendChild(el("span", "verdict-word", c.ok ? "Kept" : "Redo that one"));
  box.appendChild(head);
  box.appendChild(el("p", "note", c.message));
  return box;
}

function renderProgress(list) {
  const complete = list.filter((p) => takesDone(p.id) >= TAKES).length;
  const box = el("div", "stack");
  const label = el("div", "row small muted");
  label.appendChild(el("span", null, `${complete} of ${list.length} phrases done in ${S.section}`));
  label.appendChild(el("span", null, S.online ? "" : "offline — saved on device"));
  box.appendChild(label);

  const bar = el("div", "progressbar");
  const fill = el("div", "progressbar-fill");
  fill.style.width = `${(complete / list.length) * 100}%`;
  bar.appendChild(fill);
  box.appendChild(bar);

  if (S.role === "learner" && complete >= 10) {
    const btn = el("button", "btn", "Set my pitch baseline from these");
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.textContent = "Calculating…";
      try {
        const r = await (await fetch("/api/record/calibrate-from-takes", { method: "POST" })).json();
        btn.textContent = `Baseline set: ${r.median_f0} Hz`;
      } catch (_) {
        btn.textContent = "Failed — needs the server";
        btn.disabled = false;
      }
    });
    box.appendChild(btn);
  }
  return box;
}

// --- recording ---------------------------------------------------------------

/**
 * Local quality gate. Catching a dud here means she re-does one take now,
 * rather than discovering after ninety minutes that a section is unusable.
 */
function check(take) {
  if (!take) {
    return { ok: false, message: "Microphone didn't start — allow access, then hold again." };
  }
  const { samples, sampleRate, duration } = take;
  let peak = 0;
  for (let i = 0; i < samples.length; i++) peak = Math.max(peak, Math.abs(samples[i]));

  if (duration < 0.2) return { ok: false, message: "Too short — hold the button while you speak." };
  if (duration > 8) return { ok: false, message: "Very long — was the button held down after you finished?" };
  if (peak >= 0.99) return { ok: false, message: "Too loud, the sound is distorting. Move back a bit." };
  if (peak < 0.03) return { ok: false, message: "Too quiet — move closer to the phone." };

  const f0 = track(samples, sampleRate);
  const voiced = f0.filter((v) => v > 0).length / Math.max(f0.length, 1);
  if (voiced < 0.25) {
    return { ok: false, message: "Couldn't hear clear speech — try again, somewhere quieter." };
  }

  return {
    ok: true,
    message: `Good — ${duration.toFixed(1)}s, clear voice${peak > 0.9 ? ", quite loud though" : ""}.`,
  };
}

function bindHold(button, phrase) {
  const start = async (e) => {
    e.preventDefault();
    if (S.recording) return;
    S.recording = true;
    button.classList.add("recording");
    button.textContent = "Recording… release when done";
    S.recorder = new Recorder({
      onLevel: (peak) => {
        const fill = document.querySelector(".level-fill");
        if (fill) fill.style.width = `${Math.min(100, peak * 180)}%`;
      },
    });
    try {
      await S.recorder.start();
    } catch (_) {
      S.recording = false;
      button.classList.remove("recording");
      button.textContent = "Microphone blocked — allow access and reload";
    }
  };

  const stop = async (e) => {
    e.preventDefault();
    if (!S.recording) return;
    S.recording = false;
    button.classList.remove("recording");
    button.textContent = "Hold to record";
    document.querySelector(".level-fill")?.style.setProperty("width", "0%");

    const take = await S.recorder.stop();
    S.lastTake = take;
    S.lastCheck = check(take);

    if (S.lastCheck.ok) {
      await enqueue(phrase.id, S.take, S.role, take.samples, take.sampleRate);
      S.status.takes = S.status.takes || {};
      S.status.takes[phrase.id] = Math.max(takesDone(phrase.id), S.take);
      advance(false);
      flush();
    } else {
      render();
    }
  };

  button.addEventListener("pointerdown", (e) => {
    // Capture keeps the gesture bound to this button, so sliding a few pixels
    // off it mid-word doesn't silently end the take.
    try { button.setPointerCapture(e.pointerId); } catch (_) { /* older Safari */ }
    start(e);
  });
  button.addEventListener("pointerup", stop);
  button.addEventListener("pointercancel", stop);
  button.addEventListener("contextmenu", (e) => e.preventDefault());
}

function advance(skipPhrase) {
  const list = inSection();
  if (skipPhrase || S.take >= TAKES) {
    S.index = Math.min(S.index + 1, list.length - 1);
    S.take = takesDone(list[S.index].id) + 1;
    S.lastTake = null;
  } else {
    S.take += 1;
  }
  render();
}

boot();
