/* Offline shell. Lab mode is meant to work with no server at all — cache the
   app itself and the native audio clips as they're played, so a drill you've
   done once is repeatable on a train with no signal. */
const SHELL = "gorapakora-shell-v2";
const AUDIO = "gorapakora-audio-v1";
const SHELL_FILES = ["/", "/index.html", "/styles.css", "/js/app.js", "/js/api.js", "/js/audio.js", "/js/pitch.js", "/record.html", "/js/record.js", "/manifest.webmanifest"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== SHELL && k !== AUDIO).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;

  // Native recordings: cache-first and kept, they never change.
  if (url.pathname.startsWith("/api/audio/")) {
    event.respondWith(
      caches.open(AUDIO).then(async (cache) => {
        const hit = await cache.match(event.request);
        if (hit) return hit;
        const res = await fetch(event.request);
        if (res.ok) cache.put(event.request, res.clone());
        return res;
      })
    );
    return;
  }

  // Everything else API: network only — scores and profile must never be stale.
  if (url.pathname.startsWith("/api/")) return;

  // App shell: network-first so updates land, cache as the offline fallback.
  event.respondWith(
    fetch(event.request)
      .then((res) => {
        if (res.ok) caches.open(SHELL).then((c) => c.put(event.request, res.clone()));
        return res;
      })
      .catch(() => caches.match(event.request).then((hit) => hit || caches.match("/index.html")))
  );
});
