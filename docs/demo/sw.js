/* Two jobs.
   1. Add the headers that let the page use several CPU threads (cross-origin isolation).
      GitHub Pages cannot set headers itself; every file of the demo is same-origin.
   2. Keep the models and the runtime file after the first download, so a second visit starts quickly.
      Bump CACHE when a model file changes, so old copies are dropped. */
const CACHE = 'p2e-models-v1';
const KEEP = /\/(weights\/[^/]+\.onnx|ort\/[^/]+\.(wasm|mjs))$/;

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(
  caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith('p2e-models-') && k !== CACHE).map(k => caches.delete(k))))
    .then(() => self.clients.claim())));

function isolate(res) {
  if (res.status === 0) return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, {status: res.status, statusText: res.statusText, headers: h});
}

async function cached(r) {
  const c = await caches.open(CACHE);
  const hit = await c.match(r.url);
  if (hit) return hit;
  const res = await fetch(r);
  if (res.ok && res.status === 200) c.put(r.url, res.clone()).catch(() => {});
  return res;
}

self.addEventListener('fetch', e => {
  const r = e.request;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;
  const u = new URL(r.url);
  if (u.origin !== self.location.origin) return;
  const keep = r.method === 'GET' && !r.headers.has('range') && KEEP.test(u.pathname);
  e.respondWith((keep ? cached(r) : fetch(r)).then(isolate));
});
