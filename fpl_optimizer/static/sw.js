// FPL Optimizer service worker
// Strategi (K8):
//   - Navigasjon/HTML: network-first med timeout → alltid nyeste deploy når
//     nett finnes; cachet skall kun som offline-fallback.
//   - /static/*: stale-while-revalidate (versjonert via CACHE_VERSION).
//   - /api/*: network-first med cache-fallback (merket X-From-SW-Cache).
//   - Eksterne domener, /health, cron-endepunkter: passthrough.
//
// CACHE_VERSION bumpes ved hver endring i denne fila; ny SW tar over med
// skipWaiting + clients.claim, og klienten får beskjed via postMessage.

const CACHE_VERSION = 'v5-netfirst';
const STATIC_CACHE = `fpl-static-${CACHE_VERSION}`;
const API_CACHE = `fpl-api-${CACHE_VERSION}`;
const HTML_CACHE = `fpl-html-${CACHE_VERSION}`;
const NAV_TIMEOUT_MS = 4000;
const API_CACHE_MAX = 80;

const STATIC_PATHS = [
  '/static/manifest.webmanifest',
  '/static/icon-192.png',
  '/static/icon-512.png',
  '/static/icon-192.svg',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    Promise.all([
      caches.open(STATIC_CACHE).then(c => Promise.allSettled(STATIC_PATHS.map(p => c.add(p)))),
      caches.open(HTML_CACHE).then(c => c.add(new Request('/', { cache: 'reload' })).catch(() => null)),
    ]).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => !k.endsWith(CACHE_VERSION)).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
      .then(() => self.clients.matchAll({ type: 'window' }))
      .then(clients => clients.forEach(c => c.postMessage({ type: 'sw-updated', version: CACHE_VERSION })))
  );
});

// Web Push
self.addEventListener('push', (event) => {
  let data = {};
  try {
    data = event.data ? event.data.json() : {};
  } catch (e) {
    data = { title: 'FPL Optimizer', body: event.data ? event.data.text() : '' };
  }
  const options = {
    body: data.body || '',
    icon: '/static/icon-192.png',
    badge: '/static/icon-192.png',
    data: { url: data.url || '/' },
    tag: data.tag || 'fpl-default',
    renotify: !!data.renotify,
  };
  event.waitUntil(self.registration.showNotification(data.title || 'FPL Optimizer', options));
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const url = (event.notification.data && event.notification.data.url) || '/';
  event.waitUntil(
    self.clients.matchAll({ type: 'window' }).then(clients => {
      for (const c of clients) {
        if (c.url.includes(self.location.origin) && 'focus' in c) {
          c.navigate(url);
          return c.focus();
        }
      }
      if (self.clients.openWindow) return self.clients.openWindow(url);
    })
  );
});

function timeout(ms) {
  return new Promise((_, reject) => setTimeout(() => reject(new Error('timeout')), ms));
}

async function trimCache(name, max) {
  const cache = await caches.open(name);
  const keys = await cache.keys();
  for (let i = 0; i < keys.length - max; i++) await cache.delete(keys[i]);
}

async function networkFirstHtml(req) {
  try {
    const resp = await Promise.race([fetch(req), timeout(NAV_TIMEOUT_MS)]);
    if (resp.ok) {
      const copy = resp.clone();
      caches.open(HTML_CACHE).then(c => c.put('/', copy));
    }
    return resp;
  } catch (e) {
    const cached = await caches.match('/', { cacheName: HTML_CACHE });
    return cached || new Response('<h1>Offline</h1><p>Ingen nettforbindelse.</p>', {
      status: 503, headers: { 'Content-Type': 'text/html; charset=utf-8' },
    });
  }
}

async function networkFirstApi(req) {
  try {
    const resp = await fetch(req);
    if (resp.ok) {
      const copy = resp.clone();
      caches.open(API_CACHE).then(c => c.put(req, copy)).then(() => trimCache(API_CACHE, API_CACHE_MAX));
    }
    return resp;
  } catch (e) {
    const cached = await caches.match(req, { cacheName: API_CACHE });
    if (cached) {
      const headers = new Headers(cached.headers);
      headers.set('X-From-SW-Cache', '1');
      return new Response(await cached.blob(), { status: cached.status, headers });
    }
    return new Response(JSON.stringify({ error: 'offline', cached: false }), {
      status: 503, headers: { 'Content-Type': 'application/json' },
    });
  }
}

async function staleWhileRevalidate(req) {
  const cached = await caches.match(req, { cacheName: STATIC_CACHE });
  const network = fetch(req).then(resp => {
    if (resp.ok) {
      const copy = resp.clone();
      caches.open(STATIC_CACHE).then(c => c.put(req, copy));
    }
    return resp;
  }).catch(() => cached);
  return cached || network;
}

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname === '/health' || url.pathname === '/sw.js' || url.pathname.startsWith('/api/predictions/')) return;

  if (req.mode === 'navigate' || (req.headers.get('accept') || '').includes('text/html')) {
    event.respondWith(networkFirstHtml(req));
    return;
  }
  if (url.pathname.startsWith('/api/')) {
    event.respondWith(networkFirstApi(req));
    return;
  }
  if (url.pathname.startsWith('/static/')) {
    event.respondWith(staleWhileRevalidate(req));
  }
});
