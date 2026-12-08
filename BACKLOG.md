# FPL Optimizer — Backlog

**North star:** Fantasy Premier League. Gode råd. Hjelpe brukeren oppnå best mulig resultater.
Hver feature måles mot: *gjør den brukerens FPL-rang bedre, eller gjør den ikke det?*

---

## Best-in-class-veikart — gjenstående (per 2026-12-06)

Kilde: [`docs/vurdering-2026-12.md`](docs/vurdering-2026-12.md). Regler og Definition of Done: [`AGENTS.md`](AGENTS.md).
Prioritet: **P0** = blokkerer deploy/drift · **P1** = neste leveranse · **P2** = viktig løft · **P3** = fundament/nice-to-have.
Rolle = under-agent i `.claude/agents/`.

### Levert på branch `arena/3ce2f927-fpl-optimizer` (ikke merget til master ennå)

- [x] **K1–K4** xPts-motor (`xpts.py`), kaptein/optimizer/transfers/multi-GW på xPts, per-90-composite kun til visning, doble chips + DEFCON — `15c1f5f`
- [x] Backtester 2024-25/2025-26/2026-27 + `docs/model.md` — `15c1f5f`
- [x] Agent-oppsett: `AGENTS.md`, ny `CLAUDE.md`, roller i `.claude/agents/`, PR-mal, CI (ruff · template-sjekk · pytest · gunicorn) — `a605ac7`
- [x] **K5** `esc()` på navn/lag/nyheter (48 steder) · **K6** `require_admin` (fail closed), eier-token per lag-ID, rate limit — `a605ac7`
- [x] **K7** `db.py` (Postgres via `DATABASE_URL`, ellers SQLite) for prefs/watchlist/push — `a605ac7`
- [x] **K8** service worker network-first for HTML · **K9** ny bunnmeny + Utforsk-ark, hash-ruting, fokusfeller — `a605ac7`
- [x] **K10** pinnede avhengigheter, `gunicorn.conf.py` (gthread), gzip, CSP/sikkerhetshoder, PNG-ikoner, `lang="nb"`, `--warn-tint`, dobbel skip-link — `a605ac7`
- [x] Chip-MC ex ante (rettet oppblåste gevinster), «Vent»-råd, chip-kort i UI rettet · planner ~4× raskere + hold-plan-feil rettet — `4b2aede`

### P0 · Før/ved deploy (manuelt — Robert)

- [ ] **Merge branchen til master** etter review (åpne PR, sjekk at CI er grønn).
- [ ] **`CRON_TOKEN`**: Render genererer verdien (`generateValue` i `render.yaml`). Kopier den til GitHub-secret `CRON_TOKEN` — ellers får `predictions-snapshot.yml` 401.
- [ ] **`DATABASE_URL`**: opprett gratis Postgres (Neon/Supabase/Render) og sett i Render. Uten den forsvinner innstillinger/push ved hver redeploy.
- [ ] Sjekk at Render bruker ny startkommando (`gunicorn -c gunicorn.conf.py …`) og healthcheck `/health`.
- [ ] Røyktest i prod: `/#/kaptein`, Utforsk-arket, lagre innstillinger (skal gi `X-Owner-Token`), `curl -X POST …/api/cache/invalidate` uten token → 401/503.
- [ ] Eksisterende brukere: første lagring etter deploy «claimer» lag-ID-et for enheten. Ved behov for reset: slett rad i `team_owners` (eller send `X-Cron-Token`).

### P1 · Neste leveranse (levert — `fb60ed3`)

- [x] **Plan-flate: vis bytte-alternativer** fra `/api/optimize` — `free_transfers`, `plans` (0–N bytter med brutto/netto gevinst, hit, rull-verdi) og `best_plan` som «Anbefalt». Kort per alternativ med ut → inn og xPts-gevinst. *(frontend)*
- [x] **Multi-GW-tabell: vis alle bytter per GW** (i dag bare `transfer_out/in` = første bytte), kaptein per GW og bank. *(frontend)*
- [x] **«Hvorfor»-forklaring av xPts** på spillerkort/-modal: stablet bar fra `xpts_breakdown` (spilletid, mål, assist, CS, DEFCON, bonus, kort) + kampene i `xpts_fixtures`. *(frontend)*
- [x] Erstatt «Score/composite»-kolonner i topplister og tabeller med xPts (composite kun i forklaring). *(frontend)*
- [x] Playwright-/puppeteer-røyktest i CI for de fem flatene mot mock-data (fanger runtime-JS-feil som `node --check` ikke ser). *(platform)*

### P2 · Visuelt løft og IA (Fase 2)

- [ ] **Gameweek-cockpit på Hjem**: deadline-nedtelling, rang, tre beslutningskort (kaptein · bytte · benk/chip) med xPts, p10–p90 og én «fordi …»-setning, knapper «Godta plan» / «Juster». *(frontend)*
- [ ] **Pitch som helt**: fullbredde på mobil, xPts-chip og 3 FDR-prikker per spiller; live-poeng under GW. *(frontend)*
- [ ] **Design-token-codemod**: ~686 rå `font-size` → `--fs-*`, ~384 hex → tokens, ~959 inline-stiler → klasser. Skript + visuell diff. *(frontend)*
- [ ] **Komponentbibliotek i CSS**: `card`, `stat`, `pill`, `player-chip`, `fixture-chip`, `delta`, `sheet`, `skeleton`. *(frontend)*
- [ ] **Ett ikonsett** (Lucide-stil SVG) i stedet for ~100 emoji-entiteter (vises som tomme bokser uten emoji-font). *(frontend)*
- [ ] **SVG-hjelpere** `sparkline`, `bar`, `band`, `fdrStrip`; fargeblind-vennlig FDR-skala. *(frontend)*
- [ ] **Bunnark i stedet for modaler** på mobil; sticky «Bekreft bytte». Krymp toppstripen til navn · rang · deadline. *(frontend)*
- [ ] **Full i18n via ordbok** — fjern inline `isNo ? … : …` (hundrevis), alle strenger i `I18N.no/en`. *(frontend)*
- [ ] **Rydd skjulte/legacy features**: bestem skjebne for Bet Builder, Match Centre, Prediction Tracker, Draft (innlem i Utforsk eller slett). *(frontend + Robert)*
- [ ] Gjenstående `innerHTML` uten escaping (318 steder totalt): innfør tagged template `html\`` som escaper som standard og migrer. *(frontend)*
- [ ] A11y-runde: kontrast ≥ 4,5:1 i begge temaer, touch-mål ≥ 44 px, `prefers-reduced-motion`, `<div onclick>` → `<button>` (268 stk.). Mål Lighthouse a11y > 95. *(frontend)*

### P2 · Funksjoner som flytter rang (Fase 3)

- [x] **Push-varsler i drift**: `push_jobs.py` + `POST /api/cron/push/<deadline|injury|price>`, `.github/workflows/cron-jobs.yml` (deadline/skade hver time, pris 02:20, precompute hver 3. time), egne prefs per type, døde abonnement ryddes — `8b04839`. *Gjenstår manuelt: VAPID-nøkler i Render + `APP_URL`/`CRON_TOKEN` som GH-secrets (se AA).*
- [x] **«Godta plan»-flyt**: `plan_log.py` (db.py), `POST /api/plan/accept` (eier-token, kun neste GW), `GET /api/plan/history/<id>` med vurdering etter GW (fulgt/delvis/ikke, bytte- og kapteinsdelta), knapp på plan-kort, seksjon i Arkiv — `a09821a`
- [x] **Live-GW-modus**: `live_gw.py` (bonus etter BPS, autobytter med formasjonsregler, VC tar over, live minilige-tabell), `GET /api/live/<id>/summary`, live-kort på Hjem med 60 s polling; rettet bonusfordeling ved likt BPS — `39c8657`
- [x] **EO-bevisst kaptein**: `league_eo` + `eo_captain_options`, `GET /api/league/<id>/captain-eo`, anbefalt holdning etter avstand til lederen, tabell i Kaptein — `eee2b67`
- [x] **Prisendringsprognose**: `price_forecast.py`, `GET /api/price-forecast[?user_id=]` (lag + watchlist), kort og piller i Priser — `01aa394`
- [x] **Chip-vinduer fra `bootstrap["chips"]`** (vilkårlig antall sett/split, ukjente chips rapporteres) — `7dcf4cd`
- [x] **Ærlighet/Arkiv**: per-spiller xPts og `ep_next` logges ved deadline; MAE/bias per GW, vår kaptein mot FPLs ep_next-kaptein, bytte-ROI over 3 GW, historiske backtester (også der vi taper); `GET /api/predictions/honesty` + seksjon i Arkiv — `54ac090`

### P2 · Modell og optimering

- [x] Sjekk xPts-nivå for toppspisser mot ekte data (Haaland ~6 i mock virker lavt; forsvarere topper pga. DEFCON + CS + `ep_blend`). Vurder `ep_blend` kun når `ep_next` er ferskt. *(model)* — `ep_blend` kun nedover (`ep_blend_cap`), backtestet — `e47047e`
- [x] Kalibrering per posisjon (bias −0,07 til −0,09 totalt; sjekk per pos/prisklasse). *(model)* — `attack_scale` per posisjon — `e47047e`
- [x] Usikkerhet: p10–p90 per spiller fra `uncertainty.py` koblet til xPts (brukes av cockpit-kortene). *(model)* — eksakt poengfordeling i `xpts_dist.py`, bånd i API/UI — `e47047e`
- [x] Planner: warm start / incumbent fra enkeltrunde-optimering for å kutte rot-heuristikk (~2–3 s per profil på én kjerne); vurder forhåndsberegning i cron for kjente brukere. *(optimizer)* — MIP-start implementert (`HiGHSWarm`; ga ikke målbar gevinst), delt multi-GW-cache + `/api/cron/precompute` — `8b04839`
- [ ] Planner: modeller benkerekkefølge/autobytte-verdi og chips (BB/FH/WC) inne i flerrunde-MILP-en. *(optimizer)*
- [x] Rang-simulering og chip-MC forhåndsberegnet i cron + cache for tunge kall: `shared_cache`-dekorator (delt SQLite, nøkkel per parametre + neste GW, `?fresh=1`), varmet av `/api/cron/precompute`. *(platform)*

### P3 · Fundament (Fase 4)

- [ ] **Splitt `web.html`** (~15k linjer, 870 KB) i `static/css/*.css` + `static/js/*.js` (ES-moduler) med filhash for cache-busting; flytt inline `onclick` til event delegation (kreves for å fjerne `'unsafe-inline'` fra CSP). *(frontend)*
- [ ] **Splitt `web.py`** (~4k linjer) i Flask-blueprints (`routes/players.py`, `league.py`, `plan.py`, `push.py`, `admin.py`). *(platform)*
- [ ] Én delt `httpx.Client` med retry/backoff i `api.py`. *(platform)*
- [ ] Input-validering på alle endepunkter (typer/grenser) + strukturerte feilsvar; ikke lek `str(e)` til klient. *(platform)*
- [ ] Strukturert logging + enkel feilrapportering (f.eks. Sentry free) og responstidsmåling per endepunkt. *(platform)*
- [ ] `CACHE_VERSION` i `sw.js` fra git-SHA ved oppstart i stedet for manuell bump. *(platform)*
- [ ] Testdekning: snapshot-test av xPts for faste spillere, API-kontrakttester for `/api/optimize` og `/api/multi-gw`. *(platform + reviewer)*
- [ ] Lighthouse i CI (mål: ytelse > 85, a11y > 95 på mobil). *(platform)*

### Målinger (følges opp per GW)

Kapteinsfangst · xPts-MAE vs `ep_next` · transfer-ROI over 3 GW · tid til første svar på Hjem (< 3 s på 4G) · andel «Godta plan» · push-opt-in · Lighthouse · grønn CI.

---

## Gjenstående oppgaver (per 2026-05-02)

Funksjonaliteten er ferdig utviklet — disse punktene er **aktivering og drift**.

### A · Aktiver push-varsler (krever VAPID-keys)

Push-stack (`push_notifications.py` + service worker) er bygget og deployet,
men trenger VAPID-nøkler for å faktisk sende varsler. Se [Avhengighet AA](#aa--miljøvariabler-som-må-konfigureres) for full env-var-tabell.

**Steg:**

1. Generer VAPID-nøkkelpar lokalt:
   ```bash
   pip install py-vapid
   vapid --gen
   # Eller online: https://web-push-codelab.glitch.me/
   ```
   Output gir public/private key.

2. Legg de fire env-varene i Render (se tabell AA under).

3. Render restartet automatisk. Toggle "🔔 Aktiver varsler" i
   Innstillinger virker da på `https://fpl.kolakowski.no`.

4. Test manuelt: `curl -X POST https://fpl.kolakowski.no/api/push/test/2006459`
   etter du har subscriba.

**Status:** ikke aktivert. Estimert tid: 15 min.

### AA · Miljøvariabler som må konfigureres

Komplett oversikt over alle env-vars koden bruker. Sett dem i
[Render Dashboard](https://dashboard.render.com) → fpl-optimizer →
Environment, og som GitHub Actions secrets der det trengs for cron.

| Navn | Status | Hvor satt | Verdi / format | Brukes i |
|------|--------|-----------|----------------|----------|
| `APP_URL` | ✅ satt | GH Actions secret | `https://fpl.kolakowski.no` | predictions-snapshot cron + **cron-jobs.yml** (push deadline/skade/pris, precompute) — jobbene hoppes over hvis secret mangler |
| `VAPID_PUBLIC_KEY` | ❌ mangler | Render env | base64-streng (~88 tegn) | push subscribe + send (uten VAPID svarer `/api/cron/push/*` 503, som cron behandler som OK) |
| `VAPID_PRIVATE_KEY` | ❌ mangler | Render env | base64-streng (~44 tegn) | push send |
| `VAPID_SUBJECT` | ❌ mangler | Render env | `mailto:robert@kolakowski.no` | push send (kontakt-info) |
| `CRON_TOKEN` | ⚠️ genereres av Render (`render.yaml`) — må kopieres til GH secret | Render env + GH secret | random 32-tegns string | **påkrevd i prod**: alle admin/cron-endepunkter (fail closed) + predictions-snapshot cron + **cron-jobs.yml** (`/api/cron/push/*`, `/api/cron/precompute`) |
| `DATABASE_URL` | ❌ mangler | Render env | `postgresql://…` (Neon/Supabase/Render) | varig lagring av prefs, watchlist, push-abonnement, eier-tokens |
| `WEB_CONCURRENCY` / `GUNICORN_THREADS` / `GUNICORN_TIMEOUT` | ✅ default (2 / 4 / 120) | render.yaml / Render env | heltall | `gunicorn.conf.py` |
| `FOOTBALL_DATA_API_KEY` | ❌ mangler (valgfri) | Render env | API-token fra football-data.org | dommerstatistikk i predictions |
| `FPL_DATA_DIR` | ✅ default | (ikke satt) | sti til data/-mappen | overstyrer default `<repo>/data` — sett kun hvis volume mountes andre steder |
| `TSDL_PL_XLSX` | ✅ default | (ikke satt) | full sti til xlsx-fil | overstyrer default Scraper-output-sti for `build_team_priors.py` lokal kjøring |
| `PYTHON_VERSION` | ✅ satt | render.yaml | `3.11.12` | Render build runtime |

**Generering av CRON_TOKEN** (random 32-byte hex):
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

**Verifisering** etter alle env-vars er satt:
```bash
curl https://fpl.kolakowski.no/api/push/public-key
# Skal returnere: {"public_key": "...", "enabled": true}
```

Hvis `enabled: false` mangler enten `VAPID_PUBLIC_KEY` eller
`VAPID_PRIVATE_KEY`. Hvis `public_key: null` er begge tomme.

### B · Sett opp cron-jobber for varsler

Når VAPID er aktivert, må noe trigger `/api/push/dispatch` for å sende
ekte varsler. Tre cron-jobber bør settes opp:

| Trigger | Schedule | Endepunkt-payload |
|---------|----------|-------------------|
| **Deadline-påminnelse** | Fredag 09:00 (24t før kickoff) | `{"kind": "deadline", "team_id": <id>}` |
| **Skadekontroll** | Hver time | `{"kind": "injury", "team_id": <id>, "body": "Saka flagget — sjekk laget"}` |
| **Prisendringer** | Daglig 02:00 | `{"kind": "price", "team_id": <id>, "body": "Cherki +0.1M"}` |

**Implementasjons-alternativer:**

- **GitHub Actions** (anbefalt — gratis, allerede etablert mønster):
  Ny `.github/workflows/push-notifications.yml` som ligner
  `predictions-snapshot.yml`. Bruker `APP_URL` + `CRON_TOKEN` som secrets.
  Itererer over alle team-IDs i `data/user_prefs.db` (eller bare ditt eget
  i starten).
- **Render Cron Job** ($1/mnd per cron) — Render har egen cron-tjeneste
  som er mer robust enn GH Actions for tidsfølsomme trigger.

**Status:** ikke utviklet. Estimert tid: 1 dag for å bygge robuste varsler
med riktig logikk (når er deadline reelt, hvordan detect skader, etc.).

### C · End-to-end-test på mobil + desktop

Etter Render-deploy av siste commit, gjør en grundig testrunde:

- [ ] Hard refresh `https://fpl.kolakowski.no` på desktop (Ctrl+Shift+R)
- [ ] Hard refresh på mobil (eller installer som PWA)
- [ ] Gå gjennom alle 5 IA-destinasjoner: Hjem · Plan · Kaptein · Liga · Lag · Arkiv
- [ ] Test mørk modus toggle (Innstillinger > Utseende)
- [ ] Test PWA-install (Chrome: ⋮ → "Install app")
- [ ] Klikk på en spiller — sjekk at lag-DNA + foto + ML-baseline vises
- [ ] Klikk Liga → Chelsea → sjekk at rang-simulering med narrativ vises
- [ ] Klikk Lag → bytt mellom Premier League / Bundesliga
- [ ] Klikk Spiller → sjekk Differensial-radar (4 modus)
- [ ] Klikk del-knapp på kapteinkort — verifiser tekst-format
- [ ] Compare 4 spillere (åpne en spiller → Sammenlign → Legg til)
- [ ] Test fixture-tooltip (hover på kamp i top-bar)

**Status:** krever menneskelig testing. Estimert tid: 30 min.

### D · Feilsøk og polerings basert på testing

Etter punkt C vil vi finne ting som ikke virker som forventet. Eksempler
fra siste sesjoner: roterende tekst, tomrom mellom sidebar og innhold,
£0.0 i kort, etc. Disse fixes inkrementelt.

**Status:** alltid pågående. Tidsbruk: avhengig av funn.

---

## Sesjonslogg 2026-05-01

**Levert i én sesjon:** 10 backlog-punkter (#1-#10) på MVP-nivå →
4 backend-fundamenter løftet til best-practice (#2 #4 #7 #8) →
4 ekstra moduler løftet (Dixon-Coles A, transfer-EV B, multi-GW C, SQLite cache D) →
9 design-punkter (5 P-punkter + 4 V-punkter) levert.

**Resultat:** 71 endepunkter, 8 nye Python-moduler (`backtest`, `uncertainty`,
`chip_mc`, `league_intel`, `live_bonus`, `ml_baseline`, `score_history`,
`user_prefs`, `cache`), 9 nye UI-flater. Appen importerer rent.

**Filer endret:** `analyzer.py`, `models.py`, `multi_gw.py`, `optimizer.py`,
`predictions.py`, `transfers.py`, `web.py`, `templates/web.html`.
**Filer nye:** se modulliste over.

---

## "Til neste nivå" — prioritert (mai 2026)

**Alle 10 punkter + 4 ekstra forbedringer levert på best-practice-nivå**
(mai 2026). Backend er ferdig og verifisert end-to-end.

### Best-practice-løft fullført

- **#2** Backtest bruker nå LIVE `score_players()` på rekonstruerte snapshots
  (`_player_snapshot_at_gw`) — ingen parallell forenklet replay-formel
- **#4** Bootstrap er fixture-aware (vekter samples mot kommende motstanders
  difficulty + hjemme/borte) og justerer for skader/availability med widening
  av p10-p90-intervallet
- **#7** Mini-liga har ekte rank-EV-simulering (`evaluate_transfer_rank_ev`):
  for en kandidattransfer simuleres 300 baner av resten av sesongen, beregner
  endring i median-rang + sannsynlighet for at transfer forbedrer ranglerin
- **#8** Chip-MC bruker dynamic programming over (used_chips, gw)-tilstand
  med korrekte FPL 2024+-regler (WC1 i GW≤19, WC2 i GW≥20)
- **A** Predictions.py er nå Dixon-Coles-korrigert (rho=-0.18) — fikser
  at independent Poisson underestimerer 0-0/1-1 og overestimerer narrow scorelinjer
- **B** Transfers.py har nytt `plan_transfers()` som velger optimalt blant
  0/1/2-transfer-planer med ekte hit-cost-math (-4 per ekstra transfer)
- **C** Multi-GW kan nå ta `uncertainty_map`-parameter og bruke real-EP fra
  fixture-vektet bootstrap istedenfor composite_score-deltaer
- **D** SQLite-backed shared cache (`cache.py`) overlever restarts og deles
  mellom gunicorn-workers; ETag-støtte for HTTP 304

| # | Tema | Modul | Endepunkt(er) |
|---|------|-------|---------------|
| 1 | Persistent score-historikk | `score_history.py` | `/api/score-history*` |
| 2 | Backtest-motor | `backtest.py` | `/api/backtest/captain`, `/top-n` |
| 3 | ML-baseline (linear regression) | `ml_baseline.py` | `/api/ml/{train,compare}` |
| 4 | Bayesiansk usikkerhet | `uncertainty.py` | `/api/captain-uncertainty` |
| 5 | Brukerpreferanser (SQLite) | `user_prefs.py` | `/api/user-prefs/*` |
| 6 | Live BPS-projected bonus | `live_bonus.py` | `/api/live/projected-bonus` |
| 7 | Mini-liga-intelligens | `league_intel.py` | `/api/league/<id>/intelligence` |
| 8 | Monte Carlo chip-strategi | `chip_mc.py` | `/api/chips/monte-carlo` |
| 9 | score_overrides per spiller | `optimizer.py` | `select_squad(score_overrides=...)` |
| 10 | Forklarbarhet / score-breakdown | `analyzer.py` | `/api/score-breakdown/<id>` |

### Pragmatiske beslutninger underveis

- **#5** ble levert som lett SQLite-prefs-store nøkket på FPL team-ID (som
  brukeren uansett limer inn) i stedet for full magic-link auth + e-post-
  varsler. Migrer til ekte auth ved å legge til `users(id, email)` og mappe
  `team_id → user_id`. Web Push-varsler ligger fortsatt under "Park / Deferred"
  fordi det krever cron + VAPID.
- **#3** ble linear ridge regression i ren Python (ingen sklearn/LightGBM)
  for å unngå deps-bloat. Gir RMSE ~3.8 — ikke state-of-the-art, men nok til
  å vise hvor heuristikken er overkonfident. Oppgrader senere til LightGBM
  hvis vi vil ha 3 sesongers historikk og bedre kalibrering.
- **#6** er foreløpig kun et HTTP polling-endepunkt; ekte live-mode krever
  WebSocket (Flask-SocketIO) som er en del jobb på Render free.

### UI-eksponering levert

- **#10:** "Hvorfor denne spilleren?" i player-modalen (topp-3 score-bidrag)
- **#2:** "Kjør backtest"-kort på Honesty-siden (capture rate, Salah-baseline)
- **#4:** Risk-mode-toggle på kapteinkortet (⚖️/🛡️/🚀) med p10/p50/p90-intervaller
- **Bilder:** Spillerbilder i transfer-rader og backtest-tabell

### UI-eksponering levert (mai 2026)

Alle nye backend-endepunkter har nå frontend-overflater:

- **Chip MC-graf på hjem-siden:** SVG-stolpediagram per gjenværende GW per chip
  med sannsynlighet og snittgevinst. Mappes WC1+WC2 → "Wildcard" automatisk.
- **Backtest-trendgraf:** SVG-linjegraf modell vs maks mulig per GW + tabell
  med top-3 score-bidrag per pick.
- **Rang-simuleringspanel på liga-siden:** Median-rang, 80%-intervall, P(seier),
  P(topp-3) basert på 200 sample-baner over resten av sesongen.
- **Live BPS-strip:** Synlig kun under kampvindu, poller hvert 60. sek mens
  kamper pågår. Viser 🥇🥈🥉 per fixture med BPS-tall.
- **ML-baseline ved siden av FPL ep_next** i player-modal "Hvorfor"-panel.
  Cachet i frontend (én train per sesjon).
- **📊 Transfer-rang-EV-knapp** i hver transfer-rad åpner modal med
  EP-gevinst, forventet rang-endring, P(forbedrer rang).
- **☆ Følg-spilleren-knapp** i player-modal-header. Persistert via
  `/api/user-prefs/<team_id>/watched/<player_id>`.
- **Risk-mode-toggle synker til server-side prefs** — lagres per FPL team-ID
  via `/api/user-prefs`. Henter automatisk ved sync når team-ID settes.

### Designvurdering mottatt (1. mai 2026) — utvalg implementert

Ekstern designvurdering pekte på reelle svakheter. Tatt 5 P0/P1-punkter inn
i ny iterasjon (se neste blokk). Avvist: full React/Storybook-migrering
(3-6 måneders kostnad, marginal nytte), Lighthouse-budsjett-jakt,
Style Dictionary-pipeline. Behold vanilla-JS-stacken.

### Design-løft 2026-05 — alle 9 punkter levert

Etter ekstern designvurdering: utvidet plan med visuelle V-punkter inn i sprinten.

- [x] **P0** Auto-aktiver demo for førstegangsbesøkende — fjerner "ser-ødelagt-ut"
  empty-states på Hjem
- [x] **P0** Legacy-sidebar gated bak `legacy_nav`-toggle (var allerede på plass).
  Bunn-nav konsolidert til de 5 IA-destinasjonene (Hjem · Plan · Kaptein · Liga · Arkiv).
  More-meny redirecter til Innstillinger når legacy er av.
- [x] **P1+V1** "Ukens beslutning" som H1 på Hjem med TLDR-syntese av kaptein +
  transfer i én setning. Drill-down via eksisterende kort.
- [x] **P1** Norsk språk-pass på dashboard empty-states, More-meny, transfer-CTA.
- [x] **P2** Skeleton-states på 6 widgets (kapteinkort, bonus, skader, priser,
  kommende kamper, benk) — animert shimmer som respekterer
  `prefers-reduced-motion`.
- [x] **V2** Type-skala formalisert (12/13/14/15/16/20/24/32/48/64 — ingen
  mellomverdier), ny `--fs-micro` lagt til.
- [x] **V3** Token-blokk i CSS dokumentert med bruksregler. Ingen rop med
  rødfarge, ingen hardkodede hex i komponenter.
- [x] **V4** Logo-monogram bug fikset (FPL …ptimizer → FPL Optimizer med tett
  kerning og enhetlig font-vekt).
- [x] **V5** `uiIcon()`-helper med Lucide-stil SVG-ikoner brukt for
  risk-mode-toggle, watch-knapp og transfer-rang-EV-knapp. Semantiske emoji
  beholdt (🥇🥈🥉 bonus, ⚽ live).

---

## Park / Deferred

### Sesjonslogg 2026-05-02 (sen kveld) — 10 best-in-class-løft

Komplett implementasjon av "10 viktigste løft for å nå best-in-class".
Alle 10 levert med best-practice-tilnærming (UX, visuell design, kvalitativ
informasjon).

**Visuell foundation (#5, #4, #6):**

- **#5 Lag-farger + foto:** TEAM_COLORS-mapping (keyed by FPL team code)
  med [primary, on-primary, secondary] per Premier League-klubb. Helpere
  `teamColors(teamId)`, `teamStripe()`, `teamPill()`. Plan-pitchen har nå
  foto + lag-farget posisjons-stripe på toppen av hver tile. Player-modal-
  header med 3px venstre-stripe + foto-ramme i lagets primærfarge.
- **#4 Animasjoner:** CSS-tokens for ease-funksjoner og varigheter.
  page-fade ved nav-endring (240ms ease-out + 6px translateY), hover-lift
  på interaktive kort, knappe-press scale 0.97, captain-armbånd puls (2.4s
  loop). `animateNumber()`-helper teller opp/ned med ease-out-cubic over
  700ms, flash-fargen grønn/rød underveis. `prefers-reduced-motion`
  respektert globalt.
- **#6 Mørk modus:** Token-overrides under `html[data-theme="dark"]` med
  Ink-Slate-palett, AA-kontrast på all tekst. Auto-respekt for
  `prefers-color-scheme: dark`. FOUC-prevention via inline-script i
  `<head>`. Toggle i Innstillinger > Utseende cycler System / Mørk / Lys,
  lagrer i localStorage.

**Plattform (#3):**

- **#3 PWA installability:** `manifest.webmanifest` med navn, theme-color
  amber, three icon-størrelser (192, 512, maskable-512). SVG-ikoner med
  logo-monogrammet (sirkel + femkant). Service worker (`/sw.js`) med tre
  strategier: stale-while-revalidate for statiske, network-first for
  `/api/*` med offline-fallback, passthrough for `/health` og predictions.
  Apple touch-icon + meta-tags for iOS "Add to Home Screen".

**Onboarding & innholdsdypde (#9, #8, #10):**

- **#9 Onboarding-tour:** Erstatter gammel 11-stegs engelsk tour med 7
  norske steg ankret i de 5 IA-destinasjonene + Lag-DNA. Auto-trigget
  1.5s etter første `loadUser()`-success (markert i localStorage).
  Tour-tooltip-knapper oversatt basert på currentLocale.
- **#8 Differensial-radar:** Øverst på Spiller-siden, før søk. 4 filter-
  modus: Differensial (form>=5, eierskap<10%, lette kamper), Toppform
  (form>=6), Verdi (poeng-per-million), Stigende pris. Topp 10 per modus
  med foto, navn, lag, form, eierskap, pris, total-poeng. Lag-farget
  venstre-stripe per rad.
- **#10 Sharing/eksport:** `shareOrCopy()`-helper med Web Share API
  (mobil) → clipboard (desktop) → prompt-fallback. `showToast()` for
  bekreftelser. `shareCaptain()` genererer kuratert tekst med kapteinpick
  + meta + 'fordi'-tekst + visekaptein. Del-knapp øverst-høyre på
  hjem-kapteinkortet.

**Backend-tunge funksjoner (#1, #2):**

- **#1 Push-varsler (Web Push via VAPID):** `push_notifications.py` med
  SQLite-store for subscriptions. 5 nye API-endepunkter:
  `/api/push/{public-key, subscribe, unsubscribe, test, dispatch}`. SW
  har `push`-event handler + `notificationclick` for å åpne URL.
  Innstillinger har "🔔 Aktiver varsler"-toggle med detection av
  ikke-støtte / ikke-konfigurert. Tre planlagte varsel-typer (deadline,
  injury, price). **Aktivering krever VAPID_PUBLIC_KEY,
  VAPID_PRIVATE_KEY, VAPID_SUBJECT, CRON_TOKEN i Render env-vars.**
  pywebpush + openpyxl lagt til requirements.
- **#2 Live match-day:** Mini-liga battle på Hjem (over BPS-strippen).
  Synlig kun under match-day, auto-poll hver 30. sek. Viser dine GW-
  poeng + 4 toppe rivaler med live delta ('Per +12 leder' grønnt,
  '-7 taper' rødt). Animert rød live-prikk øverst.

**Power-tool (#7):**

- **#7 4-spiller compare:** `CompareState` refaktorert fra `{aId, bId}`
  til `{ids: [...]}`. `openCompareModal(...args)` tar opptil 4 ids
  variadic. Tabell-layout med 1 stat-rad per metrikk × N kolonner.
  Vinner-verdi per rad fargelagt grønn. Add-picker med "Legg til
  spiller (N/4)". Horizontal scroll på små skjermer.

### Sesjonslogg 2026-05-02 (kveld) — Lag-DNA + forklarbar-DNA-løft

**Forklarbar-DNA på 7 flater** — alle bruker form/kamper/eierskap/risiko-
vokabular i klartekst og leder til konkret handling:
- Liga rang-simulering: narrativ analyse (median, 80%-intervall, P(seier),
  konkret handling basert på posisjon)
- Chip-strategi: per-chip 'hvorfor GW X' + risiko-advarsel
- Spiller-modal 'Hvorfor denne spilleren': åpningssetning, gradert rotasjons-
  advarsel, fixture-letthet i klartekst, dødball-oppside
- Arkiv 'Hvor er modellen svak?': ærlig selvkritikk basert på siste 6 GW
  backtest med konkrete bom-eksempler
- Hjem 'Læring fra forrige uke': syntetisert fra prediction-log + backtest
- Kapteinkort FORDI: form gradert, eierskap som differensial-vink, risiko-flagg
- Liga catch-up: eierskap i klartekst + form-evaluering + handling
- Hjem 'Vinnende strategi nå': meta-coaching med 4 sesongfase-scenarioer

**Lag-DNA-pipeline (helt nytt):**

Utnytter `C:\Users\rober\Claude prosjekter\Scraper\output` (147 ark per liga)
til å berike appen med empirisk xG/xGA/CS-data per lag.

- `scripts/build_team_priors.py`: leser tsdl_Premier_League.xlsx +
  tsdl_Bundesliga.xlsx, henter xG/xGA hjemme/borte, CS%, 1./2. omgangs-split,
  BTTS. Output: `data/team_priors.json` (multi-liga v2-format).
- `scripts/update_priors.ps1`: Windows Task Scheduler-script (kjører mandag +
  torsdag 06:30), bygger fresh JSON, committer + pusher hvis endret. Render
  auto-deployer.
- `fpl_optimizer/team_priors.py`: backend-loader med mtime-watching (hot
  reload uten Render-restart), get_league/get_team/league_xg_table/
  team_dna_narrative/fixture_difficulty_from_xg.
- 4 nye API-endepunkter: `/api/team-priors`, `/table?league=PL|BL`,
  `/<team_name>?league=...`, `/fixture-difficulty?home=...&away=...`.

**4 visuelle plasseringer:**

1. Egen **"Lag"-fane** i sidebar (mellom Arkiv og Spiller). Liga-switcher
   PL/Bundesliga, Sterkest+Svakest-hero, full scatter-plot (380px), tabell
   sortert etter net xG.
2. **Mini-DNA i player-modal**: 3 nøkkeltall (Net xG, CS%, 2.-omg-andel) +
   narrativ for spillerens lag.
3. **Top-3/Bunn-3 på Hjem**: kompakt blokk med tre sterkeste og tre svakeste
   PL-lag, lenker til Lag-fanen.
4. **Fixture-tooltip**: hover på top-bar-fixtures gir empirisk xG-prediksjon
   ('Arsenal 2.4 - 0.8 Burnley · FDR 1 vs 5').

**Tall fra dataen (status 2026-05-02):**
- Arsenal: net xG +0.91, CS 47% (sterkest i PL)
- Bayern: net xG +1.81 (sterkest i Bundesliga, mer dominant enn Arsenal)
- Burnley: net xG -1.17 (svakest i PL)

**Endringslogg-tekstene** for 2026-05-01-leveransen omskrevet fra teknisk
jargong til folkelig 'hva fikk du, og hvorfor er det bra'-stil med bullet-
lister.

**Bug-fixes underveis:**
- Liga 'Koble til'-melding viste seg selv om bruker var koblet til
  (`display:flex` overstyrte `[hidden]`-attributtet) — fikset med global
  `[hidden] { display: none !important }`
- Plan-sidens 'Avansert: kjør optimizer fra bunn'-summary roterte teksten
  90° (en CSS-regel i wizardens 'Vis meg hvordan' lekket til alle
  `<details>`-elementer) — scopet til `.wiz-howto`
- Transfer-kort viste £0.0 fordi backend returnerer `cost`, frontend leste
  `price` — fikset med fallback
- PowerShell-script update_priors.ps1 feilet pga em-dashes + 2>&1-redirect
  i PS 5.1 — omskrevet til ASCII-only + & call-operator
- skeleton-state på Liga-leagues-bar (var blank ved cold load)

### Feilsøking 2026-05-02 — pågående

`fpl.kolakowski.no` er live, team-tilkobling fungerer (Nicholas 2006459 lastet
inn med 12 ligaer). Bugs avdekket og fikset:

- **JS-syntaksfeil**: `'This week\\'s call'` brøt template literal → hele
  scriptet feilet å parse → wizardSubmitId og autoDetectFplId ble aldri
  globale. Browser-konsollen var "ReferenceError" overalt. Fix commit `2d3dee9`.
- **1-klikks team-tilkobling**: 3-stegs wizard (Hent → Bekreft → Gå) kollapset
  til ett klikk. Fix commit `ff53926`.
- **404 på /api/leagues og /api/transfer-suggestions**: frontend kalte
  endepunkter som ikke fantes med de navnene. La til backend-aliaser som
  mapper til /api/user (leagues) og suggest_transfers (suggestions).
  Fix commit `56d2ee9`.
- **Rå SVG-tekst i risk-mode-toggle**: `_riskModeLabel` returnerer SVG-string,
  men `labelEl.textContent =` escapet det. Bytter til `innerHTML`. Fix `56d2ee9`.
- **Captain-projection viste 0.8 pts**: leste composite_score (0-1 normalisert)
  i stedet for ekte EP. Bytter til captain_ev / ep_next×2. Fix `56d2ee9`.
- **Tomrom mellom sidebar og innhold på bred skjerm**: `.container { margin: 0 auto }`
  sentrerte i tilgjengelig plass. Bytter til venstre-justert. Fix `aa6cca0`.
- **Roterende "Avansert"-tekst på Plan**: en global CSS-regel i wizardens
  "Vis meg hvordan"-details (`details[open] > summary > span:first-child {
  transform: rotate(90deg) !important }`) lekket til ALLE details-elementer,
  inkludert Plan-sidens "Avansert: kjør optimizer fra bunn"-summary. Scoper
  til .wiz-howto. Fix `b641551`.
- **£0.0 i transfer-kort**: backend-aliaset returnerer player.to_dict() med
  `cost`-felt, mens frontend leste `price`. Legger til fallback. Fix `b641551`.

Gjenstår å feilsøke (neste sesjon):
- Verifisere at deploy `b641551` faktisk fjerner roterende tekst og
  £0.0-bug etter cache-flush
- Se om Hjem-siden renderer riktig nå med Nicholas' data (kaptein, transfer,
  liga-kort)
- Test alle 5 IA-destinasjoner end-to-end

### Hosting & domene — AKTIVERT (2026-05-01)

`https://fpl.kolakowski.no` er live med gyldig Let's Encrypt SSL og GH Actions
cron som treffer riktig URL.

Oppsett:
- **Render-tjeneste:** `fpl-optimizer-e8js.onrender.com` (Free-tier)
- **Custom domain:** `fpl.kolakowski.no` (CNAME hos Loopia/Domeneshop)
- **Keep-alive:** UptimeRobot pinger `/health` hvert 5. min — appen sover aldri,
  så Free-tier oppleves som Starter.
- **GH Actions secret `APP_URL`:** satt til `https://fpl.kolakowski.no`,
  predictions-snapshot cron verifisert grønn (manuell run #2 → success 16s).

Hikker underveis (lærdom for fremtiden):
- Loopia opprettet parkerings-A-records (194.9.94.86/85) ved siden av CNAME-en
  fra "Ingen innstillinger > Parkert"-defaulten. Per DNS-spec ulovlig — løst
  ved å slette og gjenopprette subdomenet med DNS direkte.
- Førsteinntrykk på `fpl.kolakowski.no` viste empty-state-bug: 'Loading fixtures...'
  + 4 tomme stat-kort + duplisert hero/wizard. Fix-pakke (commits 5a5cf3d, 2ee7245,
  e3c6848): `body.not-connected`-klasse satt som default, fjernes kun ved
  bekreftet `loadUser()`-success. Skjuler `#dash-stats`, `#fixture-ticker`,
  `.hjem-page-head` til team-ID er koblet. Hero-card sentrert med 720px max-width
  for å matche wizardens akse.

### Cron keepalive — hindrer at GH Actions deaktiveres (2026-09-19)

**Problemet:** GitHub deaktiverer planlagte workflows i *offentlige* repoer når
repoet har vært uten aktivitet i 60 dager. Workflow-kjøringer teller ikke som
aktivitet — bare ekte push. `predictions-snapshot` skulle levere den aktiviteten
ved å committe loggen, men committet aldri noe (feilen er rettet i #2: `git diff`
ser ikke utrackede filer). Siste push var 2026-07-27, så cron-en ville blitt
slått av ~2026-09-25.

**Allerede på master (#2, #3):** en `keepalive`-jobb i `predictions-snapshot.yml`
som kaller `PUT .../workflows/predictions-snapshot.yml/enable` på hver kjøring,
commit-feilen rettet, og JSON-validering av nedlastet logg før commit. Med
commit-feilen borte er den ordinære mekanismen — loggen committes, pushen er
aktivitet — tilbake i funksjon. Det er hovedforsvaret.

**Dette tillegget** (`.github/workflows/keepalive.yml`, mandager 05:17 UTC +
`workflow_dispatch`, ingen nye secrets) dekker hullene som står igjen når
loggen *ikke* endrer seg — typisk utenom sesong, som er nøyaktig situasjonen som
utløste problemet:

1. **Fornying** — `disable` → `enable` på hver workflow, ikke bare `enable`.
   Et `enable`-kall på en workflow som allerede er `active` er et no-op, og det
   er uavklart om det i det hele tatt teller som aktivitet; en faktisk
   tilstandsendring gjør det. Deaktiverte workflows slås på igjen, så løsningen
   reparerer seg selv. Keepalive hopper over seg selv: blir jobben avbrutt
   mellom `disable` og `enable`, ville den ellers stått igjen permanent av.
2. **Heartbeat-commit** — har repoet vært uten push i ≥ 21 dager, skrives ny
   tidsstempel til `.github/keepalive-heartbeat.txt` og pushes. En ekte push
   nullstiller klokken garantert, uavhengig av hvordan GitHub teller API-kall.
   Er repoet aktivt, hoppes steget over — maks ~12 støy-commits i året.
3. **Vaktbikkje** — feiler jobben (→ e-post fra GitHub) hvis
   `predictions-snapshot` ikke har kjørt på 14 dager. Tirsdag + fredag betyr at
   14 dagers stillhet er en reell feil, ikke en rolig uke.

Et `if: always()`-steg til slutt slår på igjen alt som ikke står som `active`,
slik at en avbrutt kjøring aldri kan etterlate en deaktivert workflow.

Eneste endring i `predictions-snapshot.yml`: `git pull --rebase --autostash` før
push, siden keepalive nå også kan pushe til `master`. Uten det ville en kollisjon
gitt non-fast-forward-feil og et tapt snapshot. Resten av filen er som på master.

### Web Push (server-side)
Send faktisk varsel mandag morgen via cron + Push-API. Bare opt-in-flow
finnes nå (browser-permission, lokal flag). Trenger backend-job.
Når GH Actions-cron er på plass for predictions, kan samme mekanisme
gjenbrukes til å pinge Push-API.

### Bet Builder / Match Centre / Prediction Tracker / Draft
Skjult bak feature flags i Innstillinger. Kode beholdt for reversibilitet.
Vurderes slettet permanent etter 60-90 dager hvis ingen savner det.

---

## Levert (mai 2026)

### 4 ideer plukket fra ekstern redesign-vurdering ✓
- **Plain-norsk toggle:** Innstillinger → "Plain norsk i stat-labels". Erstatter
  forkortelser (xG, xA, xGI, FDR, ICT, BPS, EO, PPG, Form, Own%, Proj Min,
  Total Pts, Influence, Creativity, Threat) med klare norske begreper i
  spiller-modal, sammenligning og advanced tab. Forkortelse beholdes i parentes.
- **Honesty-modul UI:** `renderModelAccuracy` i Arkiv kobler nå til
  `/api/predictions/hit-rate`. Viser ekte tall (captain ø·snitt, transfer-vinnere %,
  1X2-treff, O2.5/BTTS) når GW-er er ferdige. Honest empty-state inntil
  første GW har data.
- **Onboarding Team ID-veiledning:** Expandable "Vis meg hvordan, steg for steg"
  under Team ID-input. 4 numererte kort med browser-mockup som viser hvor i
  URL-en (`/entry/<b>1234567</b>/event/29`) ID-en ligger. NO + EN.
- **Plan A vs Plan B vs Plan C i Multi-GW:** `plan_transfers()` parametriseres
  med `risk_profile` (safe / balanced / aggressive). `/api/multi-gw/<id>`
  returnerer alle tre i én respons. Frontend viser tre cards med
  total xPts-gevinst, antall bytter og hit-cost — bruker velger profil.



### Spiller-modal (full) ✓
ep_next-projeksjon (FPL offisiell) + egen modell, set-piece-badges (PK/FK/Hjørne
med ordre), rotasjons-badge ved >40% risiko, ny Advanced tab med per-90/ICT/BPS/risk.
Tilgjengelig overalt openPlayerModal() kalles fra (Hjem, Plan, søk).

### Sammenligning hvor som helst ✓
`openCompareModal(idA, idB?)` — universell compare-modal med søke-picker for
motstander hvis bare én spiller er gitt. ⇄-knapp i spiller-modal gir
launchpoint fra alle eksisterende klikkflater.

### Touch drag-and-drop på Plan-pitch ✓
Long-press (250ms) → drag-modus med haptic feedback. `elementFromPoint`
detekterer drop-target under finger, samme-posisjon-validering, snap-back
ved ugyldig drop. Tap-tap-fallback bevart for tilgjengelighet.

### Liga line-chart caching ✓
localStorage TTL 10 min + nytt server-side batch-endepunkt
`/api/users/history?ids=...` med ThreadPoolExecutor. Reduserer 5 sekvensielle
HTTP-roundtrips til 1 og kutter wall-clock til ~1× FPL API-latency.

### Real predictions log ✓
Ny `predictions_log.py` med disk-persistering (atomic write via temp+rename).
Tracker både fixture-prediksjoner (1X2/O2.5/BTTS) og FPL-anbefalinger
(captain, top transfer, differential). Endepunkter:
`/api/predictions/{hit-rate, log, snapshot, refresh-actuals}`.
GH Actions cron (`predictions-snapshot.yml`) committer JSON tilbake til repo
fredag 17:00 UTC (snapshot) og tirsdag 00:30 UTC (actuals) — gratis
persistens på Render free.

### Bet Builder / Match Centre / Prediction Tracker / Draft
Skjult bak feature flags i Innstillinger. Kode beholdt for reversibilitet.
Vurderes slettet permanent etter 60-90 dager hvis ingen savner det.

---

## Eksternt / produkt-strategi

### Premium-tier
`AppConfig.premiumFeatures` har scaffold for `multi_gw`, `mini_league_spy`,
`ai_chat`. Ingen billing wired. Beslutning om monetisering er produkt-
strategi, ikke teknisk.

### AI Coach
Premium-feature i scaffold. Krever LLM-integrasjon (Claude/GPT API),
kontekst om brukerens lag + ligaer + historikk. Ikke startet.
