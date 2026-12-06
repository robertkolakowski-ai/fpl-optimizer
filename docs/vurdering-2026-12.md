# FPL Optimizer: helhetlig vurdering og plan for et tydelig løft

*Dato: 2026-12-06 · Grunnlag: kodegjennomgang av `master` @ `c156be1` (hele `fpl_optimizer/`, `web.html`, workflows, `data/predictions_log.json`). Testene kjører grønt (28/28). Live-UI er ikke testet med ekte data, fordi sandkassen ikke når FPL-API-et. Visuelle funn bygger derfor på CSS og markup.*

---

## 0. Konklusjon

Appen har **mye mer funksjonalitet enn de fleste FPL-verktøy**: 82 endepunkter, Dixon-Coles, Monte Carlo for chips, rangsimulering, backtest, PWA og push. Den har også en gjennomtenkt designprofil med Paper, Ink, Amber og Fraunces. Problemet er ikke mangel på features. Tre ting står i veien:

1. **Kjernemodellen gir ikke forventede poeng.** `composite_score` er en 0–1-indeks som normaliseres *innenfor hver posisjon*. Optimizer, kapteinsvalg og transfers bruker den som om den var poeng. Derfor har modellen kapteinert en **forsvarer** (De Cuyper) i GW 11, 12 og 14, med 1 og 2 faktiske poeng (`data/predictions_log.json`). Dette svekker hele nordstjernen: «bedre FPL-rang».
2. **Frontenden er én fil på 866 KB.** Den har 15 400 linjer, 959 inline `style=`, 686 hardkodede fontstørrelser, 318 `innerHTML` og **null escaping**. Designsystemet finnes på papiret, men følges ikke. Hver ny feature øker gjelden.
3. **Informasjonsarkitekturen sier fem flater, men koden har 38 paneler.** Mobilnavigasjonen markerer feil fane på 4 av 5 sider. Hjem lenker til legacy-sider som ikke finnes i menyen, og det finnes ingen URL-ruting, så tilbakeknappen og delbare lenker virker ikke.

**Anbefaling:** Ikke bygg flere features nå. Bruk de neste fire–seks ukene på (A) en ekte xPts-motor, (B) å rydde IA-en ned til de fem flatene og (C) en mobil-først «Gameweek-cockpit» som gjør appens beste svar synlige på tre sekunder. Det er dette som gir et tydelig løft.

---

## 1. Hva som er bra og bør beholdes

- **Tydelig posisjonering.** «Vi viser deg *hvorfor*, ikke bare hva» er en ekte differensiator, og score-breakdown (`/api/score-breakdown`) støtter den.
- **Designtokens** (`web.html` linje 47–140): et godt fundament med semantiske farger, typeskala, spacing og mørk modus.
- **Ærlighetsmodulen.** Predictions-loggen med cron-snapshot og hit-rate er sjelden i FPL-verktøy og bygger tillit, når tallene er riktige.
- **Avanserte motorer** som allerede finnes: Dixon-Coles (`predictions.py`), bootstrap-usikkerhet (`uncertainty.py`), chip-DP (`chip_mc.py`) og rang-EV i minilige (`league_intel.py`). De er råmaterialet til xPts-motoren.
- **Drift.** Keepalive og snapshot-workflows er robuste og godt dokumentert.

---

## 2. Kritiske funn (fiks først)

| # | Funn | Bevis | Konsekvens |
|---|------|-------|------------|
| K1 | **Kaptein velges på `composite_score`** fordi `expected_points` ikke finnes på `Player` | `web.py:3532`, `models.py` | Forsvarere blir kaptein. Hit-rate og «captain_expected» (0.88–0.95) er meningsløse tall |
| K2 | **Optimizer maksimerer en posisjonsnormalisert indeks**, ikke poeng. Alle 15 spillere vektes likt (benken teller like mye som startere), og skader og suspensjoner er ikke straffet | `analyzer.py:25-31, 179-211`, `optimizer.py:73-76` | Budsjettet brukes på benken, og en 0.8-forsvarer «er verdt» like mye som en 0.8-spiss. Skadde spillere kan bli valgt |
| K3 | **Sesongtotaler i stedet for per 90.** xG, CS og bonus er totaler, og min-maks er sårbart for uteliggere. Aggressiv modus legger til `(xG+xA)*0.05`, som kan overstige hele 0–1-skalaen | `analyzer.py:196-205`, `optimizer.py:46-49` | Volum belønnes framfor kvalitet, og risikomodusene blir ustabile |
| K4 | **FPL-regler fra 2025/26 mangler.** Defensive contributions (DEFCON) er ikke modellert. Chip-MC antar at bare Wildcard finnes to ganger (alle chips er doble per halvsesong) | `grep defensive_contribution` gir 0 treff, `chip_mc.py:9-11,22` | Forsvarere og defensive midtbanespillere undervurderes systematisk, og chip-råd blir feil |
| K5 | **Lagret XSS.** Liganavn, managernavn og lagnavn (brukerstyrt tekst fra FPL) settes inn via `innerHTML` uten escaping | `web.html:6817, 6916, 5963, 5231` | Et ondsinnet liganavn kan kjøre JS hos alle medlemmer som åpner ligaen |
| K6 | **Åpne skrive-endepunkter.** `/api/push/test/<id>` (spam til hvem som helst), `/api/cache/invalidate`, `/api/user-prefs/<id>` (POST og DELETE uten eierskap), og `CRON_TOKEN` er *valgfri*, så `/api/push/dispatch` er åpen når den mangler | `web.py:419, 528, 712-730, 439` | Misbruk og DoS mot FPL-API via cache-flush, og overskriving av andres preferanser |
| K7 | **SQLite på et flyktig filsystem.** Push-abonnementer og brukerpreferanser lagres i `data/*.db` på Render free | `push_notifications.py:34`, `user_prefs.py:30` | Alt forsvinner ved hver deploy og restart, så push «virker», men faller stille bort |
| K8 | **Service workeren serverer gammel HTML.** `/` er stale-while-revalidate med statisk `CACHE_VERSION='v4-push'` | `static/sw.js:9,14,112` | Brukere ser forrige versjon etter deploy (derfor står «hard refresh» i testsjekklisten) |
| K9 | **Feil aktiv fane i mobilnavigasjonen.** `bnMap` peker til `nav-transfers-planner`, som ikke finnes i bunnmenyen. Kaptein og Arkiv markerer Hjem, og «Mer»-menyen har ingen knapp som åpner den | `web.html:8710-8730, 15333-15348, 8521` | Brukeren mister orienteringen på mobil. Spiller, Lag og Innstillinger er bare tilgjengelige via hamburgermenyen |
| K10 | **Avhengighetsrisiko.** Kravene er upinnet, `PULP_CBC_CMD` fjernes i PuLP 4 (deprecation-varsler i testene), og `pandas` er installert uten å brukes | `requirements.txt`, `optimizer.py:3` | Neste Render-build kan knekke optimizeren. Unødvendig byggetid |

Mindre feil som tar fem minutter å rette:

- `--warn-tint: --brand-accent-tint;` er ugyldig CSS (`web.html:98, 169`), så det skal være `var(...)`.
- `lang="en"` på `<html>` mens UI-et er norsk. To skip-links (`2855`, `2857`).
- Død kode `... if False else None` i `web.py:3588`. Flere moduler kaller FPL direkte og bryter regelen «alt via `api.py`» (`web.py:3650`, `backtest.py`, `league_intel.py` m.fl.).
- `render.yaml` kjører gunicorn med standardoppsettet (1 sync-worker, 30 s timeout). Tunge kall som rangsimulering, LP og MC blokkerer alle andre brukere og kan bli drept midt i forespørselen.
- Delte, muterbare `Player`-objekter i cachen: `score_players()` skriver `composite_score` med forskjellig `lookahead` per forespørsel, som gir race conditions med flere tråder.
- HTML-en (866 KB, 198 KB gzip) serveres uten komprimering og caching. Det betyr treg første innlasting på mobil.
- PWA-ikonene er bare SVG. iOS `apple-touch-icon` støtter ikke SVG, og Android foretrekker PNG.

---

## 3. UX og informasjonsarkitektur

**Status:** Navigasjonen lover fem destinasjoner (Hjem · Plan · Kaptein · Liga · Arkiv), men har i tillegg Lag, Spiller, Hva er nytt, Innstillinger og Guide, 21 legacy-sider bak et flagg, 7 sider bak feature-flagg (Draft, Bet Builder, Match Centre) og en død «Mer»-meny med 30 lenker.

### Problemer
1. **Ingen URL-ruting.** Du kan ikke dele «se kapteinsvalget mitt», tilbakeknappen lukker appen, og en refresh sender deg alltid til Hjem.
2. **Blindveier.** Hjem lenker til `nav-team-live` («Full visning») og `nav-fixtures-list` («Alle»), som er legacy-sider uten markert meny.
3. **Toppstripen er overlesset.** Den har elleve elementer (Rank, Points, GW Pts, Value, Bank, FTs, Chips, Deadline, Sync, cache-alder, NO/EN), og alle etikettene er på engelsk.
4. **Språkblanding.** Det finnes 106 `data-i18n`, 208 inline `currentLocale==='no' ? … : …` og mange hardkodede engelske strenger («Loading dashboard...», «Optimize Squad», «Connect your FPL team», «Total Points»). Bytte av språk re-rendrer ikke dynamisk innhold.
5. **Onboarding:** Wizarden har fortsatt tre steg i markup, men ble kollapset til ett klikk. Hero, wizard og «demo»-lenke konkurrerer om oppmerksomheten.
6. **Tilgjengelighet:** Sidebar-elementene er `<div onclick>`, ikke `<a>` eller `<button>`, så de kan ikke nås med tastatur. Modaler mangler fokusfelle og `role="dialog"`. 0.6 rem (9.6 px) tekst finnes 17 steder, under eget gulv på 12 px.

### Forslag: én tydelig struktur
```
Hjem       → Gameweek-cockpit (deadline, 3 beslutninger, live under GW)
Lag        → Pitch + benk + bytteplan (Plan + Mitt lag + Transfer-forslag + Multi-GW)
Kaptein    → Kaptein/visekaptein med usikkerhet + EO i ligaen
Liga       → Minilige, rivaler, rang-sim, liga-differensialer
Utforsk    → Spillere, kampprogram/FDR, sammenlign, dødballer (tidligere «legacy»)
(Profil-ark: Innstillinger, Hva er nytt, Arkiv/Ærlighet, Guide)
```
- **Hash-ruting** (`#/kaptein`, `#/spiller/411`, `#/liga/12345`) med `history.pushState`. Det er en liten endring i `switchNav`, men gir stor effekt.
- **Slett** Draft, Bet Builder, Match Centre og Prediction Tracker. Backlog sa 60–90 dager, og nå har det gått over 200. Det fjerner anslagsvis 2 500–3 000 linjer JS.
- **Bunnmenyen** får SVG-ikoner (samme sett som sidebaren, ikke emoji), fem faner som over, og et «Mer»-ark som faktisk åpnes.

---

## 4. Visuelt løft

Fundamentet (Paper, Ink, Amber, Fraunces, Inter Tight og JetBrains Mono) er distinkt. Det som mangler er **disiplin og et visuelt midtpunkt**.

### 4.1 Rydd i designsystemet (forutsetning)
- Erstatt de 686 rå `font-size`-verdiene med `--fs-*`, de 384 hex-fargene med tokens og de 959 inline-stilene med klasser. Det kan gjøres mekanisk med codemod og skript.
- Lag et lite komponentbibliotek i CSS: `card`, `stat`, `pill`, `player-chip`, `fixture-chip`, `delta`, `sheet` og `skeleton`, og bruk dem overalt.
- Ett ikonsett (Lucide-stil, som allerede brukes i sidebaren) i stedet for emoji-entiteter (102 stk.).

### 4.2 Gameweek-cockpit på Hjem (signaturflaten)
```
┌───────────────────────────────────────────────────────────┐
│  GW 15 · Deadline lør 12:30  ⏱ 1d 02t 14m      Rang 412k ↑│
├───────────────────────────────────────────────────────────┤
│  ① KAPTEIN        Haaland (C) 8.4 xPts  ▓▓▓▓▓▓░ 72 % trygg │
│     fordi: hjemme mot SHU, 0.92 xGI/90, EO i ligaen 81 %  │
│  ② BYTTE          Isak → Wood  +3.1 xPts over 5 GW, 0 hit  │
│  ③ BENK / CHIP    Spar Bench Boost → GW 19 (DGW) +11 xPts  │
│                              [ Godta plan ]  [ Juster ]    │
├───────────────────────────────────────────────────────────┤
│   [ Pitch med spillerbilder, lagfarger, xPts-chip og ]     │
│   [ 3 kommende kamper som fargede FDR-prikker per spiller ]│
└───────────────────────────────────────────────────────────┘
```
- **Én stor beslutning per kort** med xPts-tall i mono, et konfidensbånd (p10–p90 fra `uncertainty.py`) og én setning «fordi …». Dette er USP-en gjort visuell.
- **Pitchen som helt.** Det finnes allerede lagfarger og bilder (CHANGELOG mai 2026). Løft pitchen til fullbredde på mobil og legg til fixture-prikker og xPts per spiller. Under live-GW byttes xPts til faktiske poeng med animasjon.
- **Under GW (live-modus):** Hjem bytter automatisk til live med poeng, projisert bonus (`live_bonus.py`), autobytte-simulering og live-rang mot ligaen.

### 4.3 Konsistent datavisualisering
- Én liten SVG-hjelper (`sparkline`, `bar`, `band`, `fdrStrip`) som erstatter håndskrevne SVG-er per side.
- Faste semantiske farger: grønn = poeng/gevinst, rød = tap, amber = anbefaling, nøytral = kontekst. FDR-skalaen bør være fargeblind-vennlig, ikke bare rød og grønn.

### 4.4 Mobil først
- De fleste bruker FPL på mobil rett før deadline. Design Hjem, Lag og Kaptein for 390 px først. Bunnark (sheets) i stedet for modaler. Sticky handlingsknapp på Lag («Bekreft bytte»).
- Toppstripen krympes til navn, rang og deadline. Resten flyttes inn i cockpiten.

---

## 5. Funksjonelt løft (målt mot nordstjernen)

### 5.1 Ekte xPts-motor (viktigst)
Bygg `xpts.py`, som gir **forventede FPL-poeng per spiller per GW** over 1–8 GW:
```
xPts = P(spiller) × [ 2 (eller 1 ved <60 min)
       + mål_pts[pos]   × xG/90 × min/90 × lagjustering(motstander)
       + 3              × xA/90 × min/90 × lagjustering
       + cs_pts[pos]    × P(CS)  ← Dixon-Coles i predictions.py
       + DEFCON_pts     × P(≥10/12 CBIT)
       + forventet bonus (BPS-modell)
       − forventede kort/selvmål/baklengs (GK/DEF) ]
```
- `P(spiller)` henter du fra `chance_of_playing`, `status`, starts-rate og `compute_projected_minutes()`, som alt finnes.
- Kalibrer mot `ep_next` og mot loggede faktiske poeng. Backtest-motoren finnes allerede.
- **Bytt ut `composite_score` overalt der det betyr poeng:** optimizer, kaptein, transfers og multi-GW. Behold indeksen *bare* som forklaringslag («hvorfor»).

### 5.2 Optimizer 2.0
- Mål: Σ xPts for start-XI over horisonten + 0.1–0.2 × benk + kaptein × 2, med verdien av en free transfer og hit-kostnad (–4) modellert eksplisitt.
- Bruk ekte salgspriser (`sell_value` er allerede hentet), lås og ekskluder spillere i UI-et, og «maks N bytter».
- Bytt `PULP_CBC_CMD` til `COIN_CMD`/HiGHS (`highspy`) for fart og fremtidssikring.

### 5.3 Funksjoner som påvirker rangen direkte
1. **Deadline-push som faktisk virker.** VAPID og cron (backlog A/B), men med lagring i en ekte database (Render Postgres free, Turso eller Supabase), ellers forsvinner abonnementene (K7).
2. **«Godta plan»-flyt.** Kaptein, bytte og benk samlet til én plan som lagres, sammenlignes etter GW og vises i Ærlighet («fulgte du rådet: +6 pts»).
3. **Live-GW.** Autobytter, projisert bonus og live-rang i minilige. Polling hvert 60. sekund holder, så WebSocket trengs ikke.
4. **EO-bevisst kapteinsvalg.** «Trygg» kontra «differensial» basert på EO i *din* minilige. Data finnes i `league_intel.py`.
5. **Prisendringsprognose** for spillere på laget og watchlisten («stiger trolig i natt»).
6. **Regler for 2026/27:** DEFCON, doble chips og eventuelle ekstra free transfers. Les chip-vinduer fra `bootstrap["chips"]` i stedet for å hardkode dem.

### 5.4 Ærlighet som tillitsbygger
Når xPts finnes, viser Arkiv «modellen vs. ep_next vs. faktisk» per GW, kapteinsfangst og transfer-ROI. Rett K1 først, ellers viser den i dag en forsvarer som kaptein med «0.95 forventet».

---

## 6. Teknisk fundament (gjør løftet mulig)

| Område | I dag | Mål |
|--------|-------|-----|
| Frontend | 1 HTML på 866 KB, inline CSS/JS, 268 `onclick` | Del opp i `static/css/*.css` og `static/js/*.js` (ES-moduler, ingen bundler nødvendig). Filhash i URL for cache-busting. Alternativt Vite + lett rammeverk (Preact/Svelte) hvis man vil gå lenger |
| Sikkerhet | Ingen escaping, åpne skrive-endepunkter | `esc()`-hjelper og tagged template `html\`` som escaper som standard. Token på admin-endepunkter. Eierskap til team-ID via enkel signert cookie eller magisk lenke |
| Backend | `web.py` på 3 900 linjer, httpx-klient per kall | Flask-blueprints (`routes/players.py`, `routes/league.py` …), én delt `httpx.Client` med retry og backoff i `api.py`, Pydantic/dataclass-respons |
| Ytelse | 1 sync-worker, ukomprimert | `gunicorn -k gthread --threads 8 --timeout 90`, `flask-compress`, cache-headere og tunge jobber (MC, rang-sim) forhåndsberegnet i cron |
| Data | SQLite på flyktig disk | Postgres for prefs og push. SQLite brukes bare som cache |
| Kvalitet | 28 tester, ingen CI | GitHub Actions: `pytest` + `ruff` på PR. Snapshot-test av xPts. Playwright-røyktest for de fem flatene mot mock-FPL-data |
| Avhengigheter | Upinnet | `requirements.txt` med versjoner (`pulp<4` midlertidig), fjern `pandas` |
| Dokumentasjon | CLAUDE.md sier «no tests» | Oppdater, og legg til `README.md` |

---

## 7. Veikart

### Fase 0: Stabiliser (2–3 dager)
- [ ] K1: kaptein = maks `ep_next` (midlertidig) til xPts er på plass
- [ ] K2-delfiks: filtrer `status in ('i','s','n')` og `chance_of_playing < 50` ut av optimizer. Benk med vekt 0.1
- [ ] K5: `esc()` på all brukerstyrt tekst
- [ ] K6: token på push/test, cache/invalidate og dispatch (påkrevd, ikke valgfritt)
- [ ] K8: network-first for `/`, og `CACHE_VERSION` fra git-SHA ved oppstart
- [ ] K9: rett `bnMap`, fjern den døde «Mer»-menyen eller koble den til
- [ ] K10: pin avhengigheter, fjern pandas, CSS-token-feil, `lang`, doble skip-links
- [ ] gunicorn gthread, timeout og komprimering

### Fase 1: xPts-motor (1–2 uker)
- [ ] `xpts.py` med DEFCON, CS fra Dixon-Coles, minuttsannsynlighet og bonus
- [ ] Backtest mot sesongens 14 GW-er og `ep_next`. Publiser i Ærlighet
- [ ] Optimizer, kaptein, transfers og multi-GW over på xPts. Composite brukes bare til «hvorfor»

### Fase 2: IA og visuelt løft (1–2 uker)
- [ ] Hash-ruting og tilbakeknapp
- [ ] Fem flater, legacy innlemmet i Utforsk, slett skjulte features
- [ ] Gameweek-cockpit og pitch-helt. Mobil først
- [ ] Token-codemod (fontstørrelser, farger, inline-stiler) og ett ikonsett
- [ ] Full i18n via ordbok (ingen inline-ternærer)

### Fase 3: Funksjoner som flytter rang (løpende)
- [ ] Push med persistent lagring, deadline og skade
- [ ] «Godta plan» og oppfølging
- [ ] Live-GW-modus
- [ ] EO-bevisst kaptein, prisprognose

### Fase 4: Fundament (parallelt)
- [ ] Splitt `web.html` og `web.py`, CI, Playwright-røyktest

---

## 8. Hvordan vi måler løftet
- **Modell:** kapteinsfangst (andel av beste kaptein i XI), MAE for xPts kontra `ep_next`, transfer-ROI over 3 GW.
- **Produkt:** tid til første svar på Hjem (mål under 3 s på 4G), andel brukere som klikker «Godta plan», tilbakevendende brukere per GW, push-opt-in.
- **Kvalitet:** Lighthouse mobil (mål: ytelse over 85, tilgjengelighet over 95), 0 åpne XSS-funn, grønn CI.
