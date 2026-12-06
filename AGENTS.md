# AGENTS.md — arbeidsavtale for kode-agenter (og mennesker)

Denne fila er **kanonisk** for alle agenter (Claude Code, Codex, Cursor, Copilot …).
`CLAUDE.md` peker hit. Rollene for spesialiserte under-agenter ligger i `.claude/agents/`.

## 1. Produktet på 30 sekunder

FPL Optimizer (fpl.kolakowski.no) er en *forklarbar* Fantasy Premier League-rådgiver:
xPts-modell → MILP-optimalisering (lag, bytter, flerrunde-plan, chips) → enkel SPA
på norsk/engelsk. Ambisjon: **best in class** på modellkvalitet, beslutningsstøtte,
UX/a11y, ytelse og driftssikkerhet. Kilde for veikart: `docs/vurdering-2026-12.md`.
Modellen er dokumentert i `docs/model.md`.

## 2. Kommandoer

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export FPL_MOCK=1 FPL_DATA_DIR=/tmp/fpldata      # offline, deterministisk mock-sesong

.venv/bin/ruff check .                            # lint (må være grønn)
.venv/bin/python scripts/check_template.py        # syntaks-sjekk av inline JS i web.html
.venv/bin/python -m pytest                        # ~140 tester, ~20 s
.venv/bin/gunicorn -c gunicorn.conf.py fpl_optimizer.web:app   # prod-lik server (PORT=8000)
.venv/bin/python scripts/backtest_xpts.py --season 2025-26     # modell-backtest (trenger vaastav-data)
```

Mock-bruker: team-ID `100001`, liga `9001`, neste GW 11. CI (`.github/workflows/ci.yml`)
kjører nøyaktig lint → template-sjekk → pytest → gunicorn-config.

## 3. Arkitektur

```
FPL API ─► api.py (httpx, eneste nettverkskilde) ─► models.py (dataclasses)
                 │                                     │
            mock_fpl.py (FPL_MOCK=1)                   ▼
                                       xpts.py  (forventede poeng per kamp, forklarbar)
                                       analyzer.py (per-90 composite – kun visning)
                                                       │
           optimizer.py (lag-MILP, transfer-MILP, kaptein) ◄─┤
           planner.py   (flerrunde-MILP, FT-banking, hits)  ◄─┤
           chip_mc.py   (Monte Carlo for chips)             ◄─┘
                                                       │
           web.py (Flask JSON-API) ─► templates/web.html (SPA, vanilla JS)
           security.py (headers, CSP, gzip, admin-/eier-token, rate limit)
           db.py (Postgres via DATABASE_URL, ellers SQLite i FPL_DATA_DIR)
```

## 4. Ufravikelige regler

1. **Beslutninger rangeres på `xpts`**, aldri på `composite_score`/form/PPG.
   Composite er en visningsindeks. Kaptein = `pick_captain` (xPts + risiko).
2. **All FPL-trafikk går via `api.py`/`make_client`**. Ingen direkte httpx andre steder.
3. **FPL-regler er fasit**: 5 FT maks banket, WC/FH bevarer FT, DEFCON (+2: DEF ≥10, MID/FWD ≥12),
   −4 per hit, 3 per lag, 2/5/5/3. Endrer du regler → oppdater `docs/model.md` + tester.
4. **Persistens via `db.connect()`** — aldri `sqlite3.connect` direkte i nye moduler
   (unntak: `cache.py`, som er bevisst lokal/ephemeral).
5. **Muterende endepunkter skal beskyttes**: cron/admin → `@require_admin`;
   per-lag skriving → `@require_team_owner()`; tunge beregninger → `@rate_limit()`.
6. **Frontend: all dynamisk tekst i `innerHTML` skal gjennom `esc()`**
   (navn, lag, nyheter, liga-navn). Ingen `onclick="f('${streng}')"` med brukerdata —
   bruk `data-*`-attributter. Kjør `scripts/check_template.py` etter hver endring i web.html.
7. **Redigering av store filer** (`web.py` ~4k linjer, `web.html` ~15k linjer):
   gjentatte snutter finnes mange steder. Ikke bruk global søk/erstatt — rediger med
   unik kontekst eller linjenummer, og verifiser med ruff/check_template.
8. **Solver-budsjett**: MILP-er bruker HiGHS (fallback CBC), `gap 0.005`, tidsgrense ≤ 12 s.
9. **Tester først for modell/optimizer-endringer.** Modellendringer krever backtest-tall
   (MAE, r, ρ, top-11) mot baseline i `docs/backtest/` i PR-beskrivelsen.
10. **Ingen hemmeligheter i repo.** Konfig via env: `CRON_TOKEN`, `DATABASE_URL`,
    `VAPID_*`, `FPL_MOCK`, `FPL_DATA_DIR`.

## 5. Konvensjoner

- Python 3.11, `from __future__ import annotations`, dataclasses, type hints på offentlige funksjoner.
- Ruff-konfig i `pyproject.toml` (linjelengde 120). Ingen ubrukte variabler/imports.
- Kommentarer/dokumentasjon på norsk er OK (brukerne er norske); kode-identifikatorer på engelsk.
- UI-tekst: alltid begge språk (`I18N.no` / `I18N.en` eller `isNo ? … : …`). `lang` = `nb`/`en`.
- Design-tokens (`--brand-*`, `--sp-*`, `--fs-*`, `--warn`/`--danger`/`--info`) — ingen nye hex-farger.
- Tilgjengelighet: knapper er `<button>`, dialoger har `role="dialog"` + `aria-modal` + `trapFocus()`.
- Ruting: `switchNav(panelId)` + hash-ruter (`#/kaptein`, `#/p/<panel>`). Nye paneler får alias i `ROUTE_ALIASES` ved behov.
- Hver leveranse: oppføring i `CHANGELOG.json` (norsk + engelsk) og grønn CI.

## 6. Definition of Done

- [ ] `ruff check .`, `scripts/check_template.py` og `pytest` er grønne
- [ ] Nye/endrede endepunkter har test (minst smoke) og riktig sikkerhets-dekoratør
- [ ] UI-endringer verifisert på mobil (390 px) og desktop, lys/mørk, nb/en
- [ ] Modellendringer: backtest-tall + `docs/model.md` oppdatert
- [ ] `CHANGELOG.json` oppdatert

## 7. Roller (under-agenter)

| Rolle | Fil | Ansvar |
|---|---|---|
| model | `.claude/agents/model.md` | xPts, kalibrering, backtest |
| optimizer | `.claude/agents/optimizer.md` | MILP-er, planner, chips |
| frontend | `.claude/agents/frontend.md` | SPA, design-system, a11y, i18n |
| platform | `.claude/agents/platform.md` | sikkerhet, persistens, deploy, CI, ytelse |
| reviewer | `.claude/agents/reviewer.md` | kodegjennomgang mot reglene over |
