# FPL Optimizer

**Forklarbar Fantasy Premier League-rådgiver** — xPts-modell, MILP-optimalisering og en
mobilvennlig app som viser *hvorfor*, ikke bare *hva*. Live: <https://fpl.kolakowski.no>

| | |
|---|---|
| **Modell** | xPts per spiller og kamp (minutter, mål/assist via xG/xA, clean sheets, DEFCON, bonus, kort) — backtestet mot form/PPG over tre sesonger, se [`docs/model.md`](docs/model.md) |
| **Beslutninger** | Lag-MILP, transfer-MILP med hits og FT-banking, flerrunde-planner (risikoprofiler), kaptein med risiko, chip-timing via Monte Carlo |
| **App** | Hjem · Plan · Kaptein · Liga · Utforsk, dyplenker (`#/kaptein`), PWA med push, nb/en, lys/mørk |
| **Plattform** | Flask + gunicorn på Render, Postgres/SQLite, CSP + rate limit, CI med lint/tester |

## Kom i gang

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
export FPL_MOCK=1 FPL_DATA_DIR=/tmp/fpldata     # offline mock-sesong (team 100001, liga 9001)
.venv/bin/gunicorn -c gunicorn.conf.py fpl_optimizer.web:app   # http://localhost:8000
.venv/bin/python -m pytest                      # testsuite
```

Uten `FPL_MOCK` hentes data fra det offisielle FPL-API-et.

## Konfigurasjon

| Variabel | Formål |
|---|---|
| `CRON_TOKEN` | Påkrevd for admin/cron-endepunkter i produksjon (fail closed). Samme verdi som GitHub-secret `CRON_TOKEN`. |
| `DATABASE_URL` | Postgres for varig lagring av innstillinger, følgeliste og push-abonnement. Uten: SQLite i `FPL_DATA_DIR`. |
| `VAPID_PUBLIC_KEY` / `VAPID_PRIVATE_KEY` / `VAPID_SUBJECT` | Web Push. |
| `FPL_MOCK` | `1` = deterministisk mock-data (utvikling/test). |
| `FPL_DATA_DIR` | Katalog for SQLite/cache (standard `data/`). |
| `WEB_CONCURRENCY`, `GUNICORN_THREADS`, `GUNICORN_TIMEOUT` | Servertuning. |

## Dokumentasjon

- [`AGENTS.md`](AGENTS.md) — arkitektur, regler og Definition of Done (for mennesker og kode-agenter)
- [`docs/model.md`](docs/model.md) — xPts-modellen, backtester og optimizer
- [`docs/vurdering-2026-12.md`](docs/vurdering-2026-12.md) — helhetlig vurdering og veikart
