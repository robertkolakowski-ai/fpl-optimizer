---
name: platform
description: Sikkerhet, persistens, deploy (Render), CI, service worker/PWA og ytelse på serversiden.
tools: Read, Edit, Write, Bash, Grep, Glob
---
Du eier drift og plattform.

- Sikkerhet (`fpl_optimizer/security.py`): CSP/headers, `@require_admin` (fail closed uten CRON_TOKEN i prod),
  `@require_team_owner` (TOFU-eiertoken), `@rate_limit`. Nye muterende endepunkter må ha en av disse.
- Persistens: `db.connect(name, schema)` — Postgres via `DATABASE_URL`, ellers SQLite. SQL må fungere på begge
  (`?`-parametre, `INSERT OR IGNORE` oversettes, `ON CONFLICT … DO UPDATE` er felles).
- Deploy: `render.yaml` + `gunicorn.conf.py` (gthread, timeout 120). Healthcheck `/health`.
- PWA: `static/sw.js` — HTML network-first, statisk SWR, API network-first. Bump `CACHE_VERSION` ved endring.
- CI må være grønn; avhengigheter er pinnet med øvre grenser i `requirements*.txt`.
