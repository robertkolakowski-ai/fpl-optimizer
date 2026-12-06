# CLAUDE.md

Les **`AGENTS.md`** først — den er kanonisk for kommandoer, arkitektur, regler og
Definition of Done. Denne fila inneholder bare Claude Code-spesifikke tillegg.

## Raskstart

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
FPL_MOCK=1 FPL_DATA_DIR=/tmp/fpldata .venv/bin/python -m pytest
```

## Under-agenter

Spesialiserte roller i `.claude/agents/` (model, optimizer, frontend, platform, reviewer).
Bruk `reviewer` før commit på større endringer.

## Arbeidsflyt

1. Les relevant del av `docs/vurdering-2026-12.md` / `docs/model.md`.
2. Skriv/oppdater test → implementer → `ruff check .` → `scripts/check_template.py` → `pytest`.
3. Oppdater `CHANGELOG.json` og ev. dokumentasjon. Små, fokuserte commits.

## Fallgruver vi har gått i

- Global `str.replace` i `web.py`/`web.html` treffer mange like snutter (f.eks.
  `player_map = {p.id: p for p in players}`) → rediger med unik kontekst.
- `ruff --fix` på F841 kan etterlate hengende uttrykk → fjern ubrukte variabler for hånd.
- `Player.sell_value` er en property — sett `selling_price`. Kopier spillere før mutasjon.
- JS i HTML-attributter inne i JS-strenger trenger `\'` — kjør `check_template.py`.
- fantasy.premierleague.com kan være utilgjengelig fra sandkasser → `FPL_MOCK=1`.
