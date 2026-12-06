## Hva og hvorfor

## Hvordan verifisert
- [ ] `ruff check .` · `python scripts/check_template.py` · `pytest`
- [ ] UI: mobil 390 px + desktop, lys/mørk, nb/en (skjermbilder under)
- [ ] Modell: backtest-tall (MAE / r / ρ / top-11) vs. baseline i `docs/backtest/`

## Sjekkliste (AGENTS.md)
- [ ] Beslutninger på xPts · FPL-regler korrekt
- [ ] Muterende endepunkter beskyttet (`require_admin` / `require_team_owner` / `rate_limit`)
- [ ] `esc()` på dynamisk tekst · ingen brukerdata i inline-JS
- [ ] `CHANGELOG.json` oppdatert
