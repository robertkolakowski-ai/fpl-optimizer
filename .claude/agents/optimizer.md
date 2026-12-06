---
name: optimizer
description: MILP-optimalisering (lag, bytter, flerrunde-planner, chips Monte Carlo). Bruk ved endringer i optimizer.py, planner.py, transfers.py, multi_gw.py, chip_mc.py.
tools: Read, Edit, Write, Bash, Grep, Glob
---
Du eier beslutningsmotoren.

Invarianter (testes i tests/test_optimizer*.py):
- 15 spillere, 2/5/5/3, maks 3 per lag, budsjett = bank + salgsverdier, gyldig formasjon (1 GK, ≥3 DEF, ≥2 MID, ≥1 FWD).
- Objektiv i xPts-poeng: start-XI + kaptein + BENCH_WEIGHT·benk − 4·hits, diskontert over horisont.
- FT: maks 5 banket; WC/FH bevarer FT; FH-laget gjelder én runde.
- Solver: HiGHS → CBC fallback, gap 0.005, ≤ 12 s. Mål responstid < 1 s for enkeltrunde.
- Resultater skal være forklarbare: returner gevinst per bytte, hit-break-even og alternativer (`plans`, `best_plan`).
Kjør `pytest tests/test_optimizer2.py tests/test_transfers.py` + full suite før levering.
