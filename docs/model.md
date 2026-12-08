# xPts-modellen og Optimizer 2.0

> Kildekode: `fpl_optimizer/xpts.py`, `optimizer.py`, `planner.py`, `chip_mc.py`
> Backtest: `scripts/backtest_xpts.py` → resultater i `docs/backtest/xpts-<sesong>.json`

## 1. Prinsipp

Alle beslutninger i appen (lag, kaptein, bytter, plan, chips, rangsimulering) tas på
**forventede FPL-poeng (xPts)** per spiller per kamp. Tallet er i ekte poeng, så det kan
sammenlignes på tvers av posisjoner og mot et −4-hit. `composite_score` (0–1, normalisert
innen posisjon) er kun en visningsindeks og brukes **aldri** til beslutninger.

## 2. Modellen per kamp

For spiller *p* mot motstander *o* (hjemme/borte):

| Komponent | Modell |
|---|---|
| Minutter | `MinutesModel`: P(start), P(innbytter), forventede minutter ved start/innbytte. Rekency-vektet over siste 6 runder (`recent_minutes/starts`) blandet med sesongen (75/25). Tilgjengelighet fra `status` + `chance_of_playing`. |
| Lag-λ | Poisson-mål for/mot: 0,7·xG + 0,3·mål per kamp, krympet mot FPLs styrketall, hjemmefordel. λ<sub>for</sub> = angrep<sub>p</sub> × forsvar<sub>o</sub> × liga-snitt. |
| Mål / assist | Per-90-rater (xG, xA) krympet mot posisjonsprior (450 min), skalert med λ<sub>for</sub>/lagets snitt. × 10/6/5/4 og × 3. |
| Clean sheet | P(60+ min) × e<sup>−λ<sub>mot</sub>·andel</sup> × 4/4/1/0 × 0,85 (kalibrert). |
| Innslupne | −E[⌊X/2⌋], X ~ Poisson(λ<sub>mot</sub>) for GK/DEF. |
| Redninger | E[⌊S/3⌋] med S skalert etter motstanderens angrep. |
| **DEFCON** | 2 × P(DC ≥ 10 (DEF) / 12 (MID/FWD)), DC ~ negativ binomial rundt per-90-rate. |
| Bonus | Bonus per 90, elastisk mot kampkvalitet (CS-sannsynlighet / angrepsfaktor). |
| Kort | −(gule + 3·røde) per 90. |

DGW = summen av kampene, BGW = 0. Neste runde blandes 25 % med FPLs `ep_next` (inneholder
pressekonferanse-nyheter); backtesten viser at blandingen øker korrelasjonen fra 0,38 til 0,40.
Skadet/suspendert spiller = 0 neste runde, gradvis tilbake i senere runder.

## 3. Backtest (walk-forward, ingen lekkasje)

Før hver runde *g* bygges et snapshot kun med data fra rundene < *g*; modellen spår *g*.
Data: vaastav/Fantasy-Premier-League (offentlig historikk).

| Sesong (GW) | n | MAE | RMSE | Pearson | Spearman | Bias | Topp-11 snitt |
|---|---|---|---|---|---|---|---|
| 2024-25 (5–38) | 14 135 | 1,64 | 2,52 | **0,444** | 0,506 | −0,04 | 5,77 |
| 2025-26 (5–38) | 13 897 | 1,79 | 2,66 | **0,410** | 0,496 | −0,04 | 4,82 |
| 2026-27 (5–10) | 2 553 | 1,73 | 2,56 | **0,423** | 0,506 | −0,06 | 4,80 |

Naive rangeringer (samme spillere):

| Sesong | Form r / ρ / topp-11 | Poeng per kamp r / ρ / topp-11 |
|---|---|---|
| 2024-25 | 0,349 / 0,473 / 4,44 | 0,333 / 0,395 / 4,61 |
| 2025-26 | 0,319 / 0,452 / 3,82 | 0,282 / 0,354 / 3,78 |
| 2026-27 | 0,351 / 0,460 / 4,33 | 0,287 / 0,390 / 4,20 |

xPts slår begge på alle mål i alle sesonger, og topp-11 etter xPts scorer 0,4–1,1 poeng mer
per spiller per runde.

### Kaptein (velg fra de 30 mest eide, snitt poeng per runde)

| Sesong | xPts | Gammel composite* | Poeng per kamp | Mest eid | Form | Fasit (beste) |
|---|---|---|---|---|---|---|
| 2024-25 | 7,97 | 6,85 | 8,44 | 7,12 | 5,68 | 15,35 |
| 2025-26 | 6,59 | 6,35 | 6,00 | 5,35 | 5,32 | 14,18 |
| 2026-27 | 6,50 | 6,83 | 2,83 | 6,17 | 4,50 | 14,00 |
| **Samlet (74 GW)** | **7,24** | 6,53 | 6,77 | 6,15 | 5,50 | — |

\* composite med per-90-korrigeringen (K3). Med den opprinnelige composite-en var tallene
6,59 / 7,03 / 6,83. Kapteinsvalg har høy varians; forskjeller under ~0,5 poeng per runde
er innenfor støyen over én sesong.

### Rettferdig sammenligning mot FPLs egne xP

`merged_gw.csv`s `xP`-kolonne er ~80 % nuller fra 2025-26 og kan ikke brukes. De separate
`xP{gw}.csv`-filene korrelerer 0,65–0,73 med **samme** runde, men bare 0,3–0,4 med neste. De er altså
hentet under eller etter runden (lekkasje). Den rettferdige testen er derfor fil *g* mot runde *g + 1*,
der FPL har minst like mye informasjon som modellen:

| Sesong | Runder | xPts r | FPL xP r | xPts MAE | FPL xP MAE |
|---|---|---|---|---|---|
| 2025-26 | 3,4,5,6,7,9,10,25,30 | **0,365** | 0,327 | **1,85** | 1,96 |
| 2026-27 | 4,5,6 | 0,371 | 0,384 | 1,92 | 1,92 |

### Kalibrering

Kjør `scripts/backtest_xpts.py --grid` for å søke i parametre.
Gjeldende standardverdier (`XptsParams`): `shrink_minutes=450`, `recent_vs_season=0.75`,
`cs_multiplier=0.85`, `finishing_weight=0` (ekte mål og assist i tillegg til xG og xA ga ingen gevinst).

**Per posisjon (des. 2026).** Uten justering lå snitt-prediksjonen under fasit for MID (×1,04–1,06)
og FWD (×1,04–1,08) i alle tre sesonger, mest for MID i prisklassen ≥ 5,5M (×1,06–1,12). xG/xA
undervurderer realiserte FPL-returer (straffer, FPLs rause assist-regler). `attack_scale =
(1,0; 1,0; 1,10; 1,05)` skalerer mål og assist for GK/DEF/MID/FWD. Effekt: bias −0,07 → −0,04,
topp-11 +0,07–0,08 per spiller per runde, og kaptein 6,84 → 7,24 i snitt. MAE øker med 0,01
fordi poengfordelingen er skjev; det er rangering som teller for beslutningene.

**FPLs ep_next (`ep_blend=0.25`, `ep_blend_cap=0`).** Testet mot de ekte `xP{g}`-filene som ep_next
for runde *g + 1* (2025-26):

| Variant | MAE | r | Kaptein |
|---|---|---|---|
| Ingen blanding | 1,715 | 0,428 | 9,12 |
| 25 % blanding, symmetrisk (gammel) | 1,712 | 0,423 | 8,75 |
| 25 % blanding, maks +0,3 opp | 1,694 | 0,428 | 9,12 |
| **25 % blanding, kun ned (ny)** | **1,676** | **0,431** | **9,12** |

FPLs ep_next er formdrevet og blåser opp «hot streaks». Den får derfor bare trekke ned, for
pressekonferanse-nyheter og tvil. Dette fjernet også mock-oppblåsingen av forsvarere (Gabriel 6,2 → 5,0).

### Usikkerhet: p10–p90 (`xpts_dist.py`)

Poengfordelingen for neste runde regnes eksakt med diskret konvolusjon fra de samme inputene som
xPts:
- en minutt-tilstandsblanding (ingen, innbytter, start < 60, start ≥ 60);
- Poisson for mål, assist, baklengs og redninger;
- Bernoulli for clean sheet, DEFCON og gult kort;
- bonus fordelt på 1, 2 og 3 poeng.

Dobbeltrunder konvolveres. Ut kommer `xpts_p10/p50/p90`, `p_haul` (P ≥ 10) og `p_blank` (P ≤ 2),
for ca. 0,1 ms per spiller. Fordelingens snitt treffer xPts innenfor ~3 %. Komponentene regnes som
uavhengige gitt minutter, så halen er litt for smal.

## 4. Optimizer 2.0

**Squad, XI og kaptein i én MILP** (`optimizer.select_squad`):

```
max Σ V_p·start_p + 0,1·Σ V_p·benk_p + Σ xPts_neste_p·kaptein_p
V_p = Σ_t 0,9^t · xPts_p,t   (horisont 1–8)
```

Regler: 2/5/5/3, maks 3 per klubb, budsjett, gyldig formasjon og én kaptein blant de 11. Du kan
låse eller ekskludere spillere. Risikoprofil: *safe* straffer minuttrisiko og belønner høyt eierskap,
*aggressive* belønner lavt eierskap. Løseren er HiGHS (CBC som reserve).

**Bytter** (`optimize_transfers`): samme modell forankret i din tropp, med ekte salgspriser.
Den løses for 0..k bytter og rangeres på netto gevinst:
`netto = Δ xPts over horisonten − 4·hits + 1,2·(FT som rulles, maks 5)`.

**Flerrundeplan** (`planner.py`): én MILP over hele horisonten med kjøp og salg per runde,
FT-banking (1–5), hits, bank, XI og kaptein per runde, og en friksjon per bytte etter risikoprofil
(safe 1,5 uten hits, balanced 0,5, aggressive 0,2). Den finner f.eks. «rull nå, dobbeltbytt før DGW».

**Chips** (`chip_mc.py`): 2025/26-reglene, der alle chips kommer to ganger (sett 1 i GW1–19 og
sett 2 i GW20–38), med maks én chip per runde. Hver runde får per-spiller-snitt fra xPts. Etter
xPts-horisonten brukes xPts per kamp × antall kamper, slik at DGW/BGW prises inn. Monte Carlo trekker
null-inflaterte, høyreskjeve gamma-poeng.

*Planlegg ex ante, evaluer med Monte Carlo* (desember 2026): Eksakt DP per halvsesong fordeler
chipsene på **forventede** gevinster (benk = de fire svakeste i laget ditt eller i et modell-lag fra
`select_squad`, TC = kapteinens xPts, FH/WC = gapet mot rundens beste XI). Monte Carlo scorer så
*den anbefalte planen* (snitt, p10–p90), og teller hvor ofte hver runde var best i etterkant
(robusthet). Tidligere versjoner rapporterte snittgevinst *betinget på å være best i etterkant*.
Det er en max-av-N-statistikk som blåste opp alle chips (BB ≈ 27 mot ≈ 18 forventet med et sterkt
mock-lag, ≈ 10–12 med en vanlig benk). Er toppen flat (< 3 % mellom beste og nest beste runde, typisk
utenfor xPts-horisonten uten DGW/BGW), blir rådet «vent» i stedet for en tilfeldig runde.

**Rangsimulering**: XI og kaptein fra samme MILP, og per-spiller-poeng trekkes fra
P(spiller) × Gamma(snitt, CV etter posisjon).

**Gratisbytter**: FPL eksponerer ikke tallet offentlig. `api.estimate_free_transfers` spiller av
historikken (+1 per runde, maks 5, WC/FH bevarer).
