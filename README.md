# IC3 · U7 · UrbanTwin: rețeaua de senzori de aer din București

**Întrebare:** cum estimăm câmpul continuu de PM2.5/PM10 în punctele neobservate din București,
ca să alegem locul următorului senzor?
**Client:** Urbanism, Primăria București. **Decizia:** unde se investește în următorul senzor fizic.

## Stratul 1: Observații (CP1)

| Pas | Script | Ieșire |
|---|---|---|
| 1. Descărcare PM orar OpenAQ v3 (paginat, cu interval de timp) | `src/01_download_openaq.py` | `data/raw/openaq_locations.csv`, `data/raw/openaq_hourly.csv` |
| 2. Landsat 8/9 LST din GEE (compozit lunar la stații + grilă 500 m) | `src/02_landsat_lst_gee.py` | `data/raw/landsat_lst_*.csv` |
| 3. Curățare, aliniere zilnică, goluri, split spațial, data card | `src/03_build_dataset.py` | `data/processed/*.csv`, `figures/*.png`, `datacard_U7.md` |


```bash
pip install -r requirements.txt
# Windows PowerShell:  $env:OPENAQ_API_KEY="cheia_ta"
export OPENAQ_API_KEY=cheia_api
python src/01_download_openaq.py --start 2024-01-01 --end 2025-01-01
earthengine authenticate - pentru autentificare
python src/02_landsat_lst_gee.py --project <IDUL RESPECTIV> --start 2024-01-01 --end 2025-01-01
python src/03_build_dataset.py

```

## Stratul 2: Reprezentare (CP2)

**Sarcina:** estimez PM-ul zilnic într-o stație „ascunsă” folosind doar celelalte stații din aceeași zi
(imită un punct fără senzor).

| Pas | Script | Ieșire |
|---|---|---|
| 4. Embeddings AlphaEarth (Google Satellite Embedding V1, 64-d, 10 m) la stații + grilă 500 m | `src/05_alphaearth_gee.py` | `data/raw/alphaearth_stations.csv`, `data/raw/alphaearth_grid_500m.csv` |
| 5. Baseline-uri pe split spațial vs. aleator, PM10 și PM2.5 | `src/06_baselines.py` | `data/processed/baseline_summary.csv`, `baseline_results_per_fold.csv`, `baseline_info.json`, `figures/fig_baselines_*.png` |

- **Reprezentarea A:** coordonate, LST lunar (Landsat), calendar (zi din an, zi din săptămână),
  vecinii din aceeași zi (IDW, media orașului, distanța la cea mai apropiată stație cunoscută).
- **Alternativa B:** embeddings AlphaEarth (64 valori) în locul coordonatelor + LST, cu aceiași vecini.
  Intră automat în `06_baselines.py` dacă există `data/raw/alphaearth_stations.csv`.
- **Baseline-uri:** climatologie lunară, media orașului din aceeași zi, IDW (1/d²), Random Forest pe A (și pe B).
  Persistența (mâine = azi) nu se aplică: într-un punct fără senzor nu există „azi”.
- **Metrici:** RMSE (principală), MAE, R², medie ± abatere pe fold-uri.
- **Protocol:** split **spațial**, cele 5 fold-uri de stații de la CP1. Stațiile de test nu apar deloc la antrenare,
  exact ca un punct fără senzor. Splitul **aleator** pe rânduri stație-zi e rulat doar ca să arate cât de mult
  umflă rezultatele (leakage). LOYO e amânat: deocamdată avem doar anul 2024.

Rezultat (RMSE spațial, µg/m³): la PM10 (62 stații) IDW și media orașului ≈ 11,3, RF (A) 11,9; cu split aleator,
RF ar părea cu ~35% mai bun. La PM2.5 sunt doar 15 stații (R² ≈ 0), deci concluziile sunt slabe.

```bash
python src/05_alphaearth_gee.py --project <IDUL RESPECTIV> --year 2024   # opțional, pentru B
python src/06_baselines.py            # ambele ținte; sau --target pm10 / pm25
```

Slide-uri: `CP2_U7.pptx`

## Stratul 3: Învățare (CP3)

**Metoda:** Gaussian Process (kriging ordinar) pe log(PM+1), cu hiperparametri comuni pentru toate zilele:
`k = c + σ²·Matérn3/2(d/ℓ) + τ²`. Aici `c` e nivelul zilei (integrat analitic), `σ², ℓ` dau diferențele locale,
iar `τ²` e zgomotul. Varianta a doua adaugă LST ca dimensiune cu lungimea ei de corelație.
Hiperparametrii se învață din verosimilitatea marginală, doar pe stațiile de antrenare.
GP dă și o incertitudine în fiecare punct, de care avem nevoie la amplasarea senzorului (CP4–5).

| Pas | Script | Ieșire |
|---|---|---|
| 6. GP vs. baseline-uri, 5 fold-uri spațiale × 3 seed-uri (42, 7, 123), IC 95% bootstrap pe stații | `src/07_gp_vs_baselines.py` | `results_v1_U7.csv`, `data/processed/cp3_*.csv`, `cp3_predictions.csv.gz`, `figures/fig_cp3_rmse_ci.png` |

- Seed-ul schimbă împărțirea stațiilor în fold-uri (KMeans, ca la CP1; seed 42 = fold-urile CP1) și seed-ul RF.
- IC: bootstrap pe stații (2000 de eșantioane), aceleași pentru toate metodele, deci Δ față de IDW e pereche.
- RMSE e comasat pe toate stație-zilele testate, nu mediat pe fold-uri, de aceea diferă puțin de CP2.

**Rezultat (negativ, raportat ca atare):** la PM10, GP are RMSE 11,07 µg/m³ față de 11,02 la IDW
(Δ +0,05, IC 95% [−0,12; +0,24]), deci nu e mai bun. Nicio metodă nu bate semnificativ IDW sau media orașului.
Câștigul GP e incertitudinea calibrată: 88% din valori cad în intervalul de 90% (PM2.5: 91%).
GP învață că doar ~12% din variație e spațială structurată (ℓ ≈ 5 km), iar restul e nivelul zilei plus zgomot.
LST nu ajută. PM2.5 are 15 stații și IC foarte late.

```bash
python src/07_gp_vs_baselines.py        # ~2 min; sau --target pm10 / pm25
```

Slide-uri: `CP3_U7.pptx`

## Stratul 4: Predicție pe cazuri noi și ablație (CP4)

**Noutatea față de CP3:** separ ce se vede la inferență (valorile vecinilor din ziua respectivă) de datele
din care se învață parametrii. La „an”, „perioadă” și „eveniment”, hiperparametrii GP și arborii RF sunt
învățați fără zilele testate. Stațiile de test sunt mereu ascunse complet.

| Pas | Script | Ieșire |
|---|---|---|
| 7. Cazuri nevăzute (zonă, perioadă, eveniment) + ablație pe surse, IC 95% pereche | `src/08_unseen_ablation.py` | `data/processed/cp4_unseen.csv`, `cp4_ablation.csv`, `cp4_info.json`, `figures/fig_cp4_unseen.png` |
| 8. An nevăzut (LOYO real, 2023 ↔ 2024, PM10) | `src/09_loyo.py` | `data/processed/pm_daily_2023.csv`, `cp4_loyo.csv`, `cp4_loyo_info.json` |

- **Zonă nouă:** periferia (≥ 8 km de centru, 24 de stații) e ascunsă integral; antrenarea se face doar pe cele 38 de stații din centru.
- **An nou:** în 2023, OpenAQ are doar cele 7 stații EEA (`RO0065A`–`RO0072A`); rețeaua B-x apare în 2024. Testul are două direcții:
  - *2023 → 2024:* învăț doar pe 2023 și prezic stațiile ascunse din 2024, 5 fold-uri × 3 seed-uri;
  - *2024 → 2023:* învăț pe 2024 și ascund pe rând fiecare dintre cele 7 stații în 2023.
- **Perioadă nouă:** oct–dec 2024, cu parametrii învățați pe ian–aug.
- **Eveniment:** cele 17 zile cu media orașului ≥ 50 µg/m³ PM10 (valoarea limită UE pe 24 h), nevăzute la antrenare.
- **Ablație:** scot pe rând senzorii low-cost, jumătate din stații, vecinii din aceeași zi, LST, calendarul și coordonatele.
  Separat, înlocuiesc LST cu AlphaEarth (`src/05_alphaearth_gee.py`): în RF intră cele 64 de valori, în GP primele 3 componente principale.

**Rezultat (PM10):**

- GP nu e niciodată semnificativ mai slab decât IDW. Îl bate o singură dată: la 2024 → 2023, −0,41 [−0,80; −0,11].
- **An nou:** precizia ține (GP învățat pe 2023 față de învățat pe 2024: +0,06, nesemnificativ). În schimb, **calibrarea scade**:
  învățat pe cele 7 stații din 2023, intervalul de 90% al GP acoperă doar 68% din valori, față de 88%. RF învățat pe 2023 e semnificativ mai slab decât IDW: +0,80 [0,40; 1,24].
- La periferie, eroarea crește de la ~46% la ~52% din medie.
- **RF cedează la episoade:** Δ +5,6 µg/m³ față de IDW, IC [2,8; 8,1]. GP rămâne la +0,6 (nesemnificativ), cu o acoperire de 86–90% a intervalului de 90%.
- În ablație, singura sursă cu efect clar e **densitatea rețelei**: cu jumătate din stații, IDW +0,45 [0,29; 0,62] și GP +0,29 [0,08; 0,47].
- LST, calendarul și coordonatele au Δ ≈ 0.
- **AlphaEarth în locul LST:** în GP ajută marginal, −0,10 [−0,21; −0,004], iar GP ajunge la nivelul IDW. În RF strică:
  +1,28 [0,42; 2,14]. Cu 64 de valori per stație, RF învață „amprenta” stațiilor de antrenare și nu generalizează la stații noi.
- Cei 3 senzori low-cost citesc de 2–3 ori mai mult decât referința. La PM2.5, RF fără ei scade de la 22,1 la 14,3 µg/m³.

**Decizie:** continui cu aceeași întrebare, dar pivotez contribuția spre amplasare (varianța GP, informație mutuală).

```bash
python src/08_unseen_ablation.py        # ~5 min
# an nevazut: o singura data, descarc 2023 (cheia in .env) si LST 2023
python src/01_download_openaq.py --start 2023-01-01 --end 2024-01-01   # -> redenumit openaq_hourly_2023.csv
python src/02_landsat_lst_gee.py --project <ID> --start 2023-01-01 --end 2024-01-01   # -> *_2023.csv
python src/09_loyo.py                    # ~3 min
```

Slide-uri: `CP4_U7.pptx` / `CP4_U7.pdf` · Articol, secțiunea Methods: [`docs/articol_methods_U7.md`](docs/articol_methods_U7.md)

Documente: [`datacard_U7.md`](datacard_U7.md) · [`docs/SOA_U7.md`](docs/SOA_U7.md)

Cheia API **nu** se pune în cod. Se citește din variabila de mediu `OPENAQ_API_KEY`, pe care o poți ține
într-un fișier `.env` (ignorat de git) și o încarci cu `set -a; . ./.env; set +a`.
