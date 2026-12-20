# Articol (draft) · U7 · UrbanTwin București

*Estimarea PM10/PM2.5 în puncte fără senzor și alegerea locului următorului senzor: cât de bine se poate, cu ce surse și pe ce cazuri*

## 2. Methods

### 2.1 Formularea problemei

Fie $\mathcal{S}$ mulțimea stațiilor de monitorizare din București și $y_{s,t}$ concentrația medie zilnică de PM (µg/m³) la stația $s$ în ziua $t$. Clientul (Direcția de Urbanism, Primăria București) trebuie să aleagă un punct **fără senzor** în care să instaleze următorul senzor fizic. Ca să facă asta, are nevoie de două lucruri:

- o estimare $\hat y_{s^*,t}$ în orice punct $s^* \notin \mathcal{S}$;
- incertitudinea acelei estimări.

Sarcina de învățare imită exact această situație. Pentru o stație ascunsă $s^*$ și o zi $t$, estimăm $y_{s^*,t}$ folosind:

- observațiile din aceeași zi ale celorlalte stații, $\{y_{s,t} : s \in \mathcal{S}_{\text{train}}\}$;
- covariabile statice sau lente ale locului: coordonate, temperatura suprafeței (LST), calendar.

Nu folosim persistența ($\hat y_{s^*,t} = y_{s^*,t-1}$), pentru că într-un punct fără senzor nu există o valoare de ieri.

Distingem două mulțimi de observații:

- $\mathcal{K}$ (*known*): observațiile disponibile la inferență, adică valorile stațiilor de antrenare din ziua prezisă;
- $\mathcal{F} \subseteq \mathcal{K}$ (*fit*): observațiile din care se învață parametrii modelului.

În evaluarea standard, $\mathcal{F} = \mathcal{K}$. În testele de generalizare (§2.6), $\mathcal{F}$ exclude zilele de test. Astfel modelul nu a văzut niciodată regimul respectiv, dar primește la inferență, ca în exploatare, valorile vecinilor din ziua aceea.

### 2.2 Date

**Observații PM.** Concentrațiile orare de PM10 și PM2.5 provin din OpenAQ API v3. Am luat toate locațiile pe o rază de 25 km în jurul centrului Bucureștiului (44,4323 N; 26,1063 E), pentru perioada 1 ianuarie – 31 decembrie 2024. Rețeaua cuprinde:

- stațiile de referință RNMCA/EEA (coduri `RO00xxA` și `B-x`), 59 de stații;
- senzori low-cost, 4 stații, identificați prin câmpul `isMonitor` din OpenAQ.

Pașii de curățare au fost următorii:

1. Am unit locațiile duplicate, adică același nume și aceleași coordonate (29 de cazuri).
2. Am eliminat valorile lipsă, negative sau peste 1000 µg/m³.
3. Am marcat, fără să le elimin, orele în care PM2.5 > 1,05 · PM10 (1,9%).
4. Am convertit orele din UTC în ziua locală (Europe/Bucharest).
5. Am păstrat o zi doar dacă are cel puțin 18 ore valide, adică 75%, criteriul UE pentru media zilnică.

Rezultatul are 62 de stații PM10 cu 6 641 stație-zile și 15 stații PM2.5 cu 1 386 stație-zile. Golurile sunt mari: mediana zilelor lipsă pe senzor e 77%. Septembrie 2024 e practic absent din date.

**Anul 2023 (pentru testul pe an nevăzut).** Am descărcat 2023 cu aceeași procedură și aceiași pași de curățare. În OpenAQ, în 2023 există date doar pentru cele 7 stații de referință EEA (`RO0065A`–`RO0072A`), cu 1 887 stație-zile PM10. Rețeaua `B-x` apare abia în 2024. Toate cele 7 stații există și în setul din 2024, cu același identificator. PM2.5 are doar 3 stații în 2023, așa că testul pe an se face numai pe PM10.

**Temperatura suprafeței (LST).** Folosim Landsat 8/9 Collection 2 Level-2, banda ST_B10 la 30 m, din Google Earth Engine. Procedura:

- conversia în °C: $T = 0{,}00341802 \cdot DN + 149{,}0 - 273{,}15$;
- mascarea norilor, umbrelor și zăpezii pe baza `QA_PIXEL`;
- compozitul median lunar, mediat pe un buffer de 100 m în jurul fiecărei stații.

98% din stație-zile din 2024 au LST atașat. Pentru 2023 am extras LST cu aceeași procedură, din 75 de scene Landsat; acoperirea la cele 7 stații e de 96%. Lipsurile se completează cu media lunară a orașului.

**Coordonate.** Latitudinea și longitudinea sunt proiectate local în km: $x = 111{,}32\cos(44{,}43°)\,\Delta\lambda$, $y = 110{,}57\,\Delta\varphi$.

### 2.3 Baseline-uri

Toate metodele folosesc doar $\mathcal{K}$ (stațiile de antrenare). Stația prezisă e exclusă din proprii vecini.

- **Climatologie:** media lunară a stațiilor de antrenare.
- **Media orașului (zi):** $\hat y_{s^*,t} = \frac{1}{|\mathcal{K}_t|}\sum_{s \in \mathcal{K}_t} y_{s,t}$.
- **IDW:** $\hat y_{s^*,t} = \sum_s w_s y_{s,t} / \sum_s w_s$, cu $w_s = d(s^*,s)^{-2}$ și $d \ge 0{,}1$ km.
- **Random Forest (A):** 300 de arbori, `min_samples_leaf` = 5, `max_features` = 0,5. Are 11 caracteristici:
  - coordonatele $(x,y)$;
  - LST lunar;
  - ziua din an ($\sin$, $\cos$) și ziua din săptămână;
  - climatologia lunară;
  - caracteristici de vecinătate din aceeași zi: IDW, media orașului, distanța la cea mai apropiată stație cunoscută, numărul de stații cunoscute.

### 2.4 Modelul: Gaussian Process (kriging ordinar)

Modelăm $z_{s,t} = \log(1 + y_{s,t}) - \mu$ ca un proces gaussian spațial. Zilele sunt realizări independente, iar **hiperparametrii sunt comuni** pentru toate zilele:

$$
k\big((s,t),(s',t)\big) = c + \sigma^2\,\big(1+\sqrt{3}\,r\big)\,e^{-\sqrt{3}\,r} + \tau^2\,\mathbb{1}[s=s'],
\qquad r^2 = \frac{\lVert \mathbf{x}_s - \mathbf{x}_{s'} \rVert^2}{\ell^2}\;\Big(+\,\frac{(L_{s,t}-L_{s',t})^2}{\ell_L^2}\Big).
$$

Termenii au următoarea semnificație:

- $c$ este varianța nivelului zilei. Constanta necunoscută a zilei e integrată analitic, ceea ce face din model un kriging ordinar.
- $\sigma^2$ și $\ell$ descriu abaterile locale ale stațiilor de la media zilei și distanța pe care acestea rămân corelate (nucleu Matérn 3/2).
- $\tau^2$ este zgomotul de senzor și variabilitatea la scară mai mică decât rețeaua.

Varianta *coord+LST* adaugă LST ca a treia dimensiune, cu lungimea de corelație proprie $\ell_L$.

Hiperparametrii $\theta = (c, \sigma^2, \ell, \tau^2[, \ell_L])$ se estimează prin maximizarea verosimilității marginale însumate pe toate zilele (L-BFGS-B, în spațiul logaritmic, cu limite). Pentru eficiență, matricile zilnice sunt completate cu identitatea până la aceeași dimensiune și descompuse Cholesky în lot. La estimare se folosesc **doar** observațiile din $\mathcal{F}$.

Predicția în $s^*$ e media și varianța posterioară condiționate pe $\mathcal{K}_t$. Revenirea pe scara µg/m³ folosește media lognormală: $\hat y = \exp(\mu + m + v/2) - 1$.

Intervalul predictiv de 90% este $m \pm 1{,}645\sqrt{v}$ pe scara logaritmică. Calibrarea lui se raportează ca procentul de valori observate care cad în interval. Varianta posterioară e mărimea pe care o folosim mai departe la amplasarea senzorului.

### 2.5 Protocol de evaluare

**Split spațial.** Stațiile se grupează în $2K = 10$ blocuri prin KMeans pe coordonate. Blocurile se repartizează echilibrat în $K = 5$ fold-uri. La fiecare rundă, un fold întreg de stații e ascuns: nu apare nici în $\mathcal{F}$, nici în $\mathcal{K}$. Stațiile aflate în același punct fizic dar raportate de doi furnizori (< 50 m) ajung automat în același fold, ceea ce previne scurgerea de informație.

Procedura se repetă pentru 3 seed-uri (42, 7, 123). Seed-ul schimbă atât fold-urile, cât și seed-ul RF. Un split aleator pe rânduri stație-zi a fost rulat doar la CP2, ca să arate cât de mult umflă rezultatele: RF pare cu ~35% mai bun.

**Metrici.** Metrica principală e RMSE în µg/m³, calculat pe toate stație-zilele testate dintr-un seed și apoi mediat pe seed-uri. Raportăm și MAE, R², RMSE relativ (RMSE împărțit la media observată, în %) și acoperirea intervalului de 90% pentru GP.

**Intervale de încredere.** Folosim bootstrap pe stații, cu 2 000 de eșantioane, pentru că stația e unitatea independentă, nu ziua. Aceleași eșantioane se aplică tuturor metodelor, deci diferențele $\Delta$RMSE sunt **pereche**. O diferență cu IC 95% care nu conține 0 este considerată semnificativă.

### 2.6 Generalizare pe cazuri nevăzute

Testele de mai jos se fac pe PM10, iar stațiile de test sunt mereu ascunse complet.

| Caz | Ce e nevăzut | $\mathcal{F}$ (învățare) | Test |
|---|---|---|---|
| Referință | stații | toate zilele, stațiile de antrenare | toate zilele, stațiile ascunse; 5 fold-uri × 3 seed-uri |
| Zonă nouă | o regiune întreagă | stațiile la < 8 km de centru (38) | toate stațiile la ≥ 8 km (24), un singur split geografic |
| An nou, 2023 → 2024 | anul testat | doar 2023 (cele 7 stații EEA, fără cele ascunse) | 2024, stațiile ascunse; 5 fold-uri × 3 seed-uri |
| An nou, 2024 → 2023 | anul testat | doar 2024 (fără stația ascunsă) | 2023, fiecare dintre cele 7 stații ascunsă pe rând (leave-one-station-out) |
| Perioadă nouă | un sezon | ianuarie–august 2024 | octombrie–decembrie 2024; 5 × 3 |
| Eveniment | episoadele de poluare | zilele fără episod | cele 17 zile cu media orașului ≥ 50 µg/m³ (valoarea limită UE pe 24 h); 5 × 3 |

În toate cazurile, $\mathcal{K}$ conține valorile vecinilor din ziua testată. Hiperparametrii GP și arborii RF sunt însă învățați fără anul, perioada sau episoadele testate.

Pentru anul nou raportăm două comparații pereche, pe exact aceleași stație-zile:

- fiecare metodă față de IDW;
- același model învățat pe celălalt an față de învățat pe anul testat. Aceasta e *costul anului nevăzut*.

Pentru că cele două rețele diferă mult (7 față de 62 de stații), testul 2023 → 2024 măsoară simultan schimbarea anului și învățarea dintr-o rețea rară. Testul 2024 → 2023 are doar 7 stații de test, deci intervalele lui de încredere sunt late. Climatologia se calculează pe (an, lună), ca lunile celor doi ani să nu se amestece.

### 2.7 Ablație pe surse

Pe protocolul din §2.5 (5 fold-uri × 3 seed-uri, PM10 și PM2.5), scoatem pe rând câte o sursă de informație. Pentru fiecare model (RF, GP coord+LST, IDW), măsurăm $\Delta$RMSE față de varianta completă, pereche pe aceleași stație-zile.

| Sursă scoasă | Implementare |
|---|---|
| Senzorii low-cost | eliminați din $\mathcal{K}$ (nu mai servesc ca vecini sau la antrenare); rămân în test dacă sunt ascunși |
| Densitatea rețelei | o jumătate aleatoare, dependentă de seed, din stațiile de antrenare |
| Vecinii din aceeași zi | RF fără IDW, medie, distanță și număr de vecini |
| LST Landsat | RF fără LST; GP coord în loc de GP coord+LST |
| Calendar + climatologie | RF fără ziua din an, ziua din săptămână și climatologie |
| Coordonate | RF fără $(x,y)$ |
| + AlphaEarth (în locul LST) | RF: cele 64 de valori în loc de LST; GP: primele 3 componente principale ca dimensiuni suplimentare în kernel, cu lungime de corelație proprie $\ell_E$ (în loc de LST) |

**AlphaEarth.** Folosim Google Satellite Embedding V1 (anual, 2024, 10 m), care dă un vector de 64 de valori pentru fiecare pixel. Vectorul e mediat pe un buffer de 100 m în jurul fiecărei stații. Pentru GP, embedding-urile sunt reduse prin PCA la 3 componente (71% din variație). PCA e învățat pe grila de 500 m a orașului (6 080 de celule), deci nu folosește etichete și nu depinde de split. Componentele sunt scalate la varianță 1 pe grilă. Kernelul devine $r^2 = \lVert \mathbf{x}_s - \mathbf{x}_{s'} \rVert^2/\ell^2 + \lVert \mathbf{e}_s - \mathbf{e}_{s'} \rVert^2/\ell_E^2$.

AlphaEarth e o sursă *adăugată*, nu scoasă, deci pentru rândul ei $\Delta < 0$ înseamnă că sursa ajută.

### 2.8 Reproductibilitate

Pipeline-ul complet e în `src/`:

| Script | Rol |
|---|---|
| `01_download_openaq.py`, `02_landsat_lst_gee.py`, `03_build_dataset.py` | date |
| `06_baselines.py` | baseline-uri |
| `07_gp_vs_baselines.py` | GP vs. baseline-uri |
| `08_unseen_ablation.py` | cazuri nevăzute (zonă, perioadă, eveniment) și ablație |
| `09_loyo.py` | an nevăzut (2023 ↔ 2024) |

Seed-urile sunt fixate, iar toate cifrele din text sunt generate de aceste scripturi (`results_v1_U7.csv`, `data/processed/cp4_*.csv`). Cheia OpenAQ se citește din variabila de mediu `OPENAQ_API_KEY`.
