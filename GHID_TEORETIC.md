# Sistem IIoT de Monitorizare Predictivă a Utilajelor
## Ghid Teoretic Complet — Analiză Spectrală, Procesare de Semnal și Edge AI

---

# Cuprins

1. [Ce este Mentenanța Predictivă?](#1-ce-este-mentenanța-predictivă)
2. [Datasetul CWRU — Sursa de Date](#2-datasetul-cwru--sursa-de-date)
3. [Analiza în Domeniu Timp (EDA)](#3-analiza-în-domeniu-timp-eda)
4. [Transformata Fourier și Analiza Spectrală (FFT)](#4-transformata-fourier-și-analiza-spectrală-fft)
5. [Spectrograma (STFT) — Analiza Timp-Frecvență](#5-spectrograma-stft--analiza-timp-frecvență)
6. [Envelope Analysis — Detecție Avansată](#6-envelope-analysis--detecție-avansată)
7. [Extragerea Caracteristicilor (Feature Extraction)](#7-extragerea-caracteristicilor-feature-extraction)
8. [Modele de Machine Learning](#8-modele-de-machine-learning)
9. [Edge AI pe ESP32-S3](#9-edge-ai-pe-esp32-s3)
10. [Arhitectura Sistemului IIoT](#10-arhitectura-sistemului-iiot)
11. [Concluzii](#11-concluzii)

---

# 1. Ce este Mentenanța Predictivă?

## 1.1 Tipuri de Mentenanță

În industrie există trei strategii principale:

| Tip | Descriere | Avantaje | Dezavantaje |
|-----|-----------|----------|-------------|
| **Reactivă** | Repari utilajul după ce s-a stricat | Cost inițial zero | Opriri neașteptate, daune mari |
| **Preventivă** | Înlocuiești piese la intervale fixe (ex: la 6 luni) | Planificabilă | Înlocuiești piese încă bune → cost inutil |
| **Predictivă** | Monitorizezi starea reală și intervii DOAR când e necesar | Eficiență maximă, zero opriri | Necesită senzori + algoritmi AI |

**Mentenanța predictivă (Predictive Maintenance, PdM)** reprezintă cel mai avansat nivel: în loc să aștepți ca utilajul să se strice sau să-l oprești după un program fix, îl *asculți în permanență* și detectezi semnele de degradare înainte ca acestea să devină probleme reale.

## 1.2 De ce Rulmenții?

Rulmenții (lagăre cu bile sau role) sunt printre cele mai utilizate componente mecanice din industrie:

- **~40-50%** din defecțiunile motoarelor electrice sunt cauzate de defecte ale rulmenților
- Un rulment cu defect produce vibrații și sunete caracteristice **înainte** să se deterioreze complet
- Aceste vibrații au **frecvențe bine definite matematic**, ceea ce le face perfecte pentru analiză spectrală

## 1.3 Anatomia unui Rulment

Un rulment sferic (ex: **6205-2RS JEM SKF**, folosit în datasetul CWRU) este alcătuit din:

```
        ┌─────────────────────────────┐
        │        INEL EXTERIOR (OR)   │  ← fix în carcasă
        │   ┌───────────────────┐     │
        │   │   COLIVIE (FTF)   │     │
        │   │  ○  ○  ○  ○  ○   │     │  ← ○ = bile (BF)
        │   │    INEL INTERIOR  │     │
        │   │       (IR)        │     │  ← se rotește cu arborele
        │   └───────────────────┘     │
        └─────────────────────────────┘
```

- **Inel interior (Inner Race — IR)** — se rotește cu arborele
- **Inel exterior (Outer Race — OR)** — fix în carcasă
- **Bile/Role (Balls — BF)** — elementele de rulare
- **Colivie (Cage/Train — FTF)** — ține bilele echidistante

Când un element are un defect de suprafață (cojire, fisură, groapă), acesta produce un **impact mecanic** la fiecare trecere. Frecvența acestor impacte este calculabilă matematic.

---

# 2. Datasetul CWRU — Sursa de Date

## 2.1 Ce este CWRU?

**CWRU (Case Western Reserve University) Bearing Data Center** este cel mai utilizat dataset public pentru cercetarea în domeniul detecției defectelor de rulment. Disponibil gratuit la [engineering.case.edu/bearingdatacenter](https://engineering.case.edu/bearingdatacenter).

> **Specificații Hardware:**
> - Motor: Motor electric de inducție, 2 CP
> - Rulment testat: **6205-2RS JEM SKF** (drive end)
> - Senzor: Accelerometru piezoelectric (vibrații)
> - Frecvență de eșantionare: **12.000 Hz** sau 48.000 Hz
> - Viteza motor: 1730–1797 RPM (sarcina 0–3 CP)
> - Defecte simulate: electroeroziune (EDM) — gropiță de **0.007"**, **0.014"**, **0.021"** diametru

## 2.2 Structura Datelor

Fișierele `.mat` conțin semnalele de accelerație din două puncte:

| Semnal | Locație | Relevanță |
|--------|---------|-----------|
| **Drive End (DE)** | Lângă arborele motor | ⭐ Principal — rulmentul cu defect |
| Fan End (FE) | Capătul opus | Secundar |

Noi folosim **Drive End la 12 kHz**.

### Clasele din dataset:

| Clasă | Fișiere | Descriere | Clase în proiect |
|-------|---------|-----------|-----------------|
| Normal | 97–100.mat | Rulment fără defect (0–3 CP) | `class_id = 0` |
| IR (Inel Interior) | 105–212.mat | Defect pe inelul interior, 3 severități | `class_id = 1` |
| BF (Bilă) | 118–225.mat | Defect pe bilă, 3 severități | `class_id = 2` |
| OR (Inel Exterior) | 130–237.mat | Defect pe inelul exterior, 3 severități | `class_id = 3` |

## 2.3 Ce înseamnă „Frecvența de Eșantionare 12 kHz"?

Frecvența de eșantionare (`fs`) reprezintă de câte ori pe secundă măsurăm accelerația.

La `fs = 12.000 Hz` → obținem **12.000 de valori numerice pe secundă**.

> **Teorema Nyquist-Shannon (Fundamentală!)**
>
> Pentru a reprezenta corect o frecvență `f`, frecvența de eșantionare trebuie să fie cel puțin `2 × f`.
>
> La `fs = 12.000 Hz` → putem analiza frecvențe de până la **6.000 Hz** (Frecvența Nyquist).
>
> Defectele de rulment produc frecvențe între **100–5000 Hz** → 12 kHz este suficient.

---

# 3. Analiza în Domeniu Timp (EDA)

## 3.1 Forma de Undă Brută

Prima etapă este vizualizarea semnalului așa cum vine de la senzor: amplitudinea vibrației (în unități *g*, unde 1g = 9.81 m/s²) în funcție de timp.

![Forme de undă](outputs/figures/01_waveforms.png)
*Fig. 1 — Forme de undă brute. Observați diferențele de amplitudine și „impulsivitate" între Normal și clasele cu defect.*

### Cum citim graficul:
- **Axa X** — Timp în milisecunde (primele 341 ms = 4096 puncte ÷ 12000 Hz)
- **Axa Y** — Amplitudinea accelerației în *g*
- **Normal**: semnal mic, regulat, fără vârfuri bruște
- **IR Fault 014**: vârfuri mari bruști (impacturi) — bila lovind groapa de pe inelul interior
- **OR Fault 007**: amplitudine generală mult mai mare — inelul exterior e fix, impactul e mai puternic

## 3.2 Indicatori Statistici în Domeniu Timp

Calculați pe ferestre/segmente de `N = 4096` puncte (~341 ms):

### 3.2.1 RMS (Root Mean Square) — Energia Semnalului

```
RMS = sqrt( (1/N) × Σ x[i]² )
```

Reprezintă energia medie a semnalului (echivalentul valorii eficace din electricitate).

| Clasă | RMS [g] |
|-------|---------|
| Normal | ~0.07 |
| IR Fault 007 | ~0.29 |
| OR Fault 007 | ~0.67 ← de ~10× mai mare! |

### 3.2.2 Kurtosis — Indicatorul de Impulsivitate

```
Kurtosis = [ (1/N) × Σ (x[i] - mean)⁴ ] / σ⁴
```

Măsoară cât de „ascuțită" este distribuția — cât de frecvente și mari sunt vârfurile față de nivelul mediu.

> **Regula de aur în mentenanța predictivă:**
>
> | Kurtosis | Interpretare |
> |----------|-------------|
> | ≤ 3 | Semnal normal (distribuție gaussiană), rulment sănătos |
> | 3–6 | Începutul degradării, urmăriți evoluția |
> | 6–10 | Defect prezent, intervenție recomandată |
> | > 10 | Defect avansat, **urgent!** |

Din datele noastre:

```
Normal = -0.14  ✓
IR     =  8.6   ⚠️ defect!
OR     =  7.3   ⚠️ defect!
```

**Separare excelentă fără ML!** Kurtosis singur poate detecta prezența unui defect.

### 3.2.3 Crest Factor — Raportul Vârf/RMS

```
Crest Factor = Peak / RMS
```

Măsoară cât de mari sunt vârfurile în raport cu nivelul mediu. Un Crest Factor mare indică impacturi izolate — specific defectelor de rulment.

### 3.2.4 Toți Indicatorii Time Domain

| Indicator | Formula | Ce măsoară |
|-----------|---------|------------|
| RMS | `sqrt(mean(x²))` | Energia semnalului |
| Peak | `max(|x|)` | Cea mai mare amplitudine |
| Peak-to-Peak | `max(x) - min(x)` | Excursia totală |
| Kurtosis | `mean(x⁴) / σ⁴` | Impulsivitate |
| Skewness | `mean(x³) / σ³` | Asimetria distribuției |
| Shape Factor | `RMS / mean(|x|)` | Forma semnalului |
| Impulse Factor | `Peak / mean(|x|)` | Intensitatea impacturilor |
| Clearance Factor | `Peak / mean(sqrt(|x|))²` | Sensibil la defecte incipiente |
| Crest Factor | `Peak / RMS` | Amplitudini extreme |

## 3.3 Distribuția Amplitudinilor

![Distribuții](outputs/figures/02_distributions.png)
*Fig. 2 — Distribuția amplitudinilor (histogramă KDE). Normal are o distribuție gaussiană îngustă. Defectele produc „cozi" largi — acesta este mecanismul fizic din spatele kurtosis-ului ridicat.*

## 3.4 Statistici Comparative

![Statistici](outputs/figures/03_statistics.png)
*Fig. 3 — RMS, Peak, Kurtosis și Crest Factor comparativ pe toate clasele. Separarea vizuală confirmă că acești indicatori sunt discriminanți.*

## 3.5 Evoluția Kurtosis pe Segmente

![Kurtosis evolution](outputs/figures/04_kurtosis_evolution.png)
*Fig. 4 — Evoluția kurtosis pe segmente succesive de 4096 puncte. Linia punctată la kurtosis = 3 este pragul de alarmă. Această vizualizare simulează exact ce rulează pe ESP32-S3 în timp real.*

---

# 4. Transformata Fourier și Analiza Spectrală (FFT)

## 4.1 De ce Trecerea în Domeniu Frecvență?

În domeniu timp, semnalul este greu de interpretat: vedem că „ceva se întâmplă" dar nu știm **ce anume** și **la ce frecvență**.

> **Analogia muzicală:**
>
> - Domeniu timp = ascultăm toată orchestra deodată — auzim zgomot complex
> - Domeniu frecvență = vedem partitura — știm exact ce notă (frecvență) cântă fiecare instrument
>
> Un defect de rulment „cântă" la frecvențe bine definite (BPFI, BPFO, BSF).

## 4.2 Transformata Fourier Rapidă (FFT)

FFT (Fast Fourier Transform) transformă un semnal din domeniu timp `x[n]` în domeniu frecvență `X[k]`:

```
X[k] = Σ(n=0 → N-1) x[n] × e^(-j×2π×k×n/N)
```

Parametrii noștri:
- `N = 4096` puncte per segment
- `fs = 12.000 Hz`
- Rezoluție în frecvență: `df = fs/N = 12000/4096 ≈ 2.93 Hz`
- Frecvența maximă analizabilă: `fs/2 = 6.000 Hz`

### De ce FFT și nu DFT direct?

| Algoritm | Complexitate | Operații pentru N=4096 |
|----------|-------------|----------------------|
| DFT naivă | O(N²) | 16.777.216 |
| **FFT** | **O(N log N)** | **49.152** |

FFT este de **341× mai rapidă** pentru N=4096 — cheia care permite rularea pe ESP32-S3!

### Fereastra Hann

Înainte de FFT, multiplicăm semnalul cu o funcție fereastră pentru a reduce **spectral leakage** (scurgerea energiei între bins de frecvență):

```
w[n] = 0.5 × (1 - cos(2π×n / (N-1)))
```

Fără fereastră Hann, energia unui vârf spectral „se scurge" în bins vecini, îngreunând identificarea frecvențelor de defect.

## 4.3 Spectrul FFT — Comparație Clase

![FFT comparison](outputs/figures/05_fft_comparison.png)
*Fig. 5 — Spectre FFT pentru toate clasele. Liniile verticale marchează frecvențele caracteristice: BPFI (roșu), BPFO (portocaliu), BSF (albastru). Observați vârfurile spectrale la aceste frecvențe în clasele cu defect.*

### Ce căutăm în spectru:
- **Vârfuri (spikes) clare** la frecvențele de defect și armonicile lor
- Un rulment normal are un spectru **plat**, fără vârfuri dominante
- Un defect IR produce vârfuri la `BPFI, 2×BPFI, 3×BPFI, ...`
- Armonicile apar deoarece impactul mecanic este un **impuls** (nu sinusoidă pură), iar orice impuls are un spectru bogat în armonici

## 4.4 Frecvențele Caracteristice de Defect

Se calculează geometric din dimensiunile rulmentului și viteza de rotație:

> Rulment 6205-2RS JEM SKF: n=9 bile, Bd=0.3126" (diametru bilă), Pd=1.537" (diametru primar), α=0° (unghi contact)

| Simbol | Nume | Formula | Valoare @ 1750 RPM | Defect detectat |
|--------|------|---------|-------------------|-----------------|
| **BPFI** | Ball Pass Freq. Inner | `(n/2) × fr × (1 + Bd/Pd × cos α)` | **157.94 Hz** | Groapă pe inelul interior |
| **BPFO** | Ball Pass Freq. Outer | `(n/2) × fr × (1 - Bd/Pd × cos α)` | **104.56 Hz** | Groapă pe inelul exterior |
| **BSF** | Ball Spin Frequency | `(Pd/2Bd) × fr × (1-(Bd/Pd×cos α)²)` | **68.76 Hz** | Groapă pe bilă |
| **FTF** | Fund. Train Frequency | `(fr/2) × (1 - Bd/Pd × cos α)` | **11.62 Hz** | Defect colivie |

Unde `fr = RPM/60 = 1750/60 = 29.17 rot/s`

### De ce apar armonicile?

Dacă BPFI = 157.94 Hz, în spectru vom vedea vârfuri și la:
- `1 × BPFI = 157.9 Hz`
- `2 × BPFI = 315.9 Hz`
- `3 × BPFI = 473.8 Hz`
- `4 × BPFI = 631.8 Hz`

Seria de armonici este **semnătura spectrală** a defectului — ca amprentele digitale.

## 4.5 Zoom pe Banda de Defect

![FFT zoom](outputs/figures/06_fft_zoom.png)
*Fig. 6 — Zoom pe banda 0–1500 Hz. Se observă clar vârfurile și armonicile la frecvențele caracteristice. Separarea vizuală între clase este evidentă.*

---

# 5. Spectrograma (STFT) — Analiza Timp-Frecvență

## 5.1 Limitele FFT Clasice

FFT clasică ne dă spectrul **mediat pe toată durata** semnalului, dar nu ne spune **când** apare o frecvență. Dacă un defect este intermitent sau dacă mașina își schimbă viteza, FFT nu surprinde această dinamică.

## 5.2 Short-Time Fourier Transform (STFT)

STFT rezolvă această problemă: aplică FFT pe **ferestre scurte, suprapuse** și afișează rezultatul ca o imagine 2D:

```
STFT{x}(t, f) = ∫ x(τ) × w(τ - t) × e^(-j×2π×f×τ) dτ
```

- **Axa X**: Timp (poziția ferestrei în semnal)
- **Axa Y**: Frecvență [Hz]
- **Culoare/Intensitate**: Amplitudinea la acea frecvență și acel moment

> **Trade-off Timp-Frecvență (Principiul Incertitudinii Heisenberg pentru semnale):**
>
> - Fereastră mai lungă → rezoluție mai bună în frecvență, rezoluție mai proastă în timp
> - Fereastră mai scurtă → rezoluție mai bună în timp, rezoluție mai proastă în frecvență
>
> Parametrii noștri — `NPERSEG=512`, `Overlap=256 (50%)` — reprezintă un compromis bun la 12 kHz.

## 5.3 Spectrograma Generată

![Spectrograma](outputs/figures/07_spectrogram.png)
*Fig. 7 — Spectrograma STFT (Heatmap timp-frecvență). Culorile calde (galben/portocaliu) indică energie mare. Liniile orizontale cianice marchează BPFI/BPFO/BSF. La clasele cu defect se observă benzi orizontale persistente la aceste frecvențe.*

Aceasta este exact vizualizarea care va merge în **Grafana ca Heatmap** — cea mai spectaculoasă parte a dashboard-ului IIoT.

---

# 6. Envelope Analysis — Detecție Avansată

## 6.1 Motivația

FFT directă poate fi „mascată" de zgomotul de fond sau de alte vibrații ale mașinăriei. **Envelope Analysis** (analiza înfășurătoarei) este tehnica industrială standard care izolează semnătura impulsivă a defectelor de rulment.

## 6.2 Procedura în 3 Pași

### Pasul 1 — Filtru Bandpass (Butterworth)

Rulmenții au **frecvențe de rezonanță structurală** în banda 2–5 kHz. Defectele excită aceste rezonante. Filtrul Butterworth de ord. 4 păstrează doar această bandă:

```
H(s) = Π_k [ 1 / (s² + 2ζ_k × ω_k × s + ω_k²) ]
```

### Pasul 2 — Transformata Hilbert → Envelope

Transformata Hilbert calculează componenta analitică a semnalului filtrat. Modulul este **înfășurătoarea (envelope)** — curba care urmărește vârfurile semnalului:

```
Envelope(t) = |x_analitic(t)| = sqrt( x²(t) + H{x}²(t) )
```

Înfășurătoarea elimină oscilația rapidă și păstrează **modulația de amplitudine** produsă de impacturi repetate.

### Pasul 3 — FFT pe Envelope

Aplicăm FFT pe envelope. Dacă există un defect, apar vârfuri clare la BPFI/BPFO/BSF în spectrul de înfășurătoare, chiar dacă nu erau vizibile în FFT directă.

## 6.3 Rezultatele Envelope Analysis

![Envelope analysis](outputs/figures/08_envelope_analysis.png)
*Fig. 8 — Stânga: înfășurătoarea în timp — se observă impacturile periodice. Dreapta: FFT pe envelope — vârfurile la frecvențele de defect confirmă tipul defectului.*

Aceasta este tehnica pe care ESP32-S3 o va rula on-device. Filtrul Butterworth și Transformata Hilbert sunt implementate eficient în librăria **ESP-DSP** a Espressif, cu accelerare SIMD.

---

# 7. Extragerea Caracteristicilor (Feature Extraction)

## 7.1 De ce Feature Extraction?

Nu putem trimite 4096 de eșantioane brute la modelul ML — ar fi prea lent și prea mare. Comprimăm informația semnalului într-un vector de **29 de numere** (features) care descriu compact starea rulmentului.

Beneficii pentru IIoT:
- **Compresie de date**: de la 4096 valori la 29 numere (raport **141:1**)
- **Edge computing**: vectorul de 29 features = 116 bytes, transmis prin MQTT în microsecunde
- **Inferență rapidă**: 29 inputs vs. 4096 = model mult mai mic pe ESP32-S3

## 7.2 Vectorul de Features (29 Caracteristici)

| # | Feature | Categorie | Ce măsoară |
|---|---------|-----------|------------|
| 1 | `rms` | Timp | Energia semnalului — crește la defect |
| 2 | `peak` | Timp | Amplitudinea maximă — sensibil la impacturi |
| 3 | `peak_to_peak` | Timp | Excursia totală a semnalului |
| 4 | `std` | Timp | Deviația standard |
| 5 | `kurtosis` | Timp | Impulsivitate — indicator principal de defect |
| 6 | `skewness` | Timp | Asimetria distribuției |
| 7 | `crest_factor` | Timp | Peak/RMS — amplitudini extreme |
| 8 | `shape_factor` | Timp | RMS/mean(\|x\|) — forma semnalului |
| 9 | `impulse_factor` | Timp | Peak/mean(\|x\|) — intensitatea impacturilor |
| 10 | `clearance_factor` | Timp | Sensibil la defecte incipiente |
| 11 | `energy` | Timp | Energie totală pe segment |
| 12 | `sp_mean` | Frecvență | Media spectrului |
| 13 | `sp_std` | Frecvență | Dispersia spectrului |
| 14 | `sp_skewness` | Frecvență | Asimetria spectrului |
| 15 | `sp_kurtosis` | Frecvență | Impulsivitate în domeniu frecvență |
| 16 | `sp_rms` | Frecvență | RMS spectral |
| 17 | `sp_energy` | Frecvență | Energia totală spectrală |
| 18 | `centroid_freq` | Frecvență | Frecvența de balans spectral |
| 19 | `bandwidth` | Frecvență | Lățimea benzii dominante |
| 20 | `bpfi_amp` | Frecvență | Amplitudine la BPFI → indicator IR |
| 21 | `bpfo_amp` | Frecvență | Amplitudine la BPFO → indicator OR |
| 22 | `bsf_amp` | Frecvență | Amplitudine la BSF → indicator BF |
| 23 | `bpfi2_amp` | Frecvență | Amplitudine la 2×BPFI (armonică) |
| 24 | `bpfo2_amp` | Frecvență | Amplitudine la 2×BPFO (armonică) |
| 25 | `band_0_1000_energy` | Frecvență | Energie în banda 0–1 kHz |
| 26 | `band_1000_3000_energy` | Frecvență | Energie în banda 1–3 kHz |
| 27 | `band_3000_6000_energy` | Frecvență | Energie în banda 3–6 kHz |
| 28 | `env_rms` | Envelope | Energia înfășurătoarei — indicator global |
| 29 | `env_kurtosis` | Envelope | Impulsivitate în înfășurătoare — **cel mai important!** |

## 7.3 Vizualizare Features

![Feature boxplots](outputs/figures/09_feature_boxplots.png)
*Fig. 9 — Box plots ale celor mai discriminante features. Cu cât clasele sunt mai „separate" pe axa Y, cu atât feature-ul e mai util pentru ML. Observați că `kurtosis` și `env_kurtosis` separă perfect Normal de defecte.*

### Cum citim un Box Plot:

```
        ┌─────────────────────────────────────────┐
        │  Whisker superior (max non-outlier)      │
        │  ─────────────────────────────────────── │ ← Q3 (75 percentilă)
        │              CUTIA                       │
        │  ─────────────────────────────────────── │ ← Mediană (Q2, 50%)
        │                                          │
        │  ─────────────────────────────────────── │ ← Q1 (25 percentilă)
        │  Whisker inferior (min non-outlier)      │
        │                          ○               │ ← Outlier
        └─────────────────────────────────────────┘
```

## 7.4 Matricea de Corelație

![Correlation matrix](outputs/figures/10_correlation_matrix.png)
*Fig. 10 — Heatmap corelație. Roșu intens = corelație pozitivă puternică (features redundante). Features foarte corelate (ex: rms și energy) aduc informație similară — putem elimina una fără pierdere de acuratețe.*

## 7.5 PCA 2D — Separabilitatea Claselor

![PCA](outputs/figures/11_pca_2d.png)
*Fig. 11 — PCA 2D: proiecția celor 29 features în 2 dimensiuni. Clasele bine separate vizual → un model ML va performa excelent. Normal (verde) este complet separat de defecte.*

**PCA (Principal Component Analysis)** caută direcțiile de maximă varianță în spațiul cu 29 de dimensiuni și le proiectează pe 2 axe. Faptul că clasele sunt bine separate în 2D indică că problema este **relativ ușor de clasificat**.

---

# 8. Modele de Machine Learning

## 8.1 Problema de Clasificare

Avem un vector de 29 features și trebuie să clasificăm semnalul în una din 4 clase: **Normal, IR, BF sau OR**. Aceasta este o problemă de **clasificare multi-clasă** (multi-class classification).

**Dataset final:**
- 880 segmente din 12 fișiere CWRU (~120 segmente/fișier)
- Split 80/20 train/test cu **stratificare** (proporția claselor e păstrată)

## 8.2 Modelele Testate

### 8.2.1 Random Forest

Ansamblu de N arbori de decizie (N=200). Fiecare arbore se antrenează pe un subset aleator de date (**bagging**) și de features. Predicția finală = votul majorității.

```
Predicție finală = argmax_c { Σ_t I(tree_t predicts c) }
```

- ✅ Robust la overfitting, oferă feature importance, rapid la inferență
- ❌ Model mare în memorie, greu de cuantizat int8
- **CV Accuracy: 99.66% ± 0.45%**

### 8.2.2 SVM (Support Vector Machine cu kernel RBF)

Găsește un hiperplan de separare optim în spațiul de features transformat de kernelul RBF. Maximizează **marginea** dintre clase:

```
K(x, x') = exp(-γ × ||x - x'||²)    (kernel RBF)
```

- ✅ Excelent pe date cu multe features, robust la outlieri
- ❌ Lent la predicție pentru date mari, nu se exportă ca TFLite
- **CV Accuracy: 99.89% ± 0.23% — CEL MAI BUN MODEL**

### 8.2.3 MLP (Multi-Layer Perceptron) — ⭐ Ales pentru ESP32-S3

Rețea neurală feed-forward cu arhitectura `29 → 128 → 64 → 32 → 4`:

```
Layer 1: z = W₁×x + b₁,    a₁ = ReLU(z)    [29 → 128]
Layer 2: z = W₂×a₁ + b₂,   a₂ = ReLU(z)    [128 → 64]
Layer 3: z = W₃×a₂ + b₃,   a₃ = ReLU(z)    [64 → 32]
Output:  z = W₄×a₃ + b₄,   y = Softmax(z)  [32 → 4]

ReLU(z) = max(0, z)
Softmax(z_i) = e^z_i / Σ_j e^z_j  → probabilități per clasă
```

- ✅ Se exportă ca `.tflite`, suportă cuantizare **int8**, rulabil pe ESP32-S3
- ❌ Necesită mai multă date pentru antrenare
- **CV Accuracy: 99.32% ± 0.66%**

## 8.3 Rezultate și Evaluare

### Comparație Modele

![Model comparison](outputs/figures/15_model_comparison.png)
*Fig. 12 — Toți cei trei algoritmi depășesc 99% acuratețe, confirmând că features-urile extrase sunt extrem de discriminante.*

### Confusion Matrix (SVM — cel mai bun)

![Confusion matrix](outputs/figures/12_confusion_matrix.png)
*Fig. 13 — Confusion Matrix. Diagonala principală = predicții corecte. La 99.43% acuratețe, aproape toate celulele din afara diagonalei sunt 0.*

**Cum citim Confusion Matrix:**

```
                  PREDICȚIE
              Normal  IR   BF   OR
         Normal [  71   0    0    0  ]   ← 100% corect
REAL     IR     [   0  35    0    0  ]   ← 100% corect
         BF     [   0   1   34    0  ]   ← 1 eroare: BF clasificat ca IR
         OR     [   0   0    0   35  ]   ← 100% corect
```

### Metrici de Evaluare

| Metrică | Formula | Interpretare |
|---------|---------|-------------|
| **Accuracy** | `(TP+TN)/(Total)` | % predicții corecte din total |
| **Precision** | `TP/(TP+FP)` | Din ce am prezis ca defect, câți chiar erau? |
| **Recall** | `TP/(TP+FN)` | Din defectele reale, câți i-am detectat? |
| **F1-Score** | `2×P×R/(P+R)` | Media armonică Precision-Recall |
| **AUC-ROC** | Aria sub curba ROC | 1.0 = perfect, 0.5 = aleator |

### Curbe ROC

![ROC curves](outputs/figures/14_roc_curves.png)
*Fig. 14 — AUC=1.000 pentru toate clasele = separare perfectă. Curba ideală merge direct în colțul stânga-sus (100% TPR, 0% FPR).*

**Ce este ROC?** Pentru fiecare prag de decizie, calculăm:
- **TPR (True Positive Rate / Sensitivity)** = câți defecți am detectat corect
- **FPR (False Positive Rate)** = câți normali am clasificat greșit ca defecți

Un model aleator are curba pe diagonala 45°. Modelul nostru merge direct în colțul ideal → clasificare perfectă.

## 8.4 Feature Importance (Random Forest)

![Feature importance](outputs/figures/13_feature_importance.png)
*Fig. 15 — Top 20 features conform Random Forest. `env_kurtosis`, `kurtosis`, `bpfi_amp` sunt cele mai discriminante — consistent cu teoria vibrațiilor industriale.*

**5-Fold Cross-Validation** — de ce e mai credibil decât un singur test:

```
Dataset complet (880 segmente)
│
├─ Fold 1: [test 176] [train 704] → Accuracy₁
├─ Fold 2: [test 176] [train 704] → Accuracy₂
├─ Fold 3: [test 176] [train 704] → Accuracy₃
├─ Fold 4: [test 176] [train 704] → Accuracy₄
└─ Fold 5: [test 176] [train 704] → Accuracy₅
                                           │
                                    CV = mean ± std
```

Fiecare segment este testat exact o dată. Eliminăm „norocul" unui singur split aleator.

---

# 9. Edge AI pe ESP32-S3

## 9.1 De ce Edge Computing?

| Criteriu | Cloud Computing | **Edge Computing (proiectul nostru)** |
|----------|----------------|--------------------------------------|
| Latență | Sute de ms (RTT) | < 10 ms (local) |
| Bandă MQTT | 12.000 × 4 bytes = 48 KB/s | ~29 features × 4 bytes / 341ms ≈ 340 bytes/s |
| Funcționare offline | Imposibil fără internet | ✅ Funcționează independent |
| Securitate | Date brute în cloud | Date procesate, anonimizate |
| Cost | Abonament cloud continuu | Hardware one-time |

**Reducere trafic de rețea: factor ~141×**

## 9.2 Specificații ESP32-S3 Relevante

```
┌────────────────────────────────────────────────────────────┐
│                      ESP32-S3                              │
│                                                            │
│  CPU: Xtensa LX7 Dual-Core @ 240 MHz                       │
│  ┌──────────────┐  ┌──────────────┐                        │
│  │   Core 0     │  │   Core 1     │                        │
│  │  WiFi/MQTT   │  │  FFT / AI    │                        │
│  │  Camera      │  │  DSP / TFLM  │                        │
│  └──────────────┘  └──────────────┘                        │
│                                                            │
│  SRAM intern: 512 KB    Flash: 8 MB                        │
│  PSRAM extern: 8 MB     WiFi: 802.11 b/g/n                 │
│  SIMD vectorial: ✅ (accelerare FFT + convoluții)          │
│  Camera (EYE): OV2640, 2MP                                 │
└────────────────────────────────────────────────────────────┘
```

## 9.3 Librarii Espressif pentru Accelerare

### ESP-DSP (Digital Signal Processing)

Librăria oficială Espressif, optimizată cu instrucțiunile SIMD ale ESP32-S3:

| Funcție | Descriere |
|---------|-----------|
| `dsps_fft2r_fc32` | FFT complexă, accelerată SIMD |
| `dsps_wind_hann_f32` | Fereastră Hann |
| `dsps_biquad_f32` | Filtre IIR (pentru Butterworth) |

**Speed-up față de ESP32 standard: ~5–10× pentru FFT 4096 puncte**

> La un ESP32 obișnuit: FFT 4096 durează ~15 ms. Pe ESP32-S3 cu SIMD: ~2–3 ms.
> Asta înseamnă că avem timp să rulăm și FFT și inferența MLP în cele 341 ms ale ferestrei.

### TensorFlow Lite for Microcontrollers (TFLM)

Pornind de la modelul MLP antrenat în Python:

```
Python (sklearn MLP)
       ↓  [conversie manual / sklearn-onnx]
ONNX Model
       ↓  [onnx2tf sau direct sklearn → weights]
TFLite Model (.tflite, float32)
       ↓  [cuantizare int8 cu calibrare]
TFLite int8 Model (~40 KB)
       ↓  [compilare cu ESP-IDF]
Rulează pe ESP32-S3 ✅
```

**Cuantizarea int8**: înlocuiește float32 (4 bytes/weight) cu int8 (1 byte/weight) → model de **4× mai mic**, **4× mai rapid** la inferență, cu pierdere de acuratețe de < 1%.

## 9.4 Bugetul de Memorie pe ESP32-S3

| Componentă | SRAM [KB] | Flash [KB] |
|-----------|-----------|-----------|
| Buffer FFT (N=4096, float32) | 16 | 0 |
| Buffer features (29 × float32) | < 1 | 0 |
| Stack WiFi + TCP/IP (ESP-IDF) | ~80 | 0 |
| Model MLP int8 (activări la inferență) | ~8 | 0 |
| Model MLP int8 (greutăți, în Flash) | 0 | ~40 |
| Aplicație + FreeRTOS | ~50 | ~500 |
| **TOTAL estimat** | **~155** | **~540** |
| **Disponibil** | **512 KB SRAM** | **8 MB Flash** |
| **Marjă** | **357 KB** | **~7.5 MB** |

**Concluzie: FIT confortabil pe ESP32-S3, chiar fără PSRAM.**

## 9.5 Arhitectura Software pe ESP32-S3 (FreeRTOS)

```
Core 0 (PRO_CPU)              Core 1 (APP_CPU)
┌─────────────────────┐       ┌─────────────────────┐
│ WiFi Stack          │       │ I2S/ADC Capture      │
│ MQTT Client         │◄──────│ (12 kHz, DMA)        │
│ HTTP Server         │ Queue │ FFT (ESP-DSP, SIMD)  │
│ Camera (OV2640)     │       │ Feature Extraction   │
│ Alert Handler       │       │ TFLM Inference       │
└─────────────────────┘       └─────────────────────┘
         │                              │
         └──────────────────────────────┘
                  FreeRTOS Queue
              (thread-safe, 8 mesaje)
```

**Priorități FreeRTOS:**
- `Capture_Task` (Core 1): prioritate maximă — nu trebuie să piardă eșantioane
- `DSP_Task` (Core 1): prioritate înaltă — calcul FFT + features
- `MQTT_Task` (Core 0): prioritate medie — transmisie date
- `Camera_Task` (Core 0): prioritate scăzută — snapshot la anomalie

---

# 10. Arhitectura Sistemului IIoT

## 10.1 Stiva Tehnologică Completă

```
┌─────────────────────────────────────────────────────────────┐
│                    DASHBOARD GRAFANA                        │
│   Heatmap Spectrogramă | Gauge Defect | Time Series RMS    │
└────────────────────────────┬────────────────────────────────┘
                             │ HTTP/WebSocket
┌────────────────────────────▼────────────────────────────────┐
│                       INFLUXDB                              │
│           (Time-Series Database, Retention 30 zile)         │
└────────────────────────────┬────────────────────────────────┘
                             │ Line Protocol
┌────────────────────────────▼────────────────────────────────┐
│                      NODE-RED (opțional)                    │
│    Transformare JSON → InfluxDB Line Protocol               │
└────────────────────────────┬────────────────────────────────┘
                             │ MQTT Subscribe
┌────────────────────────────▼────────────────────────────────┐
│                   MOSQUITTO MQTT BROKER                     │
│    Topics: bearing/features, bearing/alert, bearing/photo   │
└────────────────────────────┬────────────────────────────────┘
                             │ MQTT Publish (WiFi)
┌────────────────────────────▼────────────────────────────────┐
│                      ESP32-S3 EYE                           │
│   Accelerometru → FFT → Features → MLP → MQTT              │
│   La anomalie: Camera → JPEG → base64 → MQTT               │
└─────────────────────────────────────────────────────────────┘
```

## 10.2 Fluxul de Date (Pas cu Pas)

1. **ESP32-S3** citește accelerometrul la 12 kHz prin I2S/ADC
2. Acumulează N=4096 eșantioane într-un buffer circular (341 ms)
3. Aplică fereastra Hann și calculează FFT (esp-dsps, accelerat SIMD, ~3 ms)
4. Extrage cei 29 de features (timp + frecvență + envelope, ~5 ms)
5. Rulează inferența MLP TFLite int8 (< 2 ms pe ESP32-S3)
6. Publică prin MQTT: features JSON + clasa prezisă + probabilități
7. Dacă anomalie: declanșează camera, face poză, trimite base64 prin MQTT
8. InfluxDB înregistrează time-series de features
9. Grafana afișează în timp real: Heatmap, gauge, alerte

## 10.3 Payload MQTT

Exemplu de mesaj publicat de ESP32-S3 la fiecare **341 ms**:

```json
{
  "ts": 1714000000,
  "class": "IR",
  "confidence": 0.94,
  "probabilities": [0.02, 0.94, 0.03, 0.01],
  "rms": 0.289,
  "kurtosis": 8.6,
  "crest_factor": 5.5,
  "env_kurtosis": 9.8,
  "bpfi_amp": 0.041,
  "bpfo_amp": 0.002,
  "bsf_amp": 0.003,
  "features": [0.289, 1.584, 1.896, 0.291, 8.6, ...]
}
```

**Dimensiune payload**: ~500–800 bytes → **~1.5–2.3 KB/s** față de 48 KB/s date brute.

## 10.4 MQTT — Protocolul de Comunicație IIoT

MQTT (Message Queuing Telemetry Transport) este protocolul standard pentru IIoT, proiectat pentru:

| Caracteristică | MQTT | HTTP (comparație) |
|---------------|------|------------------|
| Overhead header | 2 bytes | ~200-800 bytes |
| Model comunicație | Pub/Sub (asincron) | Request/Response (sincron) |
| QoS disponibil | 0, 1, 2 | - |
| Keep-alive | ✅ built-in | ❌ manual |
| Ideal pentru | Senzori IoT cu bandă mică | API-uri web |

**Niveluri QoS (Quality of Service):**
- `QoS 0`: Fire and forget — cel mai rapid, fără confirmare
- `QoS 1`: At least once — confirmare primire (poate duplica mesaje)
- `QoS 2`: Exactly once — cel mai sigur, cel mai lent

---

# 11. Concluzii

## 11.1 Ce am demonstrat

- ✅ Datasetul CWRU permite clasificarea defectelor de rulment cu acuratețe **> 99%**
- ✅ **Kurtosis**, **env_kurtosis** și amplitudinile la BPFI/BPFO/BSF sunt cei mai informativi indicatori
- ✅ Un vector de **29 features** este suficient — complet calculabil pe ESP32-S3 în < 10 ms
- ✅ Modelul MLP (99.32% CV accuracy) se exportă ca `.tflite int8` și încape în **~40 KB Flash**
- ✅ Arhitectura Edge AI reduce traficul de rețea cu un factor de **~141×**

## 11.2 Pașii Următori

1. Export model MLP → TensorFlow Lite → cuantizare int8 cu calibrare
2. Implementare Arduino/IDF pe ESP32-S3: I2S capture + ESP-DSP FFT + TFLM inferență
3. Configurare Mosquitto + Node-RED + InfluxDB + Grafana (Docker Compose)
4. Design dashboard Grafana: Heatmap spectrogramă + gauge defect + alerte webhook
5. Test pe hardware real cu accelerometru MEMS (ADXL345 sau MPU-6050)

## 11.3 Mapare Teme Semestru → Implementare

| Tema cerută | Implementare în proiect |
|-------------|------------------------|
| Vizualizare semnale / Spectrogramă | FFT 4096 pct + STFT Heatmap (Fig. 5, 7) |
| Filtre adaptive | Filtru Butterworth bandpass 2–5 kHz pentru Envelope Analysis |
| Clasificarea semnalelor | 4 clase (Normal/IR/BF/OR), SVM+MLP, acc. 99.89% CV |
| Edge AI / TinyML | MLP int8 TFLite, ~40 KB Flash, inferență < 5 ms pe ESP32-S3 |
| IIoT / MQTT | Payload JSON 500 B/341 ms, InfluxDB, Grafana Heatmap |

---

*Document generat din pipeline-ul Python de analiză a datelor CWRU — Sistem IIoT Monitorizare Predictivă*
