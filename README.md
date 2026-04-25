# IIoT Predictive Maintenance — ESP32-S3 + CWRU + Edge AI

> Sistem IIoT de monitorizare predictivă a stării utilajelor folosind analiză spectrală și Edge AI.
> Analiză vibrații rulment pe datasetul CWRU, FFT, extragere features și clasificare ML — pregătit pentru deployment pe ESP32-S3.

---

## Rezultate

| Model | CV Accuracy | AUC |
|-------|------------|-----|
| SVM (RBF) | **99.89% ± 0.23%** | 1.000 |
| Random Forest | 99.66% ± 0.45% | 1.000 |
| MLP (→ TFLite) | 99.32% ± 0.66% | 0.999 |

4 clase: **Normal · Inner Race (IR) · Ball Fault (BF) · Outer Race (OR)**

---

## Structura Proiectului

```
├── src/
│   ├── download_cwru.py      # Descarcă datasetul CWRU (.mat)
│   ├── eda.py                # EDA: forme de undă, kurtosis, statistici
│   ├── fft_analysis.py       # FFT, spectrogramă STFT, envelope analysis
│   ├── feature_extraction.py # 29 features (timp + frecvență + envelope)
│   └── ml_train.py           # RF, SVM, MLP + grafice evaluare
├── outputs/
│   └── figures/              # 15 grafice generate
├── data/
│   ├── raw/                  # Fișiere .mat CWRU (excluse din repo)
│   └── processed/            # features.csv generat (exclus din repo)
├── models/                   # Modele antrenate (excluse din repo)
├── run_all.py                # Rulează pipeline-ul complet
├── GHID_TEORETIC.md          # Documentație teoretică completă (RO)
└── requirements.txt
```

---

## Pornire Rapidă

```bash
# 1. Instalează dependențele
pip install -r requirements.txt

# 2. Descarcă datasetul CWRU (12 fișiere demo, ~50 MB)
python src/download_cwru.py

# 3. Rulează pipeline-ul complet
python run_all.py

# Sau pas cu pas:
python src/eda.py                # EDA + vizualizare domeniu timp
python src/fft_analysis.py       # FFT + spectrogramă
python src/feature_extraction.py # Extragere features → data/processed/features.csv
python src/ml_train.py           # Antrenare ML → models/
```

Graficele se salvează în `outputs/figures/`. Nu este necesar niciun Jupyter Notebook.

---

## Pipeline

```
CWRU .mat
    │
    ▼
[EDA] Forme de undă · Distribuții · Kurtosis evolution
    │
    ▼
[FFT] Spectru amplitudini · Zoom bandă defect · STFT Spectrogramă
      Envelope Analysis (Butterworth BP → Hilbert → FFT)
    │
    ▼
[Features] 29 caracteristici per segment de 4096 puncte
           Time domain: RMS, Peak, Kurtosis, Crest Factor, ...
           Freq domain: Centroid, BPFI/BPFO/BSF amp, band energy, ...
           Envelope:    env_RMS, env_Kurtosis
    │
    ▼
[ML] Random Forest · SVM · MLP
     5-fold CV · Confusion Matrix · ROC Curves · Feature Importance
```

---

## Grafice Generate

| # | Grafic | Descriere |
|---|--------|-----------|
| 01 | `01_waveforms.png` | Forme de undă brute per clasă |
| 02 | `02_distributions.png` | Distribuția amplitudinilor (KDE) |
| 03 | `03_statistics.png` | RMS, Peak, Kurtosis, Crest Factor comparativ |
| 04 | `04_kurtosis_evolution.png` | Evoluția kurtosis pe segmente |
| 05 | `05_fft_comparison.png` | Spectre FFT cu BPFI/BPFO/BSF marcate |
| 06 | `06_fft_zoom.png` | Zoom bandă 0–1500 Hz + armonici |
| 07 | `07_spectrogram.png` | Spectrogramă STFT (Heatmap) |
| 08 | `08_envelope_analysis.png` | Envelope Analysis (Hilbert) |
| 09 | `09_feature_boxplots.png` | Box plots top features per clasă |
| 10 | `10_correlation_matrix.png` | Matrice corelație features |
| 11 | `11_pca_2d.png` | PCA 2D — separabilitate clase |
| 12 | `12_confusion_matrix.png` | Confusion Matrix (numar + procente) |
| 13 | `13_feature_importance.png` | Top 20 features — Random Forest |
| 14 | `14_roc_curves.png` | Curbe ROC cu AUC per clasă |
| 15 | `15_model_comparison.png` | Comparație RF vs. SVM vs. MLP |

---

## Dataset — CWRU

[Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter)

- **Rulment**: 6205-2RS JEM SKF (Drive End)
- **Sampling rate**: 12.000 Hz
- **Viteza motor**: 1750 RPM (1 HP)
- **Defecte simulate**: electroeroziune 0.007", 0.014", 0.021"

### Frecvențe caracteristice @ 1750 RPM

| Simbol | Frecvență | Defect |
|--------|-----------|--------|
| BPFI | 157.94 Hz | Inel interior |
| BPFO | 104.56 Hz | Inel exterior |
| BSF | 68.76 Hz | Bilă |
| FTF | 11.62 Hz | Colivie |

---

## Arhitectura IIoT (Target Hardware)

```
Accelerometru MEMS
       │ I2S / SPI
       ▼
  ESP32-S3 EYE
  ├── Core 1: FFT (ESP-DSP SIMD) + Feature Extraction + TFLite Inference
  └── Core 0: WiFi + MQTT Publish + Camera (snapshot la anomalie)
       │ MQTT
       ▼
  Mosquitto Broker
       │
       ▼
  Node-RED → InfluxDB → Grafana
                              └── Heatmap spectrogramă
                              └── Gauge defect + probabilități
                              └── Alerte webhook
```

**Buget memorie ESP32-S3**: ~155 KB SRAM din 512 KB disponibili · model MLP int8 ~40 KB Flash

---

## Dependențe

```
numpy · scipy · pandas · matplotlib · seaborn · scikit-learn · requests
```

Python 3.10+ recomandat.

---

## Documentație

Vezi [GHID_TEORETIC.md](GHID_TEORETIC.md) pentru explicații complete despre:
- Teoria mentenanței predictive
- Cum funcționează FFT și spectrograma
- Frecvențele BPFI/BPFO/BSF și cum se calculează
- Toți cei 29 de features și interpretarea lor
- Modelele ML și metricile de evaluare
- Arhitectura Edge AI pe ESP32-S3
