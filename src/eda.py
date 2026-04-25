"""
01 — EDA: Analiza Exploratorie a Datelor CWRU
==============================================
Vizualizeaza semnalele de vibratie in domeniul timp:
  - Forma de unda bruta (Normal vs. Fault)
  - Distributia amplitudinilor (histogram)
  - Statistici descriptive (mean, std, RMS, Kurtosis, Crest Factor)
  - Comparatie multi-clasa pe acelasi grafic
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # fara display, salveaza in fisier
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import loadmat
from scipy import stats

# ─── Configurare cai ──────────────────────────────────────────────────────────
ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW    = os.path.join(ROOT, "data", "raw")
FIG    = os.path.join(ROOT, "outputs", "figures")
os.makedirs(FIG, exist_ok=True)

# ─── Parametri CWRU ───────────────────────────────────────────────────────────
FS = 12_000          # Sampling rate Drive End 12k [Hz]
SEGMENT = 4096       # Puncte per segment analizat
OVERLAP = 2048

# ─── Catalogul de fisiere si etichete ─────────────────────────────────────────
CATALOG = {
    "97.mat":  ("Normal",        "normal",   "#2ecc71"),
    "105.mat": ("IR Fault 007",  "ir_007",   "#e74c3c"),
    "169.mat": ("IR Fault 014",  "ir_014",   "#c0392b"),
    "118.mat": ("BF Fault 007",  "bf_007",   "#3498db"),
    "185.mat": ("BF Fault 014",  "bf_014",   "#2980b9"),
    "130.mat": ("OR Fault 007",  "or_007",   "#f39c12"),
    "197.mat": ("OR Fault 014",  "or_014",   "#e67e22"),
}


# ─── Utilitare ────────────────────────────────────────────────────────────────
def load_signal(mat_path: str) -> np.ndarray:
    """Incarca semnalul DE (Drive End) dintr-un fisier .mat CWRU."""
    mat = loadmat(mat_path)
    # CWRU foloseste chei de forma 'X097_DE_time', 'X098_DE_time' etc.
    de_keys = [k for k in mat.keys() if "DE_time" in k]
    if not de_keys:
        # fallback: prima cheie care nu e metadate
        de_keys = [k for k in mat.keys() if not k.startswith("_")]
    key = de_keys[0]
    return mat[key].ravel().astype(np.float64)


def compute_stats(sig: np.ndarray) -> dict:
    rms      = np.sqrt(np.mean(sig**2))
    peak     = np.max(np.abs(sig))
    kurt     = stats.kurtosis(sig, fisher=True)   # excess kurtosis
    skew_val = stats.skew(sig)
    crest    = peak / rms if rms > 0 else 0
    return {
        "mean":   np.mean(sig),
        "std":    np.std(sig),
        "rms":    rms,
        "peak":   peak,
        "kurtosis": kurt,
        "skewness": skew_val,
        "crest_factor": crest,
    }


def available_files() -> list:
    found = []
    for fname in CATALOG:
        path = os.path.join(RAW, fname)
        if os.path.exists(path):
            found.append(fname)
    return found


# ─── Plot 1: Time-domain waveforms ───────────────────────────────────────────
def plot_waveforms(files: list):
    print("\n[EDA] Plot 1 — Forme de unda in domeniu timp...")
    n = len(files)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, fname in zip(axes, files):
        label, tag, color = CATALOG[fname]
        sig = load_signal(os.path.join(RAW, fname))
        seg = sig[:SEGMENT]
        t   = np.arange(len(seg)) / FS * 1000   # ms

        ax.plot(t, seg, color=color, linewidth=0.6, alpha=0.9)
        ax.set_ylabel("Amplitudine [g]", fontsize=9)
        ax.set_title(f"{label}  |  RMS={np.sqrt(np.mean(seg**2)):.4f} g  |  "
                     f"Kurt={stats.kurtosis(seg, fisher=True):.2f}", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, t[-1])

    axes[-1].set_xlabel("Timp [ms]", fontsize=10)
    fig.suptitle("Forme de Unda — Vibratie Rulment (CWRU Dataset)\n"
                 "Drive End Accelerometer @ 12 kHz", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG, "01_waveforms.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot 2: Distributii amplitudini ─────────────────────────────────────────
def plot_distributions(files: list):
    print("\n[EDA] Plot 2 — Distributii amplitudini...")
    fig, ax = plt.subplots(figsize=(12, 6))

    for fname in files:
        label, tag, color = CATALOG[fname]
        sig = load_signal(os.path.join(RAW, fname))[:SEGMENT * 4]
        ax.hist(sig, bins=120, alpha=0.55, color=color,
                label=label, density=True, edgecolor="none")

    ax.set_xlabel("Amplitudine [g]", fontsize=11)
    ax.set_ylabel("Densitate probabilitate", fontsize=11)
    ax.set_title("Distributia Amplitudinilor — Normal vs. Defecte\n"
                 "(KDE density, 4096×4 puncte)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    out = os.path.join(FIG, "02_distributions.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot 3: Statistici comparative (bar chart) ──────────────────────────────
def plot_statistics(files: list):
    print("\n[EDA] Plot 3 — Statistici comparative...")
    records = []
    for fname in files:
        label, tag, color = CATALOG[fname]
        sig  = load_signal(os.path.join(RAW, fname))[:SEGMENT * 4]
        s    = compute_stats(sig)
        s["label"] = label
        s["color"] = color
        records.append(s)

    df = pd.DataFrame(records).set_index("label")
    metrics = ["rms", "peak", "kurtosis", "crest_factor"]
    titles  = ["RMS [g]", "Peak [g]", "Kurtosis (excess)", "Crest Factor"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.ravel()

    for ax, metric, title in zip(axes, metrics, titles):
        colors = df["color"].tolist()
        bars = ax.bar(df.index, df[metric], color=colors, edgecolor="white", linewidth=0.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(df.index)))
        ax.set_xticklabels(df.index, rotation=30, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        # valori deasupra barelor
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Indicatori Statistici — Comparatie Clase\n"
                 "Kurtosis > 3 indica prezenta defectului de rulment",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG, "03_statistics.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot 4: Kurtosis per segment (evolutie) ─────────────────────────────────
def plot_kurtosis_evolution(files: list):
    """Arata cum variaza kurtosis pe segmente succesive — util pentru detectie anomalie."""
    print("\n[EDA] Plot 4 — Evolutie Kurtosis pe segmente...")
    fig, ax = plt.subplots(figsize=(13, 5))

    for fname in files:
        label, tag, color = CATALOG[fname]
        sig   = load_signal(os.path.join(RAW, fname))
        n_seg = len(sig) // SEGMENT
        kurts = [stats.kurtosis(sig[i*SEGMENT:(i+1)*SEGMENT], fisher=True)
                 for i in range(n_seg)]
        ax.plot(kurts, color=color, linewidth=1.2, label=label, alpha=0.85)

    ax.axhline(3, color="black", linestyle="--", linewidth=1,
               label="Prag defect (Kurtosis = 3)")
    ax.set_xlabel("Index segment", fontsize=11)
    ax.set_ylabel("Kurtosis (excess)", fontsize=11)
    ax.set_title("Evolutia Kurtosis pe Segmente de 4096 Puncte\n"
                 "Valori > 3 indica impacte periodice (defect rulment)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    out = os.path.join(FIG, "04_kurtosis_evolution.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Tabel statistici ─────────────────────────────────────────────────────────
def print_stats_table(files: list):
    print("\n" + "="*75)
    print(f"{'Clasa':<20} {'RMS':>8} {'Peak':>8} {'Kurt':>8} {'Skew':>8} {'Crest':>8}")
    print("-"*75)
    for fname in files:
        label, tag, _ = CATALOG[fname]
        sig  = load_signal(os.path.join(RAW, fname))[:SEGMENT * 4]
        s    = compute_stats(sig)
        print(f"{label:<20} {s['rms']:>8.4f} {s['peak']:>8.4f} "
              f"{s['kurtosis']:>8.3f} {s['skewness']:>8.3f} {s['crest_factor']:>8.3f}")
    print("="*75)
    print("Interpretare:")
    print("  RMS   — energia generala a semnalului")
    print("  Kurtosis > 3 — impacte periodice, indicator de defect rulment")
    print("  Crest Factor > 4 — amplitudini de varf mari fata de RMS\n")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    files = available_files()
    if not files:
        print("[EROARE] Nu s-au gasit fisiere .mat in", RAW)
        print("Ruleaza mai intai: python src/download_cwru.py")
        sys.exit(1)

    print(f"[EDA] Fisiere gasite: {len(files)}")
    for f in files:
        print(f"  - {f}  ({CATALOG[f][0]})")

    print_stats_table(files)
    plot_waveforms(files)
    plot_distributions(files)
    plot_statistics(files)
    plot_kurtosis_evolution(files)

    print(f"\n[EDA] Gata! Graficele sunt in: {FIG}")


if __name__ == "__main__":
    main()
