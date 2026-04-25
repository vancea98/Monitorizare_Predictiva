"""
02 — FFT & Spectrograma
========================
Trecerea din domeniu timp in domeniu frecventa:
  - Spectrul de amplitudini (FFT)
  - Spectrograma (STFT — Short Time Fourier Transform)
  - Frecventele caracteristice de defect ale rulmentului CWRU (6205-2RS JEM SKF)
  - Comparatie spectre Normal vs. Defect
  - Envelope Analysis (demodulare) — detectie impacte repetate
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.io import loadmat
from scipy import signal as sp_signal
from scipy.fft import fft, fftfreq, rfft, rfftfreq

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW  = os.path.join(ROOT, "data", "raw")
FIG  = os.path.join(ROOT, "outputs", "figures")
os.makedirs(FIG, exist_ok=True)

# ─── Parametri CWRU ───────────────────────────────────────────────────────────
FS      = 12_000
N_FFT   = 4096      # puncte FFT (putere a lui 2 pentru eficienta)
RPM     = 1750      # 1HP load
OMEGA   = RPM / 60  # [rot/sec]

# ─── Frecvente caracteristice rulment 6205-2RS JEM SKF (CWRU) ────────────────
# Numar bile: 9, diametru bila: 0.3126", diametru prim: 1.537", unghi contact: 0°
BPFI = 5.4152 * OMEGA   # Ball Pass Frequency Inner race  [Hz]
BPFO = 3.5848 * OMEGA   # Ball Pass Frequency Outer race  [Hz]
BSF  = 2.3574 * OMEGA   # Ball Spin Frequency             [Hz]
FTF  = 0.3983 * OMEGA   # Fundamental Train Frequency     [Hz]

FAULT_FREQS = {
    "BPFI (Defect inel interior)":  BPFI,
    "BPFO (Defect inel exterior)":  BPFO,
    "BSF  (Defect bila)":            BSF,
    "FTF  (Colivie)":               FTF,
}

CATALOG = {
    "97.mat":  ("Normal",        "#2ecc71"),
    "105.mat": ("IR Fault 007",  "#e74c3c"),
    "118.mat": ("BF Fault 007",  "#3498db"),
    "130.mat": ("OR Fault 007",  "#f39c12"),
    "169.mat": ("IR Fault 014",  "#c0392b"),
    "185.mat": ("BF Fault 014",  "#2980b9"),
    "197.mat": ("OR Fault 014",  "#e67e22"),
}


def load_signal(mat_path: str) -> np.ndarray:
    mat = loadmat(mat_path)
    de_keys = [k for k in mat.keys() if "DE_time" in k]
    if not de_keys:
        de_keys = [k for k in mat.keys() if not k.startswith("_")]
    return mat[de_keys[0]].ravel().astype(np.float64)


def compute_fft(sig: np.ndarray, n: int = N_FFT):
    """Returneaza (frecvente, magnitudini) pentru FFT cu fereastra Hann."""
    win  = np.hanning(n)
    seg  = sig[:n] * win
    X    = rfft(seg)
    freq = rfftfreq(n, d=1.0 / FS)
    mag  = (2.0 / n) * np.abs(X)   # magnitudine in unilateral, factorizata
    mag_db = 20 * np.log10(mag + 1e-12)  # dB
    return freq, mag, mag_db


def available_files():
    return [f for f in CATALOG if os.path.exists(os.path.join(RAW, f))]


# ─── Plot 1: Spectrul FFT — Normal vs. toate defectele ───────────────────────
def plot_fft_comparison(files: list):
    print("\n[FFT] Plot 1 — Comparatie spectre FFT...")
    fig, axes = plt.subplots(len(files), 1, figsize=(14, 3.2 * len(files)), sharex=True)
    if len(files) == 1:
        axes = [axes]

    for ax, fname in zip(axes, files):
        label, color = CATALOG[fname]
        sig  = load_signal(os.path.join(RAW, fname))
        freq, mag, _ = compute_fft(sig)

        ax.plot(freq, mag, color=color, linewidth=0.7, alpha=0.85)
        ax.set_ylabel("Amplitudine [g]", fontsize=9)
        ax.set_title(label, fontsize=10, fontweight="bold", color=color)
        ax.grid(True, alpha=0.25)
        ax.set_xlim(0, FS / 2)

        # Marcheaza frecventele caracteristice si armonicile
        markers = {"BPFI": (BPFI, "#c0392b", "--"),
                   "BPFO": (BPFO, "#e67e22", ":"),
                   "BSF":  (BSF,  "#2980b9",  "-."),
                   "1X":   (OMEGA, "#27ae60", "--")}
        for harm in range(1, 6):
            for name, (f0, mc, ls) in markers.items():
                fh = f0 * harm
                if fh < FS / 2:
                    ax.axvline(fh, color=mc, linestyle=ls, linewidth=0.8, alpha=0.6)
                    if harm == 1:
                        ax.text(fh, ax.get_ylim()[1] * 0.85, f"{name}",
                                rotation=90, fontsize=6, color=mc, va="top")

    axes[-1].set_xlabel("Frecventa [Hz]", fontsize=10)
    fig.suptitle(f"Spectru FFT — Comparatie Normal vs. Defecte\n"
                 f"N={N_FFT} puncte, fs={FS} Hz, Fereastra Hann, RPM={RPM}",
                 fontsize=12, fontweight="bold")

    # Legenda frecvente caracteristice
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color="#c0392b", linestyle="--", label=f"BPFI = {BPFI:.1f} Hz"),
        Line2D([0], [0], color="#e67e22", linestyle=":",  label=f"BPFO = {BPFO:.1f} Hz"),
        Line2D([0], [0], color="#2980b9", linestyle="-.", label=f"BSF  = {BSF:.1f}  Hz"),
        Line2D([0], [0], color="#27ae60", linestyle="--", label=f"1X   = {OMEGA:.1f} Hz"),
    ]
    axes[0].legend(handles=legend_items, fontsize=8, loc="upper right")

    plt.tight_layout()
    out = os.path.join(FIG, "05_fft_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot 2: Zoom pe banda de defect ─────────────────────────────────────────
def plot_fft_zoom(files: list, f_low=0, f_high=1500):
    print(f"\n[FFT] Plot 2 — Zoom FFT [{f_low}-{f_high} Hz] (banda defecte)...")
    fig, ax = plt.subplots(figsize=(13, 5))

    for fname in files:
        label, color = CATALOG[fname]
        sig  = load_signal(os.path.join(RAW, fname))
        freq, mag, _ = compute_fft(sig)
        mask = (freq >= f_low) & (freq <= f_high)
        ax.plot(freq[mask], mag[mask], color=color, linewidth=1,
                label=label, alpha=0.8)

    # Frecvente caracteristice + armonici
    colors_fc = {"BPFI": "#c0392b", "BPFO": "#e67e22", "BSF": "#2980b9"}
    for name, (f0, mc, ls) in {"BPFI": (BPFI, "#c0392b", "--"),
                                "BPFO": (BPFO, "#e67e22", ":"),
                                "BSF":  (BSF,  "#2980b9",  "-.")}.items():
        for harm in range(1, int(f_high / f0) + 1):
            fh = f0 * harm
            if f_low <= fh <= f_high:
                ax.axvline(fh, color=mc, linestyle=ls, linewidth=1, alpha=0.5)
                ax.text(fh + 2, ax.get_ylim()[1] * 0.01,
                        f"{name}×{harm}", rotation=90, fontsize=6, color=mc)

    ax.set_xlabel("Frecventa [Hz]", fontsize=11)
    ax.set_ylabel("Amplitudine [g]", fontsize=11)
    ax.set_title(f"Zoom Spectru FFT — Banda Caracteristica de Defect [{f_low}–{f_high} Hz]\n"
                 "Varfuri la multipli ai BPFI/BPFO/BSF indica defectul corespunzator",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG, "06_fft_zoom.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot 3: Spectrograma STFT (Heatmap) ─────────────────────────────────────
def plot_spectrogram(files: list, max_freq=3000):
    print("\n[FFT] Plot 3 — Spectrograme STFT (Heatmap)...")
    n = len(files)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    nperseg  = 512
    noverlap = 256

    for ax, fname in zip(axes, files):
        label, color = CATALOG[fname]
        sig = load_signal(os.path.join(RAW, fname))
        # Folosim max 2 sec de semnal
        sig_crop = sig[:FS * 2]

        f, t_stft, Zxx = sp_signal.stft(
            sig_crop, fs=FS, window="hann",
            nperseg=nperseg, noverlap=noverlap
        )
        Sxx = np.abs(Zxx)
        Sxx_db = 20 * np.log10(Sxx + 1e-12)

        mask = f <= max_freq
        im = ax.pcolormesh(t_stft, f[mask], Sxx_db[mask, :],
                           shading="gouraud", cmap="inferno",
                           vmin=-80, vmax=0)
        ax.set_title(label, fontsize=10, fontweight="bold", color=color)
        ax.set_xlabel("Timp [s]", fontsize=9)
        if ax == axes[0]:
            ax.set_ylabel("Frecventa [Hz]", fontsize=9)

        # Marcheaza frecventele caracteristice
        for name, f0 in [("BPFI", BPFI), ("BPFO", BPFO), ("BSF", BSF)]:
            if f0 <= max_freq:
                ax.axhline(f0, color="cyan", linestyle="--", linewidth=0.8, alpha=0.7)

    fig.colorbar(im, ax=axes, label="Amplitudine [dB]", shrink=0.6)
    fig.suptitle(f"Spectrograma STFT — Normal vs. Defecte Rulment\n"
                 f"NPERSEG={nperseg}, Overlap={noverlap}, fs={FS} Hz",
                 fontsize=12, fontweight="bold")
    out = os.path.join(FIG, "07_spectrogram.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot 4: Envelope Analysis (Hilbert) ─────────────────────────────────────
def plot_envelope(files: list, band=(2000, 5000), f_max_env=500):
    """
    Analiza de inconvoiere (envelope analysis):
      1. Filtru bandpass pe banda de rezonanta (2-5 kHz)
      2. Hilbert transform -> envelope
      3. FFT pe envelope -> apar frecventele de defect
    """
    print(f"\n[FFT] Plot 4 — Envelope Analysis (banda {band[0]}-{band[1]} Hz)...")
    from scipy.signal import butter, filtfilt, hilbert

    n = min(len(files), 4)
    selected = files[:n]
    fig, axes = plt.subplots(n, 2, figsize=(14, 3.5 * n))
    if n == 1:
        axes = [axes]

    sos = butter(4, [band[0], band[1]], btype="bandpass", fs=FS, output="sos")

    for i, fname in enumerate(selected):
        label, color = CATALOG[fname]
        sig  = load_signal(os.path.join(RAW, fname))[:N_FFT * 4]

        # Filtru bandpass
        filt_sig = sp_signal.sosfilt(sos, sig)
        # Envelope via Hilbert
        env = np.abs(sp_signal.hilbert(filt_sig))

        # Time plot
        t = np.arange(N_FFT) / FS * 1000
        axes[i][0].plot(t, env[:N_FFT], color=color, linewidth=0.7)
        axes[i][0].set_title(f"{label} — Envelope", fontsize=9, color=color)
        axes[i][0].set_xlabel("Timp [ms]", fontsize=8)
        axes[i][0].set_ylabel("Env [g]", fontsize=8)
        axes[i][0].grid(True, alpha=0.3)

        # FFT pe envelope
        freq_e, mag_e, _ = compute_fft(env - np.mean(env))
        mask = freq_e <= f_max_env
        axes[i][1].plot(freq_e[mask], mag_e[mask], color=color, linewidth=0.8)
        axes[i][1].set_title(f"{label} — Spectru Envelope", fontsize=9, color=color)
        axes[i][1].set_xlabel("Frecventa [Hz]", fontsize=8)
        axes[i][1].set_ylabel("Amp [g]", fontsize=8)
        axes[i][1].grid(True, alpha=0.3)

        # Frecvente de defect
        for name, f0 in [("BPFI", BPFI), ("BPFO", BPFO), ("BSF", BSF)]:
            if f0 <= f_max_env:
                axes[i][1].axvline(f0, color="#7f8c8d", linestyle="--",
                                   linewidth=0.8, alpha=0.7)
                axes[i][1].text(f0 + 1, mag_e[mask].max() * 0.7,
                                name, fontsize=6, rotation=90, color="#7f8c8d")

    fig.suptitle(f"Envelope Analysis — Detectie Defecte prin Demodulare\n"
                 f"Filtru Butterworth BP [{band[0]}-{band[1]} Hz], Transformata Hilbert",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG, "08_envelope_analysis.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Print frecvente caracteristice ──────────────────────────────────────────
def print_bearing_frequencies():
    print("\n" + "="*55)
    print("Frecvente Caracteristice Rulment 6205-2RS JEM SKF")
    print(f"  RPM = {RPM},  Omega = {OMEGA:.2f} rot/s")
    print("-"*55)
    for name, f in FAULT_FREQS.items():
        print(f"  {name}: {f:.2f} Hz  (armonici: {f*2:.1f}, {f*3:.1f}, {f*4:.1f} Hz)")
    print("="*55)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    files = available_files()
    if not files:
        print("[EROARE] Nu s-au gasit fisiere .mat in", RAW)
        print("Ruleaza: python src/download_cwru.py")
        sys.exit(1)

    print(f"[FFT] Fisiere disponibile: {len(files)}")
    print_bearing_frequencies()

    plot_fft_comparison(files)
    plot_fft_zoom(files, f_low=0, f_high=1500)
    plot_spectrogram(files[:4])   # max 4 per rand
    plot_envelope(files[:4])

    print(f"\n[FFT] Gata! Graficele sunt in: {FIG}")


if __name__ == "__main__":
    main()
