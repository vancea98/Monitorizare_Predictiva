"""
03 — Extragere Features (Time + Frequency Domain)
===================================================
Transforma semnalele brute intr-un vector de caracteristici
care va fi folosit pentru antrenarea modelului ML.

Features extrase:
  TIME DOMAIN   — RMS, Peak, Kurtosis, Skewness, Crest Factor,
                  Shape Factor, Impulse Factor, Clearance Factor, Energy
  FREQ DOMAIN   — Spectral Mean, Std, Skew, Kurtosis, RMS Spectral,
                  Energie in benzi (0-1k, 1-3k, 3-6k Hz)
                  Frecventa centroid, Bandwidth
  ENVELOPE      — Kurtosis envelope, RMS envelope

Salveaza: data/processed/features.csv  (standa pentru ML)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.io import loadmat
from scipy import stats, signal as sp_signal
from scipy.fft import rfft, rfftfreq
from sklearn.preprocessing import StandardScaler

ROOT      = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW       = os.path.join(ROOT, "data", "raw")
PROCESSED = os.path.join(ROOT, "data", "processed")
FIG       = os.path.join(ROOT, "outputs", "figures")
os.makedirs(PROCESSED, exist_ok=True)

FS     = 12_000
N_FFT  = 4096
STEP   = 2048       # hop intre segmente (50% overlap)
RPM    = 1750
OMEGA  = RPM / 60

# Frecvente caracteristice
BPFI = 5.4152 * OMEGA
BPFO = 3.5848 * OMEGA
BSF  = 2.3574 * OMEGA

# Catalog: fisier -> (label_text, class_id, fault_type)
#   class_id: 0=Normal, 1=IR, 2=BF, 3=OR
CATALOG = {
    "97.mat":  ("Normal_0HP", 0, "Normal"),
    "98.mat":  ("Normal_1HP", 0, "Normal"),
    "99.mat":  ("Normal_2HP", 0, "Normal"),
    "105.mat": ("IR_007_1HP", 1, "IR"),
    "169.mat": ("IR_014_1HP", 1, "IR"),
    "209.mat": ("IR_021_1HP", 1, "IR"),
    "118.mat": ("BF_007_1HP", 2, "BF"),
    "185.mat": ("BF_014_1HP", 2, "BF"),
    "222.mat": ("BF_021_1HP", 2, "BF"),
    "130.mat": ("OR_007_1HP", 3, "OR"),
    "197.mat": ("OR_014_1HP", 3, "OR"),
    "234.mat": ("OR_021_1HP", 3, "OR"),
}

BAND_LIMITS = [(0, 1000), (1000, 3000), (3000, 6000)]


def load_signal(mat_path: str) -> np.ndarray:
    mat = loadmat(mat_path)
    de_keys = [k for k in mat.keys() if "DE_time" in k]
    if not de_keys:
        de_keys = [k for k in mat.keys() if not k.startswith("_")]
    return mat[de_keys[0]].ravel().astype(np.float64)


# ─── Calculul unui singur vector de features dintr-un segment ────────────────
def extract_features_from_segment(seg: np.ndarray) -> dict:
    n   = len(seg)
    seg = seg - np.mean(seg)   # remove DC offset

    # ── Time Domain ──────────────────────────────────────────────────────────
    rms    = np.sqrt(np.mean(seg**2))
    peak   = np.max(np.abs(seg))
    kurt   = stats.kurtosis(seg, fisher=True)
    skew   = stats.skew(seg)
    crest  = peak / (rms + 1e-12)
    shape  = rms / (np.mean(np.abs(seg)) + 1e-12)
    impuls = peak / (np.mean(np.abs(seg)) + 1e-12)
    clear  = peak / (np.mean(np.sqrt(np.abs(seg))) + 1e-12) ** 2
    energy = np.sum(seg**2)
    p2p    = np.max(seg) - np.min(seg)
    std    = np.std(seg)

    # ── Frequency Domain ─────────────────────────────────────────────────────
    win  = np.hanning(n)
    X    = rfft(seg * win)
    freq = rfftfreq(n, d=1.0 / FS)
    mag  = np.abs(X) * 2 / n

    sp_mean   = np.mean(mag)
    sp_std    = np.std(mag)
    sp_skew   = stats.skew(mag)
    sp_kurt   = stats.kurtosis(mag, fisher=True)
    sp_rms    = np.sqrt(np.mean(mag**2))
    sp_energy = np.sum(mag**2)

    # Frecventa centroid si bandwidth
    centroid  = np.sum(freq * mag) / (np.sum(mag) + 1e-12)
    bandwidth = np.sqrt(np.sum((freq - centroid)**2 * mag) / (np.sum(mag) + 1e-12))

    # Energie pe benzi de frecventa
    band_energies = {}
    for f_low, f_high in BAND_LIMITS:
        mask = (freq >= f_low) & (freq < f_high)
        band_energies[f"band_{f_low}_{f_high}_energy"] = np.sum(mag[mask]**2)

    # Amplitudine la frecventele caracteristice (+/- 5 Hz)
    def amp_at(f0, bw=5):
        mask = (freq >= f0 - bw) & (freq <= f0 + bw)
        return np.max(mag[mask]) if mask.any() else 0.0

    bpfi_amp = amp_at(BPFI)
    bpfo_amp = amp_at(BPFO)
    bsf_amp  = amp_at(BSF)
    # A doua armonice
    bpfi2_amp = amp_at(2 * BPFI)
    bpfo2_amp = amp_at(2 * BPFO)

    # ── Envelope Analysis ────────────────────────────────────────────────────
    from scipy.signal import butter, sosfilt
    sos  = butter(4, [2000, 5000], btype="bandpass", fs=FS, output="sos")
    filt = sosfilt(sos, seg)
    env  = np.abs(sp_signal.hilbert(filt))
    env_rms  = np.sqrt(np.mean(env**2))
    env_kurt = stats.kurtosis(env, fisher=True)

    feats = {
        # Time
        "rms":            rms,
        "peak":           peak,
        "peak_to_peak":   p2p,
        "std":            std,
        "kurtosis":       kurt,
        "skewness":       skew,
        "crest_factor":   crest,
        "shape_factor":   shape,
        "impulse_factor": impuls,
        "clearance_factor": clear,
        "energy":         energy,
        # Frequency
        "sp_mean":        sp_mean,
        "sp_std":         sp_std,
        "sp_skewness":    sp_skew,
        "sp_kurtosis":    sp_kurt,
        "sp_rms":         sp_rms,
        "sp_energy":      sp_energy,
        "centroid_freq":  centroid,
        "bandwidth":      bandwidth,
        # Bearing fault frequencies
        "bpfi_amp":       bpfi_amp,
        "bpfo_amp":       bpfo_amp,
        "bsf_amp":        bsf_amp,
        "bpfi2_amp":      bpfi2_amp,
        "bpfo2_amp":      bpfo2_amp,
        # Envelope
        "env_rms":        env_rms,
        "env_kurtosis":   env_kurt,
        **band_energies,
    }
    return feats


# ─── Proceseaza toate fisierele → DataFrame ────────────────────────────────────
def build_dataset(max_segments_per_file: int = 100) -> pd.DataFrame:
    records = []
    files   = [f for f in CATALOG if os.path.exists(os.path.join(RAW, f))]

    if not files:
        print("[EROARE] Nu s-au gasit fisiere .mat in", RAW)
        sys.exit(1)

    print(f"\n[FEAT] Procesare {len(files)} fisiere, max {max_segments_per_file} seg/fisier...")
    for fname in files:
        label_str, class_id, fault_type = CATALOG[fname]
        sig  = load_signal(os.path.join(RAW, fname))
        n_total = len(sig)
        starts  = range(0, n_total - N_FFT, STEP)
        count   = 0

        for start in starts:
            if count >= max_segments_per_file:
                break
            seg = sig[start:start + N_FFT]
            if len(seg) < N_FFT:
                break
            feats = extract_features_from_segment(seg)
            feats["label"]      = label_str
            feats["class_id"]   = class_id
            feats["fault_type"] = fault_type
            feats["file"]       = fname
            records.append(feats)
            count += 1

        print(f"  {fname:12s}  ({label_str:20s})  -> {count} segmente")

    df = pd.DataFrame(records)
    print(f"\n[FEAT] Total: {len(df)} segmente, {len(df.columns)} coloane")
    return df


# ─── Vizualizare features ─────────────────────────────────────────────────────
def plot_feature_importance(df: pd.DataFrame):
    """Box plots ale celor mai discriminante features."""
    print("\n[FEAT] Plot — Feature Box Plots...")
    numeric_cols = [c for c in df.columns
                    if c not in ("label", "class_id", "fault_type", "file")]
    top_features = ["rms", "kurtosis", "crest_factor", "impulse_factor",
                    "env_kurtosis", "bpfi_amp", "bpfo_amp", "bsf_amp",
                    "centroid_freq", "bandwidth"]
    top_features = [f for f in top_features if f in df.columns]

    n  = len(top_features)
    nc = 5
    nr = (n + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(4 * nc, 3.5 * nr))
    axes = axes.ravel()

    palette = {"Normal": "#2ecc71", "IR": "#e74c3c", "BF": "#3498db", "OR": "#f39c12"}
    for ax, feat in zip(axes, top_features):
        sns.boxplot(data=df, x="fault_type", y=feat, hue="fault_type",
                    palette=palette, ax=ax, order=["Normal", "IR", "BF", "OR"],
                    linewidth=0.8, fliersize=2, legend=False)
        ax.set_title(feat, fontsize=9, fontweight="bold")
        ax.set_xlabel("")
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Distributia Features pe Clase de Defect\n"
                 "(fiecare box = distributie pe toate segmentele din acea clasa)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG, "09_feature_boxplots.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


def plot_correlation_matrix(df: pd.DataFrame):
    """Heatmap de corelatie intre features."""
    print("\n[FEAT] Plot — Correlation Matrix...")
    numeric_cols = [c for c in df.columns
                    if c not in ("label", "class_id", "fault_type", "file")]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
                annot=False, linewidths=0.3, ax=ax,
                vmin=-1, vmax=1, cbar_kws={"shrink": 0.8})
    ax.set_title("Matricea de Corelatie a Features\n"
                 "Rosu = corelatie pozitiva, Albastru = corelatie negativa",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG, "10_correlation_matrix.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


def plot_pca_2d(df: pd.DataFrame):
    """PCA 2D pentru a verifica separabilitatea claselor."""
    from sklearn.decomposition import PCA
    print("\n[FEAT] Plot — PCA 2D separabilitate clase...")

    numeric_cols = [c for c in df.columns
                    if c not in ("label", "class_id", "fault_type", "file")]
    X = df[numeric_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    colors = {"Normal": "#2ecc71", "IR": "#e74c3c", "BF": "#3498db", "OR": "#f39c12"}
    fig, ax = plt.subplots(figsize=(9, 7))
    for ft, grp in df.groupby("fault_type"):
        idx = grp.index
        ax.scatter(X_pca[idx, 0], X_pca[idx, 1],
                   c=colors.get(ft, "gray"), label=ft, alpha=0.6, s=20, edgecolors="none")

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% varianta)", fontsize=11)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% varianta)", fontsize=11)
    ax.set_title("PCA 2D — Separabilitatea Claselor de Defect\n"
                 "Fiecare punct = un segment de 4096 esantioane",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG, "11_pca_2d.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")
    return X_scaled, pca


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    df = build_dataset(max_segments_per_file=120)

    # Salveaza CSV
    csv_path = os.path.join(PROCESSED, "features.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[FEAT] Features salvate: {csv_path}")

    # Statistici per clasa
    print("\n[FEAT] Rezumat pe clase:")
    print(df.groupby("fault_type")[["rms", "kurtosis", "crest_factor",
                                     "env_kurtosis"]].mean().round(4).to_string())

    plot_feature_importance(df)
    plot_correlation_matrix(df)
    plot_pca_2d(df)
    print(f"\n[FEAT] Gata! Graficele in: {FIG}")
    print(f"        CSV:              {csv_path}")


if __name__ == "__main__":
    main()
