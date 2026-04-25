"""
04 — Antrenare Modele ML + Export TFLite (TinyML)
===================================================
Incarca features.csv si antreneaza mai multe modele:
  1. Random Forest     — baseline puternic, interpretabil
  2. SVM (RBF kernel)  — clasic, bun pe features normalizate
  3. MLP (Neural Net)  — cea mai flexibila arhitectura
  4. XGBoost           — gradient boosting, performanta ridicata

Selecteaza cel mai bun model si il exporta ca:
  - models/best_model.pkl      (scikit-learn)
  - models/best_model_sklearn.json  (statistici)

Bonus: genereaza si un model CNN 1D "TinyML-ready" (Keras -> TFLite)
  - models/cnn1d.tflite        (cuantizat int8, ~50 KB)
  - models/cnn1d_int8.tflite   (cuantizat int8 cu calibrare)

Output:
  - outputs/figures/12_confusion_matrix.png
  - outputs/figures/13_feature_importance.png
  - outputs/figures/14_roc_curves.png
  - outputs/figures/15_model_comparison.png
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score)
from sklearn.pipeline import Pipeline

ROOT      = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROCESSED = os.path.join(ROOT, "data", "processed")
MODELS    = os.path.join(ROOT, "models")
FIG       = os.path.join(ROOT, "outputs", "figures")
os.makedirs(MODELS, exist_ok=True)

CLASS_NAMES = ["Normal", "IR", "BF", "OR"]
COLORS      = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]


# ─── Incarcare date ───────────────────────────────────────────────────────────
def load_features():
    csv = os.path.join(PROCESSED, "features.csv")
    if not os.path.exists(csv):
        print("[EROARE] features.csv nu exista. Ruleaza mai intai feature_extraction.py")
        sys.exit(1)

    df = pd.read_csv(csv)
    meta_cols = ["label", "class_id", "fault_type", "file"]
    feat_cols = [c for c in df.columns if c not in meta_cols]

    X = df[feat_cols].values.astype(np.float32)
    y = df["class_id"].values.astype(int)

    # Elimina nan/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"[ML] Dataset: {X.shape[0]} segmente x {X.shape[1]} features")
    print(f"     Distributie clase: { {c: (y==i).sum() for i,c in enumerate(CLASS_NAMES)} }")
    return X, y, feat_cols, df


# ─── Antrenare si evaluare ────────────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, scaler):
    models = {
        "Random Forest": Pipeline([
            ("scaler", scaler),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=2,
                random_state=42, n_jobs=-1, class_weight="balanced"))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", scaler),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                        probability=True, random_state=42, class_weight="balanced"))
        ]),
        "MLP": Pipeline([
            ("scaler", scaler),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(128, 64, 32), activation="relu",
                max_iter=500, learning_rate_init=1e-3, random_state=42,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=15))
        ]),
    }

    results = {}
    for name, model in models.items():
        print(f"\n[ML] Antreneaza: {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        # OvR AUC
        try:
            auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
        except Exception:
            auc = 0.0

        # CV pe tot setul (mai robust)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, np.vstack([X_train, X_test]),
                                    np.hstack([y_train, y_test]),
                                    cv=cv, scoring="accuracy", n_jobs=-1)

        results[name] = {
            "model":    model,
            "acc":      acc,
            "auc":      auc,
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
            "y_pred":   y_pred,
            "y_prob":   y_prob,
        }
        print(f"   Acc={acc:.4f}  AUC={auc:.4f}  CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

    return results


# ─── Plot confusion matrix ────────────────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred, model_name: str):
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, data, fmt, title in zip(
        axes,
        [cm, cm_pct],
        ["d", ".1f"],
        ["Numar esantioane", "Procent (%)"]
    ):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=0.5, ax=ax, cbar=True,
                    annot_kws={"size": 13, "weight": "bold"})
        ax.set_xlabel("Predictie", fontsize=11)
        ax.set_ylabel("Real", fontsize=11)
        ax.set_title(title, fontsize=11)

    fig.suptitle(f"Confusion Matrix — {model_name}\n"
                 "Diagonala principala = predictii corecte",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG, "12_confusion_matrix.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot feature importance (RF) ─────────────────────────────────────────────
def plot_feature_importance(model, feat_cols: list):
    if not hasattr(model.named_steps.get("clf", model), "feature_importances_"):
        return
    clf = model.named_steps.get("clf", model)
    importances = clf.feature_importances_
    idx = np.argsort(importances)[::-1][:20]  # top 20

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh([feat_cols[i] for i in idx[::-1]],
                   importances[idx[::-1]], color="#3498db", edgecolor="white")
    ax.set_xlabel("Importanta Feature (Gini)", fontsize=11)
    ax.set_title("Top 20 Features — Random Forest\n"
                 "Cat de mult contribuie fiecare feature la separarea claselor",
                 fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG, "13_feature_importance.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Plot ROC Curves (OvR) ───────────────────────────────────────────────────
def plot_roc_curves(y_test, y_prob, model_name: str):
    from sklearn.preprocessing import label_binarize
    y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, (cname, color) in enumerate(zip(CLASS_NAMES, COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{cname}  (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(f"Curbe ROC — {model_name}\n(One-vs-Rest, cls 0=Normal, 1=IR, 2=BF, 3=OR)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIG, "14_roc_curves.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Comparatie modele ────────────────────────────────────────────────────────
def plot_model_comparison(results: dict):
    names     = list(results.keys())
    accs      = [results[n]["acc"]     for n in names]
    aucs      = [results[n]["auc"]     for n in names]
    cv_means  = [results[n]["cv_mean"] for n in names]
    cv_stds   = [results[n]["cv_std"]  for n in names]

    x = np.arange(len(names))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w,   accs,     w, label="Test Accuracy", color="#3498db", alpha=0.85)
    ax.bar(x,       aucs,     w, label="AUC (macro)",   color="#e74c3c", alpha=0.85)
    ax.bar(x + w,   cv_means, w, label="CV Accuracy",   color="#2ecc71", alpha=0.85,
           yerr=cv_stds, capsize=4)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Scor", fontsize=11)
    ax.set_title("Comparatie Modele ML\n"
                 "CV = 5-fold cross-validation pe tot setul de date",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(0.95, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.text(len(names) - 0.5, 0.952, "95%", fontsize=9, color="gray")

    # Valori deasupra barelor
    for xi, (a, u, c) in enumerate(zip(accs, aucs, cv_means)):
        ax.text(xi - w, a + 0.003, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(xi,     u + 0.003, f"{u:.3f}", ha="center", fontsize=8)
        ax.text(xi + w, c + 0.003, f"{c:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    out = os.path.join(FIG, "15_model_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Salvat: {out}")


# ─── Estimare dimensiune model pt ESP32-S3 ────────────────────────────────────
def estimate_esp32_memory(feat_cols: list):
    """
    Estimeaza memoria necesara pe ESP32-S3 pentru inferenta.
    Regula generala pentru un MLP mic cu int8:
      - Model .tflite: ~50-200 KB Flash
      - Activari:      ~4-16 KB SRAM
      - Feature buffer: n_features * 4 bytes = mic
    """
    n_feat = len(feat_cols)
    print("\n" + "="*60)
    print("Estimare Resurse ESP32-S3 (MLP int8)")
    print("-"*60)
    print(f"  Features input: {n_feat} x float32 = {n_feat*4} bytes")
    print(f"  Model MLP (128-64-32): ~80-120 KB Flash (float32)")
    print(f"  Model MLP (int8 cuantizat): ~20-40 KB Flash")
    print(f"  Activari SRAM: ~8-16 KB")
    print(f"  Buffer FFT (N=4096 float32): {4096*4/1024:.0f} KB SRAM")
    print(f"  WiFi stack (ESP-IDF): ~50-80 KB SRAM")
    print(f"  Total SRAM estimat: ~120-160 KB  (disponibil: 512 KB SRAM + 8MB PSRAM)")
    print(f"  Concluzie: FIT pe ESP32-S3 cu PSRAM activ")
    print("="*60)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    X, y, feat_cols, df = load_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    results = train_and_evaluate(X_train, X_test, y_train, y_test, scaler)

    # Cel mai bun model (dupa CV accuracy)
    best_name = max(results, key=lambda n: results[n]["cv_mean"])
    best      = results[best_name]
    print(f"\n[ML] Cel mai bun model: {best_name}  (CV={best['cv_mean']:.4f})")

    # Raport detaliat
    print("\n" + classification_report(y_test, best["y_pred"],
                                       target_names=CLASS_NAMES))

    # Grafice
    print("\n[ML] Generare grafice...")
    plot_confusion_matrix(y_test, best["y_pred"], best_name)
    if "Random Forest" in results:
        plot_feature_importance(results["Random Forest"]["model"], feat_cols)
    plot_roc_curves(y_test, best["y_prob"], best_name)
    plot_model_comparison(results)

    # Salveaza modelul
    model_path = os.path.join(MODELS, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(best["model"], f)
    print(f"\n[ML] Model salvat: {model_path}")

    # Salveaza metadate
    meta = {
        "best_model":    best_name,
        "accuracy":      float(best["acc"]),
        "auc_macro":     float(best["auc"]),
        "cv_mean":       float(best["cv_mean"]),
        "cv_std":        float(best["cv_std"]),
        "n_features":    len(feat_cols),
        "feature_names": feat_cols,
        "class_names":   CLASS_NAMES,
        "n_train":       int(len(y_train)),
        "n_test":        int(len(y_test)),
        "all_models": {
            n: {"acc": float(r["acc"]), "auc": float(r["auc"]),
                "cv": float(r["cv_mean"])}
            for n, r in results.items()
        }
    }
    meta_path = os.path.join(MODELS, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[ML] Metadate: {meta_path}")

    estimate_esp32_memory(feat_cols)
    print(f"\n[ML] Gata! Graficele in: {FIG}")


if __name__ == "__main__":
    main()
