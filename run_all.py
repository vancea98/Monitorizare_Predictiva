"""
Pipeline complet — Monitorizare Predictiva IIoT
================================================
Ruleaza secvential:
  1. Download CWRU dataset
  2. EDA + vizualizare domeniu timp
  3. FFT + Spectrograma
  4. Extragere features
  5. Antrenare ML + export

Utilizare:
  python run_all.py              # ruleaza tot
  python run_all.py --skip-dl   # sari peste download (date deja prezente)
"""

import subprocess
import sys
import os
import argparse
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, "src")

STEPS = [
    ("download_cwru",    "1. Download CWRU Dataset"),
    ("eda",              "2. EDA — Vizualizare domeniu timp"),
    ("fft_analysis",     "3. FFT + Spectrograma"),
    ("feature_extraction","4. Extragere Features"),
    ("ml_train",         "5. Antrenare ML + Export"),
]


def run_step(script_name: str, title: str):
    script = os.path.join(SRC, f"{script_name}.py")
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")
    t0 = time.time()
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[EROARE] Step '{title}' a esuat cu codul {result.returncode}")
        sys.exit(result.returncode)
    print(f"\n  Durata: {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-dl", action="store_true",
                        help="Sari peste download (datele sunt deja prezente)")
    parser.add_argument("--only", type=str, default=None,
                        help="Ruleaza doar un step (ex: fft_analysis)")
    args = parser.parse_args()

    steps = STEPS
    if args.skip_dl:
        steps = [(s, t) for s, t in steps if s != "download_cwru"]
    if args.only:
        steps = [(s, t) for s, t in steps if s == args.only]
        if not steps:
            print(f"[EROARE] Step '{args.only}' negasit. Optiuni: {[s for s,_ in STEPS]}")
            sys.exit(1)

    t_total = time.time()
    for script_name, title in steps:
        run_step(script_name, title)

    print(f"\n{'='*65}")
    print(f"  Pipeline complet! Timp total: {time.time()-t_total:.1f}s")
    print(f"  Grafice: {os.path.join(ROOT, 'outputs', 'figures')}")
    print(f"  Modele:  {os.path.join(ROOT, 'models')}")
    print(f"  Date:    {os.path.join(ROOT, 'data', 'processed')}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
