"""
CWRU Bearing Dataset Downloader
=================================
Case Western Reserve University Bearing Data Center
Descarca fisierele .mat pentru:
  - Normal baseline
  - Inner Race Fault (IR)
  - Ball Fault (BF)
  - Outer Race Fault (OR)
la 3 severitati de defect: 0.007", 0.014", 0.021"
"""

import os
import requests
import time

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
BASE_URL = "https://engineering.case.edu/sites/default/files"

# ──────────────────────────────────────────────────────────────────────────────
# Catalog fisiere CWRU (12k Drive End, 1HP load = 1750 RPM)
# Format: { "filename": "eticheta" }
# ──────────────────────────────────────────────────────────────────────────────
FILES = {
    # Normal
    "97.mat":  "Normal_0HP",
    "98.mat":  "Normal_1HP",
    "99.mat":  "Normal_2HP",
    "100.mat": "Normal_3HP",

    # Inner Race Fault (fault diameter: 0.007", 0.014", 0.021")
    "105.mat": "IR_007_1HP",
    "106.mat": "IR_007_2HP",
    "107.mat": "IR_007_3HP",
    "108.mat": "IR_007_0HP",
    "169.mat": "IR_014_1HP",
    "170.mat": "IR_014_2HP",
    "171.mat": "IR_014_3HP",
    "172.mat": "IR_014_0HP",
    "209.mat": "IR_021_1HP",
    "210.mat": "IR_021_2HP",
    "211.mat": "IR_021_3HP",
    "212.mat": "IR_021_0HP",

    # Ball Fault
    "118.mat": "BF_007_1HP",
    "119.mat": "BF_007_2HP",
    "120.mat": "BF_007_3HP",
    "121.mat": "BF_007_0HP",
    "185.mat": "BF_014_1HP",
    "186.mat": "BF_014_2HP",
    "187.mat": "BF_014_3HP",
    "188.mat": "BF_014_0HP",
    "222.mat": "BF_021_1HP",
    "223.mat": "BF_021_2HP",
    "224.mat": "BF_021_3HP",
    "225.mat": "BF_021_0HP",

    # Outer Race Fault (@ 6 o'clock position)
    "130.mat": "OR_007_1HP",
    "131.mat": "OR_007_2HP",
    "132.mat": "OR_007_3HP",
    "133.mat": "OR_007_0HP",
    "197.mat": "OR_014_1HP",
    "198.mat": "OR_014_2HP",
    "199.mat": "OR_014_3HP",
    "200.mat": "OR_014_0HP",
    "234.mat": "OR_021_1HP",
    "235.mat": "OR_021_2HP",
    "236.mat": "OR_021_3HP",
    "237.mat": "OR_021_0HP",
}

# Subset minimal pentru demo rapid (Normal + o severitate din fiecare fault)
DEMO_FILES = {
    "97.mat":  "Normal_0HP",
    "98.mat":  "Normal_1HP",
    "99.mat":  "Normal_2HP",
    "105.mat": "IR_007_1HP",
    "169.mat": "IR_014_1HP",
    "209.mat": "IR_021_1HP",
    "118.mat": "BF_007_1HP",
    "185.mat": "BF_014_1HP",
    "222.mat": "BF_021_1HP",
    "130.mat": "OR_007_1HP",
    "197.mat": "OR_014_1HP",
    "234.mat": "OR_021_1HP",
}


def download_file(filename: str, dest_dir: str) -> bool:
    url = f"{BASE_URL}/{filename}"
    dest = os.path.join(dest_dir, filename)

    if os.path.exists(dest):
        print(f"  [SKIP] {filename} exista deja.")
        return True

    print(f"  [DOWN] {filename}  <-  {url}")
    try:
        resp = requests.get(url, timeout=30, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        size_kb = os.path.getsize(dest) / 1024
        print(f"         OK  ({size_kb:.0f} KB)")
        return True
    except Exception as e:
        print(f"         EROARE: {e}")
        return False


def main(demo_only: bool = True):
    os.makedirs(DATA_DIR, exist_ok=True)
    catalog = DEMO_FILES if demo_only else FILES
    print(f"\n{'='*60}")
    print(f"CWRU Download  ({'demo subset' if demo_only else 'complet'}) — {len(catalog)} fisiere")
    print(f"Dest: {os.path.abspath(DATA_DIR)}")
    print(f"{'='*60}\n")

    ok, fail = 0, 0
    for fname, label in catalog.items():
        success = download_file(fname, DATA_DIR)
        if success:
            ok += 1
        else:
            fail += 1
        time.sleep(0.3)   # politicos cu serverul

    print(f"\nRezultat: {ok} OK, {fail} ERORI")

    # Salveaza un catalog local
    catalog_path = os.path.join(DATA_DIR, "catalog.txt")
    with open(catalog_path, "w") as f:
        for fname, label in catalog.items():
            dest = os.path.join(DATA_DIR, fname)
            status = "OK" if os.path.exists(dest) else "LIPSA"
            f.write(f"{status}\t{fname}\t{label}\n")
    print(f"Catalog salvat in {catalog_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="Descarca setul complet (nu doar demo)")
    args = parser.parse_args()
    main(demo_only=not args.full)
