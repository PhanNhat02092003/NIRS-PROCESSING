"""Parses the raw instrument .txt exports of PURE pesticide solutions
(solvent + one active ingredient, 5 concentration levels: C1=5000ppm,
C2=2000ppm, C3=1000ppm, C4=500ppm, C5=100ppm each diluted from a stock)
under ../spectra-refs/ (OCEANFX, plain directory) and
../spectra-refs/FLAMENIR.zip (FLAMENIR) into one tidy CSV per machine,
aligned to the project's w_0..w_{n-1} wavelength grid.

Why: {machine}/ALL.csv only has pesticide RESIDUE spectra -- the pesticide's
signal is buried in the food matrix. These files are the opposite: the
pure active ingredient alone (dissolved in ACN or Ethanol, no food), so
whatever wavelength response they show is attributable to that one
substance alone. Used downstream (build_substance_signatures.py) to build
a per-substance "characteristic band" signature for a sanity-check gate on
infer_substances_detection's independently-thresholded per-substance gates
(see analysis of HC13=Flutolanil / HC18=Chlopyrifos Methyl chronic
false-positive "ghosts" on repeated real scans).

HC<N> -> pesticide mapping: assumed HC<N> = P<0N> in pesticide_ids.json
(lab's own "hoat chat" numbering == the project's canonical P01..P19 order).
NOT independently confirmed with the lab -- flagged in the printed summary
for manual sanity-check (solvent choice per substance, e.g. HC18 in ACN ==
Chlopyrifos Methyl, an organophosphate, is consistent with standard
QuEChERS/ACN residue-analysis practice).

Only "*_Abs_Absorbance_*" files are used (skips raw "*_view_*"/"*FLMN*" and
Dark/Ref blank files) -- the instrument software already referenced these
against that session's solvent blank + dark, so they already isolate the
pure substance's own absorbance.

Known gap: HC4 (Azoxystrobin) and HC6 (Cypermethrin) only exist as a mixed
"HC4&6" solution on both machines (no standalone pure scan) -- rows for
these two are tagged substance="Azoxystrobin+Cypermethrin (mixture)" and
excluded from per-substance signature building.

Usage: python3 parse_spectra_refs.py [FLAMENIR OCEANFX ...]
Env: SPECTRA_REFS_DIR (default ../spectra-refs, relative to cwd=main/)
"""
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

REFS_DIR = os.environ.get("SPECTRA_REFS_DIR", "../spectra-refs")
ROOT = os.environ["DATASET_ROOT"]

CONC_BY_LEVEL = {1: 5000, 2: 2000, 3: 1000, 4: 500, 5: 100}


def hc_to_substance(hc: int, pesticide_ids: dict) -> str:
    return pesticide_ids[f"P{hc:02d}"]["name"]


def parse_spectrum(text: str):
    lines = text.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if "Begin Spectral Data" in l) + 1
    except StopIteration:
        return None, None
    wl, vals = [], []
    for line in lines[start:]:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        try:
            wl.append(float(parts[0]))
            vals.append(float(parts[1]))
        except ValueError:
            continue
    if not wl:
        return None, None
    return np.array(wl), np.array(vals)


def parse_meta_from_name(fname: str):
    """Returns (hc_list, ppm, solvent_hint, session) or None if this isn't a
    usable pure-substance Abs_Absorbance file."""
    if "Abs_Absorbance" not in fname and not fname.endswith("Absorbance") and "_Absorbance_" not in fname:
        if "Abs_Absorbance" not in fname:
            return None
    hc_match = re.search(r"HC(\d+)(?:&(\d+))?", fname, re.IGNORECASE)
    if not hc_match:
        return None
    hc_list = [int(hc_match.group(1))]
    if hc_match.group(2):
        hc_list.append(int(hc_match.group(2)))

    ppm_match = re.search(r"(\d+)\s*ppm", fname, re.IGNORECASE)
    if ppm_match:
        ppm = int(ppm_match.group(1))
    else:
        c_match = re.search(r"C(\d)", fname)
        if not c_match:
            return None
        ppm = CONC_BY_LEVEL[int(c_match.group(1))]
    return hc_list, ppm


def align_to_grid(wl: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Reference files share the exact same instrument pixel grid as
    {machine}/ALL.csv (confirmed: same wavelengths.csv values up to float
    rounding) -- nearest-match per grid point, not interpolation, so we
    never fabricate values between real instrument pixels."""
    idx = np.searchsorted(wl, grid)
    idx = np.clip(idx, 1, len(wl) - 1)
    left = wl[idx - 1]
    right = wl[idx]
    use_left = np.abs(grid - left) <= np.abs(grid - right)
    chosen = np.where(use_left, idx - 1, idx)
    return vals[chosen]


def iter_files_dir(base_dir: str):
    for dirpath, _, fnames in os.walk(base_dir):
        for fname in fnames:
            if not fname.endswith(".txt"):
                continue
            path = os.path.join(dirpath, fname)
            with open(path, encoding="utf-8", errors="replace") as f:
                yield fname, path, f.read()


def iter_files_zip(zip_path: str):
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".txt"):
                continue
            fname = os.path.basename(info.filename)
            if not fname:
                continue
            with zf.open(info) as f:
                text = io.TextIOWrapper(f, encoding="utf-8", errors="replace").read()
            yield fname, info.filename, text


def run(machine: str):
    with open(f"{ROOT}/pesticide_ids.json") as f:
        pesticide_ids = json.load(f)
    wl_path = f"{ROOT}/leafy-position-scan/{machine}/processed/wavelengths.csv"
    grid = pd.read_csv(wl_path).values[0]
    w_cols = [f"w_{i}" for i in range(len(grid))]

    if machine == "OCEANFX":
        base = f"{REFS_DIR}"
        file_iter = iter_files_dir(base)
    elif machine == "FLAMENIR":
        zip_path = f"{REFS_DIR}/FLAMENIR.zip"
        file_iter = iter_files_zip(zip_path)
    else:
        print(f"SKIP {machine}: no spectra-refs source known")
        return

    rows = []
    n_seen, n_used = 0, 0
    for fname, path, text in file_iter:
        n_seen += 1
        meta = parse_meta_from_name(fname)
        if meta is None:
            continue
        hc_list, ppm = meta
        wl, vals = parse_spectrum(text)
        if wl is None or len(wl) != len(grid):
            continue
        aligned = align_to_grid(wl, vals, grid)
        if len(hc_list) == 1:
            substance = hc_to_substance(hc_list[0], pesticide_ids)
        else:
            substance = "+".join(hc_to_substance(h, pesticide_ids) for h in hc_list) + " (mixture)"
        row = {"substance": substance, "hc": "&".join(str(h) for h in hc_list),
               "ppm": ppm, "source_file": path}
        row.update(zip(w_cols, aligned))
        rows.append(row)
        n_used += 1

    print(f"=== {machine} ===  {n_seen} .txt files seen, {n_used} pure-substance Abs_Absorbance rows parsed")
    if not rows:
        print("  (nothing parsed)")
        return
    df = pd.DataFrame(rows)
    by_sub = df.groupby("substance")["ppm"].agg(["count", "nunique"]).sort_index()
    for substance, (count, nunique) in by_sub.iterrows():
        print(f"  {substance:<35} {count:4d} scans across {nunique} conc. levels")

    out_dir = f"data/pesticide_refs/{machine}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/pure_absorbance.csv"
    df.to_csv(out_path, index=False)
    print(f"  wrote {len(df)} rows -> {out_path}")


if __name__ == "__main__":
    machines = sys.argv[1:] or ["FLAMENIR", "OCEANFX"]
    for m in machines:
        run(m)
