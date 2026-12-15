"""Convert RanSMAP storage-access traces into the dissertation's 1-second window schema.

  .venv/bin/python scripts/build_ransmap_windows.py [--root ../benchmark_datasets/ransmap/dataset]
        [--out ../benchmark_datasets/ransmap_windows] [--subsets original mix variants extra] [--jobs 8]

RanSMAP (Hirano & Kobayashi, Computers & Security 2024; CC BY-ND 4.0) records storage
access captured by a thin hypervisor: for every read, time + LBA + size; for every
write, time + LBA + size + normalised write entropy in [0, 1]. There are no files,
paths, processes or users, so only the storage part of the 18 behavioural features
can be computed. The others are set to 0 and listed as unavailable in metadata.json.

A run is one application executed on one machine configuration for ~190 s. Every
window of a ransomware run is labelled ransomware (the dataset's own labelling); in
`mix`, benign applications and ransomware run at the same time and the run is
labelled ransomware. host_id is the run, so temporal sequences never cross runs.

The derived windows stay inside the project: CC BY-ND forbids redistributing
modified versions of the data.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from dtsim.schema import FEATURE_COLUMNS, HIGH_ENTROPY_THRESHOLD, LABEL_BENIGN, LABEL_RANSOMWARE

RANSOMWARE = {"Conti", "Darkside", "LockBit", "REvil", "Ryuk", "WannaCry"}
AVAILABLE = ["ops_per_s", "n_events", "read_ratio", "write_ratio", "read_write_ratio",
             "bytes_written_per_s", "mean_write_entropy", "frac_high_entropy_writes", "entropy_delta"]
UNAVAILABLE = [c for c in FEATURE_COLUMNS
               if c not in AVAILABLE + ["window_start_ns", "window_end_ns", "host_id", "role", "label", "family"]]
NS = 1_000_000_000


def family_of(app: str) -> str:
    """'Conti' -> 'Conti'; 'Conti_05' (variants) -> 'Conti_05'; 'Zip_Conti' (mix) -> 'Conti'; benign -> ''."""
    parts = app.split("_")
    if parts[0] in RANSOMWARE:
        return app
    fam = [p for p in parts if p in RANSOMWARE]
    return fam[0] if fam else ""


def load(run: str, name: str, usecols, names):
    csv = os.path.join(run, name + ".csv")
    zp = os.path.join(run, name + ".zip")
    kw = dict(header=None, usecols=usecols, names=None, skipinitialspace=True)
    try:
        if os.path.exists(csv):
            df = pd.read_csv(csv, **kw)
        elif os.path.exists(zp):
            with zipfile.ZipFile(zp) as zf:
                df = pd.read_csv(zf.open(zf.namelist()[0]), **kw)
        else:                     # a few upstream runs ship without this trace
            return pd.DataFrame(columns=names)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=names)
    df.columns = names
    return df


def run_windows(run: str) -> pd.DataFrame:
    subset, cpu, ram, app, name = run.split(os.sep)[-5:]
    w = load(run, "ata_write", [0, 1, 3, 4], ["sec", "ns", "size", "ent"])
    r = load(run, "ata_read", [0, 1, 3], ["sec", "ns", "size"])
    tw = w["sec"].to_numpy(np.int64) * NS + w["ns"].to_numpy(np.int64)
    tr = r["sec"].to_numpy(np.int64) * NS + r["ns"].to_numpy(np.int64)
    if not len(tw) and not len(tr):
        return pd.DataFrame()
    t0 = min(tw.min() if len(tw) else np.iinfo(np.int64).max, tr.min() if len(tr) else np.iinfo(np.int64).max)
    iw, ir = (tw - t0) // NS, (tr - t0) // NS
    n = int(max(iw.max() if len(iw) else 0, ir.max() if len(ir) else 0)) + 1
    writes = np.bincount(iw, minlength=n).astype(float)
    reads = np.bincount(ir, minlength=n).astype(float)
    ent_bits = np.clip(w["ent"].to_numpy(float), 0.0, 1.0) * 8.0      # normalised -> bits/byte
    bytes_w = np.bincount(iw, weights=w["size"].to_numpy(float), minlength=n)
    ent_sum = np.bincount(iw, weights=ent_bits, minlength=n)
    hi = np.bincount(iw, weights=(ent_bits > HIGH_ENTROPY_THRESHOLD).astype(float), minlength=n)
    keep = (reads + writes) > 0
    k = np.where(keep)[0]
    tot = reads[k] + writes[k]
    wr = writes[k]
    mean_ent = np.divide(ent_sum[k], wr, out=np.zeros_like(wr), where=wr > 0)
    fam = family_of(app)
    df = pd.DataFrame({
        "window_start_ns": t0 + k.astype(np.int64) * NS,
        "window_end_ns": t0 + (k.astype(np.int64) + 1) * NS,
        "host_id": f"{subset}/{cpu}/{ram}/{name}",
        "role": app,
        "ops_per_s": tot, "n_events": tot.astype(int),
        "read_ratio": reads[k] / tot, "write_ratio": wr / tot,
        "read_write_ratio": np.where(wr > 0, reads[k] / np.maximum(wr, 1), reads[k]),
        "bytes_written_per_s": bytes_w[k],
        "mean_write_entropy": mean_ent,
        "frac_high_entropy_writes": np.divide(hi[k], wr, out=np.zeros_like(wr), where=wr > 0),
        "entropy_delta": np.maximum(0.0, mean_ent - 4.5),
        "label": LABEL_RANSOMWARE if fam else LABEL_BENIGN,
        "family": fam,
    })
    for c in UNAVAILABLE:
        df[c] = 0.0
    df = df[FEATURE_COLUMNS]
    df["subset"], df["config"], df["app"], df["run"] = subset, f"{cpu}/{ram}", app, name
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT.parent / "benchmark_datasets" / "ransmap" / "dataset"))
    ap.add_argument("--out", default=str(ROOT.parent / "benchmark_datasets" / "ransmap_windows"))
    ap.add_argument("--subsets", nargs="+", default=["original", "mix", "variants", "extra"])
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"source": "RanSMAP (Hirano & Kobayashi, Computers & Security 2024, doi:10.1016/j.cose.2024.104202); "
                      "cite also IEEE CSR 2022 doi:10.1109/CSR54599.2022.9850340. CC BY-ND 4.0 — do not redistribute.",
            "window_s": 1, "available_features": AVAILABLE, "unavailable_features_set_to_zero": UNAVAILABLE,
            "entropy": "RanSMAP entropy is normalised to [0,1]; multiplied by 8 to bits/byte",
            "label": "run-level: every window of a ransomware (or mix) run is ransomware", "subsets": {}}
    frames = []
    for subset in args.subsets:
        runs = sorted(p for p in glob.glob(os.path.join(args.root, subset, "*", "*", "*", "*")) if os.path.isdir(p))
        ts = time.time()
        with Pool(args.jobs) as pool:
            parts = [df for df in pool.imap_unordered(run_windows, runs, chunksize=4) if len(df)]
        dfs = pd.concat(parts, ignore_index=True)
        frames.append(dfs)
        meta["subsets"][subset] = {"runs": len(runs), "windows": int(len(dfs)),
                                   "ransomware_windows": int((dfs["label"] == LABEL_RANSOMWARE).sum()),
                                   "apps": sorted(dfs["app"].unique().tolist())}
        print(f"[{subset}] {len(runs)} runs -> {len(dfs):,} windows "
              f"({meta['subsets'][subset]['ransomware_windows']:,} ransomware) in {time.time() - ts:.0f}s", flush=True)
    allw = pd.concat(frames, ignore_index=True)
    allw.to_parquet(out / "windows_1s.parquet", index=False, compression="zstd")
    meta["seconds"] = round(time.time() - t0, 1)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {len(allw):,} windows -> {out}/windows_1s.parquet in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
