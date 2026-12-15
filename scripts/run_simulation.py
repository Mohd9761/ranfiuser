"""End-to-end emulator-track dataset generation.

  python scripts/run_simulation.py [--days 1] [--out dataset] [--windows 1 5]

Produces labeled atomic events + windowed features (CSV+Parquet) + a full
statistical validation report. Runs anywhere (no VM, no malware).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from dtsim.orchestrator import generate_dataset, load_configs
from dtsim.features import window_features
from dtsim.validation import validate
from dtsim.export import export_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1, help="number of simulated days")
    ap.add_argument("--out", default="dataset", help="output directory")
    ap.add_argument("--windows", type=float, nargs="+", default=[1.0, 5.0],
                    help="window sizes in seconds")
    ap.add_argument("--config", default=str(ROOT / "config"))
    args = ap.parse_args()

    config_dir = Path(args.config)
    outdir = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)

    t0 = time.time()
    frames = []
    DAY_NS = 24 * 3600 * int(1e9)
    for day in range(args.days):
        print(f"[gen] day {day+1}/{args.days} ...", flush=True)
        df = generate_dataset(config_dir, day=day)
        # Offset each day onto its own calendar day, otherwise every day restarts
        # at t=0 and the temporal train/test split would interleave days.
        df["ts_ns"] = df["ts_ns"] + day * DAY_NS
        df["day"] = day
        frames.append(df)
    events = pd.concat(frames, ignore_index=True)
    events = events.sort_values(["ts_ns", "host_id"]).reset_index(drop=True)
    print(f"[gen] {len(events):,} atomic events in {time.time()-t0:.1f}s")

    windows = {}
    for w in args.windows:
        label = f"{int(w)}s" if float(w).is_integer() else f"{w}s"
        print(f"[feat] windowing at {w}s ...", flush=True)
        windows[label] = window_features(events, window_s=w)
        print(f"[feat] windows_{label}: {len(windows[label]):,} rows")

    hosts_cfg, rans_cfg = load_configs(config_dir)
    config_snapshot = {
        "seed": hosts_cfg["seed"], "days": args.days,
        "duration_hours": hosts_cfg["duration_hours"],
        "n_hosts": len(hosts_cfg["hosts"]),
        "injections": rans_cfg["injections"],
        "window_sizes_s": args.windows,
    }

    print("[export] writing CSV + Parquet ...", flush=True)
    meta = export_dataset(events, windows, outdir, config_snapshot)

    print("[validate] statistical validation ...", flush=True)
    primary = windows[list(windows)[0]]
    vstats = validate(events, primary, outdir / "validation")

    print(f"\nDONE in {time.time()-t0:.1f}s -> {outdir}")
    print(f"  events: {meta['n_events']:,} | windows: {meta['windows']}")
    if "entropy_ks_D" in vstats:
        print(f"  entropy separability KS D = {vstats['entropy_ks_D']:.3f}")
    if "top_auc_features" in vstats:
        top = vstats["top_auc_features"][:3]
        print("  top discriminative features (AUC): " + ", ".join(f"{t['feature']}({t['auc']:.2f})" for t in top))


if __name__ == "__main__":
    main()
