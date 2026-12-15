"""Model 1 on the public benchmark RanSMAP (storage-access features only).

  .venv/bin/python scripts/run_benchmark_ransmap.py [--windows ../benchmark_datasets/ransmap_windows/windows_1s.parquet]
        -> results/benchmark_ransmap.json

Windows come from scripts/build_ransmap_windows.py. Only 9 of the 18 behavioural
features exist in RanSMAP (no files, processes or users); the rest are zero, so this
benchmarks the storage/entropy part of the model, not user behaviour. There are no
users either, so the deviation d uses the population baseline of benign training runs.

Protocol on `original` (12 applications x 12 machine configurations x 10 runs):
within each application and configuration, runs in time order 1-6 train, 7-8
calibration, 9-10 test. The detector is trained once; its alert thresholds are then
calibrated under each false-alarm budget in BUDGETS and the model is applied
unchanged to
  mix       benign applications and ransomware running at the same time
  variants  seven Conti variants never seen in training
  extra     other CPUs / memory (hardware generalisation)

Why two budgets: RanSMAP's benign applications include real encryption, compression
and secure-deletion tools (AESCrypt, Zip, SDelete), which write like ransomware. The
0.01 % budget used on the dissertation's dataset pushes every threshold above most
ransomware here, so a 1 % budget is reported as well. Run-level results (ransomware
runs detected, benign runs with any alert) are reported next to window-level ones,
since RanSMAP labels whole runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

np.seterr(all="ignore")

from dtsim.dt_system import alert_metrics, HybridDetector
from dtsim.experiments import per_family_report
from dtsim.schema import FEATURE_COLUMNS, LABEL_RANSOMWARE
from run_model1 import Model1, compare_references, ratio_scenarios, s_vs_d, summary, clean, log

BUDGETS = {"fpr_0.01pct": 1e-4, "fpr_1pct": 1e-2}


def split_runs(o: pd.DataFrame):
    runs = o[["host_id", "config", "role", "run"]].drop_duplicates()     # role = application
    runs["rank"] = runs.sort_values("run").groupby(["config", "role"]).cumcount()
    rank = dict(zip(runs["host_id"], runs["rank"]))
    r = o["host_id"].map(rank)
    return o[r < 6], o[(r >= 6) & (r < 8)], o[r >= 8]


def run_level(res):
    """Per application: runs, runs with at least one alert, and for ransomware the
    window recall; benign runs with an alert are run-level false positives."""
    w, alert, y = res["w"], res["alert"], res["y"]
    out, ben_runs, ben_alert, mal_runs, mal_hit = {}, 0, 0, 0, 0
    for app, idx in w.groupby("role").indices.items():
        runs = w["host_id"].values[idx]
        n_runs, hit = len(set(runs)), len(set(runs[alert[idx]]))
        entry = {"runs": n_runs, "runs_with_alert": hit}
        if y[idx].any():
            entry["window_recall"] = float(alert[idx][y[idx] == 1].mean())
            mal_runs += n_runs; mal_hit += hit
        else:
            entry["alert_windows"] = int(alert[idx].sum())
            ben_runs += n_runs; ben_alert += hit
        out[app] = entry
    return {"by_app": out,
            "ransomware_runs_detected": f"{mal_hit}/{mal_runs}",
            "ransomware_run_detection_rate": mal_hit / mal_runs if mal_runs else None,
            "benign_runs_with_alert": f"{ben_alert}/{ben_runs}",
            "benign_run_false_positive_rate": ben_alert / ben_runs if ben_runs else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", default=str(ROOT.parent / "benchmark_datasets" / "ransmap_windows" / "windows_1s.parquet"))
    ap.add_argument("--out", default=str(ROOT / "results" / "benchmark_ransmap.json"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--skip-cnn-svm", action="store_true")
    args = ap.parse_args()
    HybridDetector.__init__.__defaults__ = (0, args.epochs)
    t0 = time.time()

    allw = pd.read_parquet(args.windows)
    meta = json.loads((Path(args.windows).parent / "metadata.json").read_text())
    base = allw[FEATURE_COLUMNS + ["config", "run"]]
    drop = lambda x: x.drop(columns=["config", "run"])
    orig = base[allw["subset"] == "original"]
    tr, va, te = split_runs(orig)
    log(f"original: train {len(tr):,} / calibration {len(va):,} / test {len(te):,} windows; "
        f"ransomware share {(orig['label'] == LABEL_RANSOMWARE).mean():.2f}")
    out = {"dataset": {"name": "RanSMAP", "citation": meta["source"],
                       "available_features": meta["available_features"],
                       "unavailable_features_set_to_zero": meta["unavailable_features_set_to_zero"],
                       "subsets": meta["subsets"]},
           "protocol": {"split": "per application and configuration, runs 1-6 train, 7-8 calibration, 9-10 test",
                        "budgets": BUDGETS, "epochs": args.epochs, "seed": 0,
                        "deviation_d": "population baseline of benign training runs (RanSMAP has no users)"}}

    m1 = Model1(drop(tr), drop(va), max_fpr=min(BUDGETS.values()))
    out["model1"] = {"train_sequences": m1.train_sequences, "seconds": m1.seconds}
    log(f"Model 1 trained on {m1.train_sequences:,} sequences in {m1.seconds:.0f}s")

    for bname, budget in BUDGETS.items():
        cal = m1.recalibrate(drop(va), budget)
        log(f"--- budget {bname}: th_s={cal['th_s']:.4f} th_d={cal['th_d']} "
            f"(calibration F1 {cal['f1']:.3f}, FPR {cal['fpr']:.5f}, within budget {cal['within_budget']})")
        r = m1.run(drop(te))
        rows, ratio_inputs = compare_references(m1, r, drop(tr), drop(va),
                                                skip_cnn_svm=args.skip_cnn_svm, max_fpr=budget)
        res = {"calibration": cal,
               "test_original": {
                   "comparison": {k: dict(summary(v), window_level=v.get("window_level")) for k, v in rows.items()},
                   "run_level_model1": run_level(r),
                   "per_family_model1": per_family_report(r["w"], r["y"], r["alert"].astype(int), r["s"]),
                   "s_vs_d": s_vs_d(r, cal),
                   "accuracy_scenarios": {k: ratio_scenarios(r["y"], p, s) for k, (p, s) in ratio_inputs.items()},
               }}
        mm, rl = rows["Model 1 (s or d, alert after k)"], res["test_original"]["run_level_model1"]
        log(f"original test: F1={mm['f1']:.3f} recall={mm['recall']:.3f} | ransomware runs "
            f"{rl['ransomware_runs_detected']} | benign runs with alert {rl['benign_runs_with_alert']} "
            f"| median {mm['median_seconds_to_alert']}s")
        for subset in ("mix", "variants", "extra"):
            part = base[allw["subset"] == subset]
            if not len(part):
                continue
            rs = m1.run(drop(part))
            met = alert_metrics(rs["w"], rs["y"], rs["s"], rs["alert"])
            res[f"test_{subset}"] = dict(summary(met), run_level=run_level(rs))
            rl = res[f"test_{subset}"]["run_level"]
            log(f"{subset:8s}: F1={met['f1']:.3f} recall={met['recall']:.3f} | ransomware runs "
                f"{rl['ransomware_runs_detected']} | benign runs with alert {rl['benign_runs_with_alert']}")
        out[bname] = res
        _save(out, args.out, t0)

    _save(out, args.out, t0)
    log(f"done in {time.time() - t0:.0f}s -> {args.out}")


def _save(out, path, t0):
    out["seconds"] = round(time.time() - t0, 1)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(out), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
