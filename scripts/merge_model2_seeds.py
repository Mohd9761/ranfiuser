"""Merge Model 2 runs done one seed per process into results/model2.json.

  .venv/bin/python scripts/merge_model2_seeds.py results/model2_seed0.json results/model2_seed1.json ...
        [--out results/model2.json]

Running all seeds in one process was killed twice by macOS for memory (the second
seed's twin process started while the first seed's data was still held), so each
seed now runs in its own invocation (`run_model2.py --seeds N --out ...`) and this
script rebuilds the combined file. The first input keeps its day-by-day detail,
traces and poisoning scenario — the simulator page reads those keys — and every
input contributes to per_seed and summary_over_seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_model2 import clean, summarise   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "results" / "model2.json"))
    ap.add_argument("--transport-from", default=None,
                    help="a seed file run with --twin process whose Sync/Feedback transport figures to report "
                         "when none of the merged seeds ran the twin as a separate process")
    args = ap.parse_args()

    docs = [json.loads(Path(p).read_text()) for p in args.inputs]
    seed_runs, twin_mode = [], {}
    for doc in docs:
        # a single-seed file stores its seed's detail at the top level
        seed = doc["per_seed"][0]["seed"]
        twin_mode[seed] = doc["protocol"].get("twin", "process")
        seed_runs.append({"seed": seed, "initial": doc["initial"],
                          "pooled_after_feedback": doc["pooled_after_feedback"],
                          "pooled_all_online_days": doc["pooled_all_online_days"],
                          "twin_log": doc["twin_log"]})
    seeds = [r["seed"] for r in seed_runs]
    if len(set(seeds)) != len(seeds):
        sys.exit(f"duplicate seeds in inputs: {seeds}")

    out = dict(docs[0])
    out["protocol"] = dict(docs[0]["protocol"], seeds=seeds)
    out["per_seed"] = [{k: r[k] for k in ("seed", "initial", "pooled_after_feedback", "pooled_all_online_days")}
                       for r in seed_runs]
    out["summary_over_seeds"] = summarise(seed_runs)
    # Sync/Feedback transport figures are only meaningful where the twin really was a
    # separate process; detection metrics use every seed.
    proc_runs = [r for r in seed_runs if twin_mode[r["seed"]] == "process"]
    source = [f"seed {r['seed']}" for r in proc_runs]
    if not proc_runs and args.transport_from:
        ref = json.loads(Path(args.transport_from).read_text())
        if ref["protocol"].get("twin") == "process":
            proc_runs = [{"seed": ref["per_seed"][0]["seed"], "twin_log": ref["twin_log"],
                          "pooled_after_feedback": ref["pooled_after_feedback"],
                          "pooled_all_online_days": ref["pooled_all_online_days"]}]
            source = [f"{args.transport_from} (seed {ref['per_seed'][0]['seed']}, process mode)"]
    transport = summarise(proc_runs).get("sync_feedback_metrics") if proc_runs else None
    out["summary_over_seeds"]["sync_feedback_metrics"] = transport
    out["summary_over_seeds"]["sync_feedback_metrics_from_seeds"] = source
    out["protocol"]["twin_mode_per_seed"] = twin_mode
    out["seconds"] = round(sum(d.get("seconds", 0) for d in docs), 1)
    out["merged_from"] = [str(p) for p in args.inputs]
    Path(args.out).write_text(json.dumps(clean(out), indent=1, allow_nan=False))
    s = out["summary_over_seeds"]["pooled_after_feedback"]
    print(f"merged seeds {seeds} -> {args.out}")
    for m in ("model1", "model1_no_d", "model2"):
        f1 = s[m]["f1"]
        print(f"  {m:12s} F1 {f1['mean']:.3f} ± {f1['std']:.3f}  false alerts {s[m]['false_alerts']['mean']:.1f}")


if __name__ == "__main__":
    main()
