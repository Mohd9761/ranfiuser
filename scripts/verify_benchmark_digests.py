"""Post-hoc Sync consistency for results/model2_benchmark.json.

The run stored digests over FEATURE_COLUMNS, which include label/family. The twin receives no
labels, so those two digests differ by construction. This script
reproduces both stored digests from the data and compares the telemetry columns alone.
Output: results/model2_benchmark_consistency.json.  Run from simulator/ with .venv/bin/python.
"""
import sys, json, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from dtsim.schema import FEATURE_COLUMNS, LABEL_BENIGN
from dtsim.dt_system import ordered
import run_model2_benchmark as rb
allw = pd.read_parquet("../benchmark_datasets/ransmap_windows/windows_1s.parquet")
keep = [c for c in dict.fromkeys(FEATURE_COLUMNS + ["host_id","role","label","family","window_start_ns","window_end_ns",rb.UNIT,"run"]) if c in allw.columns]
base = allw[keep]; orig = base[allw["subset"]=="original"]
tr, ca, te = rb.split_runs(orig)
periods = [te] + [base[allw["subset"]==s] for s in ("mix","variants","extra")]
H = lambda w, cols: int(pd.util.hash_pandas_object(w[cols].round(6), index=False).sum() % (1 << 62))
log = json.load(open("results/model2_benchmark.json"))["twin_log"]
rows = []
tele = [c for c in FEATURE_COLUMNS if c not in ("label","family")]
for i, e in enumerate(log):
    w = ordered(periods[i])
    phys = H(w, FEATURE_COLUMNS)
    twin = H(ordered(w.drop(columns=["label","family"]).assign(label=LABEL_BENIGN, family="")), FEATURE_COLUMNS)
    c = e["consistency"]
    rows.append({"after_period": e["after_period"], "physical_digest_reproduced": phys == c["physical_window_digest"],
                 "twin_digest_reproduced": twin == c["twin_window_digest"],
                 "telemetry_digests_match": H(w, tele) == H(ordered(w.drop(columns=["label", "family"])), tele)})
    print(rows[-1])
json.dump({"exchanges": rows, "all_telemetry_match": all(r["telemetry_digests_match"] and r["physical_digest_reproduced"]
           and r["twin_digest_reproduced"] for r in rows)}, open("results/model2_benchmark_consistency.json", "w"), indent=1)
