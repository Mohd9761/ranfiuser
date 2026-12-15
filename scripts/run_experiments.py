"""Run the full DT-AI IDS evaluation protocol and write results.json.

  .venv\Scripts\python.exe scripts/run_experiments.py [--window 1s]

Protocol:
  1. Chronological day-boundary split (no leakage between adjacent windows)
  2. Baselines + the supervisor's CNN+SVM reference + the proposed hybrid
  3. TWIN ABLATION: proposed detector with and without the per-user digital-twin
     deviation features -- this is what isolates the twin's contribution
  4. Per-family recall breakdown + benign false-positive rate
  5. Leave-one-family-out (ZERO-DAY), run with the PROPOSED detector, with the
     benign test pool held out of training (no benign-side leakage)
  6. Leave-one-USER-out: generalisation to a user whose baseline was never seen
  7. Episode-level early detection
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Spurious OpenBLAS "divide by zero in matmul" warnings on finite, bounded input.
np.seterr(all="ignore")

from dtsim.experiments import (prepare_matrix, with_twin, fit_twin, build_models,
                               evaluate, decision_scores, temporal_split,
                               per_family_report, early_detection,
                               calibrate_threshold, NUMERIC_FEATURES, has_torch)
from dtsim.schema import LABEL_RANSOMWARE
from dtsim.twin import TWIN_FEATURE_NAMES
from dtsim.deep_models import TORCH, make_sequences, fit_cnn_svm, fit_proposed_hybrid

SEQ_LEN = 8       # windows of temporal context for the proposed model
NEG_PER_POS = 20  # benign:malicious ratio when subsampling for deep training


def load_windows(win: str = "1s") -> pd.DataFrame:
    p = ROOT / "dataset" / f"windows_{win}.parquet"
    if not p.exists():
        sys.exit(f"missing {p} — run scripts/run_simulation.py first")
    return pd.read_parquet(p)


def fit_predict(model, Xtr, ytr, Xte, Xva=None, yva=None, objective="f1"):
    """Fit, then choose the operating point on VALIDATION (never on test)."""
    model.fit(Xtr, ytr)
    s_te = decision_scores(model, Xte)
    if Xva is None or yva is None:
        return model.predict(Xte), s_te, {"threshold": None, "note": "model default"}
    s_va = decision_scores(model, Xva)
    thr, diag = calibrate_threshold(yva, s_va, objective=objective)
    diag["threshold"] = thr
    return (s_te >= thr).astype(int), s_te, diag


def subsample_idx(y, neg_per_pos=NEG_PER_POS, seed=0, floor=20000):
    """Keep every positive, sample the benign majority (deep training only)."""
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    n_neg = min(len(neg), max(neg_per_pos * len(pos), floor))
    return np.sort(np.concatenate([pos, rng.choice(neg, n_neg, replace=False)]))


def run_proposed(tr, te, twin, seed=0, va=None):
    """Fit the proposed detector on `tr`, score `te`.

    When `va` is given the decision threshold is calibrated on that validation
    split rather than left at an arbitrary 0.5. Returns
    (pred, score, y_test_seq, test_idx, calibration).
    """
    Xtr, ytr = with_twin(twin, tr)
    Xte, yte = with_twin(twin, te)
    Xtr_s, ytr_s, itr = make_sequences(Xtr, ytr, tr["host_id"].values,
                                       tr["window_start_ns"].values, SEQ_LEN)
    Xte_s, yte_s, ite = make_sequences(Xte, yte, te["host_id"].values,
                                       te["window_start_ns"].values, SEQ_LEN)
    if ytr_s.sum() < 5 or yte_s.sum() < 3:
        return None
    sel = subsample_idx(ytr_s, seed=seed)

    if va is not None and len(va):
        # score validation and test in one fit, then pick the cut on validation
        Xva, yva = with_twin(twin, va)
        Xva_s, yva_s, iva = make_sequences(Xva, yva, va["host_id"].values,
                                           va["window_start_ns"].values, SEQ_LEN)
        n_va = len(Xva_s)
        if n_va and yva_s.sum() >= 3:
            X_join = np.concatenate([Xva_s, Xte_s])
            F_join = np.concatenate([Xva[iva], Xte[ite]])
            _, s_join, _ = fit_proposed_hybrid(
                Xtr_s[sel], ytr_s[sel], X_join, Xtr[itr[sel]], F_join, seed=seed)
            s_va, s_te = s_join[:n_va], s_join[n_va:]
            thr, cal = calibrate_threshold(yva_s, s_va, objective="f1")
            cal["threshold"] = thr
            return (s_te >= thr).astype(int), s_te, yte_s, ite, cal

    pred, score, _ = fit_proposed_hybrid(
        Xtr_s[sel], ytr_s[sel], Xte_s, Xtr[itr[sel]], Xte[ite], seed=seed)
    return pred, score, yte_s, ite, {"threshold": 0.5, "note": "model default"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="1s")
    ap.add_argument("--out", default="results")
    ap.add_argument("--skip-slow", action="store_true",
                    help="skip CNN+SVM and the per-fold deep runs (fast iteration)")
    args = ap.parse_args()
    outdir = ROOT / args.out
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    w = load_windows(args.window)
    fams = sorted(set(w[w.family != ""].family))
    print(f"[data] {len(w):,} windows | ransomware {int((w.label==LABEL_RANSOMWARE).sum()):,} "
          f"({100*(w.label==LABEL_RANSOMWARE).mean():.2f}%) | families {fams}")

    results = {"dataset": {
        "windows": int(len(w)),
        "ransomware_windows": int((w.label == LABEL_RANSOMWARE).sum()),
        "imbalance_ratio": float((w.label != LABEL_RANSOMWARE).sum() /
                                 max((w.label == LABEL_RANSOMWARE).sum(), 1)),
        "families": fams,
        "n_behavioural_features": len(NUMERIC_FEATURES),
        "n_twin_features": len(TWIN_FEATURE_NAMES),
        "window_size": args.window,
        "hosts": int(w["host_id"].nunique()),
        "torch_available": has_torch(),
    }}

    # ---------------- 1) chronological split -------------------------------
    tr, va, te = temporal_split(w)
    print(f"[split] train={len(tr):,}({int((tr.label==LABEL_RANSOMWARE).sum())} mal) "
          f"val={len(va):,} test={len(te):,}({int((te.label==LABEL_RANSOMWARE).sum())} mal)")
    results["split"] = {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)),
                        "train_mal": int((tr.label == LABEL_RANSOMWARE).sum()),
                        "test_mal": int((te.label == LABEL_RANSOMWARE).sum())}

    # ---------------- 2) the digital twin ----------------------------------
    twin = fit_twin(tr)
    print(f"[twin] baselines fitted for {len(twin.baselines)} users "
          f"(+ population fallback); {len(TWIN_FEATURE_NAMES)} deviation features")
    results["twin"] = {"n_user_baselines": len(twin.baselines),
                       "features": TWIN_FEATURE_NAMES,
                       "note": "fitted on training-partition benign windows only"}

    Xtr, ytr = with_twin(twin, tr)
    Xva, yva = with_twin(twin, va)
    Xte, yte = with_twin(twin, te)

    # ---------------- 3) tabular baselines ---------------------------------
    main_rows, roc_data = {}, {}
    for name, m in build_models().items():
        if args.skip_slow and "SVM" in name:
            continue
        t = time.time()
        pred, score, cal = fit_predict(m, Xtr, ytr, Xte, Xva, yva)
        met = evaluate(yte, pred, score); met["fit_seconds"] = round(time.time() - t, 2)
        met["calibration"] = cal
        main_rows[name] = met; roc_data[name] = score
        print(f"  {name:26s} F1={met['f1']:.3f} PR-AUC={met.get('pr_auc',0):.3f} "
              f"recall={met['recall']:.3f} FPR={met['fpr']:.5f}")

    # supervisor's reference architecture
    if TORCH and not args.skip_slow:
        t = time.time()
        p_cs, s_cs, info_cs = fit_cnn_svm(Xtr, ytr, Xte, seed=0)
        met = evaluate(yte, p_cs, s_cs); met["fit_seconds"] = round(time.time() - t, 2)
        met["info"] = info_cs
        main_rows["CNN+SVM (reference baseline)"] = met
        print(f"  {'CNN+SVM (reference)':26s} F1={met['f1']:.3f} PR-AUC={met.get('pr_auc',0):.3f} "
              f"recall={met['recall']:.3f} FPR={met['fpr']:.5f}")

    # ---------------- 4) proposed detector + TWIN ABLATION -----------------
    proposed = None
    if TORCH:
        for label, tw in (("PROPOSED CNN-BiLSTM-Attn + GB", twin),
                          ("PROPOSED without twin (ablation)", None)):
            t = time.time()
            r = run_proposed(tr, te, tw, seed=0, va=va)
            if r is None:
                continue
            pred, score, y_seq, idx, cal = r
            met = evaluate(y_seq, pred, score); met["fit_seconds"] = round(time.time() - t, 2)
            met["info"] = {"seq_len": SEQ_LEN, "twin_features": tw is not None}
            met["calibration"] = cal
            main_rows[label] = met
            print(f"  {label[:26]:26s} F1={met['f1']:.3f} PR-AUC={met.get('pr_auc',0):.3f} "
                  f"recall={met['recall']:.3f} FPR={met['fpr']:.5f}")
            if tw is not None:
                proposed = (pred, score, y_seq, idx)

    results["temporal_split_results"] = main_rows
    best = max(main_rows, key=lambda k: main_rows[k].get("pr_auc", 0))
    results["best_model"] = best
    print(f"[best by PR-AUC] {best}")

    # ---------------- 5) per-family + early detection ----------------------
    if proposed is not None:
        pred, score, y_eval, idx = proposed
        te_eval = te.iloc[idx]
        results["per_family_model"] = "PROPOSED CNN-BiLSTM-Attn + GB"
    else:
        bm = build_models()[best if best in build_models() else "RandomForest"]
        pred, score, _ = fit_predict(bm, Xtr, ytr, Xte, Xva, yva)
        te_eval, y_eval = te, yte
        results["per_family_model"] = best

    results["per_family"] = per_family_report(te_eval, y_eval, pred, score)
    print("[per-family]", {k: round(v["recall"], 3)
                           for k, v in results["per_family"].items() if k != "_benign"})

    ed = early_detection(te_eval, y_eval, pred, consecutive=2)
    results["early_detection"] = ed["summary"]
    results["early_detection"]["note"] = (
        "episodes counted as contiguous runs of ransomware windows on one host "
        "across the held-out test days")
    results["early_detection_episodes"] = ed["episodes_detail"]
    print(f"[early] {ed['summary']['episodes_detected']}/{ed['summary']['episodes']} episodes, "
          f"median windows-to-detect={ed['summary']['median_windows_to_detect']}")

    # ---------------- 6) ZERO-DAY: leave-one-family-out --------------------
    # Fixes vs the earlier version: (a) runs the PROPOSED detector, not a
    # substitute; (b) the benign test pool is HELD OUT of training, so the
    # reported FPR is not a memorisation artifact.
    loo = {}
    zd_deep = TORCH and not args.skip_slow
    rng = np.random.default_rng(7)
    benign_all = w.index[w["label"] != LABEL_RANSOMWARE].to_numpy()
    benign_test_idx = rng.choice(benign_all, size=min(30000, len(benign_all)), replace=False)
    benign_test_set = set(benign_test_idx.tolist())

    for f in fams:
        # training: everything except (this family) and (the benign test pool)
        keep = np.array([(i not in benign_test_set) for i in w.index])
        tr_mask = keep & ~((w["label"] == LABEL_RANSOMWARE) & (w["family"] == f)).to_numpy()
        w_tr = w[tr_mask]
        w_te = pd.concat([w[(w["label"] == LABEL_RANSOMWARE) & (w["family"] == f)],
                          w.loc[benign_test_idx]]).sort_values(["host_id", "window_start_ns"])
        zd_twin = fit_twin(w_tr)
        t = time.time()
        if zd_deep:
            r = run_proposed(w_tr, w_te, zd_twin, seed=0)
            if r is None:
                continue
            p, s, yb, _, _ = r
            model_used = "PROPOSED CNN-BiLSTM-Attn + GB"
        else:
            Xa, ya = with_twin(zd_twin, w_tr); Xb, yb = with_twin(zd_twin, w_te)
            m = build_models()["XGBoost-like(HistGB)"]
            p, s, _ = fit_predict(m, Xa, ya, Xb)
            model_used = "XGBoost-like(HistGB)"
        met = evaluate(yb, p, s)
        loo[f] = {"recall_on_unseen_family": met["recall"], "pr_auc": met.get("pr_auc"),
                  "fpr": met["fpr"], "n_test_windows": int(yb.sum()),
                  "seconds": round(time.time() - t, 1)}
        print(f"  [zero-day] unseen={f:16s} recall={met['recall']:.3f} FPR={met['fpr']:.5f}")
    results["zero_day_leave_one_family_out"] = loo
    results["zero_day_model"] = model_used if loo else None
    results["zero_day_protocol"] = ("benign test pool held out of training; "
                                    "held-out family entirely removed from training")

    # ---------------- 7) leave-one-USER-out --------------------------------
    # A per-user twin framework must be tested on a user whose baseline was
    # never seen. The twin falls back to its population baseline for that user.
    lou = {}
    hosts = sorted(w["host_id"].unique())
    for h in hosts:          # every monitored user, not a sample of them
        w_tr = w[w["host_id"] != h]
        w_te = w[w["host_id"] == h]
        if (w_te["label"] == LABEL_RANSOMWARE).sum() < 5:
            continue
        u_twin = fit_twin(w_tr)
        if TORCH and not args.skip_slow:
            r = run_proposed(w_tr, w_te, u_twin, seed=0)
            if r is None:
                continue
            p, s, yb, _, _ = r
        else:
            Xa, ya = with_twin(u_twin, w_tr); Xb, yb = with_twin(u_twin, w_te)
            p, s, _ = fit_predict(build_models()["XGBoost-like(HistGB)"], Xa, ya, Xb)
        met = evaluate(yb, p, s)
        lou[h] = {"recall": met["recall"], "pr_auc": met.get("pr_auc"),
                  "fpr": met["fpr"], "f1": met["f1"], "n_mal": int(yb.sum())}
        print(f"  [unseen-user] {h}: recall={met['recall']:.3f} F1={met['f1']:.3f} FPR={met['fpr']:.5f}")
    results["leave_one_user_out"] = lou

    # ---------------- figures ----------------------------------------------
    names = list(main_rows)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [main_rows[n].get("pr_auc", 0) for n in names], 0.4, label="PR-AUC")
    ax.bar(xs + 0.2, [main_rows[n]["f1"] for n in names], 0.4, label="F1")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Model comparison (chronological split)")
    fig.tight_layout(); fig.savefig(outdir / "figures" / "model_comparison.png", dpi=140); plt.close(fig)

    (outdir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nDONE in {time.time()-t0:.1f}s -> {outdir}/results.json")


if __name__ == "__main__":
    main()
