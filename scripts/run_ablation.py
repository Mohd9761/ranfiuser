"""Component ablation + a like-for-like baseline comparison.

Two questions the main experiment leaves open:

  1. WHICH COMPONENT of the proposed detector earns its keep? The detector is
     CNN -> BiLSTM -> attention -> [embedding || raw features] -> GB head. The
     headline number cannot attribute credit among those parts. This script
     reports the ladder:
        A. raw features + GB                    (no deep stage at all)
        B. deep network alone (softmax output)  (no GB head, no raw skip)
        C. embedding + GB                       (deep stage, no raw skip)
        D. embedding + raw + GB                 (= the proposed detector)
     A->D isolates the deep stage; C->D isolates the raw-feature skip
     connection; B->C isolates the GB head.

  2. IS THE REFERENCE BASELINE COMPARISON FAIR? In the main experiment the
     proposed model receives an 8-window sequence and a raw-feature skip
     connection, while the CNN+SVM reference sees one window and no skip. Part
     of the reported gap is therefore attributable to the extra information, not
     to the architecture. This script re-runs the reference WITH the same raw
     features supplied to its head, so the comparison isolates architecture.

Usage:  .venv\Scripts\python.exe scripts/run_ablation.py [--window 1s]
Writes: results/ablation.json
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
np.seterr(all="ignore")

from dtsim.experiments import (with_twin, fit_twin, build_models, evaluate,
                               decision_scores, temporal_split, calibrate_threshold)
from dtsim.schema import LABEL_RANSOMWARE
from dtsim.deep_models import (TORCH, make_sequences, CNNBiLSTMAttn, CNNEncoder,
                               _train_torch, _embeddings, _scores)

SEQ_LEN = 8
NEG_PER_POS = 20


def subsample_idx(y, seed=0, floor=20000):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    n = min(len(neg), max(NEG_PER_POS * len(pos), floor))
    return np.sort(np.concatenate([pos, rng.choice(neg, n, replace=False)]))


def gb_head(Ftr, ytr, Fva, yva, Fte):
    """Gradient-boosted head + threshold calibrated on validation."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    n_pos = max(int(ytr.sum()), 1); n_neg = max(len(ytr) - n_pos, 1)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=0)
    gb.fit(Ftr, ytr, sample_weight=np.where(ytr == 1, n_neg / n_pos, 1.0))
    s_va = gb.predict_proba(Fva)[:, 1]
    s_te = gb.predict_proba(Fte)[:, 1]
    thr, _ = calibrate_threshold(yva, s_va)
    return (s_te >= thr).astype(int), s_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="1s")
    args = ap.parse_args()
    if not TORCH:
        sys.exit("PyTorch required for the ablation")
    import torch
    import torch.nn as nn

    out = {}
    w = pd.read_parquet(ROOT / "dataset" / f"windows_{args.window}.parquet")
    tr, va, te = temporal_split(w)
    twin = fit_twin(tr)
    Xtr, ytr = with_twin(twin, tr)
    Xva, yva = with_twin(twin, va)
    Xte, yte = with_twin(twin, te)
    print(f"[data] train {len(tr):,} | val {len(va):,} | test {len(te):,}")

    # sequences (shared by every deep configuration)
    S = lambda X, y, d: make_sequences(X, y, d["host_id"].values,
                                       d["window_start_ns"].values, SEQ_LEN)
    Xtr_s, ytr_s, itr = S(Xtr, ytr, tr)
    Xva_s, yva_s, iva = S(Xva, yva, va)
    Xte_s, yte_s, ite = S(Xte, yte, te)
    sel = subsample_idx(ytr_s)
    print(f"[seq] fit on {len(sel):,} sequences ({int(ytr_s[sel].sum())} malicious)")

    # ---- A. raw features + GB (no deep stage) -----------------------------
    t = time.time()
    p, s = gb_head(Xtr[itr[sel]], ytr_s[sel], Xva[iva], yva_s, Xte[ite])
    out["A_raw_features_GB"] = evaluate(yte_s, p, s) | {"seconds": round(time.time()-t, 1)}
    print(f"  A raw+GB          F1={out['A_raw_features_GB']['f1']:.3f} "
          f"PR-AUC={out['A_raw_features_GB'].get('pr_auc',0):.3f}")

    # ---- train the proposed encoder once, reuse for B/C/D -----------------
    t = time.time()
    net = CNNBiLSTMAttn(Xtr_s.shape[2])
    net = _train_torch(net, Xtr_s[sel], ytr_s[sel], epochs=14, seed=0)
    train_sec = round(time.time() - t, 1)

    # ---- B. deep network alone (softmax head, no GB, no raw skip) ---------
    s_va = _scores(net, Xva_s); s_te = _scores(net, Xte_s)
    thr, _ = calibrate_threshold(yva_s, s_va)
    out["B_network_only"] = evaluate(yte_s, (s_te >= thr).astype(int), s_te) | {"seconds": train_sec}
    print(f"  B net only        F1={out['B_network_only']['f1']:.3f} "
          f"PR-AUC={out['B_network_only'].get('pr_auc',0):.3f}")

    # ---- C. embedding + GB (no raw skip) ----------------------------------
    Etr = _embeddings(net, Xtr_s[sel]); Eva = _embeddings(net, Xva_s); Ete = _embeddings(net, Xte_s)
    p, s = gb_head(Etr, ytr_s[sel], Eva, yva_s, Ete)
    out["C_embedding_GB"] = evaluate(yte_s, p, s)
    print(f"  C embed+GB        F1={out['C_embedding_GB']['f1']:.3f} "
          f"PR-AUC={out['C_embedding_GB'].get('pr_auc',0):.3f}")

    # ---- D. embedding + raw + GB (the proposed detector) ------------------
    p, s = gb_head(np.hstack([Etr, Xtr[itr[sel]]]), ytr_s[sel],
                   np.hstack([Eva, Xva[iva]]), yva_s,
                   np.hstack([Ete, Xte[ite]]))
    out["D_proposed_embedding_raw_GB"] = evaluate(yte_s, p, s)
    print(f"  D proposed        F1={out['D_proposed_embedding_raw_GB']['f1']:.3f} "
          f"PR-AUC={out['D_proposed_embedding_raw_GB'].get('pr_auc',0):.3f}")

    # ---- E. reference CNN+SVM, given the SAME raw-feature skip ------------
    # The main experiment's reference sees one window and no raw skip. Here it
    # gets the raw features too, so the comparison isolates architecture rather
    # than the information each head receives.
    t = time.time()
    enc = CNNEncoder(Xtr.shape[1])
    head = nn.Sequential(enc, nn.Linear(32, 2))
    head = _train_torch(head, Xtr[itr[sel]], ytr_s[sel], epochs=10, seed=0)
    with torch.no_grad():
        f = lambda X: enc(torch.tensor(X, dtype=torch.float32)).numpy()
        Ctr, Cva, Cte = f(Xtr[itr[sel]]), f(Xva[iva]), f(Xte[ite])
    from sklearn.svm import SVC
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    ysel = ytr_s[sel]
    pos = np.where(ysel == 1)[0]; neg = np.where(ysel == 0)[0]
    sub = np.concatenate([pos, rng.choice(neg, min(len(neg), 20000 - len(pos)), replace=False)])
    for tag, (A, B, C) in {
        "E_reference_CNN_SVM": (Ctr, Cva, Cte),
        "F_reference_CNN_SVM_with_raw": (np.hstack([Ctr, Xtr[itr[sel]]]),
                                         np.hstack([Cva, Xva[iva]]),
                                         np.hstack([Cte, Xte[ite]])),
    }.items():
        svm = Pipeline([("sc", StandardScaler()),
                        ("clf", SVC(kernel="rbf", C=2.0, gamma="scale",
                                    class_weight="balanced", random_state=0))])
        svm.fit(A[sub], ysel[sub])
        s_va = svm.decision_function(B); s_te = svm.decision_function(C)
        thr, _ = calibrate_threshold(yva_s, s_va)
        out[tag] = evaluate(yte_s, (s_te >= thr).astype(int), s_te)
        print(f"  {tag[:18]:18s} F1={out[tag]['f1']:.3f} PR-AUC={out[tag].get('pr_auc',0):.3f}")
    out["_notes"] = {
        "test_windows": int(len(yte_s)),
        "test_malicious": int(yte_s.sum()),
        "seq_len": SEQ_LEN,
        "note": ("All configurations share one train/val/test partition, one "
                 "sequence construction and one validation-calibrated threshold, "
                 "so differences are attributable to the component varied."),
    }
    (ROOT / "results" / "ablation.json").write_text(json.dumps(out, indent=2))
    print(f"\nDONE -> results/ablation.json")


if __name__ == "__main__":
    main()
