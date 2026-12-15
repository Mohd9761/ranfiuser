"""Experiment harness for the DT-AI IDS evaluation.

Implements the evaluation protocol defended in the thesis:

  P1. TEMPORAL split (train on earlier windows, test on later) — never a random
      split, which leaks adjacent windows of the same attack episode and inflates
      every metric.
  P2. GROUPED split option by host — tests generalisation to an unseen user.
  P3. PER-FAMILY reporting — aggregate accuracy hides that loud families are easy
      and evasive ones are hard.
  P4. LEAVE-ONE-FAMILY-OUT (zero-day) — train without a family, test on it. This
      is the only honest measure of generalisation to unseen ransomware.
  P5. EARLY-DETECTION metrics — time-to-detect and windows-to-detect per episode,
      not just window-level accuracy.
  P6. Imbalance-aware metrics — PR-AUC, recall at fixed low FPR, MCC. Plain
      accuracy is meaningless at 1:130 imbalance.

Models: the supervisor's CNN+SVM reference baseline, classical baselines, and the
proposed hybrid. Deep models use PyTorch if available; otherwise an MLP-based
stand-in is used and clearly reported as such.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             precision_score, recall_score, accuracy_score,
                             matthews_corrcoef, confusion_matrix, roc_curve)

from .schema import FEATURE_COLUMNS, LABEL_RANSOMWARE

warnings.filterwarnings("ignore", category=UserWarning)

NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in (
    "window_start_ns", "window_end_ns", "host_id", "role", "label", "family")]

# Heavy-tailed features are log1p-compressed (same treatment as validation).
_HEAVY = {"bytes_written_per_s", "ops_per_s", "read_write_ratio", "rename_burst",
          "delete_burst", "distinct_dirs", "distinct_exts", "n_events"}


def prepare_matrix(w: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X = w[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()
    for c in X.columns:
        if c in _HEAVY:
            X[c] = np.log1p(np.clip(X[c].astype(float), 0, None))
    y = (w["label"] == LABEL_RANSOMWARE).astype(int).values
    return X.values.astype(np.float64), y


def fit_twin(w_train: pd.DataFrame):
    """Fit the digital twin on the TRAINING partition's benign windows only."""
    from .twin import DigitalTwin
    Xtr, ytr = prepare_matrix(w_train)
    users = w_train["host_id"].values
    return DigitalTwin().fit(Xtr, users, benign_mask=(ytr == 0))


def with_twin(twin, w: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Behavioural features augmented with the twin's per-user deviation features."""
    X, y = prepare_matrix(w)
    if twin is None:
        return X, y
    D = twin.deviation_features(X, w["host_id"].values)
    return np.hstack([X, D]), y


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_models(random_state: int = 0) -> Dict[str, object]:
    """Baselines + the proposed hybrid. Keys are the names used in the report."""
    models: Dict[str, object] = {}

    # --- classical baselines -------------------------------------------------
    models["LogisticRegression"] = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=random_state))])
    models["DecisionTree"] = DecisionTreeClassifier(
        max_depth=8, class_weight="balanced", random_state=random_state)
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=random_state)
    models["XGBoost-like(HistGB)"] = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, random_state=random_state)

    # --- the supervisor's reference baseline: CNN feature extractor + SVM ----
    # A kernel SVM is O(n^2)-O(n^3) in the number of samples and does not finish
    # on ~180k windows. Standard practice (and what the CNN+SVM reference does in
    # effect) is to fit the SVM on a bounded subsample; we use an explicit RBF
    # feature map (Nystroem) + linear SVM, which approximates the RBF kernel at
    # linear cost, and additionally subsample the majority class.
    models["SVM(RBF-Nystroem)"] = Pipeline([
        ("sc", StandardScaler()),
        # gamma=None -> 1/n_features, the standard "scale"-equivalent default
        ("rbf", Nystroem(gamma=None, n_components=300, random_state=random_state)),
        ("clf", LinearSVC(C=1.0, class_weight="balanced", max_iter=5000,
                          dual="auto", random_state=random_state))])
    return models


def build_cnn_svm(random_state: int = 0, subsample: int = 30000):
    """The supervisor's reference architecture: CNN feature extractor + SVM.

    A 1-D CNN over the ordered feature vector learns a compact embedding, and an
    RBF-SVM classifies that embedding — the supervisor's reference pairing.
    Falls back to an MLP feature extractor when PyTorch is unavailable; the report
    states which was used.
    """
    return {"kind": "cnn_svm", "random_state": random_state, "subsample": subsample}


def has_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def score_at_fixed_fpr(y: np.ndarray, s: np.ndarray, target_fpr: float = 0.001):
    """Recall achievable at a fixed low false-positive rate + that threshold."""
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(fpr <= target_fpr)[0]
    if len(ok) == 0:
        return 0.0, float(thr[0])
    i = ok[-1]
    return float(tpr[i]), float(thr[i])


def evaluate(y: np.ndarray, pred: np.ndarray, score: Optional[np.ndarray]) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(set(y)) > 1 else float("nan"),
        "fpr": float(fp / max(fp + tn, 1)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if score is not None and len(set(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
        r, t = score_at_fixed_fpr(y, score, 0.001)
        out["recall_at_fpr_0.1pct"] = r
        out["threshold_at_fpr_0.1pct"] = t
    return out


def calibrate_threshold(y_val: np.ndarray, s_val: np.ndarray,
                        objective: str = "f1", max_fpr: float = 1e-3):
    """Choose the decision threshold on the VALIDATION split.

    Reporting test metrics at an arbitrary cut (e.g. a fixed 0.5 on a probability,
    or 0 on a margin) is not defensible: the operating point is a free parameter
    and must be selected on data that is neither trained on nor reported. Two
    objectives are supported:
      'f1'          -- maximise validation F1 (balanced operating point)
      'max_fpr'     -- maximise recall subject to validation FPR <= max_fpr
                       (the alarm-budget operating point an analyst would set)
    Returns (threshold, diagnostics).
    """
    if len(np.unique(y_val)) < 2:
        return 0.5, {"objective": objective, "note": "validation single-class; default used"}
    lo, hi = float(np.min(s_val)), float(np.max(s_val))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return 0.5, {"objective": objective, "note": "degenerate scores; default used"}
    # candidates: quantiles of the score distribution (robust to scale/shape)
    qs = np.unique(np.quantile(s_val, np.linspace(0.50, 0.99999, 400)))
    best_t, best_v = float(qs[0]), -np.inf
    for t in qs:
        pred = (s_val >= t).astype(int)
        tp = int(((pred == 1) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        fn = int(((pred == 0) & (y_val == 1)).sum())
        tn = int(((pred == 0) & (y_val == 0)).sum())
        fpr = fp / max(fp + tn, 1)
        if objective == "max_fpr":
            if fpr > max_fpr:
                continue
            v = tp / max(tp + fn, 1)                      # recall under the budget
        else:
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            v = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        if v > best_v:
            best_v, best_t = v, float(t)
    return best_t, {"objective": objective, "validation_score": float(best_v),
                    "max_fpr": max_fpr if objective == "max_fpr" else None}


def decision_scores(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X).astype(float)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
DAY_NS = 24 * 3600 * int(1e9)


def temporal_split(w: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.15):
    """Chronological split with no leakage between train and test.

    Prefers a DAY-boundary split (earliest days -> train, then val, latest days
    -> test). A day boundary is the right unit because each simulated day is a
    complete diurnal cycle containing every attack family; slicing by raw window
    index instead would put only the families that happen to occur late in the
    day into the test set, which both biases the evaluation and leaves whole
    families untested. Falls back to an index split when only one day exists.
    """
    w = w.sort_values("window_start_ns").reset_index(drop=True)
    day = (w["window_start_ns"] // DAY_NS).astype(int)
    days = sorted(day.unique())
    if len(days) >= 3:
        n_tr = max(1, int(round(len(days) * train_frac)))
        n_va = max(1, int(round(len(days) * val_frac)))
        if n_tr + n_va >= len(days):          # guarantee a non-empty test split
            n_va = 1
            n_tr = max(1, len(days) - 2)
        d_tr = set(days[:n_tr])
        d_va = set(days[n_tr:n_tr + n_va])
        d_te = set(days[n_tr + n_va:])
        return (w[day.isin(d_tr)].copy(), w[day.isin(d_va)].copy(),
                w[day.isin(d_te)].copy())
    n = len(w)
    i1, i2 = int(n * train_frac), int(n * (train_frac + val_frac))
    return w.iloc[:i1].copy(), w.iloc[i1:i2].copy(), w.iloc[i2:].copy()


def per_family_report(w_test: pd.DataFrame, y: np.ndarray, pred: np.ndarray,
                      score: np.ndarray) -> Dict[str, dict]:
    """Recall per ransomware family + overall benign FPR (the honest breakdown)."""
    out = {}
    fam = w_test["family"].fillna("").values
    benign_mask = y == 0
    tn = int(((pred == 0) & benign_mask).sum()); fp = int(((pred == 1) & benign_mask).sum())
    out["_benign"] = {"n": int(benign_mask.sum()), "false_positives": fp,
                      "fpr": float(fp / max(fp + tn, 1))}
    for f in sorted(set(fam[y == 1])):
        m = (y == 1) & (fam == f)
        if m.sum() == 0:
            continue
        out[f] = {"n_windows": int(m.sum()),
                  "recall": float((pred[m] == 1).mean()),
                  "mean_score": float(np.mean(score[m])) if score is not None else None}
    return out


# ---------------------------------------------------------------------------
# Early detection
# ---------------------------------------------------------------------------
def early_detection(w_test: pd.DataFrame, y: np.ndarray, pred: np.ndarray,
                    consecutive: int = 2) -> Dict[str, object]:
    """Per attack episode: windows until the detector fires `consecutive` times.

    An episode = a contiguous run of ransomware windows on one host. Reports
    windows-to-detect (=seconds at 1 s windows) and the fraction of the episode's
    windows that elapsed before detection.
    """
    df = w_test.copy()
    df["_y"] = y
    df["_p"] = pred
    df = df.sort_values(["host_id", "window_start_ns"])
    episodes = []
    for host, g in df.groupby("host_id"):
        g = g.reset_index(drop=True)
        in_ep, ep_rows = False, []
        for i, r in g.iterrows():
            if r["_y"] == 1:
                ep_rows.append(r); in_ep = True
            elif in_ep:
                episodes.append((host, pd.DataFrame(ep_rows))); ep_rows = []; in_ep = False
        if ep_rows:
            episodes.append((host, pd.DataFrame(ep_rows)))

    results = []
    for host, ep in episodes:
        if len(ep) < consecutive:
            continue
        preds = ep["_p"].values
        hit = None
        run = 0
        for i, p in enumerate(preds):
            run = run + 1 if p == 1 else 0
            if run >= consecutive:
                hit = i - consecutive + 1
                break
        results.append({
            "host": host, "family": str(ep["family"].iloc[0]),
            "episode_windows": int(len(ep)),
            "detected": hit is not None,
            "windows_to_detect": int(hit) if hit is not None else None,
            "frac_episode_elapsed": float(hit / len(ep)) if hit is not None else None,
        })
    det = [r for r in results if r["detected"]]
    summary = {
        "episodes": len(results),
        "episodes_detected": len(det),
        "episode_detection_rate": float(len(det) / len(results)) if results else float("nan"),
        "median_windows_to_detect": float(np.median([r["windows_to_detect"] for r in det])) if det else None,
        "mean_windows_to_detect": float(np.mean([r["windows_to_detect"] for r in det])) if det else None,
    }
    return {"summary": summary, "episodes_detail": results}
