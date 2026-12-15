"""Model 1 (hybrid AI-IDS) through every experiment of the dissertation.

  .venv\Scripts\python.exe scripts/run_model1.py [--window 1s] [--skip-folds]   -> results/model1.json

Model 1 is the architecture of the supervisor's first diagram: a temporal encoder
(CNN -> BiLSTM -> attention) and a gradient-boosted decision head on the embedding
plus the raw features give a score s; the per-user baseline gives a deviation d;
a window is flagged when s >= th_s or d >= th_d, and an alert is raised after k
consecutive flagged windows. Thresholds are calibrated on the validation day under
a false-alarm budget (dt_system.calibrate_alert).

Split: days 1-4 train, day 5 validation, day 6 test (day boundaries, no leakage).

Experiments
  1  comparison with the reference models (same training subsample for all)
  2  per-family recall
  3  detection by s versus d (note 6): formulas, agreement, which fires first
  4  accuracy under test class ratios 64/36, 70/30, 80/20 and the real ratio (note 5)
  5  early detection and false alerts at the alert level
  6  zero-day: leave one family out            (skipped with --skip-folds)
  7  unseen user: leave one user out           (skipped with --skip-folds)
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

from sklearn.metrics import cohen_kappa_score

from dtsim.dt_system import (HybridDetector, PhysicalSystem, alert_metrics, calibrate_alert,
                             k_consecutive, ordered, refit_baselines, training_sequences,
                             K_CONSECUTIVE, MAX_FPR, SEQ_LEN, NEG_PER_POS, NEG_FLOOR)
from dtsim.experiments import (DAY_NS, build_models, calibrate_threshold, decision_scores,
                               evaluate, per_family_report, prepare_matrix)
from dtsim.deep_models import TORCH, fit_cnn_svm
from dtsim.schema import LABEL_RANSOMWARE

RATIOS = {"64/36": 0.64, "70/30": 0.70, "80/20": 0.80}   # benign share of the test set
N_DRAWS = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def subsample_rows(y, seed=0):
    """Every ransomware window + NEG_PER_POS benign per ransomware window (floor NEG_FLOOR),
    the same rule the deep detector uses, so every model sees the same data volume."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n = min(len(neg), max(NEG_PER_POS * len(pos), NEG_FLOOR))
    return np.sort(np.concatenate([pos, rng.choice(neg, n, replace=False)]))


class Model1:
    """Fit on train, calibrate on validation, then score any window table."""

    def __init__(self, tr: pd.DataFrame, va: pd.DataFrame, seed=0, max_fpr=MAX_FPR):
        t = time.time()
        pool = tr[tr["label"] != LABEL_RANSOMWARE]
        Xs, ys, F = training_sequences([tr], seed=seed)
        det = HybridDetector(seed=seed).fit(Xs, ys, F)
        self.system = PhysicalSystem(det, refit_baselines(pool), pool, 0.5, np.inf, "Model 1")
        self.train_sequences, self.seconds = int(len(ys)), round(time.time() - t, 1)
        self.recalibrate(va, max_fpr)

    def recalibrate(self, va: pd.DataFrame, max_fpr: float):
        """Choose th_s / th_d on validation under a different false-alarm budget,
        without retraining the detector."""
        wv, _, yv, sv, dv, _ = self.system.score(va)
        self.cal = calibrate_alert(wv, yv, sv, dv, max_fpr=max_fpr)
        self.system.th_s, self.system.th_d = self.cal["th_s"], self.cal["th_d"]
        return self.cal

    def run(self, te: pd.DataFrame):
        w, X, y, s, d, scored = self.system.score(te)
        hosts = w["host_id"].values
        fs, fd = s >= self.system.th_s, d >= self.system.th_d
        return {"w": w, "X": X, "y": y, "s": s, "d": d, "scored": scored,
                "flag_s": fs, "flag_d": fd,
                "alert": k_consecutive(fs | fd, hosts),
                "alert_s": k_consecutive(fs, hosts), "alert_d": k_consecutive(fd, hosts)}


def compare_references(m1: Model1, r, tr: pd.DataFrame, va: pd.DataFrame, skip_cnn_svm=False,
                       max_fpr: float = MAX_FPR):
    """Model 1 against the reference models, all trained on the same subsample and
    thresholded on the same validation data under the same false-alarm budget."""
    rows = {"Model 1 (s or d, alert after k)": alert_metrics(r["w"], r["y"], r["s"], r["alert"]),
            "Model 1 score s only": alert_metrics(r["w"], r["y"], r["s"], r["alert_s"]),
            "Model 1 deviation d only": alert_metrics(r["w"], r["y"], r["d"], r["alert_d"])}
    Xtr, ytr = prepare_matrix(ordered(tr))
    idx = subsample_rows(ytr)
    Xv, yv = prepare_matrix(ordered(va))
    Xt, yt, hosts_t = r["X"], r["y"], r["w"]["host_id"].values
    ratio_inputs = {"Model 1 (s or d, alert after k)": (r["alert"].astype(int), r["s"])}

    def add(name, s_v, s_t, seconds):
        thr, _ = calibrate_threshold(yv, s_v, objective="max_fpr", max_fpr=max_fpr)
        pred = s_t >= thr
        alert = k_consecutive(pred, hosts_t)
        rows[name] = alert_metrics(r["w"], yt, s_t, alert)
        rows[name]["window_level"] = summary(evaluate(yt, pred.astype(int), s_t))
        rows[name]["seconds"] = seconds
        ratio_inputs[name] = (alert.astype(int), s_t)
        log(f"{name:24s} alert F1={rows[name]['f1']:.3f} FA={rows[name]['false_alerts']} ({seconds}s)")

    for name, model in build_models().items():
        t = time.time()
        model.fit(Xtr[idx], ytr[idx])
        add(name, decision_scores(model, Xv), decision_scores(model, Xt), round(time.time() - t, 1))
    if TORCH and not skip_cnn_svm:
        t = time.time()
        _, s_all, _ = fit_cnn_svm(Xtr[idx], ytr[idx], np.vstack([Xv, Xt]))
        add("CNN+SVM (reference)", s_all[:len(Xv)], s_all[len(Xv):], round(time.time() - t, 1))
    return rows, ratio_inputs


def ratio_scenarios(y, pred, score, seed=0):
    """Resample the test set to fixed benign:ransomware shares after prediction (so each
    window keeps the temporal context it was scored with). Keeps every window of the
    scarcer side and samples the other side, so the ratio holds whichever class is rarer."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keys = ["accuracy", "precision", "recall", "f1", "mcc", "fpr"]
    real = evaluate(y, pred, score)
    out = {"real": {k: real[k] for k in keys}}
    out["real"]["benign_share"] = round(len(neg) / len(y), 5)
    for name, share in RATIOS.items():
        n_neg = int(round(len(pos) * share / (1 - share)))
        if n_neg <= len(neg):
            n_pos = len(pos)
        else:
            n_neg, n_pos = len(neg), int(round(len(neg) * (1 - share) / share))
        draws = []
        for _ in range(N_DRAWS):
            idx = np.concatenate([rng.choice(pos, n_pos, replace=False) if n_pos < len(pos) else pos,
                                  rng.choice(neg, n_neg, replace=False) if n_neg < len(neg) else neg])
            m = evaluate(y[idx], pred[idx], score[idx])
            draws.append([m[k] for k in keys])
        D = np.array(draws)
        out[name] = {k: {"mean": float(D[:, i].mean()), "std": float(D[:, i].std())} for i, k in enumerate(keys)}
        out[name]["n_ransomware"], out[name]["n_benign"] = int(n_pos), int(n_neg)
    return out


def s_vs_d(r, cal):
    """Note 6: how each signal is computed and what each one detects."""
    y, fs, fd, hosts = r["y"], r["flag_s"], r["flag_d"], r["w"]["host_id"].values
    t = r["w"]["window_start_ns"].values

    def counts(mask):
        return {"both": int((fs & fd & mask).sum()), "s_only": int((fs & ~fd & mask).sum()),
                "d_only": int((~fs & fd & mask).sum()), "neither": int((~fs & ~fd & mask).sum())}

    episodes, i, n = [], 0, len(y)
    while i < n:
        if y[i] == 1:
            j = i
            while j + 1 < n and y[j + 1] == 1 and hosts[j + 1] == hosts[i]:
                j += 1
            first = lambda f: (round(float((t[i + np.argmax(f[i:j + 1])] - t[i]) / 1e9), 1)
                               if f[i:j + 1].any() else None)
            episodes.append({"host": hosts[i], "family": r["w"]["family"].values[i],
                             "windows": int(j - i + 1), "first_s_flag_s": first(fs),
                             "first_d_flag_s": first(fd)})
            i = j + 1
        else:
            i += 1
    both = [e for e in episodes if e["first_s_flag_s"] is not None and e["first_d_flag_s"] is not None]
    return {
        "formulas": {
            "s": "s = P(ransomware | last %d windows): CNN->BiLSTM->attention embedding of the window "
                 "sequence, concatenated with the current window's 18 raw features, scored by the "
                 "gradient-boosted decision head." % SEQ_LEN,
            "d": "d = dist / tau_u, where dist = sqrt(mean_j ((x_j - mu_uj) / sigma_uj)^2) over the 18 features "
                 "(diagonal Mahalanobis distance from user u's benign baseline mean mu_u and std sigma_u), "
                 "and tau_u = 99.9th percentile of dist over user u's own benign training windows. "
                 "d = 1 is the edge of that user's normal behaviour.",
            "flag": "flag = (s >= th_s) OR (d >= th_d); alert after %d consecutive flagged windows" % K_CONSECUTIVE,
            "thresholds": {"th_s": cal["th_s"], "th_d": cal["th_d"],
                           "how": "chosen on the validation day: maximise alert F1 subject to "
                                  "validation FPR <= %g; th_s is global, d is already per user" % cal["max_fpr"]},
        },
        "ransomware_windows": counts(y == 1),
        "benign_windows": counts(y == 0),
        "agreement_kappa": float(cohen_kappa_score(fs, fd)) if fs.any() or fd.any() else None,
        "episodes": episodes,
        "episodes_where_s_first": sum(e["first_s_flag_s"] < e["first_d_flag_s"] for e in both),
        "episodes_where_d_first": sum(e["first_d_flag_s"] < e["first_s_flag_s"] for e in both),
        "episodes_same_time": sum(e["first_d_flag_s"] == e["first_s_flag_s"] for e in both),
        "episodes_s_only": sum(e["first_s_flag_s"] is not None and e["first_d_flag_s"] is None for e in episodes),
        "episodes_d_only": sum(e["first_d_flag_s"] is not None and e["first_s_flag_s"] is None for e in episodes),
    }


def summary(m):
    # recall_at_fpr_0.1pct is kept because a leave-one-family-out fold can lose
    # almost all of its recall at the calibrated threshold while still ranking the
    # unseen family's windows above benign; without a recall at a FIXED budget,
    # a collapse caused by the operating point cannot be told from a collapse of
    # the representation itself.
    return {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "mcc", "fpr", "pr_auc",
                              "recall_at_fpr_0.1pct", "threshold_at_fpr_0.1pct",
                              "episodes", "episodes_detected", "median_seconds_to_alert",
                              "false_alerts") if k in m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="1s")
    ap.add_argument("--data", default=str(ROOT / "dataset"))
    ap.add_argument("--out", default=str(ROOT / "results" / "model1.json"))
    ap.add_argument("--epochs", type=int, default=14, help="lower only for a smoke test")
    ap.add_argument("--skip-folds", action="store_true", help="skip zero-day and unseen-user folds")
    ap.add_argument("--skip-cnn-svm", action="store_true")
    args = ap.parse_args()
    HybridDetector.__init__.__defaults__ = (0, args.epochs)
    t0 = time.time()

    w = pd.read_parquet(Path(args.data) / f"windows_{args.window}.parquet")
    w["day"] = (w["window_start_ns"] // DAY_NS).astype(int)
    days = sorted(int(x) for x in w["day"].unique())
    tr = w[w["day"].isin(days[:4])].drop(columns="day")
    va = w[w["day"] == days[4]].drop(columns="day")
    te = w[w["day"] == days[5]].drop(columns="day")
    fams = sorted(set(w.loc[w["label"] == LABEL_RANSOMWARE, "family"]))
    log(f"windows {len(w):,} | train days {[d + 1 for d in days[:4]]} val {days[4] + 1} test {days[5] + 1} "
        f"| test ransomware windows {int((te.label == LABEL_RANSOMWARE).sum()):,}")
    out = {"protocol": {"window": args.window, "train_days": [d + 1 for d in days[:4]],
                        "validation_day": days[4] + 1, "test_day": days[5] + 1, "seq_len": SEQ_LEN,
                        "k_consecutive": K_CONSECUTIVE, "max_fpr": MAX_FPR, "seed": 0,
                        "epochs": args.epochs, "training_subsample":
                        f"all ransomware + {NEG_PER_POS} benign per ransomware (floor {NEG_FLOOR:,})"}}

    # ---- Model 1 and the reference models ---------------------------------------
    m1 = Model1(tr, va)
    r = m1.run(te)
    log(f"Model 1 trained on {m1.train_sequences:,} sequences in {m1.seconds:.0f}s; "
        f"th_s={m1.cal['th_s']:.4f} th_d={m1.cal['th_d']} (val F1 {m1.cal['f1']:.3f}, FPR {m1.cal['fpr']:.6f})")
    out["model1"] = {"calibration": m1.cal, "train_sequences": m1.train_sequences, "seconds": m1.seconds}
    rows, ratio_inputs = compare_references(m1, r, tr, va, skip_cnn_svm=args.skip_cnn_svm)
    out["comparison"] = {k: dict(summary(v), window_level=v.get("window_level"), seconds=v.get("seconds"))
                         for k, v in rows.items()}
    out["early_detection_model1"] = rows["Model 1 (s or d, alert after k)"]["episode_detail"]

    # ---- per family, s vs d, accuracy scenarios --------------------------------
    out["per_family_model1"] = per_family_report(r["w"], r["y"], r["alert"].astype(int), r["s"])
    out["s_vs_d"] = s_vs_d(r, m1.cal)
    out["accuracy_scenarios"] = {k: ratio_scenarios(r["y"], p, s) for k, (p, s) in ratio_inputs.items()}
    a = out["accuracy_scenarios"]["Model 1 (s or d, alert after k)"]
    log("accuracy Model 1: " + " | ".join(f"{k} {a[k]['accuracy']['mean']:.4f}" if k != "real"
                                        else f"real {a[k]['accuracy']:.5f}" for k in a))
    sd = out["s_vs_d"]
    log(f"s vs d on ransomware windows {sd['ransomware_windows']} | kappa {sd['agreement_kappa']}")
    _save(out, args.out, t0)

    # ---- zero-day and unseen user ----------------------------------------------
    if not args.skip_folds:
        zd = {}
        for f in fams:
            not_f = lambda x: x[~((x["label"] == LABEL_RANSOMWARE) & (x["family"] == f))]
            te_f = te[(te["label"] != LABEL_RANSOMWARE) | (te["family"] == f)]
            m = Model1(not_f(tr), not_f(va))
            rr = m.run(te_f)
            met = alert_metrics(rr["w"], rr["y"], rr["s"], rr["alert"])
            zd[f] = dict(summary(met), recall_on_unseen_family=met["recall"], seconds=m.seconds)
            log(f"zero-day unseen={f:16s} recall={met['recall']:.3f} FA={met['false_alerts']} "
                f"episodes {met['episodes_detected']}/{met['episodes']}")
            out["zero_day_leave_one_family_out"] = zd
            _save(out, args.out, t0)
        lu = {}
        for h in sorted(w["host_id"].unique()):
            te_h = te[te["host_id"] == h]
            if (te_h["label"] == LABEL_RANSOMWARE).sum() < 5:
                continue
            m = Model1(tr[tr["host_id"] != h], va[va["host_id"] != h])
            rr = m.run(te_h)
            met = alert_metrics(rr["w"], rr["y"], rr["s"], rr["alert"])
            lu[h] = dict(summary(met), seconds=m.seconds)
            log(f"unseen user {h}: recall={met['recall']:.3f} F1={met['f1']:.3f} FA={met['false_alerts']}")
            out["leave_one_user_out"] = lu
            _save(out, args.out, t0)
    log(f"done in {time.time() - t0:.0f}s -> {args.out}")


def _save(out, path, t0):
    out["seconds"] = round(time.time() - t0, 1)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(out), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
