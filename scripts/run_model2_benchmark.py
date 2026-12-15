"""Model 2 (DT-IDS: physical system + virtual twin) on the public benchmark RanSMAP.

  .venv/bin/python scripts/run_model2_benchmark.py   -> results/model2_benchmark.json

Why this script exists separately from run_model2.py
----------------------------------------------------
run_model2.py's twin rehearses by GENERATING a replica day from the project's own
parametric model of each user (dtsim.orchestrator). RanSMAP is an externally recorded
corpus: there is no generative model of a real machine configuration, so that step
cannot be reproduced on it. Two things therefore change, and both are reported:

  adaptation unit   RanSMAP carries no user identity, so a baseline is held per
                    CONFIGURATION (one hardware/memory configuration running one
                    application) rather than per user. Alerts and sequences remain
                    per RUN, which is RanSMAP's own unit of evaluation.

  rehearsal         the twin builds its replica period by RESAMPLING what it already
                    holds -- its own confidently-benign pool, per configuration -- and
                    injecting contiguous episodes resampled from the ransomware windows
                    of the TRAINING runs. No test run ever enters a replica.

Everything else is the architecture of Chapter 6 unchanged: a physical system that
never modifies itself, Sync of the period's windows, a capped baseline update from
windows the twin itself judges confidently benign, retraining on accumulated blocks,
recalibration on held-out labelled material, a release gate, and Feedback of a single
knowledge object.

Operating periods (in order)
  enrolment    original runs 1-6   train the detector and fit the configuration baselines
  calibration  original runs 7-8   set th_s / th_d
  online 1     original runs 9-10  held-out runs of the applications seen in training
  online 2     mix                 ransomware and benign applications running together
  online 3     variants            seven Conti variants never seen in training
  online 4     extra               other CPUs and memory configurations
Sync -> rehearse -> retrain -> gate -> Feedback runs between consecutive online periods.

The no-twin ablation is the same physical system with the twin switched off: it updates
its configuration baselines in place from confidently-benign windows, exactly as Model 1
does, but receives no rehearsal, no retraining and no gated feedback.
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

from dtsim.dt_system import (CONFIDENT_BENIGN_S, DRIFT_CAP, GATE_F1_TOLERANCE, K_CONSECUTIVE,
                             MAX_FALSE_ALERTS_PER_DAY, MAX_FPR, SEQ_LEN, TH_S_MAX,
                             DigitalTwin, HybridDetector, alert_metrics, calibrate_alert,
                             cap_baselines, concat_blocks, count_false_alerts, deviation_ratio,
                             k_consecutive, ks_stat, ordered, prepare_matrix, training_sequences)
from dtsim.deep_models import make_sequences
from dtsim.schema import FEATURE_COLUMNS, LABEL_BENIGN, LABEL_RANSOMWARE
# the Sync digest compares what crossed the link: telemetry only, never the ground truth
TELEMETRY_COLUMNS = [c for c in FEATURE_COLUMNS if c not in ("label", "family")]

UNIT = "config"           # the adaptation unit on this corpus
BUDGET = 1e-2             # the 1 % false-alarm budget reported for RanSMAP in ch. 8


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


def strip(m):
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}


def fit_unit_baselines(pool: pd.DataFrame) -> DigitalTwin:
    """Baselines keyed on the adaptation unit (configuration), not on the run."""
    X, y = prepare_matrix(pool)
    return DigitalTwin().fit(X, pool[UNIT].values, benign_mask=(y == 0))


def split_runs(o: pd.DataFrame):
    """RanSMAP's own split: within each application and configuration, runs in time
    order 1-6 train, 7-8 calibrate, 9-10 test. Identical to run_benchmark_ransmap.py."""
    runs = o[["host_id", "config", "role", "run"]].drop_duplicates()
    runs["rank"] = runs.sort_values("run").groupby(["config", "role"]).cumcount()
    rank = dict(zip(runs["host_id"], runs["rank"]))
    r = o["host_id"].map(rank)
    return o[r < 6], o[(r >= 6) & (r < 8)], o[r >= 8]


# ---------------------------------------------------------------------------
# physical system, with the baseline keyed on the configuration
# ---------------------------------------------------------------------------
class BenchPhysical:
    def __init__(self, detector, baselines, pool, th_s, th_d, name,
                 update_baselines=False, enrol=None, drift_cap=None):
        self.detector, self.baselines, self.name = detector, baselines, name
        self.pool = pool.copy()
        self.th_s, self.th_d = th_s, th_d
        self.update_baselines = update_baselines
        self.enrol, self.drift_cap = enrol, drift_cap
        self.deployments = 0

    def score(self, w):
        w = ordered(w)
        X, y = prepare_matrix(w)
        Xs, _, idx = make_sequences(X, y, w["host_id"].values, w["window_start_ns"].values, SEQ_LEN)
        s = np.zeros(len(w))
        if len(Xs):
            s[idx] = self.detector.score(Xs, X[idx])
        scored = np.zeros(len(w), dtype=bool)
        scored[idx] = True
        d = deviation_ratio(self.baselines, X, w[UNIT].values)   # per configuration
        return w, X, y, s, d, scored

    def process_period(self, w_period):
        w, X, y, s, d, scored = self.score(w_period)
        flag = (s >= self.th_s) | (d >= self.th_d)
        alert = k_consecutive(flag, w["host_id"].values)         # alerts remain per run
        confident = scored & (s < CONFIDENT_BENIGN_S) & (d < 1.0) & ~flag
        capped = 0
        if self.update_baselines:
            self.pool = pd.concat([self.pool, w[confident]], ignore_index=True)
            self.baselines = fit_unit_baselines(self.pool)
            if self.enrol is not None and self.drift_cap is not None:
                self.baselines, capped = cap_baselines(self.baselines, self.enrol, self.drift_cap)
        return {"w": w, "y": y, "s": s, "d": d, "flag": flag, "alert": alert,
                "confident": confident, "scored": scored, "capped_units": capped}

    def deploy(self, knowledge):
        self.detector = knowledge["detector"]
        self.th_s, self.th_d = knowledge["th_s"], knowledge["th_d"]
        if knowledge.get("baselines") is not None:
            self.baselines = knowledge["baselines"]
        self.deployments += 1


# ---------------------------------------------------------------------------
# virtual twin, rehearsing by resampling instead of by generation
# ---------------------------------------------------------------------------
class BenchTwin:
    def __init__(self, train_windows, calib_windows, benign_pool, ransom_pool,
                 seed=0, drift_cap=DRIFT_CAP, epochs=14, gate=True, budget=BUDGET):
        self.calib = calib_windows
        self.pool = benign_pool.copy()
        self.ransom_pool = ransom_pool                  # training-run ransomware only
        self.enrol = fit_unit_baselines(self.pool)
        self.baselines = self.enrol
        self.seed, self.drift_cap, self.epochs = seed, drift_cap, epochs
        self.gate, self.budget = gate, budget
        self.train_block = training_sequences([train_windows], seed=seed)
        self.blocks = []
        self.last_synced = None
        self.calib_replicas = []
        self.knowledge = None

    def set_knowledge(self, k):
        self.knowledge = k

    # -- SYNC ---------------------------------------------------------------
    def sync(self, period, w, s, flag, scored):
        t0 = time.time()
        # a deployed system has no labels: the twin receives none, learns every window it
        # keeps as benign, and checks fidelity on those confident-benign windows only
        w = w.drop(columns=[c for c in ("label", "family") if c in w.columns])
        assert "label" not in w.columns and "family" not in w.columns
        w = ordered(w.assign(label=LABEL_BENIGN, family=""))
        X, _ = prepare_matrix(w)
        d = deviation_ratio(self.baselines, X, w[UNIT].values)
        conf = scored & (s < CONFIDENT_BENIGN_S) & (d < 1.0) & ~flag
        if conf.any():
            self.blocks.append(training_sequences([w[conf]], seed=self.seed + period))
        self.last_synced = w[conf]
        self.pool = pd.concat([self.pool, w[conf]], ignore_index=True)
        updated = fit_unit_baselines(self.pool)
        capped = 0
        if self.drift_cap is not None:
            updated, capped = cap_baselines(updated, self.enrol, self.drift_cap)
        self.baselines = updated
        digest = int(pd.util.hash_pandas_object(w[TELEMETRY_COLUMNS].round(6), index=False).sum() % (1 << 62))
        return {"synced_windows": int(len(w)), "confident_benign": int(conf.sum()),
                "baseline_pool": int(len(self.pool)), "units_capped": int(capped),
                "window_digest": digest, "seconds": round(time.time() - t0, 2)}

    # -- REHEARSAL ----------------------------------------------------------
    def _replica(self, period, tag, runs_per_unit=2, windows_per_run=400, attack_windows=60):
        """A replica period assembled from what the twin already holds: benign windows
        resampled per configuration, with one contiguous ransomware episode injected
        into each synthetic run from the training-run ransomware pool."""
        rng = np.random.default_rng(abs(hash((self.seed, period, tag))) % (2 ** 32))
        parts = []
        units = sorted(self.pool[UNIT].unique())
        rp = self.ransom_pool
        for u in units:
            ben = self.pool[(self.pool[UNIT] == u) & (self.pool["label"] != LABEL_RANSOMWARE)]
            if len(ben) < SEQ_LEN * 2:
                continue
            for k in range(runs_per_unit):
                nb = min(windows_per_run, max(len(ben), SEQ_LEN * 2))
                rows = ben.iloc[rng.integers(0, len(ben), nb)].copy()
                na = min(attack_windows, len(rp))
                atk = rp.iloc[rng.integers(0, len(rp), na)].copy() if na else rp.iloc[:0].copy()
                start = int(rng.integers(SEQ_LEN, max(SEQ_LEN + 1, nb - na)))
                blk = pd.concat([rows.iloc[:start], atk, rows.iloc[start:]], ignore_index=True)
                blk["host_id"] = f"replica-{tag}-{u}-{k}"
                blk[UNIT] = u
                blk["window_start_ns"] = (np.arange(len(blk), dtype=np.int64) * 1_000_000_000)
                blk["window_end_ns"] = blk["window_start_ns"] + 1_000_000_000
                parts.append(blk)
        return pd.concat(parts, ignore_index=True) if parts else self.pool.iloc[:0].copy()

    def _fidelity(self, replica):
        """One minus the mean per-feature KS distance between the replica's benign
        windows and the synced benign windows, averaged over configurations."""
        if self.last_synced is None or not len(replica):
            return None
        real = self.last_synced[self.last_synced["label"] != LABEL_RANSOMWARE]
        rep = replica[replica["label"] != LABEL_RANSOMWARE]
        per_unit, rng = {}, np.random.default_rng(self.seed)
        for u in sorted(set(real[UNIT]) & set(rep[UNIT])):
            a, b = real[real[UNIT] == u], rep[rep[UNIT] == u]
            if len(a) > 20000:
                a = a.iloc[rng.choice(len(a), 20000, replace=False)]
            if len(b) > 20000:
                b = b.iloc[rng.choice(len(b), 20000, replace=False)]
            Xa, _ = prepare_matrix(a)
            Xb, _ = prepare_matrix(b)
            per_unit[u] = float(np.nanmean([ks_stat(Xa[:, j], Xb[:, j]) for j in range(Xa.shape[1])]))
        if not per_unit:
            return None
        mks = float(np.mean(list(per_unit.values())))
        return {"fidelity": 1.0 - mks, "mean_ks": mks, "per_unit_ks": per_unit}

    def rehearse(self, period):
        t0 = time.time()
        w_r = self._replica(period, "rehearsal")
        if len(w_r):
            self.blocks.append(training_sequences([w_r], seed=self.seed + 1000 + period))
        self.calib_replicas = [self._replica(period, f"calibration-{k}") for k in range(2)]
        fid = self._fidelity(w_r)
        out = {"rehearsal_windows": int(len(w_r)),
               "rehearsal_ransomware_windows": int((w_r["label"] == LABEL_RANSOMWARE).sum()) if len(w_r) else 0,
               "replica_units": int(w_r[UNIT].nunique()) if len(w_r) else 0,
               "fidelity": fid, "seconds": round(time.time() - t0, 1)}
        del w_r
        return out

    # -- RETRAIN, recalibrate, GATE -----------------------------------------
    def _calibration_set(self, detector):
        tmp = BenchPhysical(detector, self.baselines, self.pool.iloc[:0], 0.5, np.inf,
                            "twin-calibration", update_baselines=False)
        parts = []
        for k, block in enumerate([self.calib] + self.calib_replicas):
            if not len(block):
                continue
            w, X, y, s, d, scored = tmp.score(block)
            parts.append((w[["host_id", "family", "window_start_ns"]].assign(host_id=w["host_id"] + f"#{k}"),
                          y, s, d))
        w = pd.concat([p[0] for p in parts], ignore_index=True)
        y, s, d = (np.concatenate([p[i] for p in parts]) for i in (1, 2, 3))
        return w, y, s, d, len(parts)

    @staticmethod
    def _evaluate(w, y, s, d, th_s, th_d):
        a = k_consecutive((s >= th_s) | (d >= th_d), w["host_id"].values)
        tp = int((a & (y == 1)).sum()); fp = int((a & (y == 0)).sum()); fn = int((~a & (y == 1)).sum())
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        return {"f1": 0.0 if p + r == 0 else 2 * p * r / (p + r), "recall": r,
                "false_alerts": count_false_alerts(a, y, w["host_id"].values)}

    def retrain(self):
        t0 = time.time()
        Xs, ys, F = concat_blocks([self.train_block] + self.blocks, seed=self.seed)
        n_seq, n_pos = int(len(ys)), int(ys.sum())
        det = HybridDetector(seed=self.seed, epochs=self.epochs).fit(Xs, ys, F)
        del Xs, ys, F
        w, y, s, d, n_blocks = self._calibration_set(det)
        cal = calibrate_alert(w, y, s, d, max_fpr=self.budget,
                              max_false_alerts=MAX_FALSE_ALERTS_PER_DAY * n_blocks, max_th_s=TH_S_MAX)
        candidate = {"detector": det, "th_s": cal["th_s"], "th_d": cal["th_d"], "baselines": self.baselines}
        cand_eval = self._evaluate(w, y, s, d, cal["th_s"], cal["th_d"])
        gate = {"enabled": self.gate, "calibration_blocks": n_blocks, "candidate": cand_eval}
        decision = "deploy_new"
        if self.gate and self.knowledge is not None:
            wc, yc, sc, dc, _ = self._calibration_set(self.knowledge["detector"])
            cur_eval = self._evaluate(wc, yc, sc, dc, self.knowledge["th_s"], self.knowledge["th_d"])
            gate["current"] = cur_eval
            worse_alerts = cand_eval["false_alerts"] > cur_eval["false_alerts"]
            worse_f1 = cand_eval["f1"] < cur_eval["f1"] - GATE_F1_TOLERANCE
            if worse_alerts or worse_f1:
                decision = "keep_current"
                gate["reason"] = ("more false alerts" if worse_alerts else "") + \
                                 (" and " if worse_alerts and worse_f1 else "") + ("lower F1" if worse_f1 else "")
        gate["decision"] = decision
        if decision == "deploy_new":
            self.knowledge = candidate
        else:
            self.knowledge = dict(self.knowledge, baselines=self.baselines)
        return {"train_sequences": n_seq, "train_positive_sequences": n_pos,
                "th_s": cal["th_s"], "th_d": cal["th_d"], "calibration_f1": round(cal["f1"], 4),
                "calibration_fpr": cal["fpr"], "calibration_false_alerts": cal["false_alerts"],
                "within_budget": cal["within_budget"], "gate": gate,
                "deployed_th_s": self.knowledge["th_s"], "deployed_th_d": self.knowledge["th_d"],
                "seconds": round(time.time() - t0, 1)}

    def feedback(self):
        return self.knowledge


def run_level(w, alert, y):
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
    ap.add_argument("--windows", default=str(ROOT.parent / "benchmark_datasets" /
                                             "ransmap_windows" / "windows_1s.parquet"))
    ap.add_argument("--out", default=str(ROOT / "results" / "model2_benchmark.json"))
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drift-cap", type=float, default=DRIFT_CAP)
    ap.add_argument("--budget", type=float, default=BUDGET)
    args = ap.parse_args()
    t0 = time.time()

    allw = pd.read_parquet(args.windows)
    meta = json.loads((Path(args.windows).parent / "metadata.json").read_text())
    keep = FEATURE_COLUMNS + ["host_id", "role", "label", "family", "window_start_ns",
                              "window_end_ns", UNIT, "run"]
    keep = [c for c in dict.fromkeys(keep) if c in allw.columns]
    base = allw[keep]
    orig = base[allw["subset"] == "original"]
    tr, ca, te = split_runs(orig)
    periods = [("online_1_original_runs_9_10", te)]
    for sub in ("mix", "variants", "extra"):
        part = base[allw["subset"] == sub]
        if len(part):
            periods.append((f"online_{len(periods) + 1}_{sub}", part))
    log(f"enrolment {len(tr):,} | calibration {len(ca):,} | online periods: "
        + ", ".join(f"{n}={len(p):,}" for n, p in periods))

    pool0 = tr[tr["label"] != LABEL_RANSOMWARE]
    ransom_pool = tr[tr["label"] == LABEL_RANSOMWARE]
    enrol = fit_unit_baselines(pool0)

    t = time.time()
    Xs, ys, F = training_sequences([tr], seed=args.seed)
    n_train_seq = int(len(ys))
    det0 = HybridDetector(seed=args.seed, epochs=args.epochs).fit(Xs, ys, F)
    del Xs, ys, F
    tmp = BenchPhysical(det0, enrol, pool0.iloc[:0], 0.5, np.inf, "calibration")
    wc, _, yc, sc, dc, _ = tmp.score(ca)
    cal0 = calibrate_alert(wc, yc, sc, dc, max_fpr=args.budget,
                           max_false_alerts=MAX_FALSE_ALERTS_PER_DAY, max_th_s=TH_S_MAX)
    del tmp, wc, yc, sc, dc
    log(f"initial detector on {n_train_seq:,} sequences in {time.time() - t:.0f}s; "
        f"th_s={cal0['th_s']:.4f} th_d={cal0['th_d']} (calibration false alerts {cal0['false_alerts']})")

    twin = BenchTwin(tr, ca, pool0, ransom_pool, seed=args.seed,
                     drift_cap=args.drift_cap, epochs=args.epochs, budget=args.budget)
    twin.set_knowledge({"detector": det0, "th_s": cal0["th_s"], "th_d": cal0["th_d"], "baselines": enrol})

    m2 = BenchPhysical(det0, enrol, pool0, cal0["th_s"], cal0["th_d"], "Model 2 physical",
                       update_baselines=False)
    nt = BenchPhysical(det0, enrol, pool0, cal0["th_s"], cal0["th_d"], "No twin",
                       update_baselines=True)

    out = {"dataset": {"name": "RanSMAP", "citation": meta["source"],
                       "available_features": meta["available_features"],
                       "unavailable_features_set_to_zero": meta["unavailable_features_set_to_zero"]},
           "protocol": {"version": 3, "adaptation_unit": UNIT, "budget": args.budget,
                        "seed": args.seed, "epochs": args.epochs, "drift_cap": args.drift_cap,
                        "k_consecutive": K_CONSECUTIVE, "seq_len": SEQ_LEN,
                        "max_fpr_reference": MAX_FPR, "th_s_max": TH_S_MAX,
                        "gate_f1_tolerance": GATE_F1_TOLERANCE,
                        "enrolment": "original runs 1-6", "calibration": "original runs 7-8",
                        "online_periods": [n for n, _ in periods],
                        "rehearsal": "resampled from the twin's own confidently-benign pool per "
                                     "configuration, with contiguous episodes resampled from the "
                                     "ransomware windows of the TRAINING runs; no test run enters a replica",
                        "no_twin_ablation": "same physical system, baselines updated in place, "
                                            "no Sync / rehearsal / retraining / Feedback"},
           "initial": {"th_s": cal0["th_s"], "th_d": cal0["th_d"],
                       "calibration_f1": round(cal0["f1"], 4), "train_sequences": n_train_seq,
                       "calibration_false_alerts": cal0["false_alerts"]},
           "periods": [], "twin_log": []}
    pooled = {k: {"y": [], "s": [], "a": [], "w": []} for k in ("model2", "no_twin")}

    import gc
    for i, (name, wp) in enumerate(periods):
        r2 = m2.process_period(wp)
        t_end = time.perf_counter()
        rn = nt.process_period(wp)
        row = {"period": name, "windows": int(len(wp)), "model2_deployments": m2.deployments,
               "thresholds": {"model2": [m2.th_s, m2.th_d], "no_twin": [nt.th_s, nt.th_d]}}
        for key, res in (("model2", r2), ("no_twin", rn)):
            met = alert_metrics(res["w"], res["y"], res["s"], res["alert"])
            row[key] = strip(met)
            row[key]["run_level"] = run_level(res["w"], res["alert"], res["y"])
            pooled[key]["y"].append(res["y"]); pooled[key]["s"].append(res["s"])
            pooled[key]["a"].append(res["alert"])
            slim = res["w"][["host_id", "family", "window_start_ns"]]
            pooled[key]["w"].append(slim.assign(host_id=slim["host_id"] + f"@{i}"))
        log(f"[{name}] M2 F1={row['model2']['f1']:.3f} FA={row['model2']['false_alerts']} "
            f"runs {row['model2']['run_level']['ransomware_runs_detected']} | "
            f"NoTwin F1={row['no_twin']['f1']:.3f} FA={row['no_twin']['false_alerts']} "
            f"runs {row['no_twin']['run_level']['ransomware_runs_detected']}")
        out["periods"].append(row)

        if i < len(periods) - 1:
            entry = {"after_period": name}
            t_s = time.perf_counter()
            sync_bytes = int(wp.memory_usage(deep=True).sum())
            entry["sync"] = dict(twin.sync(i, r2["w"], r2["s"], r2["flag"], r2["scored"]),
                                 payload_bytes=sync_bytes,
                                 round_trip_s=round(time.perf_counter() - t_s, 4))
            entry["rehearsal"] = twin.rehearse(i)
            entry["retrain"] = twin.retrain()
            t_f = time.perf_counter()
            k = twin.feedback()
            m2.deploy(k)
            entry["feedback"] = {"deployed_for_period": periods[i + 1][0],
                                 "th_s": m2.th_s, "th_d": m2.th_d,
                                 "deploy_s": round(time.perf_counter() - t_f, 4),
                                 "staleness_s": round(time.perf_counter() - t_end, 1)}
            entry["consistency"] = {
                "twin_window_digest": entry["sync"]["window_digest"],
                "physical_window_digest": int(pd.util.hash_pandas_object(
                    ordered(r2["w"])[TELEMETRY_COLUMNS].round(6), index=False).sum() % (1 << 62)),
                "deployed_th_s_matches": bool(m2.th_s == twin.knowledge["th_s"]),
                "deployed_th_d_matches": bool(m2.th_d == twin.knowledge["th_d"])}
            entry["consistency"]["digests_match"] = bool(
                entry["consistency"]["twin_window_digest"] ==
                entry["consistency"]["physical_window_digest"])
            fid = (entry["rehearsal"].get("fidelity") or {}).get("fidelity")
            g = entry["retrain"].get("gate", {})
            log(f"  [twin] sync {sync_bytes / 1e6:.1f} MB in {entry['sync']['round_trip_s']:.2f}s "
                f"({entry['sync']['confident_benign']:,} confident, {entry['sync']['units_capped']} units capped) | "
                f"retrain {entry['retrain']['seconds']:.0f}s -> {g.get('decision')} | "
                f"deployed th_s={m2.th_s:.4f} | fidelity {fid}")
            out["twin_log"].append(entry)
        del r2, rn
        gc.collect()
        out["seconds"] = round(time.time() - t0, 1)
        Path(args.out).write_text(json.dumps(clean(out), indent=1, allow_nan=False))

    out["pooled_all_periods"] = {}
    out["pooled_after_feedback"] = {}
    for key, p in pooled.items():
        w = pd.concat(p["w"], ignore_index=True)
        y, s, a = (np.concatenate(p[k]) for k in ("y", "s", "a"))
        out["pooled_all_periods"][key] = strip(alert_metrics(w, y, s, a))
        wf = pd.concat(p["w"][1:], ignore_index=True)
        yf, sf, af = (np.concatenate(p[k][1:]) for k in ("y", "s", "a"))
        out["pooled_after_feedback"][key] = strip(alert_metrics(wf, yf, sf, af))
    gates = [e["retrain"]["gate"]["decision"] for e in out["twin_log"]]
    out["gate_decisions"] = {"deploy_new": gates.count("deploy_new"),
                             "keep_current": gates.count("keep_current")}
    out["seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(clean(out), indent=1, allow_nan=False))
    log(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
