"""Model 2 — DT-IDS: a physical detection system coupled to its virtual digital twin.

Architecture (Model 2 diagram, with the supervisor-side notes of 2026-09-13):

  PHYSICAL SYSTEM (online, on the endpoint) — never changes itself
    data layer      file-operation sensor -> 1 s windows, 18 features
    detection layer temporal encoder (CNN -> BiLSTM -> attention) -> embedding
                    decision head (gradient-boosted ensemble) on embedding + raw
                    features (skip) -> score s
    baseline layer  per-user baseline Bu -> deviation d
    alert           window flagged when s >= th_s or d >= th_d; an alert is raised
                    after k consecutive flagged windows
    It only detects. Its detector, thresholds and baselines change solely when
    the twin deploys new knowledge.

  SYNC      after each day the physical system sends the twin its window sequence
            together with what it observed (s, flags, which windows were scored).

  VIRTUAL SYSTEM (the digital twin, off the endpoint; twin_service.py runs it as a
  separate process, reachable over TCP so it can live on another machine)
    updates its copy of the user baselines from confidently-benign windows,
    within a per-user drift cap anchored to the enrolment baseline (so an
    attacker cannot raise a user's normal gradually and then strike); replicates
    the organisation's users with the behaviour model and REHEARSES ransomware
    against that replica with the behavioural emulator; retrains the detector and
    recalibrates the alert thresholds under a false-alarm budget; TESTS the new
    knowledge against the currently deployed one and only releases it if it is no
    worse; measures its fidelity (how closely the replica's behaviour matches the
    synced real one).

  FEEDBACK  the approved knowledge — detector, thresholds, baselines — is deployed
            to the physical system for the next day.

Model 1 (hybrid AI-IDS) is the physical system alone: same detector, baseline and
alert rule, baseline updated in place, no twin, no rehearsal, no feedback.
"""
from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .deep_models import TORCH, make_sequences
from .experiments import prepare_matrix, evaluate, DAY_NS, NUMERIC_FEATURES
from .features import window_features
from .orchestrator import generate_from_configs
from .profiles import derive_seed
from .schema import LABEL_BENIGN, LABEL_RANSOMWARE
from .twin import DigitalTwin, UserBaseline

SEQ_LEN = 8                   # windows of temporal context (as in the main protocol)
K_CONSECUTIVE = 2             # alert after k consecutive flagged windows
CONFIDENT_BENIGN_S = 0.05     # "confidently benign": s below this, d below 1, not flagged
NEG_PER_POS = 20
NEG_FLOOR = 20000
TH_D_GRID = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, np.inf]
MAX_FPR = 1e-4                # false-alarm budget on the calibration set (alert windows / benign windows)
MAX_FALSE_ALERTS_PER_DAY = 2  # and at most this many false alert events per calibration day
                              # (v2 used 1: false alerts fell to 1.0 but one seed chose th_s = 1.0 and recall fell to 0.947)
TH_S_MAX = 0.9995             # upper bound on th_s so calibration cannot trade away recall entirely
DRIFT_CAP = 1.0               # baseline may move at most this many enrolment std (see cap_baselines)
GATE_F1_TOLERANCE = 0.002     # new knowledge may cost at most this much calibration F1
CALIBRATION_REPLICA_DAYS = 2  # replica days the twin generates for calibration, besides the labelled day


# ---------------------------------------------------------------------------
# detection layer
# ---------------------------------------------------------------------------
class HybridDetector:
    """Temporal encoder + gradient-boosted decision head with a raw-feature skip.

    Same architecture and hyper-parameters as deep_models.fit_proposed_hybrid,
    kept as an object so a trained detector can be deployed and later replaced.
    """

    def __init__(self, seed: int = 0, epochs: int = 14):
        self.seed, self.epochs = seed, epochs
        self.net = self.gb = None

    def fit(self, Xs: np.ndarray, ys: np.ndarray, Xflat: np.ndarray) -> "HybridDetector":
        from sklearn.ensemble import HistGradientBoostingClassifier
        from .deep_models import CNNBiLSTMAttn, _train_torch, _embeddings
        if not TORCH:
            raise RuntimeError("PyTorch unavailable")
        self.net = _train_torch(CNNBiLSTMAttn(Xs.shape[2]), Xs, ys,
                                epochs=self.epochs, seed=self.seed)
        F = np.hstack([_embeddings(self.net, Xs), Xflat])
        self.gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                 random_state=self.seed)
        n_pos = max(int(ys.sum()), 1)
        n_neg = max(len(ys) - n_pos, 1)
        self.gb.fit(F, ys, sample_weight=np.where(ys == 1, n_neg / n_pos, 1.0))
        return self

    def score(self, Xs: np.ndarray, Xflat: np.ndarray) -> np.ndarray:
        from .deep_models import _embeddings
        if not len(Xs):
            return np.empty(0)
        return self.gb.predict_proba(np.hstack([_embeddings(self.net, Xs), Xflat]))[:, 1]


def ordered(w: pd.DataFrame) -> pd.DataFrame:
    return w.sort_values(["host_id", "window_start_ns"]).reset_index(drop=True)


def _subsample(ys: np.ndarray, seed: int, floor: int = NEG_FLOOR) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos, neg = np.where(ys == 1)[0], np.where(ys == 0)[0]
    n_neg = min(len(neg), max(NEG_PER_POS * len(pos), floor))
    return np.sort(np.concatenate([pos, rng.choice(neg, n_neg, replace=False)]))


def training_sequences(blocks: List[pd.DataFrame], seed: int = 0):
    """Sequences from several window tables without joining across tables, then
    keep every positive and subsample the benign majority (as the main protocol)."""
    from .deep_models import sequence_index, gather_sequences
    # indices and labels of every candidate sequence first; features are gathered
    # only for the subsample (memory stays bounded as rehearsal/synced data grow)
    mats, cand = [], []
    for b in blocks:
        if not len(b):
            continue
        b = ordered(b)
        X, y = prepare_matrix(b)
        W = sequence_index(b["host_id"].values, b["window_start_ns"].values, SEQ_LEN)
        if len(W):
            k = len(mats)
            mats.append((X, W))
            cand.append(np.column_stack([np.full(len(W), k), np.arange(len(W)), y[W[:, -1]]]))
    C = np.concatenate(cand)
    sel = _subsample(C[:, 2], seed)
    Xs_all, F_all = [], []
    for k, (X, W) in enumerate(mats):
        rows = C[sel][C[sel][:, 0] == k][:, 1]
        Xs_all.append(gather_sequences(X, W[rows]))
        F_all.append(X[W[rows, -1]])
    return np.concatenate(Xs_all), C[sel][:, 2].astype(np.int64), np.concatenate(F_all)


SeqBlock = Tuple[np.ndarray, np.ndarray, np.ndarray]


def concat_blocks(blocks: List[SeqBlock], seed: int) -> SeqBlock:
    """Join already-subsampled sequence blocks and apply the same benign:ransomware
    rule once more, so training size stays bounded however many days accumulate."""
    Xs = np.concatenate([b[0] for b in blocks])
    ys = np.concatenate([b[1] for b in blocks])
    F = np.concatenate([b[2] for b in blocks])
    sel = _subsample(ys, seed)
    return Xs[sel], ys[sel], F[sel]


# ---------------------------------------------------------------------------
# baseline layer + alert rule
# ---------------------------------------------------------------------------
def deviation_ratio(twin: DigitalTwin, X: np.ndarray, users: np.ndarray) -> np.ndarray:
    """d = distance from the user's own baseline / that user's threshold (1 = edge of normal)."""
    out = np.zeros(len(X))
    for u in np.unique(users):
        m = users == u
        b = twin._for(u)
        if b is None:
            continue
        thr = b.threshold if np.isfinite(b.threshold) and b.threshold > 0 else 1.0
        out[m] = b.deviation(X[m]) / thr
    return out


def refit_baselines(pool: pd.DataFrame) -> DigitalTwin:
    X, y = prepare_matrix(pool)
    return DigitalTwin().fit(X, pool["host_id"].values, benign_mask=(y == 0))


def cap_baselines(new: DigitalTwin, enrol: DigitalTwin, cap: float = DRIFT_CAP):
    """Bound how far an updated baseline may drift from the enrolment baseline.

    Per user and per feature: the mean may move at most cap x enrolment std, the
    spread may shrink or grow at most by a factor (1 + cap), and the alarm
    threshold may grow at most by (1 + cap). Without this, windows that look
    benign can raise a user's normal a little every day until ransomware no
    longer stands out (the slow-poisoning scenario in run_model2.py).
    Returns (capped twin, number of users where any bound was applied).
    """
    out = copy.deepcopy(new)
    touched = 0
    pairs = [(u, b) for u, b in out.baselines.items()] + [("__population__", out.population)]
    for u, b in pairs:
        b0 = enrol.population if u == "__population__" else enrol.baselines.get(u)
        if b is None or b0 is None:
            continue
        lo_m, hi_m = b0.mean - cap * b0.std, b0.mean + cap * b0.std
        lo_s, hi_s = b0.std / (1 + cap), b0.std * (1 + cap)
        mean, std = np.clip(b.mean, lo_m, hi_m), np.clip(b.std, lo_s, hi_s)
        med = np.clip(b.median, b0.median - cap * b0.iqr, b0.median + cap * b0.iqr)
        iqr = np.clip(b.iqr, b0.iqr / (1 + cap), b0.iqr * (1 + cap))
        thr = min(b.threshold, b0.threshold * (1 + cap)) if np.isfinite(b0.threshold) else b.threshold
        changed = (not np.allclose(mean, b.mean) or not np.allclose(std, b.std)
                   or not np.allclose(med, b.median) or not np.allclose(iqr, b.iqr)
                   or thr != b.threshold)
        b.mean, b.std, b.median, b.iqr, b.threshold = mean, std, med, iqr, thr
        touched += int(changed and u != "__population__")
    return out, touched


def k_consecutive(flag: np.ndarray, hosts: np.ndarray, k: int = K_CONSECUTIVE) -> np.ndarray:
    """Alert on a window when it and the previous k-1 windows of the same host are flagged.
    Expects rows ordered by host, then time."""
    out = flag.astype(bool).copy()
    same = np.r_[False, hosts[1:] == hosts[:-1]]
    prev = flag.astype(bool)
    for _ in range(k - 1):            # the previous window, then the one before, ...
        prev = np.r_[False, prev[:-1]] & same
        same = same & np.r_[False, same[:-1]]
        out &= prev
    return out


def count_false_alerts(alert: np.ndarray, y: np.ndarray, hosts: np.ndarray) -> int:
    """Alert events (runs of consecutive alert windows on one host) containing no
    ransomware window — the same definition alert_metrics reports, vectorised."""
    a = alert.astype(bool)
    if not a.any():
        return 0
    same = np.r_[False, hosts[1:] == hosts[:-1]]
    start = a & ~(np.r_[False, a[:-1]] & same)
    run_id = np.cumsum(start) - 1
    idx = np.where(a)[0]
    mal = np.bincount(run_id[idx], weights=(y[idx] == 1).astype(float), minlength=int(start.sum()))
    return int((mal == 0).sum())


def alert_metrics(w: pd.DataFrame, y: np.ndarray, s: np.ndarray, alert: np.ndarray) -> Dict:
    """Window-level metrics of the alert output, episode detection, and false alerts."""
    m = evaluate(y, alert.astype(int), s)
    hosts = w["host_id"].values
    fam = w["family"].values
    t = w["window_start_ns"].values
    episodes = []
    i, n = 0, len(w)
    while i < n:                       # contiguous ransomware runs = episodes
        if y[i] == 1:
            j = i
            while j + 1 < n and y[j + 1] == 1 and hosts[j + 1] == hosts[i]:
                j += 1
            hit = np.where(alert[i:j + 1])[0]
            episodes.append({"host": hosts[i], "family": fam[i], "windows": int(j - i + 1),
                             "detected": bool(len(hit)),
                             "seconds_to_alert": None if not len(hit) else
                             round(float((t[i + hit[0]] - t[i]) / 1e9), 1)})
            i = j + 1
        else:
            i += 1
    det = [e for e in episodes if e["detected"]]
    m["episodes"] = len(episodes)
    m["episodes_detected"] = len(det)
    m["median_seconds_to_alert"] = (float(np.median([e["seconds_to_alert"] for e in det]))
                                    if det else None)
    m["false_alerts"] = count_false_alerts(alert, y, hosts)
    m["episode_detail"] = episodes
    return m


def calibrate_alert(w: pd.DataFrame, y: np.ndarray, s: np.ndarray, d: np.ndarray,
                    max_fpr: float = MAX_FPR, max_false_alerts: Optional[int] = None,
                    max_th_s: Optional[float] = None) -> Dict:
    """Choose th_s and th_d on a calibration set (never on test).

    Maximises alert-level F1 among the operating points whose calibration FPR is
    within the false-alarm budget and, when max_false_alerts is given, that raise
    at most that many false alert events. The window-level budget alone let the
    twin choose th_s as low as 0.27 and raise up to 15 false alerts over two test
    days (v1, 2026-09-15); the event limit bounds the quantity actually reported.
    If no candidate meets the limits, the one with fewest false alerts, then lowest
    FPR, is used.
    """
    hosts = w["host_id"].values
    # full score range, dense in the upper tail: the tail is where the operating point
    # sits when ransomware is rare (the dissertation's dataset, ~1:61); the lower range
    # matters when it is common (RanSMAP, ~1:1), where a tail-only grid left every
    # candidate above almost all ransomware and made the budget ineffective
    cand_s = np.unique(np.quantile(s, np.concatenate([np.linspace(0.0, 0.90, 60, endpoint=False),
                                                     np.linspace(0.90, 0.99999, 120)])))
    if max_th_s is not None:
        # never above max_th_s: v2's twin chose th_s = 1.0 once and gave up recall (0.947) for zero alerts
        cand_s = np.unique(np.append(cand_s[cand_s <= max_th_s], max_th_s))
    n_neg = max(int((y == 0).sum()), 1)
    best = {"f1": -1.0, "th_s": 0.5, "th_d": np.inf, "fpr": 1.0, "false_alerts": None, "within_budget": False}
    fallback = dict(best, false_alerts=10 ** 9)
    for td in TH_D_GRID:
        fd = d >= td
        for ts in cand_s:
            a = k_consecutive((s >= ts) | fd, hosts)
            tp = int((a & (y == 1)).sum()); fp = int((a & (y == 0)).sum())
            fn = int((~a & (y == 1)).sum())
            p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
            f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
            fpr = fp / n_neg
            fa = count_false_alerts(a, y, hosts) if max_false_alerts is not None else None
            cand = {"f1": f1, "th_s": float(ts), "th_d": float(td), "fpr": fpr, "false_alerts": fa}
            ok = fpr <= max_fpr and (max_false_alerts is None or fa <= max_false_alerts)
            if ok:
                if f1 > best["f1"]:
                    best = dict(cand, within_budget=True)
            else:
                key = ((fa if fa is not None else 0), fpr, -f1)
                if key < ((fallback["false_alerts"] or 0), fallback["fpr"], -fallback["f1"]):
                    fallback = dict(cand, within_budget=False)
    out = best if best["within_budget"] else fallback
    out["max_fpr"] = max_fpr
    out["max_false_alerts"] = max_false_alerts
    return out


# ---------------------------------------------------------------------------
# physical system
# ---------------------------------------------------------------------------
class PhysicalSystem:
    """update_baselines=True is Model 1 (baseline updated in place, optionally capped);
    update_baselines=False is Model 2's physical side, which never changes itself."""

    def __init__(self, detector: HybridDetector, twin: DigitalTwin, baseline_pool: pd.DataFrame,
                 th_s: float, th_d: float, name: str, update_baselines: bool = True,
                 enrol: Optional[DigitalTwin] = None, drift_cap: Optional[float] = None):
        self.detector, self.twin, self.name = detector, twin, name
        self.pool = baseline_pool.copy()          # windows the baselines are fitted on
        self.th_s, self.th_d = th_s, th_d
        self.update_baselines = update_baselines
        self.enrol, self.drift_cap = enrol, drift_cap
        self.deployments = 0

    def score(self, w: pd.DataFrame):
        w = ordered(w)
        X, y = prepare_matrix(w)
        Xs, _, idx = make_sequences(X, y, w["host_id"].values, w["window_start_ns"].values, SEQ_LEN)
        s = np.zeros(len(w))
        if len(Xs):
            s[idx] = self.detector.score(Xs, X[idx])
        scored = np.zeros(len(w), dtype=bool)
        scored[idx] = True
        d = deviation_ratio(self.twin, X, w["host_id"].values)
        return w, X, y, s, d, scored

    def process_day(self, w_day: pd.DataFrame) -> Dict:
        w, X, y, s, d, scored = self.score(w_day)
        flag = (s >= self.th_s) | (d >= self.th_d)
        alert = k_consecutive(flag, w["host_id"].values)
        confident = scored & (s < CONFIDENT_BENIGN_S) & (d < 1.0) & ~flag
        capped_users = 0
        if self.update_baselines:
            # only confidently-benign windows ever enter a baseline
            self.pool = pd.concat([self.pool, w[confident]], ignore_index=True)
            self.twin = refit_baselines(self.pool)
            if self.enrol is not None and self.drift_cap is not None:
                self.twin, capped_users = cap_baselines(self.twin, self.enrol, self.drift_cap)
        return {"w": w, "y": y, "s": s, "d": d, "flag": flag, "alert": alert,
                "confident": confident, "scored": scored, "capped_users": capped_users}

    def deploy(self, knowledge: Dict):
        """FEEDBACK: the only way Model 2's physical system changes."""
        self.detector = knowledge["detector"]
        self.th_s, self.th_d = knowledge["th_s"], knowledge["th_d"]
        if knowledge.get("baselines") is not None:
            self.twin = knowledge["baselines"]
        self.deployments += 1


# ---------------------------------------------------------------------------
# virtual system (digital twin)
# ---------------------------------------------------------------------------
def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (numpy only)."""
    if not len(a) or not len(b):
        return float("nan")
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                               - np.searchsorted(b, grid, side="right") / len(b))))


def twin_fidelity(real: pd.DataFrame, replica: pd.DataFrame, max_rows: int = 20000, seed: int = 0) -> Dict:
    """How closely the twin's replica reproduces the synced real behaviour:
    per user and per feature, the KS distance between benign windows; fidelity = 1 - mean KS."""
    rng = np.random.default_rng(seed)
    real = real[real["label"] != LABEL_RANSOMWARE]
    replica = replica[replica["label"] != LABEL_RANSOMWARE]
    per_user = {}
    for u in sorted(set(real["host_id"]) & set(replica["host_id"])):
        a, b = real[real["host_id"] == u], replica[replica["host_id"] == u]
        if len(a) > max_rows:
            a = a.iloc[rng.choice(len(a), max_rows, replace=False)]
        if len(b) > max_rows:
            b = b.iloc[rng.choice(len(b), max_rows, replace=False)]
        Xa, _ = prepare_matrix(a)
        Xb, _ = prepare_matrix(b)
        ks = [ks_stat(Xa[:, j], Xb[:, j]) for j in range(Xa.shape[1])]
        per_user[u] = float(np.nanmean(ks))
    mean_ks = float(np.mean(list(per_user.values()))) if per_user else float("nan")
    return {"fidelity": 1.0 - mean_ks, "mean_ks": mean_ks, "per_user_ks": per_user,
            "features": NUMERIC_FEATURES}


class VirtualTwin:
    """Keeps everything it learns from as already-subsampled sequence blocks, not raw
    windows: keeping every synced and rehearsal day as windows grew the twin's memory
    each day until retraining swapped (124 s after the first day, 3,069 s after the second)."""

    def __init__(self, hosts_cfg: dict, rans_cfg: dict, train_windows: pd.DataFrame,
                 calib_windows: pd.DataFrame, baseline_pool: pd.DataFrame, window_s: float = 1.0,
                 seed: int = 0, drift_cap: Optional[float] = DRIFT_CAP, epochs: int = 14,
                 gate: bool = True):
        self.hosts_cfg, self.rans_cfg = hosts_cfg, rans_cfg
        self.calib = calib_windows
        self.pool = baseline_pool.copy()
        self.enrol = refit_baselines(self.pool)          # anchor for the drift cap
        self.baselines = self.enrol
        self.window_s, self.seed, self.drift_cap, self.epochs = window_s, seed, drift_cap, epochs
        self.gate = gate
        self.train_block: SeqBlock = training_sequences([train_windows], seed=seed)
        self.blocks: List[SeqBlock] = []
        self.last_synced: Optional[pd.DataFrame] = None
        self.calib_replicas: List[pd.DataFrame] = []
        self.knowledge: Optional[Dict] = None            # what the physical system currently runs

    def set_knowledge(self, knowledge: Dict) -> Dict:
        """Tell the twin what the physical system is running (the initial detector)."""
        self.knowledge = knowledge
        return {"ok": True}

    # -- SYNC -----------------------------------------------------------------
    def sync(self, day: int, windows: pd.DataFrame, s: np.ndarray, flag: np.ndarray, scored: np.ndarray) -> Dict:
        """Receives the physical system's windows and observations; the twin itself
        decides which windows are confidently benign, using its own baselines.

        A deployed physical system has no labels, and the two-machine programs send
        none: the windows then arrive without `label`/`family`, every window the twin
        keeps is one it judged confidently benign and is learned as benign, and the
        fidelity check compares the replica with those windows only. If label columns
        are present (the single-machine experiment of run_model2.py) they are used as
        before, so that run stays reproducible."""
        t0 = time.time()
        labelled = "label" in windows.columns
        if not labelled:
            windows = windows.assign(label=LABEL_BENIGN, family="")
        w = ordered(windows)
        X, _ = prepare_matrix(w)
        d = deviation_ratio(self.baselines, X, w["host_id"].values)
        conf = scored & (s < CONFIDENT_BENIGN_S) & (d < 1.0) & ~flag
        if conf.any():
            self.blocks.append(training_sequences([w[conf]], seed=self.seed + day))
        self.last_synced = w if labelled else w[conf]
        self.pool = pd.concat([self.pool, w[conf]], ignore_index=True)
        updated = refit_baselines(self.pool)
        capped = 0
        if self.drift_cap is not None:
            updated, capped = cap_baselines(updated, self.enrol, self.drift_cap)
        self.baselines = updated
        return {"synced_windows": int(len(w)), "confident_benign": int(conf.sum()),
                "baseline_pool": int(len(self.pool)), "users_capped": int(capped),
                "seconds": round(time.time() - t0, 2)}

    # -- REHEARSAL ------------------------------------------------------------
    def simulate_day(self, day: int, tag: str):
        """A replica day of the organisation, generated by the twin with its own
        seed, with one emulated ransomware episode injected per user."""
        h = copy.deepcopy(self.hosts_cfg)
        r = copy.deepcopy(self.rans_cfg)
        h["seed"] = derive_seed(self.hosts_cfg["seed"], f"virtual-twin-{self.seed}", day, tag)
        rng = np.random.default_rng(h["seed"])
        fams = sorted(r["families"])
        dur = h["duration_hours"] * 3600
        r["injections"] = [{"host": x["id"], "family": fams[int(rng.integers(len(fams)))],
                            "start_s": int(rng.uniform(0.1 * dur, 0.8 * dur))}
                           for x in h["hosts"]]
        events = generate_from_configs(h, r, day=day)
        return window_features(events, window_s=self.window_s), r["injections"]

    def rehearse(self, day: int) -> Dict:
        t0 = time.time()
        w_r, inj = self.simulate_day(day, "rehearsal")
        self.blocks.append(training_sequences([w_r], seed=self.seed + 1000 + day))
        self.calib_replicas, inj_c = [], []
        for k in range(CALIBRATION_REPLICA_DAYS):       # only the latest ones are kept
            w_c, ic = self.simulate_day(day, f"calibration-{k}")
            self.calib_replicas.append(w_c)
            inj_c.append(ic)
        fid = twin_fidelity(self.last_synced, w_r, seed=self.seed) if self.last_synced is not None else None
        out = {"rehearsal_episodes": inj, "calibration_episodes": inj_c,
               "rehearsal_windows": int(len(w_r)),
               "rehearsal_ransomware_windows": int((w_r["label"] == LABEL_RANSOMWARE).sum()),
               "fidelity": fid, "seconds": round(time.time() - t0, 1)}
        del w_r
        return out

    # -- RETRAIN, recalibrate, GATE ----------------------------------------------
    def _calibration_set(self, detector: HybridDetector):
        tmp = PhysicalSystem(detector, self.baselines, self.pool.iloc[:0], 0.5, np.inf, "twin-calibration",
                             update_baselines=False)
        parts = []
        for k, block in enumerate([self.calib] + self.calib_replicas):
            w, X, y, s, d, scored = tmp.score(block)
            parts.append((w[["host_id", "family", "window_start_ns"]].assign(host_id=w["host_id"] + f"#{k}"), y, s, d))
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

    def retrain(self) -> Dict:
        t0 = time.time()
        Xs, ys, F = concat_blocks([self.train_block] + self.blocks, seed=self.seed)
        n_seq, n_pos = int(len(ys)), int(ys.sum())
        det = HybridDetector(seed=self.seed, epochs=self.epochs).fit(Xs, ys, F)
        del Xs, ys, F
        # calibrate on data the new detector was not trained on: the labelled
        # pre-deployment calibration day plus held-out replica days
        w, y, s, d, n_days = self._calibration_set(det)
        cal = calibrate_alert(w, y, s, d, max_false_alerts=MAX_FALSE_ALERTS_PER_DAY * n_days, max_th_s=TH_S_MAX)
        candidate = {"detector": det, "th_s": cal["th_s"], "th_d": cal["th_d"], "baselines": self.baselines}
        cand_eval = self._evaluate(w, y, s, d, cal["th_s"], cal["th_d"])

        gate = {"enabled": self.gate, "calibration_days": n_days, "candidate": cand_eval}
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
            # keep the deployed detector and thresholds; the baselines are still refreshed
            self.knowledge = dict(self.knowledge, baselines=self.baselines)
        return {"train_sequences": n_seq, "train_positive_sequences": n_pos,
                "th_s": cal["th_s"], "th_d": cal["th_d"], "calibration_f1": round(cal["f1"], 4),
                "calibration_fpr": cal["fpr"], "calibration_false_alerts": cal["false_alerts"],
                "within_budget": cal["within_budget"], "gate": gate,
                "deployed_th_s": self.knowledge["th_s"], "deployed_th_d": self.knowledge["th_d"],
                "seconds": round(time.time() - t0, 1)}

    # -- FEEDBACK -------------------------------------------------------------
    def feedback(self) -> Dict:
        return self.knowledge


def poison_windows(w: pd.DataFrame, host: str, level: float) -> pd.DataFrame:
    """Slow-poisoning stress test (note 7): an attacker who controls the user's session
    makes it look a little busier every day — more operations, more bytes, higher write
    entropy — while staying below the alert rule, so the confidently-benign windows fed
    to the baseline gradually move its normal upwards. Applied to benign windows of one
    host at a given level (0 = unchanged)."""
    w = w.copy()
    m = ((w["host_id"] == host) & (w["label"] != LABEL_RANSOMWARE)).to_numpy()
    f = 1.0 + level
    for c in ("ops_per_s", "n_events", "bytes_written_per_s", "distinct_dirs", "distinct_exts"):
        w[c] = w[c].astype(float)
        w.loc[m, c] = w.loc[m, c] * f
    for c in ("mean_write_entropy", "frac_high_entropy_writes", "entropy_delta"):
        w[c] = w[c].astype(float)
    w.loc[m, "mean_write_entropy"] = np.minimum(8.0, w.loc[m, "mean_write_entropy"] + 0.6 * level)
    w.loc[m, "frac_high_entropy_writes"] = np.minimum(1.0, w.loc[m, "frac_high_entropy_writes"] + 0.15 * level)
    w.loc[m, "entropy_delta"] = np.maximum(0.0, w.loc[m, "mean_write_entropy"] - 4.5)
    return w


def snippet(res: Dict, host: str, center_idx: int, before: int = 40, after: int = 80) -> Dict:
    """Compact per-window trace around one point, for the simulator page."""
    w = res["w"]
    hm = np.where(w["host_id"].values == host)[0]
    pos = int(np.searchsorted(hm, center_idx))
    sel = hm[max(0, pos - before): pos + after]
    t0 = w["window_start_ns"].values[center_idx]
    return {"t": [round(float((w["window_start_ns"].values[i] - t0) / 1e9), 1) for i in sel],
            "s": [round(float(res["s"][i]), 4) for i in sel],
            "d": [round(float(res["d"][i]), 3) for i in sel],
            "alert": [bool(res["alert"][i]) for i in sel],
            "label": [int(res["y"][i]) for i in sel]}
