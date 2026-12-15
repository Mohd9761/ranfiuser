"""Model 1 (hybrid AI-IDS) vs Model 2 (DT-IDS: physical system + virtual digital twin).

  .venv/bin/python scripts/run_model2.py [--seeds 0 1 2] [--twin process|inproc]   -> results/model2.json

Protocol (online, day by day), repeated for every seed:
  days 1-2  initial training of the detector and the per-user baselines (enrolment)
  day 3     calibration of the alert thresholds: best alert F1 within a window-level
            false-alarm budget AND at most MAX_FALSE_ALERTS_PER_DAY false alert events
            per calibration day (the same rule for both models)
  days 4-6  online operation, evaluated day by day on identical windows

  Model 1  physical system alone: detector and thresholds fixed after day 3; baselines
           updated in place from confidently-benign windows (its diagram).
  Model 2  physical system that never changes itself + the virtual twin. After each
           online day the physical side SYNCs its windows and observations; the twin
           updates its baseline copy within a drift cap, rehearses emulated
           ransomware on a replica of the users, retrains, recalibrates on the labelled
           calibration day plus replica days, and GATES the new knowledge against the
           deployed one (more false alerts or lower F1 -> keep the deployed detector and
           thresholds, refresh only the baselines). The approved knowledge is fed BACK
           for the next day. Day 4 is identical for both models by construction.

With --twin process (default) the twin runs as a separate process reached over TCP
(dtsim/twin_service.py); every Sync and Feedback exchange is timed and sized.

Slow-poisoning scenario (note 7, seed 0, Model 1 detector): one user's benign windows
are made gradually busier on days 4-5 so the in-place baseline drifts, then the day-6
attack on that user is scored with a reference, an uncapped and a capped baseline.

Labels of online days are used only to score the models, never by either system.
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

np.seterr(all="ignore")

from dtsim.dt_system import (CALIBRATION_REPLICA_DAYS, CONFIDENT_BENIGN_S, DRIFT_CAP, GATE_F1_TOLERANCE,
                             K_CONSECUTIVE, MAX_FALSE_ALERTS_PER_DAY, MAX_FPR, SEQ_LEN, TH_S_MAX,
                             HybridDetector, PhysicalSystem, VirtualTwin, alert_metrics, calibrate_alert,
                             k_consecutive, poison_windows, refit_baselines, snippet, training_sequences)
from dtsim.experiments import DAY_NS
from dtsim.orchestrator import load_configs
from dtsim.schema import LABEL_RANSOMWARE
from dtsim.twin_service import TwinClient, to_parquet_bytes

POISON_LEVELS = (4.0, 10.0)   # days 4 and 5; v1 used (1.0, 2.5), which never reached the drift cap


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


class InprocTwin:
    """Same interface as TwinClient, without a process boundary (lower memory)."""

    def __init__(self, cfg):
        self.t = VirtualTwin(cfg["hosts_cfg"], cfg["rans_cfg"], pd.read_parquet(io.BytesIO(cfg["train"])),
                             pd.read_parquet(io.BytesIO(cfg["calib"])), pd.read_parquet(io.BytesIO(cfg["pool"])),
                             window_s=cfg["window_s"], seed=cfg["seed"], drift_cap=cfg["drift_cap"],
                             epochs=cfg["epochs"])

    def call(self, *msg, raw_reply=False):
        t0 = time.perf_counter()
        op = msg[0]
        if op == "set_knowledge":
            out = self.t.set_knowledge(pickle.loads(msg[1]))
        elif op == "sync":
            _, day, wb, s, flag, scored = msg
            out = self.t.sync(day, pd.read_parquet(io.BytesIO(wb)), s, flag, scored)
        elif op == "step":
            out = {"rehearsal": self.t.rehearse(msg[1]), "retrain": self.t.retrain()}
        elif op == "knowledge":
            out = pickle.dumps(self.t.feedback(), protocol=pickle.HIGHEST_PROTOCOL)
        else:
            out = {"ok": True}
        sent = len(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
        recv = len(out) if isinstance(out, bytes) else len(pickle.dumps(out))
        return out, {"sent_bytes": sent, "received_bytes": recv, "round_trip_s": round(time.perf_counter() - t0, 4)}

    def close(self):
        pass


def run_seed(seed, w, days, hosts_cfg, rans_cfg, args, keep_traces):
    train_days, calib_day, online_days = days[:2], days[2], days[3:]
    tr = w[w["day"].isin(train_days)].drop(columns="day")
    ca = w[w["day"] == calib_day].drop(columns="day")
    window_s = float(args.window.rstrip("s"))

    import gc
    pool0 = tr[tr["label"] != LABEL_RANSOMWARE]
    enrol = refit_baselines(pool0)

    # Start the twin and hand it its data BEFORE the physical side trains: twice the
    # run was killed for memory at the moment the twin loaded its copy of the training
    # data while this process still held the training arrays of the initial detector.
    cfg = {"hosts_cfg": hosts_cfg, "rans_cfg": rans_cfg, "train": to_parquet_bytes(tr),
           "calib": to_parquet_bytes(ca), "pool": to_parquet_bytes(pool0), "window_s": window_s,
           "seed": seed, "drift_cap": args.drift_cap, "epochs": args.epochs}
    proc = None
    if args.twin == "process":
        port = args.port + seed
        key = secrets.token_hex(16)
        proc = subprocess.Popen([sys.executable, "-u", "-m", "dtsim.twin_service", "--host", "127.0.0.1",
                                 "--port", str(port), "--authkey", key],
                                cwd=str(ROOT / "src"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        client = TwinClient(("127.0.0.1", port), key.encode())
        _, init_io = client.call("init", cfg)
    else:
        client = InprocTwin(cfg)
        init_io = {"sent_bytes": sum(len(cfg[k]) for k in ("train", "calib", "pool")), "round_trip_s": 0.0}
    del cfg
    gc.collect()

    t = time.time()
    Xs, ys, F = training_sequences([tr], seed=seed)
    n_train_seq = int(len(ys))
    det0 = HybridDetector(seed=seed, epochs=args.epochs).fit(Xs, ys, F)
    del Xs, ys, F                      # the training arrays are not needed after fitting
    gc.collect()
    tmp = PhysicalSystem(det0, enrol, pool0, 0.5, np.inf, "calibration", update_baselines=False)
    wc, _, yc, sc, dc, _ = tmp.score(ca)
    cal0 = calibrate_alert(wc, yc, sc, dc, max_false_alerts=MAX_FALSE_ALERTS_PER_DAY, max_th_s=TH_S_MAX)
    del tmp, wc, yc, sc, dc
    gc.collect()
    log(f"[seed {seed}] initial detector on {n_train_seq:,} sequences in {time.time() - t:.0f}s; "
        f"th_s={cal0['th_s']:.4f} th_d={cal0['th_d']} (calibration false alerts {cal0['false_alerts']})")

    # the twin needs to know what the physical system runs, to gate its first update
    client.call("set_knowledge", pickle.dumps({"detector": det0, "th_s": cal0["th_s"], "th_d": cal0["th_d"],
                                               "baselines": enrol}, protocol=pickle.HIGHEST_PROTOCOL))

    m1 = PhysicalSystem(det0, enrol, pool0, cal0["th_s"], cal0["th_d"], "Model 1", update_baselines=True)
    m2 = PhysicalSystem(det0, enrol, pool0, cal0["th_s"], cal0["th_d"], "Model 2 physical", update_baselines=False)

    out = {"seed": seed, "initial": {"th_s": cal0["th_s"], "th_d": cal0["th_d"],
                                     "calibration_f1": round(cal0["f1"], 4), "train_sequences": n_train_seq,
                                     "calibration_false_alerts": cal0["false_alerts"]},
           "twin_init_io": init_io, "days": [], "twin_log": []}
    pooled = {k: {"y": [], "s": [], "a": [], "w": []} for k in ("model1", "model1_no_d", "model2")}
    try:
        for i, day in enumerate(online_days):
            wd = w[w["day"] == day].drop(columns="day")
            r1 = m1.process_day(wd)
            t_day_end = time.perf_counter()
            r2 = m2.process_day(wd)
            a1n = k_consecutive(r1["s"] >= m1.th_s, r1["w"]["host_id"].values)
            row = {"day": day + 1, "model2_deployed_detector": m2.deployments,
                   "thresholds": {"model1": [m1.th_s, m1.th_d], "model2": [m2.th_s, m2.th_d]}}
            for key, res, alert in (("model1", r1, r1["alert"]), ("model1_no_d", r1, a1n), ("model2", r2, r2["alert"])):
                met = alert_metrics(res["w"], res["y"], res["s"], alert)
                row[key] = strip(met)
                pooled[key]["y"].append(res["y"]); pooled[key]["s"].append(res["s"])
                pooled[key]["a"].append(alert)
                # only the columns alert_metrics needs: keeping whole day tables for three
                # models held ~9 copies of 282k x 24 columns and the run was killed for memory
                slim = res["w"][["host_id", "family", "window_start_ns"]]
                pooled[key]["w"].append(slim.assign(host_id=slim["host_id"] + f"@{day}"))
            log(f"[seed {seed} day {day + 1}] M1 F1={row['model1']['f1']:.3f} FA={row['model1']['false_alerts']} "
                f"| M2 F1={row['model2']['f1']:.3f} FA={row['model2']['false_alerts']} "
                f"ep {row['model2']['episodes_detected']}/{row['model2']['episodes']}")
            if keep_traces:
                traces = []
                for ep_start in np.where((r1["y"] == 1) & (np.r_[0, r1["y"][:-1]] == 0))[0]:
                    host = r1["w"]["host_id"].values[ep_start]
                    s1, s2 = snippet(r1, host, ep_start), snippet(r2, host, ep_start)
                    traces.append({"host": host, "family": r1["w"]["family"].values[ep_start],
                                   "t": s1["t"], "label": s1["label"], "d": s1["d"],
                                   "s_model1": s1["s"], "alert_model1": s1["alert"],
                                   "s_model2": s2["s"], "alert_model2": s2["alert"]})
                row["traces"] = traces
            out["days"].append(row)
            del r1, a1n                 # Model 1's day tables are no longer needed
            gc.collect()

            if i < len(online_days) - 1:
                entry = {"after_day": day + 1}
                # the twin sees no ground truth: labels are read by the evaluation above only
                telemetry = r2["w"].drop(columns=["label", "family"])
                assert "label" not in telemetry.columns and "family" not in telemetry.columns
                wb = to_parquet_bytes(telemetry)
                sync_reply, sync_io = client.call("sync", day, wb, r2["s"], r2["flag"], r2["scored"])
                entry["sync"] = dict(sync_reply, transport=sync_io, windows_parquet_bytes=len(wb))
                step_reply, step_io = client.call("step", day)
                entry["rehearsal"], entry["retrain"] = step_reply["rehearsal"], step_reply["retrain"]
                entry["step_io"] = step_io
                kb, fb_io = client.call("knowledge", raw_reply=True)
                t = time.perf_counter()
                m2.deploy(pickle.loads(kb))
                deploy_s = time.perf_counter() - t
                entry["feedback"] = {"deployed_for_day": online_days[i + 1] + 1, "th_s": m2.th_s, "th_d": m2.th_d,
                                     "knowledge_bytes": len(kb), "transport": fb_io,
                                     "deploy_s": round(deploy_s, 4),
                                     "staleness_s": round(time.perf_counter() - t_day_end, 1)}
                fid = (entry["rehearsal"].get("fidelity") or {}).get("fidelity")
                g = entry["retrain"].get("gate", {})
                log(f"  [twin] sync {len(wb) / 1e6:.1f} MB in {sync_io['round_trip_s']:.2f}s "
                    f"({entry['sync']['confident_benign']:,} confident, {entry['sync']['users_capped']} users capped) | "
                    f"retrain {entry['retrain']['seconds']:.0f}s | candidate th_s={entry['retrain']['th_s']:.4f} "
                    f"FA {g.get('candidate', {}).get('false_alerts')} vs current FA {g.get('current', {}).get('false_alerts')} "
                    f"-> {g.get('decision')} | deployed th_s={m2.th_s:.4f} th_d={m2.th_d} | fidelity {fid}")
                out["twin_log"].append(entry)
            # checkpoint after every online day: a 2 h seed was lost once when the
            # system killed the run for memory before the seed-level save
            part = Path(args.out).with_name(f"{Path(args.out).stem}_partial_seed{seed}.json")
            part.parent.mkdir(parents=True, exist_ok=True)      # next to --out, never over the live partials
            part.write_text(
                json.dumps(clean({k: v for k, v in out.items() if k != "_det0"}), indent=1, allow_nan=False))
    finally:
        client.close()
        if proc is not None:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    def pool(key, from_idx):
        P = pooled[key]
        m = alert_metrics(pd.concat(P["w"][from_idx:], ignore_index=True), np.concatenate(P["y"][from_idx:]),
                          np.concatenate(P["s"][from_idx:]), np.concatenate(P["a"][from_idx:]))
        m.pop("episode_detail", None)
        return strip(m)
    out["pooled_all_online_days"] = {k: pool(k, 0) for k in pooled}
    out["pooled_after_feedback"] = {k: pool(k, 1) for k in pooled}
    out["_det0"] = det0
    return out


def poisoning_scenario(seed_out, w, days, args):
    """Note 7: can an attacker raise one user's baseline and then strike unnoticed?"""
    host = args.poison_host
    train_days, calib_day, online_days = days[:2], days[2], days[3:]
    tr = w[w["day"].isin(train_days)].drop(columns="day")
    pool0 = tr[tr["label"] != LABEL_RANSOMWARE]
    enrol = refit_baselines(pool0)
    det0 = seed_out["_det0"]
    th_s, th_d = seed_out["initial"]["th_s"], seed_out["initial"]["th_d"]
    levels = {online_days[0]: POISON_LEVELS[0], online_days[1]: POISON_LEVELS[1]}   # ramp up, then strike
    res = {"host": host, "levels": {str(d + 1): v for d, v in levels.items()}, "drift_cap": args.drift_cap,
           "note": "reference = same baseline updating with no poisoning; admitted = poisoned windows "
                   "the physical system judged confidently benign and added to the baseline"}
    for name, cap, poison in (("reference_no_poisoning", None, False), ("uncapped", None, True),
                              ("capped", args.drift_cap, True)):
        ps = PhysicalSystem(det0, enrol, pool0, th_s, th_d, name, update_baselines=True,
                            enrol=enrol if cap is not None else None, drift_cap=cap)
        admitted, poisoned, capped_users = 0, 0, 0
        for d in online_days[:2]:
            wd = w[w["day"] == d].drop(columns="day")
            if poison:
                wd = poison_windows(wd, host, levels[d])
            rr = ps.process_day(wd)
            hm_d = (rr["w"]["host_id"].values == host) & (rr["y"] == 0)
            poisoned += int(hm_d.sum()) if poison else 0
            admitted += int((rr["confident"] & hm_d).sum()) if poison else 0
            capped_users = max(capped_users, rr["capped_users"])
        r = ps.process_day(w[w["day"] == online_days[2]].drop(columns="day"))
        hm = r["w"]["host_id"].values == host
        y, dd = r["y"][hm], r["d"][hm]
        fl = dd >= th_d if np.isfinite(th_d) else np.zeros(hm.sum(), bool)
        b = ps.twin.baselines.get(host)
        b0 = enrol.baselines.get(host)
        res[name] = {
            "poisoned_windows": poisoned, "admitted_to_baseline": admitted, "users_capped": capped_users,
            "attack_windows": int(y.sum()),
            "attack_windows_flagged_by_d": int((fl & (y == 1)).sum()),
            "median_d_on_attack": float(np.median(dd[y == 1])) if y.any() else None,
            "median_d_on_benign": float(np.median(dd[y == 0])) if (y == 0).any() else None,
            "alert_windows_on_attack": int((r["alert"][hm] & (y == 1)).sum()),
            "threshold_growth": float(b.threshold / b0.threshold) if b is not None and b0 is not None else None,
            "mean_shift_in_enrolment_std": float(np.mean(np.abs(b.mean - b0.mean) / (b0.std + 1e-9)))
            if b is not None and b0 is not None else None,
            "max_shift_in_enrolment_std": float(np.max(np.abs(b.mean - b0.mean) / (b0.std + 1e-9)))
            if b is not None and b0 is not None else None,
        }
    return res


def summarise(seed_runs):
    out = {}
    for model in ("model1", "model1_no_d", "model2"):
        for scope in ("pooled_after_feedback", "pooled_all_online_days"):
            vals = {k: [r[scope][model][k] for r in seed_runs if r[scope][model].get(k) is not None]
                    for k in ("f1", "recall", "precision", "false_alerts", "median_seconds_to_alert", "episodes_detected")}
            out.setdefault(scope, {})[model] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
                                                for k, v in vals.items() if v}
    tl = [e for r in seed_runs for e in r["twin_log"]]
    if tl:
        g = lambda f: [f(e) for e in tl if f(e) is not None]
        stat = lambda v: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} if v else None
        out["sync_feedback_metrics"] = {
            "sync_payload_mb": stat(g(lambda e: e["sync"]["windows_parquet_bytes"] / 1e6)),
            "sync_round_trip_s": stat(g(lambda e: e["sync"]["transport"]["round_trip_s"])),
            "twin_baseline_update_s": stat(g(lambda e: e["sync"]["seconds"])),
            "twin_rehearsal_s": stat(g(lambda e: e["rehearsal"]["seconds"])),
            "twin_retrain_s": stat(g(lambda e: e["retrain"]["seconds"])),
            "knowledge_payload_mb": stat(g(lambda e: e["feedback"]["knowledge_bytes"] / 1e6)),
            "feedback_round_trip_s": stat(g(lambda e: e["feedback"]["transport"]["round_trip_s"])),
            "deploy_s": stat(g(lambda e: e["feedback"]["deploy_s"])),
            "staleness_s": stat(g(lambda e: e["feedback"]["staleness_s"])),
            "twin_fidelity": stat(g(lambda e: (e["rehearsal"].get("fidelity") or {}).get("fidelity"))),
            "users_capped": stat(g(lambda e: e["sync"]["users_capped"])),
        }
        decisions = [e["retrain"].get("gate", {}).get("decision") for e in tl]
        out["gate_decisions"] = {d: decisions.count(d) for d in set(decisions) if d}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="1s")
    ap.add_argument("--out", default=str(ROOT / "results" / "model2.json"))
    ap.add_argument("--data", default=str(ROOT / "dataset"))
    ap.add_argument("--epochs", type=int, default=14, help="lower only for a smoke test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--twin", choices=["process", "inproc"], default="process")
    ap.add_argument("--port", type=int, default=6001)
    ap.add_argument("--drift-cap", type=float, default=DRIFT_CAP)
    ap.add_argument("--poison-host", default="host-10")
    ap.add_argument("--skip-poison", action="store_true")
    args = ap.parse_args()
    t_all = time.time()

    w = pd.read_parquet(Path(args.data) / f"windows_{args.window}.parquet")
    w["day"] = (w["window_start_ns"] // DAY_NS).astype(int)
    days = sorted(int(d) for d in w["day"].unique())
    hosts_cfg, rans_cfg = load_configs(ROOT / "config")
    log(f"protocol: train days {[d + 1 for d in days[:2]]} | calibration {days[2] + 1} | online "
        f"{[d + 1 for d in days[3:]]} | seeds {args.seeds} | twin {args.twin} | drift cap {args.drift_cap} | "
        f"false alerts/calibration day <= {MAX_FALSE_ALERTS_PER_DAY} | gate on")

    base = {"protocol": {"train_days": [d + 1 for d in days[:2]], "calibration_day": days[2] + 1,
                         "online_days": [d + 1 for d in days[3:]], "seq_len": SEQ_LEN,
                         "k_consecutive": K_CONSECUTIVE, "confident_benign_s": CONFIDENT_BENIGN_S,
                         "max_fpr": MAX_FPR, "max_false_alerts_per_calibration_day": MAX_FALSE_ALERTS_PER_DAY,
                         "calibration_replica_days": CALIBRATION_REPLICA_DAYS, "gate": True,
                         "gate_f1_tolerance": GATE_F1_TOLERANCE, "poison_levels": POISON_LEVELS,
                         "th_s_max": TH_S_MAX, "drift_cap": args.drift_cap, "seeds": args.seeds, "version": 3,
                         "seed": args.seeds[0], "window": args.window, "twin": args.twin, "epochs": args.epochs}}
    seed_runs = []
    out_path = Path(args.out)

    def save(final=False):
        first = seed_runs[0]
        doc = dict(base)
        # seed-0 detail keeps the keys the simulator page reads
        doc.update({k: first[k] for k in ("initial", "days", "twin_log", "pooled_all_online_days",
                                            "pooled_after_feedback", "twin_init_io")})
        doc["per_seed"] = [{k: r[k] for k in ("seed", "initial", "pooled_after_feedback", "pooled_all_online_days")}
                           for r in seed_runs]
        doc["summary_over_seeds"] = summarise(seed_runs)
        if "poisoning" in base:
            doc["poisoning"] = base["poisoning"]
        doc["seconds"] = round(time.time() - t_all, 1)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(clean(doc), indent=1, allow_nan=False))

    for n, seed in enumerate(args.seeds):
        r = run_seed(seed, w, days, hosts_cfg, rans_cfg, args, keep_traces=(n == 0))
        if n == 0 and not args.skip_poison:
            base["poisoning"] = poisoning_scenario(r, w, days, args)
            p = base["poisoning"]
            log(f"poisoning {p['host']}: reference d on attack {p['reference_no_poisoning']['median_d_on_attack']:.2f} | "
                f"uncapped {p['uncapped']['median_d_on_attack']:.2f} (max shift {p['uncapped']['max_shift_in_enrolment_std']:.2f} std) | "
                f"capped {p['capped']['median_d_on_attack']:.2f} (max shift {p['capped']['max_shift_in_enrolment_std']:.2f} std, "
                f"{p['capped']['users_capped']} users capped)")
        r.pop("_det0", None)
        seed_runs.append(r)
        save()
        pa = r["pooled_after_feedback"]
        log(f"[seed {seed} done] after feedback: M1 F1={pa['model1']['f1']:.3f} FA={pa['model1']['false_alerts']} | "
            f"M2 F1={pa['model2']['f1']:.3f} FA={pa['model2']['false_alerts']}")
    save(final=True)
    log(f"done in {time.time() - t_all:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
