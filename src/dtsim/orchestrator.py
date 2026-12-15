"""Multi-host simulation driver.

Builds the ten host profiles, generates benign streams, injects the scheduled
benign confounders and ransomware bursts, and merges everything into one labelled
event table under the canonical schema.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from typing import List

from .schema import EVENT_COLUMNS
from .profiles import HostProfile, derive_seed
from .benign_generator import generate_benign
from .ransomware_emulator import emulate_ransomware
from .confounders import emulate_confounder


def load_configs(config_dir: Path):
    hosts_cfg = yaml.safe_load((config_dir / "hosts.yaml").read_text())
    rans_cfg = yaml.safe_load((config_dir / "ransomware_profiles.yaml").read_text())
    return hosts_cfg, rans_cfg


def build_profiles(hosts_cfg: dict, day: int = 0) -> List[HostProfile]:
    master = hosts_cfg["seed"]
    roles = hosts_cfg["roles"]
    diurnal = hosts_cfg["diurnal"]
    profiles = []
    for h in hosts_cfg["hosts"]:
        r = roles[h["role"]]
        p = HostProfile(
            host_id=h["id"], user_id=h["user"], role=h["role"],
            lambda_base=r["lambda_base"], ext_mix=r["ext_mix"],
            size_lognorm=r["size_lognorm"], entropy_mix=r["entropy_mix"],
            markov_bias=r["markov_bias"], n_dirs=h["n_dirs"],
            files_per_dir=h["files_per_dir"], diurnal=diurnal,
            master_seed=master, day=day,
            session_start_s=float(hosts_cfg.get("session_start_hour", 0)) * 3600,
            # the filesystem layout is its own stream, independent of behaviour
            rng=np.random.default_rng(derive_seed(master, h["id"], day, "fs")),
        )
        p.build_filesystem()
        profiles.append(p)
    return profiles


def generate_dataset(config_dir: Path, day: int = 0, progress=None) -> pd.DataFrame:
    """Emulator-track end-to-end: returns the labeled atomic event table.

    `progress(stage, info)` is an optional observer (used by the simulator's
    generation page). It only reads counts; it never touches the RNG streams, so
    the output is identical with or without it.
    """
    hosts_cfg, rans_cfg = load_configs(config_dir)
    return generate_from_configs(hosts_cfg, rans_cfg, day, progress)


def generate_from_configs(hosts_cfg: dict, rans_cfg: dict, day: int = 0,
                          progress=None) -> pd.DataFrame:
    """generate_dataset from already-loaded configs.

    The virtual twin (dt_system.py) uses this to simulate its own rehearsal days
    with a different seed and its own attack schedule.
    """
    report = progress or (lambda stage, info: None)
    duration_s = int(hosts_cfg["duration_hours"] * 3600)
    report("config", {"day": day, "n_hosts": len(hosts_cfg["hosts"]),
                      "duration_s": duration_s, "seed": hosts_cfg["seed"]})
    profiles = build_profiles(hosts_cfg, day)
    by_id = {p.host_id: p for p in profiles}
    for p in profiles:
        report("filesystem", {"host": p.host_id, "user": p.user_id, "role": p.role,
                              "dirs": len(p.dirs), "files": len(p.files)})

    all_events = []
    for p in profiles:
        p.rng = p.stream("benign")
        evs = generate_benign(p, duration_s)
        all_events.extend(evs)
        report("benign", {"host": p.host_id, "role": p.role, "events": len(evs)})

    # Benign confounders: legitimate bulk/high-entropy activity (backup, archive,
    # encrypted containers, builds). Labelled benign; they make the FPR real.
    conf_defs = hosts_cfg.get("confounders", {})
    for sched in hosts_cfg.get("confounder_schedule", []):
        p = by_id.get(sched["host"])
        cfg = conf_defs.get(sched["kind"])
        if p is not None and cfg:
            p.rng = p.stream(f"confounder:{sched['kind']}:{sched['start_s']}")
            evs = emulate_confounder(p, sched["kind"], cfg, sched["start_s"])
            all_events.extend(evs)
            report("confounder", {"host": p.host_id, "kind": sched["kind"],
                                  "start_s": sched["start_s"], "events": len(evs),
                                  "process": cfg.get("process", "")})

    high_entropy = rans_cfg["high_entropy_write"]
    for inj in rans_cfg["injections"]:
        p = by_id[inj["host"]]
        fam = inj["family"]
        fam_cfg = rans_cfg["families"][fam]
        p.rng = p.stream(f"ransomware:{fam}:{inj['start_s']}")
        evs = emulate_ransomware(p, fam, fam_cfg, high_entropy, inj["start_s"])
        all_events.extend(evs)
        report("ransomware", {"host": p.host_id, "family": fam,
                              "start_s": inj["start_s"], "events": len(evs),
                              "evasion": fam_cfg.get("evasion", "none")})

    df = pd.DataFrame([e.as_row() for e in all_events], columns=EVENT_COLUMNS)
    df = df.sort_values(["host_id", "ts_ns"]).reset_index(drop=True)
    report("merge", {"events": len(df),
                     "ransomware": int((df["label"] == "ransomware").sum())})
    return df
