"""Benign confounder bursts — legitimate bulk/high-entropy file activity.

Methodological purpose: real endpoints run backups, archivers, media exports,
encryption tools and builds. These produce exactly the surface signals naive
ransomware detectors key on (high write entropy, high op-rate, mass rename,
delete-after-write). Including them is what makes the benign class realistic,
the false-positive rate meaningful, and the evaluation non-trivial.

These events are labelled BENIGN. A detector that flags them is producing a
false positive, which is precisely what we want to measure.
"""
from __future__ import annotations

import numpy as np
from typing import List

from .schema import Event, LABEL_BENIGN
from .profiles import HostProfile


def emulate_confounder(profile: HostProfile, kind: str, cfg: dict,
                       start_s: float) -> List[Event]:
    """Emit a labelled-benign burst of bulk/high-entropy file activity."""
    rng = profile.rng
    events: List[Event] = []
    op_rate = profile.lambda_base * cfg["op_rate_mult"]
    dt_mean = 1.0 / max(op_rate, 1e-3)
    e_mean, e_std = cfg["entropy"]

    all_files = list(profile.files)
    if not all_files:
        return events
    rng.shuffle(all_files)
    n_target = max(1, int(len(all_files) * cfg["files_touched_frac"]))
    targets = all_files[:n_target]

    t = float(start_s)
    pid = int(rng.integers(1000, 9000))
    proc = cfg.get("process", "explorer.exe")
    session = f"{profile.host_id}-BENIGN-{kind}"
    rw = cfg.get("read_write_ratio", 1.0)

    def emit(op, path, ext, size, nbytes, entropy, ext_changed, depth):
        nonlocal t
        t += float(rng.exponential(dt_mean))
        events.append(Event(
            ts_ns=int(t * 1e9), host_id=profile.host_id, user_id=profile.user_id,
            role=profile.role, process=proc, pid=pid, operation=op, path=path,
            ext=ext, file_size=size, bytes=nbytes, entropy=entropy,
            ext_changed=ext_changed, dir_depth=depth, session_id=session,
            label=LABEL_BENIGN, family="",   # BENIGN by construction
        ))

    for path in targets:
        meta = profile.files.get(path) or {}
        ext = meta.get("ext", "dat")
        size = int(meta.get("size", 8192))
        depth = path.count("/")

        emit("QUERYINFO", path, ext, size, 0, float("nan"), False, depth)
        if rng.random() < rw:
            emit("READ", path, ext, size, size, float("nan"), False, depth)
        entropy = float(np.clip(rng.normal(e_mean, e_std), 0.0, 8.0))
        emit("WRITE", path, ext, size, max(64, size), entropy, False, depth)

        if rng.random() < cfg.get("rename_prob", 0.0):
            emit("RENAME", path, ext, size, 0, float("nan"), False, depth)
        if rng.random() < cfg.get("delete_original_prob", 0.0):
            emit("DELETE", path, ext, size, 0, float("nan"), False, depth)

    events.sort(key=lambda e: e.ts_ns)
    return events
