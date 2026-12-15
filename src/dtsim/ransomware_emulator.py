"""SAFE behavioral emulator of ransomware file-operation SIGNATURES.

This module contains NO cryptography, NO key handling, NO persistence, NO
network, and NO propagation. It only *emits telemetry records* (schema.Event)
that reproduce the statistical file-operation pattern of ransomware phases, so
the detection pipeline can be built and validated without any real malware.
It is a measurement instrument, not a weapon: it emits telemetry records only.
"""
from __future__ import annotations

import numpy as np
from typing import List

from .schema import Event, LABEL_RANSOMWARE
from .profiles import HostProfile


def emulate_ransomware(profile: HostProfile, family: str, fam_cfg: dict,
                       high_entropy: List[float], start_s: float) -> List[Event]:
    """Emit a labeled-ransomware event burst for one host starting at start_s.

    Models: fast directory traversal, read->high-entropy-write, optional
    rename/extension-change, delete-original, across a large fraction of the
    user's files. Timing is compressed (high op rate) — the ransomware signature.
    """
    rng = profile.rng
    events: List[Event] = []
    op_rate = profile.lambda_base * fam_cfg["op_rate_mult"]  # ops/s during attack
    dt_mean = 1.0 / max(op_rate, 1e-3)
    # Evasive families override the near-max entropy of classic crypto-ransomware
    # (format-preserving, entropy-sharing and throttled variants).
    he_mean, he_std = fam_cfg.get("entropy_override", high_entropy)

    # target set: a fraction of the user's files, ordered by traversal strategy
    all_files = list(profile.files)
    rng.shuffle(all_files)
    n_target = int(len(all_files) * fam_cfg["files_touched_frac"])
    targets = all_files[:max(1, n_target)]
    if fam_cfg["traversal"] == "breadth_first":
        targets.sort(key=lambda p: (p.count("/"), p))     # shallow dirs first
    else:
        targets.sort(key=lambda p: (-p.count("/"), p))    # deep dirs first

    t = float(start_s)
    pid = int(rng.integers(1000, 9000))
    proc = "svc%04x.exe" % int(rng.integers(0, 0xFFFF))    # generic unknown process
    session = f"{profile.host_id}-ATTACK-{family}"
    reads_before = fam_cfg.get("reads_before_write", 1.0)
    partial = fam_cfg.get("partial_write_frac", 1.0)

    def emit(op, path, ext, size, nbytes, entropy, ext_changed, depth):
        nonlocal t
        t += float(rng.exponential(dt_mean))
        events.append(Event(
            ts_ns=int(t * 1e9), host_id=profile.host_id, user_id=profile.user_id,
            role=profile.role, process=proc, pid=pid, operation=op, path=path,
            ext=ext, file_size=size, bytes=nbytes, entropy=entropy,
            ext_changed=ext_changed, dir_depth=depth, session_id=session,
            label=LABEL_RANSOMWARE, family=family,
        ))

    for path in targets:
        meta = profile.files.get(path, {"ext": "dat", "size": 8192, "depth": path.count("/")})
        ext = meta["ext"]
        size = int(meta["size"])
        depth = path.count("/")

        # traversal touch (QUERYINFO/OPEN)
        emit("QUERYINFO", path, ext, size, 0, float("nan"), False, depth)
        # read phase (may be partial for intermittent families)
        if rng.random() < reads_before:
            emit("READ", path, ext, size, int(size * partial), float("nan"), False, depth)
        # transform-write: high-entropy overwrite
        write_bytes = max(64, int(size * partial))
        entropy = float(np.clip(rng.normal(he_mean, he_std), 0.0, 8.0))
        emit("WRITE", path, ext, size, write_bytes, entropy, False, depth)

        new_ext = ext
        ext_changed = False
        if rng.random() < fam_cfg["rename_prob"]:
            if rng.random() < fam_cfg["ext_change_prob"] and fam_cfg["new_ext"]:
                new_ext = fam_cfg["new_ext"]
                ext_changed = True
            emit("RENAME", path + ("." + new_ext if ext_changed else ""), new_ext,
                 size, 0, float("nan"), ext_changed, depth)
        if rng.random() < fam_cfg["delete_original_prob"]:
            emit("DELETE", path, ext, size, 0, float("nan"), False, depth)

    events.sort(key=lambda e: e.ts_ns)
    return events
