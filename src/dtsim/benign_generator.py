"""Statistical benign file-operation stream for one host over one day.

Non-homogeneous Poisson arrivals + Markov op sequences + log-normal sizes +
Gaussian-mixture write entropy + Zipfian directory access. Fully seeded.
"""
from __future__ import annotations

import numpy as np
from typing import Iterator, List

from .schema import Event, Op, LABEL_BENIGN
from .profiles import HostProfile, markov_matrix, MARKOV_STATES

# processes a benign user role tends to run (purely cosmetic labels)
ROLE_PROCS = {
    "office": ["WINWORD.EXE", "EXCEL.EXE", "POWERPNT.EXE", "explorer.exe", "OUTLOOK.EXE"],
    "developer": ["Code.exe", "python.exe", "node.exe", "git.exe", "explorer.exe"],
    "designer": ["Photoshop.exe", "Illustrator.exe", "explorer.exe", "AcroRd32.exe"],
    "analyst": ["EXCEL.EXE", "python.exe", "jupyter.exe", "explorer.exe", "AcroRd32.exe"],
    "manager": ["OUTLOOK.EXE", "WINWORD.EXE", "AcroRd32.exe", "explorer.exe", "POWERPNT.EXE"],
}


def generate_benign(profile: HostProfile, duration_s: int) -> List[Event]:
    """Produce a labeled-benign event stream for one host."""
    rng = profile.rng
    M = markov_matrix(profile.markov_bias)
    procs = ROLE_PROCS.get(profile.role, ["explorer.exe"])
    events: List[Event] = []

    t = 0.0
    state = MARKOV_STATES.index("OPEN")
    session = 0
    cur_dir = profile.zipf_dir()
    cur_file = profile.pick_file_in(cur_dir)
    pid = int(rng.integers(1000, 9000))
    proc = str(rng.choice(procs))
    ops_in_session = 0

    while t < duration_s:
        dt = profile.sample_interarrival(t)
        t += dt
        if t >= duration_s:
            break

        op_name = MARKOV_STATES[state]
        meta = profile.files.get(cur_file) or {}
        ext = meta.get("ext", "tmp")
        size = int(meta.get("size", 4096))
        nbytes = 0
        entropy = float("nan")
        ext_changed = False
        path = cur_file

        if op_name == "READ":
            nbytes = min(size, int(rng.integers(512, 1 << 16)))
        elif op_name == "WRITE":
            nbytes = int(rng.integers(256, 1 << 16))
            entropy = profile.sample_write_entropy()
            size = size + int(rng.integers(-nbytes // 2, nbytes)) if size else nbytes
            size = max(64, size)
            profile.files.setdefault(cur_file, {"ext": ext, "depth": cur_dir.count("/")})["size"] = size
        elif op_name == "CREATE":
            newext = str(rng.choice(list(profile.ext_mix)))
            path = f"{cur_dir}/new{int(rng.integers(0, 99999)):05d}.{newext}"
            size = int(np.exp(rng.normal(*profile.size_lognorm)))
            size = max(64, size)
            profile.files[path] = {"ext": newext, "size": size, "depth": cur_dir.count("/")}
            cur_file = path
            ext = newext
        elif op_name == "RENAME" or op_name == "SETINFO":
            # benign rename: occasional, same extension usually
            if rng.random() < 0.1:
                newext = str(rng.choice(list(profile.ext_mix)))
                ext_changed = newext != ext
                ext = newext
        elif op_name == "DELETE":
            if cur_file in profile.files:
                del profile.files[cur_file]

        depth = cur_dir.count("/")
        events.append(Event(
            ts_ns=int(t * 1e9),
            host_id=profile.host_id, user_id=profile.user_id, role=profile.role,
            process=proc, pid=pid, operation=op_name, path=path, ext=ext,
            file_size=size, bytes=nbytes, entropy=entropy, ext_changed=ext_changed,
            dir_depth=depth, session_id=f"{profile.host_id}-s{session:04d}",
            label=LABEL_BENIGN, family="",
        ))

        # advance Markov state
        state = int(rng.choice(len(MARKOV_STATES), p=M[state]))
        ops_in_session += 1

        # occasionally switch working file/dir/session (new "task")
        if op_name == "CLOSE" and rng.random() < 0.4:
            cur_dir = profile.zipf_dir()
            cur_file = profile.pick_file_in(cur_dir)
            if ops_in_session > rng.integers(20, 120):
                session += 1
                ops_in_session = 0
                pid = int(rng.integers(1000, 9000))
                proc = str(rng.choice(procs))

    return events
