"""Per-host behavioral profile: builds the file tree and the statistical
distributions a host draws from. Everything is seeded for reproducibility.
"""
from __future__ import annotations

import hashlib

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List


def derive_seed(master_seed: int, host_id: str, day: int = 0,
                component: str = "") -> int:
    """Deterministic seed for one (host, day, component) stream.

    `component` gives each generator its OWN random stream. Without it, benign
    behaviour, confounders and ransomware all draw sequentially from a single
    per-host generator, so changing (say) the confounder schedule shifts the
    stream and silently changes the benign data too — which makes it impossible
    to vary one factor of the dataset in isolation. Uses a stable hash (Python's
    ``hash`` is salted per process for str) so runs are reproducible across
    processes.
    """
    key = f"{master_seed}|{host_id}|{day}|{component}".encode()
    return int(hashlib.blake2b(key, digest_size=4).hexdigest(), 16)


@dataclass
class HostProfile:
    host_id: str
    user_id: str
    role: str
    lambda_base: float
    ext_mix: Dict[str, float]
    size_lognorm: List[float]
    entropy_mix: List[List[float]]     # [[w, mean, std], ...]
    markov_bias: str
    n_dirs: int
    files_per_dir: int
    diurnal: List[float]
    master_seed: int = 0
    day: int = 0
    session_start_s: float = 0.0       # clock time of t=0 on the diurnal curve
    rng: np.random.Generator = field(repr=False, default=None)
    dirs: List[str] = field(default_factory=list, repr=False)
    files: Dict[str, dict] = field(default_factory=dict, repr=False)  # path -> {ext, size}

    # Per-component RNG streams. Each generator draws from its own stream so
    # that changing one component of the dataset does not perturb the others.
    def stream(self, component: str) -> np.random.Generator:
        return np.random.default_rng(
            derive_seed(self.master_seed, self.host_id, self.day, component))

    def build_filesystem(self):
        """Create the user's initial directory tree with a Zipfian hot-set."""
        exts = list(self.ext_mix)
        probs = np.array([self.ext_mix[e] for e in exts], dtype=float)
        probs = probs / probs.sum()
        self.dirs = [f"C:/Users/{self.user_id}/work/dir{d:02d}" for d in range(self.n_dirs)]
        for d in self.dirs:
            depth = d.count("/")
            for f in range(self.files_per_dir):
                ext = self.rng.choice(exts, p=probs)
                size = int(np.exp(self.rng.normal(*self.size_lognorm)))
                size = max(64, size)
                path = f"{d}/file{f:03d}.{ext}"
                self.files[path] = {"ext": ext, "size": size, "depth": depth}

    # ---- statistical draws ---------------------------------------------------
    def diurnal_multiplier(self, t_seconds: float) -> float:
        bucket = int(((t_seconds + self.session_start_s) % 86400) / 7200) % len(self.diurnal)
        return self.diurnal[bucket]

    def sample_interarrival(self, t_seconds: float) -> float:
        """Non-homogeneous Poisson: exponential inter-op time with diurnal rate."""
        lam = self.lambda_base * max(self.diurnal_multiplier(t_seconds), 1e-3)
        return float(self.rng.exponential(1.0 / lam))

    def sample_write_entropy(self) -> float:
        comps = np.array(self.entropy_mix, dtype=float)
        w = comps[:, 0] / comps[:, 0].sum()
        k = self.rng.choice(len(comps), p=w)
        val = self.rng.normal(comps[k, 1], comps[k, 2])
        return float(np.clip(val, 0.0, 8.0))

    def zipf_dir(self) -> str:
        """Users touch a few hot folders far more than the rest (Zipf)."""
        n = len(self.dirs)
        ranks = np.arange(1, n + 1)
        p = 1.0 / ranks
        p = p / p.sum()
        # shuffle which dirs are "hot" but deterministically per host
        idx = self.rng.choice(n, p=p)
        return self.dirs[idx]

    def pick_file_in(self, directory: str) -> str:
        candidates = [p for p in self.files if p.startswith(directory + "/")]
        if not candidates:
            candidates = list(self.files)
        return self.rng.choice(candidates)


# Markov operation-sequence matrices keyed by role bias. States index into
# this order:
MARKOV_STATES = ["OPEN", "READ", "WRITE", "CREATE", "RENAME", "DELETE", "CLOSE", "QUERYINFO", "SETINFO"]


def markov_matrix(bias: str) -> np.ndarray:
    """Return a row-stochastic transition matrix over MARKOV_STATES."""
    n = len(MARKOV_STATES)
    M = np.full((n, n), 0.01)
    i = {s: k for k, s in enumerate(MARKOV_STATES)}
    # baseline open->read/query->write/close cycles
    M[i["OPEN"], i["READ"]] = 0.45
    M[i["OPEN"], i["QUERYINFO"]] = 0.25
    M[i["OPEN"], i["WRITE"]] = 0.20
    M[i["READ"], i["READ"]] = 0.30
    M[i["READ"], i["CLOSE"]] = 0.35
    M[i["READ"], i["WRITE"]] = 0.20
    M[i["WRITE"], i["WRITE"]] = 0.25
    M[i["WRITE"], i["CLOSE"]] = 0.50
    M[i["QUERYINFO"], i["READ"]] = 0.40
    M[i["QUERYINFO"], i["CLOSE"]] = 0.40
    M[i["CLOSE"], i["OPEN"]] = 0.55
    M[i["CLOSE"], i["CREATE"]] = 0.15
    M[i["CREATE"], i["WRITE"]] = 0.70
    M[i["RENAME"], i["CLOSE"]] = 0.60
    M[i["DELETE"], i["OPEN"]] = 0.50
    M[i["SETINFO"], i["CLOSE"]] = 0.60

    if bias == "bursty":     # developers: more create/delete of temp/build artifacts
        M[i["CLOSE"], i["CREATE"]] = 0.30
        M[i["CLOSE"], i["DELETE"]] = 0.15
        M[i["CREATE"], i["WRITE"]] = 0.75
    elif bias == "readheavy":
        M[i["OPEN"], i["READ"]] = 0.60
        M[i["READ"], i["READ"]] = 0.40
        M[i["WRITE"], i["CLOSE"]] = 0.60
    elif bias == "readwrite":
        pass  # balanced baseline

    M = M / M.sum(axis=1, keepdims=True)
    return M
