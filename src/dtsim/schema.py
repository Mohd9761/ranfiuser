"""Shared event & feature schema for the DT-AI IDS testbed.

Both tracks (statistical benign generator + behavioral emulator, and the
real-VM capture agent) emit records in EVENT_COLUMNS, so every downstream
module (labeling, windowing, features, validation, export) is identical
regardless of how the data was produced.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from enum import Enum
from typing import Optional


class Op(str, Enum):
    """File-system operations captured by the twin's sensor."""
    OPEN = "OPEN"
    READ = "READ"
    WRITE = "WRITE"
    CREATE = "CREATE"
    RENAME = "RENAME"       # SETINFO/rename in Windows minifilter terms
    DELETE = "DELETE"
    CLOSE = "CLOSE"
    QUERYINFO = "QUERYINFO"
    SETINFO = "SETINFO"


# Canonical column order for the atomic event table.
EVENT_COLUMNS = [
    "ts_ns",         # int64 nanosecond timestamp (monotonic within a run)
    "host_id",       # str, e.g. "host-01"
    "user_id",       # str
    "role",          # str, behavioral profile
    "process",       # str, image name
    "pid",           # int
    "operation",     # Op value
    "path",          # str, logical file path
    "ext",           # str, file extension (no dot), "" if none
    "file_size",     # int64 bytes, current size of the target file
    "bytes",         # int64 bytes transferred by this op (READ/WRITE)
    "entropy",       # float bits/byte in [0, 8] for WRITE ops, else NaN
    "ext_changed",   # bool, extension differs from pre-op extension
    "dir_depth",     # int, depth of the path from the user root
    "session_id",    # str, activity session grouping
    "label",         # str, "benign" | "ransomware"
    "family",        # str, ransomware family or "" for benign
]

# Windowed feature columns (produced by features.py).
FEATURE_COLUMNS = [
    "window_start_ns", "window_end_ns", "host_id", "role",
    "ops_per_s", "read_ratio", "write_ratio", "create_ratio",
    "rename_ratio", "delete_ratio", "read_write_ratio",
    "distinct_dirs", "distinct_exts", "dir_traversal_breadth",
    "bytes_written_per_s", "mean_write_entropy", "frac_high_entropy_writes",
    "entropy_delta", "ext_change_rate", "rename_burst", "delete_burst",
    "n_events", "label", "family",
]

HIGH_ENTROPY_THRESHOLD = 7.5   # bits/byte; > this counts as "high entropy write"

LABEL_BENIGN = "benign"
LABEL_RANSOMWARE = "ransomware"


@dataclass
class Event:
    """One atomic file-operation event."""
    ts_ns: int
    host_id: str
    user_id: str
    role: str
    process: str
    pid: int
    operation: str
    path: str
    ext: str
    file_size: int
    bytes: int
    entropy: float
    ext_changed: bool
    dir_depth: int
    session_id: str
    label: str = LABEL_BENIGN
    family: str = ""

    def as_row(self) -> dict:
        return asdict(self)
