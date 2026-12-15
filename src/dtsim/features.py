"""Windowed feature engineering: atomic events -> sliding-window feature rows.

Feature set follows ShieldFS / RansomRadar / RanSMAP: operation-rate mix,
directory-traversal breadth, write-entropy statistics, rename/delete bursts.
A window is labeled 'ransomware' iff it contains >= 1 ransomware event.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import FEATURE_COLUMNS, HIGH_ENTROPY_THRESHOLD, LABEL_BENIGN, LABEL_RANSOMWARE


def _dir_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else path


def window_features(events: pd.DataFrame, window_s: float = 1.0) -> pd.DataFrame:
    """Compute per-host sliding-window features. `events` is the atomic table."""
    if events.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    ev = events.copy()
    ev["dir"] = ev["path"].map(_dir_of)
    win_ns = int(window_s * 1e9)
    rows = []

    for host_id, g in ev.groupby("host_id"):
        g = g.sort_values("ts_ns")
        role = g["role"].iloc[0]
        t0, t1 = g["ts_ns"].min(), g["ts_ns"].max()
        edges = np.arange(t0, t1 + win_ns, win_ns)
        # bucket index per event
        g = g.assign(_win=np.clip(((g["ts_ns"] - t0) // win_ns).astype(int), 0, len(edges) - 1))
        for wi, wg in g.groupby("_win"):
            n = len(wg)
            ops = wg["operation"]
            reads = (ops == "READ").sum()
            writes = (ops == "WRITE").sum()
            creates = (ops == "CREATE").sum()
            renames = ops.isin(["RENAME", "SETINFO"]).sum()
            deletes = (ops == "DELETE").sum()
            w_writes = wg.loc[ops == "WRITE", "entropy"]
            mean_ent = float(w_writes.mean()) if len(w_writes) else 0.0
            frac_he = float((w_writes > HIGH_ENTROPY_THRESHOLD).mean()) if len(w_writes) else 0.0
            bytes_written = int(wg.loc[ops == "WRITE", "bytes"].sum())
            distinct_dirs = wg["dir"].nunique()
            distinct_exts = wg["ext"].nunique()
            ext_changes = int(wg["ext_changed"].sum())
            is_mal = (wg["label"] == LABEL_RANSOMWARE).any()
            fam = ""
            if is_mal:
                fams = wg.loc[wg["label"] == LABEL_RANSOMWARE, "family"]
                fam = fams.mode().iloc[0] if len(fams) else ""

            wstart = int(t0 + wi * win_ns)
            rows.append({
                "window_start_ns": wstart, "window_end_ns": wstart + win_ns,
                "host_id": host_id, "role": role,
                "ops_per_s": n / window_s,
                "read_ratio": reads / n, "write_ratio": writes / n,
                "create_ratio": creates / n, "rename_ratio": renames / n,
                "delete_ratio": deletes / n,
                "read_write_ratio": reads / writes if writes else float(reads),
                "distinct_dirs": distinct_dirs, "distinct_exts": distinct_exts,
                "dir_traversal_breadth": distinct_dirs / n,
                "bytes_written_per_s": bytes_written / window_s,
                "mean_write_entropy": mean_ent,
                "frac_high_entropy_writes": frac_he,
                "entropy_delta": max(0.0, mean_ent - 4.5),   # vs typical benign baseline
                "ext_change_rate": ext_changes / n,
                "rename_burst": renames / window_s,
                "delete_burst": deletes / window_s,
                "n_events": n,
                "label": LABEL_RANSOMWARE if is_mal else LABEL_BENIGN,
                "family": fam,
            })

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)
