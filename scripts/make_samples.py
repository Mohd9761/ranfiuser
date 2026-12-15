"""Readable extracts of the shipped corpus: dataset/samples/sample_{events,windows}.csv.

  .venv/bin/python scripts/make_samples.py [--data dataset]

Every column of the full tables is kept, in the same order and with the same names
(events: the 17 schema fields + `day`; windows: 4 identifiers + 18 features + 2 labels),
so a column seen in a sample is exactly the column found in the 2 GB file. One extra
column, `sample_group`, is appended last and says why the row was picked.
Rows are drawn with a fixed seed: rerunning gives the same files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 7


def group_of_events(e: pd.DataFrame) -> pd.Series:
    g = pd.Series("benign_normal", index=e.index)
    conf = e["session_id"].str.contains("-BENIGN-", regex=False, na=False)
    g[conf] = "benign_confounder:" + e.loc[conf, "session_id"].str.split("-BENIGN-").str[-1]
    rans = e["label"] == "ransomware"
    g[rans] = "ransomware:" + e.loc[rans, "family"]
    return g


def take(df: pd.DataFrame, groups: pd.Series, per_group: dict, default: int) -> pd.DataFrame:
    parts = []
    for name in sorted(groups.unique()):
        idx = groups.index[groups == name]
        n = min(per_group.get(name, default), len(idx))
        parts.append(df.loc[idx].sample(n=n, random_state=SEED).assign(sample_group=name))
    return pd.concat(parts).sort_values(parts[0].columns[0]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "dataset"))
    args = ap.parse_args()
    data = Path(args.data)
    out = data / "samples"
    out.mkdir(exist_ok=True)

    e = pd.read_parquet(data / "events.parquet")
    se = take(e, group_of_events(e), {"benign_normal": 40}, 25)
    se.to_csv(out / "sample_events.csv", index=False)

    w = pd.read_parquet(data / "windows_1s.parquet")
    gw = pd.Series("benign", index=w.index)
    gw[w["label"] == "ransomware"] = "ransomware:" + w.loc[w["label"] == "ransomware", "family"]
    sw = take(w, gw, {"benign": 150}, 25)
    sw.to_csv(out / "sample_windows.csv", index=False)

    for name, df, full in (("sample_events.csv", se, e), ("sample_windows.csv", sw, w)):
        assert list(df.columns[:-1]) == list(full.columns), name
        print(f"{name}: {len(df)} rows x {df.shape[1]} columns ({full.shape[1]} of the full table + sample_group)")


if __name__ == "__main__":
    main()
