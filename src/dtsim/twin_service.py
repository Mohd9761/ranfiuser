"""The virtual digital twin as a separate process (Model 2, notes 9-10).

  .venv/bin/python -m dtsim.twin_service --host 127.0.0.1 --port 6001 --authkey <secret>

The physical system talks to it over a TCP socket (multiprocessing.connection, pickled
messages, shared-secret authentication), so the twin can run in another process on the
same machine, in a VM, or on a second machine by changing the address. Every message is
sent as bytes, which lets the physical side measure exactly what crosses the link.

Messages (request tuple -> reply)
  ("init", config: dict)                                  -> {"ok": True}
  ("sync", day, windows_parquet: bytes, s, flag, scored)  -> sync stats dict
  ("step", day)                                           -> {"rehearsal": ..., "retrain": ...}
  ("knowledge",)                                          -> pickled knowledge bytes
  ("stop",)                                               -> {"ok": True}, then exit
"""
from __future__ import annotations

import argparse
import io
import pickle
import sys
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path

import numpy as np
import pandas as pd

from .dt_system import VirtualTwin


def _parquet(b: bytes) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(b))


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.reset_index(drop=True).to_parquet(buf, index=False, compression="zstd")
    return buf.getvalue()


def serve(host: str, port: int, authkey: bytes):
    twin = None
    with Listener((host, port), authkey=authkey) as listener:
        print(f"[twin] listening on {host}:{port}", flush=True)
        with listener.accept() as conn:
            peer = getattr(listener, "last_accepted", None)
            print(f"[twin] physical system connected from {peer[0] if peer else '?'}", flush=True)
            while True:
                raw = conn.recv_bytes()
                msg = pickle.loads(raw)
                op = msg[0]
                t_op = time.perf_counter()
                if op == "init":
                    c = msg[1]
                    twin = VirtualTwin(c["hosts_cfg"], c["rans_cfg"], _parquet(c["train"]), _parquet(c["calib"]),
                                       _parquet(c["pool"]), window_s=c["window_s"], seed=c["seed"],
                                       drift_cap=c["drift_cap"], epochs=c["epochs"])
                    reply = {"ok": True}
                elif op == "set_knowledge":
                    reply = twin.set_knowledge(pickle.loads(msg[1]))
                elif op == "sync":
                    _, day, wb, s, flag, scored = msg
                    reply = twin.sync(day, _parquet(wb), s, flag, scored)
                elif op == "step":
                    day = msg[1]
                    reply = {"rehearsal": twin.rehearse(day), "retrain": twin.retrain()}
                elif op == "knowledge":
                    kb = pickle.dumps(twin.feedback(), protocol=pickle.HIGHEST_PROTOCOL)
                    print(f"[twin] FEEDBACK  knowledge object {len(kb) / 1e6:.2f} MB sent "
                          f"(th_s={twin.knowledge['th_s']:.4f}, th_d={twin.knowledge['th_d']})", flush=True)
                    conn.send_bytes(kb)
                    continue
                elif op == "stop":
                    conn.send_bytes(pickle.dumps({"ok": True}))
                    break
                else:
                    reply = {"error": f"unknown op {op}"}
                _report(op, msg, reply, len(raw), time.perf_counter() - t_op)
                conn.send_bytes(pickle.dumps(reply, protocol=pickle.HIGHEST_PROTOCOL))
    print("[twin] stopped", flush=True)


def _report(op, msg, reply, n_bytes, seconds):
    """One line per message, so the twin's console shows what crossed the link."""
    mb = n_bytes / 1e6
    if op == "init":
        print(f"[twin] INIT      {mb:.1f} MB received (enrolment, calibration day, baseline pool, "
              f"generator configuration) in {seconds:.0f}s", flush=True)
    elif op == "set_knowledge":
        print(f"[twin] KNOWLEDGE {mb:.2f} MB received: the knowledge the physical system starts with", flush=True)
    elif op == "sync":
        print(f"[twin] SYNC      period {msg[1] + 1}: {mb:.1f} MB, {reply.get('synced_windows', 0):,} windows; "
              f"{reply.get('confident_benign', 0):,} judged confidently benign; "
              f"{reply.get('users_capped', 0)} users drift-capped", flush=True)
    elif op == "step":
        reh, ret = reply["rehearsal"], reply["retrain"]
        fid = (reh.get("fidelity") or {}).get("fidelity")
        g = ret.get("gate", {})
        print(f"[twin] REHEARSE  replica day {reh['rehearsal_windows']:,} windows, "
              f"{reh['rehearsal_ransomware_windows']:,} emulated ransomware; fidelity "
              f"{'n/a' if fid is None else f'{fid:.4f}'}", flush=True)
        print(f"[twin] RETRAIN   {ret['train_sequences']:,} sequences; candidate th_s={ret['th_s']:.4f} "
              f"th_d={ret['th_d']}; gate: {g.get('decision')} {('(' + g['reason'] + ')') if g.get('reason') else ''} "
              f"[{seconds:.0f}s]", flush=True)
    elif op == "stop":
        print("[twin] STOP", flush=True)


class TwinClient:
    """Physical-system side of the link; records bytes and wall-clock for every exchange."""

    def __init__(self, address, authkey: bytes, retries: int = 60):
        last = None
        for _ in range(retries):
            try:
                self.conn = Client(address, authkey=authkey)
                break
            except (ConnectionRefusedError, OSError) as e:
                last = e
                time.sleep(1)
        else:
            raise last

    def call(self, *msg, raw_reply: bool = False):
        payload = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        t0 = time.perf_counter()
        self.conn.send_bytes(payload)
        reply = self.conn.recv_bytes()
        elapsed = time.perf_counter() - t0
        out = reply if raw_reply else pickle.loads(reply)
        return out, {"sent_bytes": len(payload), "received_bytes": len(reply), "round_trip_s": round(elapsed, 4)}

    def close(self):
        try:
            self.call("stop")
        finally:
            self.conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6001)
    ap.add_argument("--authkey", default="dt-ids-twin")
    args = ap.parse_args()
    serve(args.host, args.port, args.authkey.encode())


if __name__ == "__main__":
    main()
