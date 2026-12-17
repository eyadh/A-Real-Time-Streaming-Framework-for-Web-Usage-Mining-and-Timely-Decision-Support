#!/usr/bin/env python3
"""Expected against collected decisions for a per-event run (--window-s 0).

Without a window every event acknowledged by the broker must produce exactly one decision,
keyed by its event id, so the run can be reconciled record by record:
  missing    acknowledged, post-warm-up events with no decision
  duplicate  extra copies of a decision (re-emitted after a recovery)
  late_1s / late_10s   first copy arrived more than 1 s / 10 s after the event was generated
Writes results/reconcile.json. Reads the raw decisions.parquet, so it runs on the host.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd


def reconcile(run_dir: str) -> dict:
    led = pd.read_parquet(os.path.join(run_dir, "producer_ledger.parquet"),
                          columns=["event_id", "t_gen_ns", "t_ack_ns", "is_warmup"])
    dec = pd.read_parquet(os.path.join(run_dir, "decisions.parquet"),
                          columns=["last_event_id", "t_collect_ns"])
    acked = led[(led["t_ack_ns"] > 0) & ~led["is_warmup"]]
    copies = dec.groupby("last_event_id").agg(n=("t_collect_ns", "size"),
                                              first=("t_collect_ns", "min"))
    m = acked.merge(copies, left_on="event_id", right_index=True, how="left")
    lat_ms = (m["first"] - m["t_gen_ns"]) / 1e6
    out = {
        "sent": int(len(led)), "acknowledged": int((led["t_ack_ns"] > 0).sum()),
        "expected": int(len(acked)),
        "decided": int(m["n"].notna().sum()),
        "missing": int(m["n"].isna().sum()),
        "duplicate": int((m["n"].fillna(1) - 1).sum()),
        "events_with_duplicates": int((m["n"] > 1).sum()),
        "late_1s": int((lat_ms > 1000).sum()), "late_10s": int((lat_ms > 10000).sum()),
        "lat_p50_ms": float(lat_ms.median()), "lat_p99_ms": float(lat_ms.quantile(0.99)),
        "lat_max_ms": float(lat_ms.max()),
        "unexpected": int((~dec["last_event_id"].isin(led["event_id"])).sum()),
    }
    os.makedirs(os.path.join(run_dir, "results"), exist_ok=True)
    with open(os.path.join(run_dir, "results", "reconcile.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    print(json.dumps(reconcile(ap.parse_args().run_dir)))
