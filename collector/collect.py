#!/usr/bin/env python3
"""
Terminal sink. Consumes `decisions`, stamps t_collect_ns, persists to parquet.

This is the single point where all wall-clock stamps land together. On a single host every
stamp comes from the same time.monotonic_ns() source, so there is no clock-skew term at all
— which is precisely why the single-host configuration was chosen for latency measurement.
State that in the paper; it is a strength, not a limitation, as long as you also report
throughput and cost from the distributed configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.schema import TOPIC_DECISIONS  # noqa: E402

_STOP = False


def _stop(*_a):
    global _STOP
    _STOP = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--group-id", default="rtbi-collector")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--idle-exit-s", type=float, default=120.0)
    ap.add_argument("--max-records", type=int, default=0)
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    os.makedirs(args.out, exist_ok=True)

    from confluent_kafka import Consumer

    consumer = Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": args.group_id,
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
        "fetch.wait.max.ms": 10,
    })
    consumer.subscribe([TOPIC_DECISIONS])

    rows: list[dict] = []
    last = time.monotonic()
    try:
        while not _STOP:
            msg = consumer.poll(0.05)
            if msg is None:
                if time.monotonic() - last > args.idle_exit_s:
                    break
                continue
            if msg.error():
                continue
            last = time.monotonic()
            rec = json.loads(msg.value())
            rec["t_collect_ns"] = time.monotonic_ns()
            rec["kafka_partition"] = msg.partition()
            rec["kafka_offset"] = msg.offset()
            rows.append(rec)
            if args.max_records and len(rows) >= args.max_records:
                break
    finally:
        consumer.close()

    if not rows:
        print("collector received nothing", file=sys.stderr)
        return 3

    df = pd.DataFrame(rows)
    df["run_id"] = args.run_id
    df.to_parquet(os.path.join(args.out, "decisions.parquet"),
                  index=False, compression="zstd")
    print(json.dumps({"run_id": args.run_id, "decisions": len(df),
                      "sessions": int(df["session_id"].nunique())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
