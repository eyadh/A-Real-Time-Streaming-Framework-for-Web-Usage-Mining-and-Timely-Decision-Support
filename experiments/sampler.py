#!/usr/bin/env python3
"""Samples backlog and throughput during a run, every --every-s seconds, into lag.csv.

Columns (counts summed over partitions; t_mono_ns on the same clock as the latency stamps):
  raw_end, features_end, decisions_end   log-end offsets of the three topics: records written
  flink_pending                          Flink KafkaSource pendingRecords metric (records in
                                         clickstream_raw not yet read by the job), summed
  model_backlog = features_end - decisions_end   feature records not yet scored (external:
                                         each feature record gives exactly one decision)

Input and completed output rates follow from the differences of raw_end and decisions_end.
This gives the direct consumer lag that the backlog slope of the paper only estimates.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.schema import TOPIC_DECISIONS, TOPIC_FEATURES, TOPIC_RAW  # noqa: E402

_STOP = False


def _stop(*_a):
    global _STOP
    _STOP = True


def get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.load(r)


def flink_pending(jm: str) -> float | None:
    """Sum of pendingRecords over the source subtasks of the running job, or None."""
    try:
        jobs = [j for j in get(f"http://{jm}/jobs/overview")["jobs"] if j["state"] == "RUNNING"]
        if not jobs:
            return None
        jid = jobs[0]["jid"]
        total, found = 0.0, False
        for v in get(f"http://{jm}/jobs/{jid}")["vertices"]:
            base = f"http://{jm}/jobs/{jid}/vertices/{v['id']}/subtasks/metrics"
            ids = [m["id"] for m in get(base) if m["id"].endswith("pendingRecords")]
            if not ids:
                continue
            for m in get(f"{base}?get={','.join(ids)}&agg=sum"):
                total += float(m.get("sum", 0.0))
                found = True
        return total if found else None
    except Exception:   # job restarting, REST not up yet: a gap in the series, not a failure
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--jobmanager", default="jobmanager:8081")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every-s", type=float, default=2.0)
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    from confluent_kafka import Consumer, TopicPartition
    c = Consumer({"bootstrap.servers": args.bootstrap, "group.id": "rtbi-sampler",
                  "enable.auto.commit": False})

    def end(topic: str) -> int | None:
        try:
            parts = c.list_topics(topic, timeout=2).topics[topic].partitions
            return sum(c.get_watermark_offsets(TopicPartition(topic, p), timeout=2)[1]
                       for p in parts)
        except Exception:
            return None

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "lag.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_mono_ns", "raw_end", "features_end", "decisions_end", "flink_pending",
                    "model_backlog"])
        while not _STOP:
            t0 = time.monotonic()
            raw, feat, dec = end(TOPIC_RAW), end(TOPIC_FEATURES), end(TOPIC_DECISIONS)
            backlog = feat - dec if feat is not None and dec is not None else None
            w.writerow([time.monotonic_ns(), raw, feat, dec, flink_pending(args.jobmanager),
                        backlog])
            fh.flush()
            time.sleep(max(0.0, args.every_s - (time.monotonic() - t0)))
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
