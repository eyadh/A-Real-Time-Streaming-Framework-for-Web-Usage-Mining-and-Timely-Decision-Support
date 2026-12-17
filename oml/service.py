#!/usr/bin/env python3
"""
Variant B: OML as an independently deployable service.

Consumes clickstream_features, runs River HAT + ADWIN, emits decisions. Deliberately the
same `infer_and_decide` call as the embedded variant, so the A/B comparison isolates
deployment topology and nothing else.

Single consumer instance by design. The model is stateful and unpartitioned; running two
replicas would give you two divergent models and a meaningless drift signal. If you need
horizontal scale here, that is a research question for Paper 2, not a config change.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common.inference import build_model, infer_and_decide, new_pending  # noqa: E402
from common.schema import TOPIC_DECISIONS, TOPIC_FEATURES  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--group-id", default="rtbi-oml")
    ap.add_argument("--label-delay", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--idle-exit-s", type=float, default=120.0)
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="if >0, snapshot model state every N records (state-size study)")
    ap.add_argument("--state-dir", default="/out/model_state")
    args = ap.parse_args()

    from confluent_kafka import Consumer, Producer

    consumer = Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": args.group_id,
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
        "fetch.wait.max.ms": 10,
    })
    consumer.subscribe([TOPIC_FEATURES])
    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 2,
                         "compression.type": "lz4"})

    model, adwin, counter = build_model(seed=args.seed)
    pending = None   # built from the first record's window length
    n = 0
    last = time.monotonic()

    try:
        while True:
            msg = consumer.poll(0.05)
            if msg is None:
                if time.monotonic() - last > args.idle_exit_s:
                    break
                continue
            if msg.error():
                continue
            last = time.monotonic()

            rec = json.loads(msg.value())
            rec["t_oml_recv_ns"] = time.monotonic_ns()
            if pending is None:
                pending = new_pending(rec.get("window_ms", 0) / 1000)
            out = infer_and_decide(model, adwin, pending, rec, args.label_delay, counter)
            out["variant"] = "external"
            producer.produce(TOPIC_DECISIONS, key=out["session_id"].encode(),
                             value=json.dumps(out, separators=(",", ":")).encode())
            producer.poll(0)
            n += 1

            if args.checkpoint_every and n % args.checkpoint_every == 0:
                os.makedirs(args.state_dir, exist_ok=True)
                import pickle
                path = os.path.join(args.state_dir, f"model_{n}.pkl")
                with open(path, "wb") as fh:
                    pickle.dump(model, fh)
                print(json.dumps({"checkpoint": path,
                                  "bytes": os.path.getsize(path), "n": n}), flush=True)
    finally:
        producer.flush(30)
        consumer.close()
        print(json.dumps({"processed": n, "drift_detections": counter.n}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
