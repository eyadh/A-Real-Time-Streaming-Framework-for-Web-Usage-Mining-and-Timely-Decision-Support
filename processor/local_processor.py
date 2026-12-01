#!/usr/bin/env python3
"""
Pure-Python reference stream processor.

*** NOT FOR PAPER NUMBERS. ***
This exists so CI and smoke tests can exercise the full pipeline without a Flink cluster,
and so `compute_window` has a second independent caller. Any latency figure produced here
characterises a single-threaded Python loop, not Apache Flink. The campaign runner refuses
to tag runs from this processor as reportable.

WindowManager is transport-agnostic and is what the tests drive directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from common.schema import TOPIC_DECISIONS, TOPIC_FEATURES, TOPIC_RAW  # noqa: E402
from common.windowing import compute_window  # noqa: E402


class WindowManager:
    """Processing-time tumbling windows keyed by session_id.

    Window assignment uses the record's arrival time (t_seen_ns), matching Flink's
    TumblingProcessingTimeWindows semantics. Windows fire when the wall clock passes their
    end boundary, which is driven by on_tick() rather than by record arrival, so idle
    sessions still flush.
    """

    def __init__(self, window_s: int, origin_ns: int | None = None):
        self.window_ns = int(window_s * 1e9)
        self.window_ms = int(window_s * 1000)
        self.origin_ns = origin_ns if origin_ns is not None else time.monotonic_ns()
        self.buckets: dict[tuple[str, int], list[dict]] = defaultdict(list)

    def _window_index(self, t_ns: int) -> int:
        return (t_ns - self.origin_ns) // self.window_ns

    def add(self, ev: dict) -> None:
        widx = self._window_index(ev["t_seen_ns"])
        self.buckets[(ev["session_id"], widx)].append(ev)

    def fire_due(self, now_ns: int) -> list[dict]:
        """Emit every window whose end boundary has passed."""
        out = []
        cur = self._window_index(now_ns)
        for key in [k for k in self.buckets if k[1] < cur]:
            sid, widx = key
            evs = self.buckets.pop(key)
            t_close = self.origin_ns + (widx + 1) * self.window_ns
            rec = compute_window(sid, evs, self.window_ms, t_close, time.monotonic_ns())
            rec["t_feat_emit_ns"] = time.monotonic_ns()
            out.append(rec)
        return out

    def drain(self) -> list[dict]:
        out = []
        for (sid, widx), evs in list(self.buckets.items()):
            t_close = self.origin_ns + (widx + 1) * self.window_ns
            rec = compute_window(sid, evs, self.window_ms, t_close, time.monotonic_ns())
            rec["t_feat_emit_ns"] = time.monotonic_ns()
            out.append(rec)
        self.buckets.clear()
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--group-id", default="rtbi-local-processor")
    ap.add_argument("--window-s", type=int, default=15)
    ap.add_argument("--variant", choices=["embedded", "external"], default="external")
    ap.add_argument("--label-delay", type=int, default=2)
    ap.add_argument("--idle-exit-s", type=float, default=90.0)
    args = ap.parse_args()

    from confluent_kafka import Consumer, Producer

    consumer = Consumer({
        "bootstrap.servers": args.bootstrap,
        "group.id": args.group_id,
        "auto.offset.reset": "latest",
        "enable.auto.commit": True,
        "fetch.wait.max.ms": 10,
    })
    consumer.subscribe([TOPIC_RAW])
    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 2,
                         "compression.type": "lz4"})

    wm = WindowManager(args.window_s)
    out_topic = TOPIC_DECISIONS if args.variant == "embedded" else TOPIC_FEATURES

    model = adwin = counter = None
    pending: list = []
    if args.variant == "embedded":
        from common.inference import build_model
        model, adwin, counter = build_model()

    last_msg = time.monotonic()
    try:
        while True:
            msg = consumer.poll(0.02)
            now = time.monotonic_ns()
            if msg is not None and not msg.error():
                ev = json.loads(msg.value())
                ev["t_seen_ns"] = now
                wm.add(ev)
                last_msg = time.monotonic()

            for rec in wm.fire_due(now):
                if args.variant == "embedded":
                    from common.inference import infer_and_decide
                    rec = infer_and_decide(model, adwin, pending, rec,
                                           args.label_delay, counter)
                    rec["variant"] = "embedded"
                producer.produce(out_topic, key=rec["session_id"].encode(),
                                 value=json.dumps(rec, separators=(",", ":")).encode())
                producer.poll(0)

            if time.monotonic() - last_msg > args.idle_exit_s:
                break
    finally:
        for rec in wm.drain():
            producer.produce(out_topic, key=rec["session_id"].encode(),
                             value=json.dumps(rec, separators=(",", ":")).encode())
        producer.flush(30)
        consumer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
