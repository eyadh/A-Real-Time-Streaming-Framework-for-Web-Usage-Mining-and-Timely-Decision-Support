#!/usr/bin/env python3
"""
Replay harness. Two modes, both needed by the paper:

  --mode rate      constant target events/sec. Use for throughput ceilings, latency
                   sweeps, and cost-per-million-events. Removes burst structure so the
                   offered load is a controlled independent variable.

  --mode fidelity  preserves the dataset's real inter-arrival distribution, time-compressed
                   by --compress. Use for realistic burstiness and backpressure behaviour.

Emits a producer-side ledger (event_id -> t_gen_ns, t_ack_ns, partition, offset). The ack
timestamp cannot live in the payload (the payload is serialized before the send), so the
ledger is joined downstream on event_id. This is the only correct way to measure stage S1.

Keying: messages are keyed by session_id so all events of a session land on one partition.
Without this, session windowing is wrong at any parallelism > 1.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.schema import TOPIC_RAW  # noqa: E402

_STOP = False


def _handle_sigterm(*_a):
    global _STOP
    _STOP = True


class Ledger:
    __slots__ = ("event_id", "t_gen_ns", "t_ack_ns", "partition", "offset", "errors")

    def __init__(self, n: int):
        self.event_id = np.zeros(n, dtype="int64")
        self.t_gen_ns = np.zeros(n, dtype="int64")
        self.t_ack_ns = np.zeros(n, dtype="int64")
        self.partition = np.full(n, -1, dtype="int32")
        self.offset = np.full(n, -1, dtype="int64")
        self.errors = 0

    def to_frame(self, upto: int) -> pd.DataFrame:
        return pd.DataFrame({
            "event_id": self.event_id[:upto],
            "t_gen_ns": self.t_gen_ns[:upto],
            "t_ack_ns": self.t_ack_ns[:upto],
            "partition": self.partition[:upto],
            "offset": self.offset[:upto],
        })


def build_payload(row, t_gen_ns: int, event_id: int, session_id: str) -> bytes:
    return json.dumps({
        "event_id": event_id,
        "cid": row.cid,
        "session_id": session_id,
        "seq_in_session": int(row.seq_in_session),
        "event_type": row.event_type,
        "url_category": row.url_category,
        "itemid": int(row.itemid),
        "ts_event_ms": int(row.ts_event_ms),
        "is_repeat_view": int(row.is_repeat_view),
        "label_converts": int(row.label_converts),
        "post_purchase": int(getattr(row, "post_purchase", 0)),
        "t_gen_ns": t_gen_ns,
    }, separators=(",", ":")).encode()


def pacing_schedule(df: pd.DataFrame, mode: str, rate: float, compress: float) -> np.ndarray:
    """Return target offsets in nanoseconds from t0, one per event."""
    n = len(df)
    if mode == "rate":
        if rate <= 0:
            raise ValueError("--rate must be > 0 in rate mode")
        step_ns = 1e9 / rate
        return (np.arange(n, dtype="float64") * step_ns).astype("int64")
    if mode == "fidelity":
        if compress <= 0:
            raise ValueError("--compress must be > 0 in fidelity mode")
        ts = df["ts_event_ms"].to_numpy(dtype="int64")
        rel_ms = ts - ts[0]
        return ((rel_ms * 1_000_000.0) / compress).astype("int64")
    raise ValueError(f"unknown mode {mode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True, help="replay.parquet from prep")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--topic", default=TOPIC_RAW)
    ap.add_argument("--mode", choices=["rate", "fidelity"], default="rate")
    ap.add_argument("--rate", type=float, default=1000.0, help="events/sec in rate mode")
    ap.add_argument("--compress", type=float, default=1000.0, help="time compression in fidelity mode")
    ap.add_argument("--duration-s", type=float, default=180.0)
    ap.add_argument("--warmup-s", type=float, default=30.0,
                    help="events in this prefix are tagged warmup and excluded from analysis")
    ap.add_argument("--linger-ms", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=65536)
    ap.add_argument("--acks", default="all")
    ap.add_argument("--compression", default="lz4")
    ap.add_argument("--out", required=True, help="output dir for producer_ledger.parquet")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true", help="pacing only; no Kafka. CI use only.")
    ap.add_argument("--loop", type=int, default=0,
                    help="1: in rate mode, replay the dataset again when it runs out; each pass "
                         "gets fresh event and session ids")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_parquet(args.replay)
    horizon_ns = int(args.duration_s * 1e9)
    if args.loop and args.mode == "rate":
        sched = (np.arange(int(args.duration_s * args.rate), dtype="float64")
                 * (1e9 / args.rate)).astype("int64")
    else:
        sched = pacing_schedule(df, args.mode, args.rate, args.compress)
    n_planned = int(np.searchsorted(sched, horizon_ns, side="right"))
    if n_planned == 0:
        print("nothing to send in the requested duration", file=sys.stderr)
        return 2
    if n_planned > len(df) and not args.loop:
        n_planned = len(df)
    n_rows = min(n_planned, len(df))
    df = df.iloc[:n_rows]
    sched = sched[:n_planned]
    id_stride = int(df["event_id"].max()) + 1   # pass p shifts event ids by p * id_stride

    ledger = Ledger(n_planned)
    sent = 0

    if args.dry_run:
        producer = None
    else:
        from confluent_kafka import Producer  # imported lazily so --dry-run needs no broker
        producer = Producer({
            "bootstrap.servers": args.bootstrap,
            "linger.ms": args.linger_ms,
            "batch.size": args.batch_size,
            "acks": args.acks,
            "compression.type": args.compression,
            "enable.idempotence": args.acks == "all",
            "queue.buffering.max.messages": 2_000_000,
            "queue.buffering.max.kbytes": 1_048_576,
        })

    def on_delivery(err, msg, idx):
        if err is not None:
            ledger.errors += 1
            return
        ledger.t_ack_ns[idx] = time.monotonic_ns()
        ledger.partition[idx] = msg.partition()
        ledger.offset[idx] = msg.offset()

    t0 = time.monotonic_ns()
    rows = list(df.itertuples(index=False))

    for i in range(n_planned):
        if _STOP:
            break
        npass, row = divmod(i, n_rows)
        row = rows[row]
        event_id = int(row.event_id) + npass * id_stride
        session_id = row.session_id if npass == 0 else f"{row.session_id}#{npass}"
        target = t0 + int(sched[i])
        # >1.5 ms early: wait. With a producer, wait inside poll() rather than sleep(): t_ack_ns
        # is stamped in the delivery callback, which only runs during poll(), so sleeping here
        # stamps acks late, inflating S1 and driving S2 negative.
        while (delta := target - time.monotonic_ns()) > 1_500_000:
            if producer is None:
                time.sleep(delta / 1e9)
            else:
                producer.poll(delta / 1e9)
        while time.monotonic_ns() < target:  # sub-ms: spin, sleep granularity is too coarse
            pass

        t_gen = time.monotonic_ns()
        ledger.event_id[i] = event_id
        ledger.t_gen_ns[i] = t_gen

        if producer is None:
            ledger.t_ack_ns[i] = time.monotonic_ns()
        else:
            payload = build_payload(row, t_gen, event_id, session_id)
            while True:
                try:
                    producer.produce(
                        args.topic,
                        key=session_id.encode(),
                        value=payload,
                        on_delivery=lambda e, m, idx=i: on_delivery(e, m, idx),
                    )
                    break
                except BufferError:
                    producer.poll(0.05)     # local queue full = producer-side backpressure
            producer.poll(0)  # every message: serve ack callbacks promptly (see above)
        sent = i + 1

    if producer is not None:
        producer.flush(60)

    t_end = time.monotonic_ns()
    frame = ledger.to_frame(sent)
    frame["run_id"] = args.run_id
    frame["is_warmup"] = (frame["t_gen_ns"] - t0) < int(args.warmup_s * 1e9)
    frame.to_parquet(os.path.join(args.out, "producer_ledger.parquet"),
                     index=False, compression="zstd")

    undelivered = int((frame["t_ack_ns"] == 0).sum())
    wall_s = (t_end - t0) / 1e9
    summary = {
        "run_id": args.run_id,
        "mode": args.mode,
        "target_rate": args.rate if args.mode == "rate" else None,
        "compress": args.compress if args.mode == "fidelity" else None,
        "planned": int(n_planned),
        "dataset_passes": n_planned / n_rows,
        "sent": int(sent),
        "delivery_errors": int(ledger.errors),
        "undelivered": undelivered,
        "wall_s": wall_s,
        "achieved_rate": sent / wall_s if wall_s > 0 else 0.0,
        "warmup_s": args.warmup_s,
        "acks": args.acks,
        "linger_ms": args.linger_ms,
    }
    with open(os.path.join(args.out, "producer_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))

    # A producer that cannot hit its own target rate invalidates the run.
    if args.mode == "rate" and summary["achieved_rate"] < 0.95 * args.rate:
        print("WARNING: producer did not sustain target rate; this run is producer-bound "
              "and must not be reported as a system throughput result.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
