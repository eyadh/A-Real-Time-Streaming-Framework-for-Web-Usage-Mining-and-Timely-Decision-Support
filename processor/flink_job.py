#!/usr/bin/env python3
"""
Stream-processing stage (Variant A and B share this job).

Processing-time tumbling windows keyed by session_id.

Why processing time and not event time: we are measuring SYSTEM latency, not reconstructing
dataset chronology. Event-time windows with watermarks would make window firing a function
of the replayed dataset clock, and the resulting "latency" would be an artefact of the
replay compression factor. Say this explicitly in the paper's methodology section; a
reviewer will ask.

Variant A (--variant embedded): the River model is invoked inside this job via a stateful
                                map after the window. Lowest latency, model lifecycle is
                                coupled to job lifecycle.
Variant B (--variant external): the job emits feature vectors to clickstream_features and a
                                separate OML service consumes them. Higher latency, model
                                independently deployable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pyflink.common import Configuration, Types, WatermarkStrategy
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import (KeyedProcessFunction, ProcessWindowFunction, RuntimeExecutionMode,
                                StreamExecutionEnvironment)
from pyflink.datastream.state import ListStateDescriptor, StateTtlConfig, ValueStateDescriptor
from pyflink.datastream.connectors.kafka import (
    KafkaOffsetsInitializer,
    KafkaRecordSerializationSchema,
    KafkaSink,
    KafkaSource,
)
from pyflink.datastream.window import TumblingProcessingTimeWindows
from pyflink.common.time import Time

from common.schema import TOPIC_DECISIONS, TOPIC_FEATURES, TOPIC_RAW
from common.windowing import compute_window


def mono_from_epoch_ms(ms: int) -> int:
    """Flink timers and windows are in epoch milliseconds (the JVM wall clock); the latency
    stamps are monotonic. Convert with the offset between the two clocks read now."""
    return ms * 1_000_000 - (time.time_ns() - time.monotonic_ns())


class StampArrival:
    """Adds t_seen_ns at the first point the record is materialised inside the job."""

    def __call__(self, raw: str) -> str:
        obj = json.loads(raw)
        obj["t_seen_ns"] = time.monotonic_ns()
        return json.dumps(obj, separators=(",", ":"))


HIST_FIELDS = ("itemid", "url_category", "is_repeat_view", "ts_event_ms")


def history_state(ttl_s: int) -> ValueStateDescriptor:
    """Per-session state: the session's earlier events as a JSON list, dropped ttl_s after the
    last write. In production the TTL is the 30-min session timeout. A replay compresses
    dataset time (about 900x at 100 ev/s, more at higher rates), so 60 s of processing time
    is already far longer than a compressed session and keeps the state from growing with
    every session ever replayed."""
    desc = ValueStateDescriptor("session_history", Types.STRING())
    desc.enable_time_to_live(
        StateTtlConfig.new_builder(Time.seconds(ttl_s)).cleanup_incrementally(10, False).build())
    return desc


def take_history(state, evs: list) -> list:
    """Returns the session's earlier events and appends evs to the state."""
    hist = json.loads(state.value() or "[]")
    state.update(json.dumps(hist + [{k: e[k] for k in HIST_FIELDS} for e in evs],
                            separators=(",", ":")))
    return hist


class WindowToFeatures(ProcessWindowFunction):
    def __init__(self, window_ms: int):
        self.window_ms = window_ms

    def process(self, key, context, elements):
        t_close = time.monotonic_ns()
        evs = [json.loads(e) for e in elements]
        rec = compute_window(key, evs, self.window_ms, t_close, time.monotonic_ns())
        # When the window was due to close, as against when this callback ran (t_close).
        rec["t_win_sched_ns"] = mono_from_epoch_ms(context.window().max_timestamp())
        rec["t_feat_emit_ns"] = time.monotonic_ns()
        yield json.dumps(rec, separators=(",", ":"))


class SessionWindowToFeatures(KeyedProcessFunction):
    """Tumbling processing-time windows with features over the session so far.

    Built on timers and the operator's own keyed state, not on ProcessWindowFunction: in
    PyFlink 1.20 a window function's global_state() makes every checkpoint fail
    (ClassCastException: VoidNamespace cannot be cast to TimeWindow), and each failed
    checkpoint restarts the job. Windows are aligned like Flink's: [k*w, (k+1)*w), firing at
    the end minus 1 ms."""

    def __init__(self, window_ms: int, session_ttl_s: int):
        self.window_ms = window_ms
        self.hist_desc = history_state(session_ttl_s)
        self.buf = self.hist = None

    def open(self, runtime_context):
        self.buf = runtime_context.get_list_state(ListStateDescriptor("window_events", Types.STRING()))
        self.hist = runtime_context.get_state(self.hist_desc)

    def process_element(self, raw, ctx):
        self.buf.add(raw)
        now = ctx.timer_service().current_processing_time()
        ctx.timer_service().register_processing_time_timer(
            now - now % self.window_ms + self.window_ms - 1)
        return ()

    def on_timer(self, timestamp, ctx):
        t_close = time.monotonic_ns()
        evs = [json.loads(e) for e in self.buf.get()]
        self.buf.clear()
        if not evs:
            return
        rec = compute_window(ctx.get_current_key(), evs, self.window_ms, t_close,
                             time.monotonic_ns(), take_history(self.hist, evs))
        rec["t_win_sched_ns"] = mono_from_epoch_ms(timestamp)   # due time of this timer
        rec["t_feat_emit_ns"] = time.monotonic_ns()
        yield json.dumps(rec, separators=(",", ":"))


class EventToFeatures(KeyedProcessFunction):
    """No window (--window-s 0): one feature record per event, over the session so far."""

    def __init__(self, session_ttl_s: int):
        self.desc = history_state(session_ttl_s)
        self.state = None

    def open(self, runtime_context):
        self.state = runtime_context.get_state(self.desc)

    def process_element(self, raw, ctx):
        ev = json.loads(raw)
        t_close = time.monotonic_ns()   # no window wait: S3 is the time to reach this operator
        rec = compute_window(ev["session_id"], [ev], 0, t_close, t_close,
                             take_history(self.state, [ev]))
        rec["t_win_sched_ns"] = t_close
        rec["t_feat_emit_ns"] = time.monotonic_ns()
        yield json.dumps(rec, separators=(",", ":"))


class EmbeddedInference:
    """Variant A. One River model per task slot. Requires parallelism 1 for a single
    coherent model, which is exactly what the single-host configuration gives us."""

    def __init__(self, window_s: int):
        self.window_s = window_s
        self.model = None
        self.adwin = None
        self.counter = None
        self.pending = None
        self.label_delay = int(os.environ.get("LABEL_DELAY_WINDOWS", "2"))

    def open(self, _ctx=None):
        from common.inference import build_model, new_pending
        self.model, self.adwin, self.counter = build_model(
            seed=int(os.environ.get("MODEL_SEED", "42")))
        self.pending = new_pending(self.window_s)

    def __call__(self, feat_json: str) -> str:
        from common.inference import infer_and_decide
        if self.model is None:
            self.open()
        rec = json.loads(feat_json)
        out = infer_and_decide(self.model, self.adwin, self.pending, rec,
                               self.label_delay, self.counter)
        out["variant"] = "embedded"
        return json.dumps(out, separators=(",", ":"))


def build_env(args) -> StreamExecutionEnvironment:
    cfg = Configuration()
    cfg.set_string("python.execution-mode", "thread")     # avoids per-record IPC to a py worker
    cfg.set_string("pipeline.object-reuse", "true")
    cfg.set_string("execution.checkpointing.interval", f"{args.checkpoint_ms} ms")
    cfg.set_string("execution.checkpointing.mode", "EXACTLY_ONCE")
    cfg.set_string("state.backend.type", "hashmap")
    # Without a checkpoint directory Flink keeps checkpoints in the JobManager's memory and
    # refuses any state snapshot above 5 MB; the failed checkpoint then restarts the job and
    # the windows since the last good checkpoint are emitted again. A few seconds of buffered
    # events at 3,000 ev/s are enough. "jobmanager" is kept only to reproduce that.
    if args.checkpoint_storage == "filesystem":
        cfg.set_string("state.checkpoint-storage", "filesystem")
        cfg.set_string("state.checkpoints.dir", "file:///checkpoints")
    else:
        cfg.set_string("state.checkpoint-storage", "jobmanager")
    env = StreamExecutionEnvironment.get_execution_environment(cfg)
    env.set_runtime_mode(RuntimeExecutionMode.STREAMING)
    env.set_parallelism(args.parallelism)
    # No env.add_jars(): the Kafka connector is baked into /opt/flink/lib (Dockerfile.flink),
    # which is on the client and cluster classpath. Under `flink run`, PyFlink 1.20's add_jars
    # appends to the YAML-list form of pipeline.jars ("['file:...']") and submission dies with
    # MalformedURLException: no protocol.
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="kafka:9092")
    ap.add_argument("--group-id", default="rtbi-processor")
    ap.add_argument("--window-s", type=int, default=15)
    ap.add_argument("--parallelism", type=int, default=1)
    ap.add_argument("--checkpoint-ms", type=int, default=30000)
    ap.add_argument("--variant", choices=["embedded", "external"], default="external")
    ap.add_argument("--features", choices=["window", "session"], default="window",
                    help="window: events of the window only; session: the session so far")
    ap.add_argument("--state-ttl-s", type=int, default=60)
    ap.add_argument("--checkpoint-storage", choices=["filesystem", "jobmanager"],
                    default="filesystem")
    args = ap.parse_args()
    if args.window_s == 0:
        args.features = "session"   # a single event says nothing without its session

    env = build_env(args)

    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(args.bootstrap)
        .set_topics(TOPIC_RAW)
        .set_group_id(args.group_id)
        .set_starting_offsets(KafkaOffsetsInitializer.latest())
        .set_value_only_deserializer(SimpleStringSchema())
        .build()
    )

    out_topic = TOPIC_DECISIONS if args.variant == "embedded" else TOPIC_FEATURES
    sink = (
        KafkaSink.builder()
        .set_bootstrap_servers(args.bootstrap)
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic(out_topic)
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .build()
    )

    stream = env.from_source(source, WatermarkStrategy.no_watermarks(), "clickstream_raw")
    stamped = stream.map(StampArrival(), output_type=Types.STRING())

    keyed = stamped.key_by(lambda s: json.loads(s)["session_id"], key_type=Types.STRING())
    if args.window_s == 0:
        # Flink holds records up to 100 ms before sending them to the next operator. A window
        # hides that wait; without one it would be most of the latency, so flush at once.
        env.set_buffer_timeout(0)
        windowed = keyed.process(EventToFeatures(args.state_ttl_s), output_type=Types.STRING())
    elif args.features == "session":
        windowed = keyed.process(SessionWindowToFeatures(args.window_s * 1000, args.state_ttl_s),
                                 output_type=Types.STRING())
    else:
        windowed = (
            keyed
            .window(TumblingProcessingTimeWindows.of(Time.seconds(args.window_s)))
            .process(WindowToFeatures(args.window_s * 1000), output_type=Types.STRING())
        )

    if args.variant == "embedded":
        windowed = windowed.map(EmbeddedInference(args.window_s), output_type=Types.STRING())

    windowed.sink_to(sink)
    env.execute(f"rtbi-{args.variant}-{args.features}-w{args.window_s}s-p{args.parallelism}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
