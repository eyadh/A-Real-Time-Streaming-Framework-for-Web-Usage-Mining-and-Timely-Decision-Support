#!/usr/bin/env python3
"""End-to-end in-process test: producer ledger -> windowing -> inference -> collector ->
analysis. Simulates broker/transport delays so the six-stage decomposition is exercised
with realistic, non-zero values. No Kafka required."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.inference import build_model, infer_and_decide  # noqa: E402
from processor.local_processor import WindowManager  # noqa: E402


def simulate(replay_path: str, out_dir: str, window_s: int = 2, rate: float = 500.0,
             duration_s: float = 12.0, seed: int = 3):
    rng = random.Random(seed)
    df = pd.read_parquet(replay_path)
    n = int(rate * duration_s)
    df = df.iloc[:n]

    t0 = time.monotonic_ns()
    step_ns = int(1e9 / rate)

    ledger_rows = []
    wm = WindowManager(window_s, origin_ns=t0)
    model, adwin, counter = build_model()
    pending: list = []
    decisions = []

    virtual_now = t0
    for i, row in enumerate(df.itertuples(index=False)):
        # --- producer ---
        t_gen = t0 + i * step_ns
        t_ack = t_gen + int(rng.gauss(1.8e6, 4e5))          # S1 ~1.8 ms broker ack
        t_ack = max(t_ack, t_gen + 50_000)
        ledger_rows.append({
            "event_id": int(row.event_id), "t_gen_ns": t_gen, "t_ack_ns": t_ack,
            "partition": 0, "offset": i,
            "is_warmup": (t_gen - t0) < int(2e9),
        })

        # --- stream processor ingest ---
        t_seen = t_ack + int(abs(rng.gauss(0.9e6, 3e5)))     # S2 ~0.9 ms consume
        ev = {
            "event_id": int(row.event_id), "session_id": row.session_id,
            "url_category": row.url_category, "itemid": int(row.itemid),
            "ts_event_ms": int(row.ts_event_ms),
            "is_repeat_view": int(row.is_repeat_view),
            "label_converts": int(row.label_converts),
            "t_gen_ns": t_gen, "t_seen_ns": t_seen,
        }
        wm.add(ev)
        virtual_now = max(virtual_now, t_seen)

        for rec in wm.fire_due(virtual_now):
            t_close = rec["t_win_close_ns"]
            rec["t_feat_emit_ns"] = t_close + int(abs(rng.gauss(0.6e6, 2e5)))   # S4
            t_infer_start = rec["t_feat_emit_ns"] + int(abs(rng.gauss(2.2e6, 6e5)))  # S5
            out = infer_and_decide(model, adwin, pending, rec, 2, counter)
            # overwrite real inference stamps with simulated transport-consistent ones
            dur = out["t_infer_done_ns"] - out["t_infer_start_ns"]
            out["t_infer_start_ns"] = t_infer_start
            out["t_infer_done_ns"] = t_infer_start + dur
            out["t_dec_emit_ns"] = out["t_infer_done_ns"] + int(abs(rng.gauss(0.4e6, 1e5)))
            out["t_collect_ns"] = out["t_dec_emit_ns"] + int(abs(rng.gauss(1.5e6, 4e5)))
            out["variant"] = "external"
            decisions.append(out)

    for rec in wm.drain():
        t_close = rec["t_win_close_ns"]
        rec["t_feat_emit_ns"] = t_close + int(abs(rng.gauss(0.6e6, 2e5)))
        t_infer_start = rec["t_feat_emit_ns"] + int(abs(rng.gauss(2.2e6, 6e5)))
        out = infer_and_decide(model, adwin, pending, rec, 2, counter)
        dur = out["t_infer_done_ns"] - out["t_infer_start_ns"]
        out["t_infer_start_ns"] = t_infer_start
        out["t_infer_done_ns"] = t_infer_start + dur
        out["t_dec_emit_ns"] = out["t_infer_done_ns"] + int(abs(rng.gauss(0.4e6, 1e5)))
        out["t_collect_ns"] = out["t_dec_emit_ns"] + int(abs(rng.gauss(1.5e6, 4e5)))
        out["variant"] = "external"
        decisions.append(out)

    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(ledger_rows).to_parquet(os.path.join(out_dir, "producer_ledger.parquet"),
                                         index=False)
    pd.DataFrame(decisions).to_parquet(os.path.join(out_dir, "decisions.parquet"), index=False)
    return len(ledger_rows), len(decisions)


def check_label_buffer() -> None:
    """Labels leave the buffer on an observed purchase or after the idle timeout, not before."""
    from common.inference import LabelBuffer
    b = LabelBuffer(timeout_s=1.0)
    s = 1_000_000_000
    assert b.add("a", {"f": 1}, 0, 0, False) == []
    assert b.add("b", {"f": 2}, 0, s // 2, False) == []
    assert b.add("a", {"f": 3}, 0, s // 2, False) == []          # a is open again
    assert b.add("c", None, 1, s // 2 + 1, True) == []           # purchase of an unseen session
    assert b.add("b", None, 1, s, True) == [({"f": 2}, 1)]       # b's purchase seen: released as 1
    assert b.expired(s + s // 2 - 1) == []                       # a idle just under 1 s
    assert b.expired(s + s // 2) == [({"f": 1}, 0), ({"f": 3}, 0)]


def main() -> int:
    check_label_buffer()
    replay = sys.argv[1]
    tmp = tempfile.mkdtemp(prefix="rtbi_test_")
    run_dir = os.path.join(tmp, "run")
    out_dir = os.path.join(tmp, "results")

    n_ev, n_dec = simulate(replay, run_dir)
    print(f"simulated events={n_ev} decisions={n_dec}")
    assert n_dec > 0, "no decisions produced"

    rc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "analysis", "analyze.py"),
         "--run-dir", run_dir, "--out-dir", out_dir, "--run-id", "test1",
         "--config", json.dumps({"window_s": 2, "rate": 500, "variant": "external"}),
         "--emit-phase2"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT})
    print(rc.stdout[-3000:])
    if rc.returncode != 0:
        print(rc.stderr, file=sys.stderr)
        return 1

    rep = json.load(open(os.path.join(out_dir, "report_test1.json")))

    failures = []
    if not rep["invariants"]["stage_sum_reconstructs_e2e"]:
        failures.append(f"stage sum != e2e (resid {rep['invariants']['stage_sum_vs_e2e_max_abs_resid_ms']})")
    if rep["counts"]["join_failures"] != 0:
        failures.append("ledger join failures")
    if rep["counts"]["negative_stage_records"] != 0:
        failures.append("negative stage durations")
    if rep["counts"]["analysed"] == 0:
        failures.append("nothing analysed after warmup exclusion")

    s3 = rep["latency_ms"]["s3_structural"]["p50_ms"]
    if not (0 < s3 <= 2000 * 1.05):
        failures.append(f"structural wait {s3} outside window bound")

    p2 = json.load(open(os.path.join(out_dir, "phase2", "manifest.json")))
    feats = pd.read_parquet(os.path.join(out_dir, "phase2", "features.parquet"))
    if p2["n_records"] != len(feats):
        failures.append("phase2 manifest/record mismatch")
    if "checkout_cnt" in p2["model_features"]:
        failures.append("leakage: checkout_cnt in model features")
    if not feats["stream_index"].is_monotonic_increasing:
        failures.append("phase2 stream not ordered")

    print("\n=== KEY RESULTS ===")
    for k in ["s1_ingest", "s2_transport_in", "s3_structural", "s4_aggregate",
              "s5_transport_ml", "s6_inference", "s7_decide_emit", "s8_transport_out",
              "e2e_worst", "e2e_best", "processing_only"]:
        t = rep["latency_ms"][k]
        print(f"  {k:18s} p50={t['p50_ms']:8.3f}ms  p99={t['p99_ms']:8.3f}ms")
    print(f"\n  phase2 records={p2['n_records']} positive_rate={p2['label']['positive_rate']:.4f}")
    print(f"  model auc={rep.get('model', {}).get('prequential_auc')}")

    if failures:
        print("\nFAILURES:", *failures, sep="\n  - ")
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
