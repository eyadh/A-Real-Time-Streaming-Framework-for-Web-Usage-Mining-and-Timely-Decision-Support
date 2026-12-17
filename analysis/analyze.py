#!/usr/bin/env python3
"""
Joins the producer ledger to the decision stream, decomposes end-to-end latency into stages,
emits the run report, and writes the Phase 2 handoff artifact.

Latency decomposition (all stamps from one monotonic clock on one host):

  S1 ingest        t_ack        - t_gen           produce -> broker ack
  S2 transport_in  t_seen       - t_ack           broker -> stream processor first touch
  S3 structural    t_win_sched  - t_seen          waiting until the window is due to close
  S3b callback     t_win_close  - t_win_sched     due -> the window callback runs (operator queue)
  S4 aggregate     t_feat_emit  - t_win_close     window function + serialization
  S5 transport_ml  t_infer_start- t_feat_emit     features -> model (Kafka hop if external)
  S6 inference     t_infer_done - t_infer_start   predict + delayed-label train
  S7 decide_emit   t_dec_emit   - t_infer_done    rule evaluation + produce
  S8 transport_out t_collect    - t_dec_emit      decisions topic -> sink

  e2e_worst = t_collect - min_t_gen   (first event in the window: full structural wait)
  e2e_best  = t_collect - max_t_gen   (last event in the window: ~no structural wait)
  processing_only = e2e_worst - S3_first

S3 is a CONFIGURATION artefact, not a system cost. Reporting e2e without separating it is
the single most common way these papers get torn apart in review.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.schema import CM_VERSION, FEATURE_FIELDS, MODEL_FEATURES  # noqa: E402

PCTS = [50, 90, 95, 99, 99.9]
S2_CLAMP_NS = 1_000_000  # S2 tolerance: ack/fetch race, see build()

STAGES = [
    "s1_ingest", "s2_transport_in", "s3_structural", "s3b_callback", "s4_aggregate",
    "s5_transport_ml", "s6_inference", "s7_decide_emit", "s8_transport_out",
]


def pct_table(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {"n": 0}
    out = {"n": int(s.size), "mean_ms": float(s.mean()), "min_ms": float(s.min()),
           "max_ms": float(s.max())}
    for p in PCTS:
        out[f"p{p}_ms"] = float(np.percentile(s, p))
    return out


def build(decisions: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    led = ledger[["event_id", "t_gen_ns", "t_ack_ns", "is_warmup"]]

    df = decisions.merge(
        led.rename(columns={"event_id": "first_event_id",
                            "t_ack_ns": "first_ack_ns",
                            "t_gen_ns": "first_gen_ns",
                            "is_warmup": "first_is_warmup"}),
        on="first_event_id", how="left")
    df = df.merge(
        led.rename(columns={"event_id": "last_event_id",
                            "t_ack_ns": "last_ack_ns",
                            "t_gen_ns": "last_gen_ns",
                            "is_warmup": "last_is_warmup"}),
        on="last_event_id", how="left")

    ns_ms = 1e-6
    # The broker answers the producer's ack and the consumer's fetch at nearly the same instant,
    # so the processor can see an event microseconds before the ack callback runs. Within 1 ms,
    # move the S1/S2 boundary to t_seen (S2 = 0, S1 absorbs the gap) so the stage sum, and with
    # it e2e, is unchanged. Larger gaps stay negative and the record is dropped as insane.
    early = df["min_t_seen_ns"] - df["first_ack_ns"]
    df["s2_clamped"] = (early < 0) & (early >= -S2_CLAMP_NS)
    ack = df["first_ack_ns"].where(~df["s2_clamped"], df["min_t_seen_ns"])
    df["s1_ingest"] = (ack - df["first_gen_ns"]) * ns_ms
    df["s2_transport_in"] = (df["min_t_seen_ns"] - ack) * ns_ms
    # S3 ends when the window is due, not when its callback runs: the wait between the two is
    # queueing inside the operator (other sessions' callbacks, inline scoring) and is a system
    # cost, so it belongs to processing time. Runs before the due-time stamp have no
    # t_win_sched_ns and keep the old boundary (S3b = 0). An event that reached the operator
    # after its window fell due (late callback) has no window wait.
    sched = df["t_win_sched_ns"] if "t_win_sched_ns" in df else df["t_win_close_ns"]
    due = np.maximum(sched.fillna(df["t_win_close_ns"]), df["min_t_seen_ns"])
    due = np.minimum(due, df["t_win_close_ns"])
    df["s3_structural"] = (due - df["min_t_seen_ns"]) * ns_ms
    df["s3b_callback"] = (df["t_win_close_ns"] - due) * ns_ms
    df["s3_close_old"] = (df["t_win_close_ns"] - df["min_t_seen_ns"]) * ns_ms
    df["s3_structural_last"] = (df["t_win_close_ns"] - df["max_t_seen_ns"]) * ns_ms
    df["s4_aggregate"] = (df["t_feat_emit_ns"] - df["t_win_close_ns"]) * ns_ms
    df["s5_transport_ml"] = (df["t_infer_start_ns"] - df["t_feat_emit_ns"]) * ns_ms
    df["s6_inference"] = (df["t_infer_done_ns"] - df["t_infer_start_ns"]) * ns_ms
    df["s7_decide_emit"] = (df["t_dec_emit_ns"] - df["t_infer_done_ns"]) * ns_ms
    df["s8_transport_out"] = (df["t_collect_ns"] - df["t_dec_emit_ns"]) * ns_ms

    df["e2e_worst"] = (df["t_collect_ns"] - df["min_t_gen_ns"]) * ns_ms
    df["e2e_best"] = (df["t_collect_ns"] - df["max_t_gen_ns"]) * ns_ms
    df["processing_only"] = df["e2e_worst"] - df["s3_structural"]

    df["is_warmup"] = df["first_is_warmup"].fillna(True).astype(bool)
    df["join_ok"] = df["first_ack_ns"].notna() & df["last_ack_ns"].notna()
    df["stage_sane"] = True
    for s in STAGES:
        df["stage_sane"] &= df[s].fillna(-1) >= 0
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True,
                    help="dir holding producer_ledger.parquet and decisions.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", default="{}", help="JSON blob of run configuration")
    ap.add_argument("--dataset-manifest", default="")
    ap.add_argument("--emit-phase2", action="store_true")
    ap.add_argument("--reportable", action="store_true",
                    help="set only for runs from the Flink processor on a quiesced host")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dec = pd.read_parquet(os.path.join(args.run_dir, "decisions.parquet"))
    led = pd.read_parquet(os.path.join(args.run_dir, "producer_ledger.parquet"))

    df = build(dec, led)
    n_all = len(df)
    valid = df[df["join_ok"] & df["stage_sane"] & ~df["is_warmup"]].copy()

    # A Flink failover replays from the last checkpoint and the non-transactional sinks emit
    # those windows' decisions again. Count the replays; keep each window's first arrival,
    # which is what a user would have seen.
    valid = valid.sort_values("t_collect_ns", kind="mergesort")
    replayed = valid.duplicated(["session_id", "first_event_id", "last_event_id"])
    n_duplicates = int(replayed.sum())
    valid = valid[~replayed]

    report = {
        "run_id": args.run_id,
        "reportable": bool(args.reportable),
        "config": json.loads(args.config),
        "cm_version": CM_VERSION,
        "counts": {
            "decisions_total": int(n_all),
            "warmup_excluded": int(df["is_warmup"].sum()),
            "join_failures": int((~df["join_ok"]).sum()),
            "negative_stage_records": int((~df["stage_sane"]).sum()),
            "s2_clamped_records": int(valid["s2_clamped"].sum()),
            "duplicate_decisions": n_duplicates,
            "analysed": int(len(valid)),
        },
        "latency_ms": {},
        "actions": {},
        "drift": {},
    }

    if valid.empty:
        # e.g. the replay ran out of events inside the warmup (high-rate ceiling runs): nothing
        # to measure. Record that instead of crashing, so summaries show the run.
        report["note"] = "no valid post-warmup decisions"
        report["invariants"] = {"stage_sum_vs_e2e_max_abs_resid_ms": None,
                                "stage_sum_reconstructs_e2e": False}
        with open(os.path.join(args.out_dir, f"report_{args.run_id}.json"), "w") as fh:
            json.dump(report, fh, indent=2)
        print(json.dumps(report, indent=2))
        return 0

    for col in STAGES + ["s3_structural_last", "s3_close_old", "e2e_worst", "e2e_best",
                         "processing_only"]:
        report["latency_ms"][col] = pct_table(valid[col])

    if "action" in valid:
        report["actions"] = {k: int(v) for k, v in valid["action"].value_counts().items()}
    if "drift_detected" in valid:
        report["drift"] = {
            "windows_with_drift": int(valid["drift_detected"].sum()),
            "final_detection_count": int(valid["adwin_n_detections"].max())
            if "adwin_n_detections" in valid else -1,
        }
    if "label_converts" in valid and "prob_high_intent" in valid:
        scored = valid
        if "post_purchase" in valid:   # unfiltered replay: outcome already observed
            scored = valid[valid["post_purchase"].fillna(0) == 0]
            report["counts"]["post_purchase_excluded_from_auc"] = int(len(valid) - len(scored))
        y = scored["label_converts"].to_numpy()
        p = scored["prob_high_intent"].to_numpy()
        if 0 < y.sum() < len(y):
            order = np.argsort(p)
            ranks = np.empty_like(order, dtype=float)
            ranks[order] = np.arange(1, len(p) + 1)
            n_pos, n_neg = int(y.sum()), int((1 - y).sum())
            auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
            report["model"] = {"prequential_auc": float(auc),
                               "positive_rate": float(y.mean())}
        else:
            report["model"] = {"prequential_auc": None, "positive_rate": float(y.mean())}

    # Sanity invariant: stages must reconstruct e2e_worst to within float noise.
    recon = valid[STAGES].sum(axis=1)
    resid = (valid["e2e_worst"] - recon).abs()
    report["invariants"] = {
        "stage_sum_vs_e2e_max_abs_resid_ms": float(resid.max()) if len(resid) else None,
        "stage_sum_reconstructs_e2e": bool(len(resid) and resid.max() < 1e-6),
    }

    if args.dataset_manifest and os.path.exists(args.dataset_manifest):
        with open(args.dataset_manifest) as fh:
            report["dataset"] = json.load(fh)

    with open(os.path.join(args.out_dir, f"report_{args.run_id}.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    valid.to_parquet(os.path.join(args.out_dir, f"latency_{args.run_id}.parquet"),
                     index=False, compression="zstd")

    if args.emit_phase2:
        emit_phase2(valid, args.out_dir, args.run_id, report)

    print(json.dumps(report, indent=2))
    if not report["invariants"]["stage_sum_reconstructs_e2e"]:
        print("WARNING: stage decomposition does not reconstruct end-to-end latency. "
              "Do not report these numbers until the instrumentation is fixed.",
              file=sys.stderr)
    return 0


def emit_phase2(valid: pd.DataFrame, out_dir: str, run_id: str, report: dict) -> None:
    """Phase 2 handoff.

    Paper 2 compares OML algorithms. It must NOT depend on Kafka, Flink, or any timing
    artefact of Paper 1's testbed. So the handoff is a deterministic, ordered, labelled
    feature stream that any River model can replay offline.
    """
    p2 = os.path.join(out_dir, "phase2")
    os.makedirs(p2, exist_ok=True)

    keep = ["session_id", "window_ms", "label_converts"] + FEATURE_FIELDS + ["friction_rate"]
    keep = [c for c in keep if c in valid.columns]
    out = valid.sort_values(["t_win_close_ns", "session_id"], kind="mergesort")[keep].copy()
    out = out.reset_index(drop=True)
    out.insert(0, "stream_index", np.arange(len(out), dtype="int64"))
    out.to_parquet(os.path.join(p2, "features.parquet"), index=False, compression="zstd")

    manifest = {
        "produced_by": "paper1-testbed",
        "source_run_id": run_id,
        "n_records": int(len(out)),
        "n_sessions": int(out["session_id"].nunique()),
        "ordering": "t_win_close_ns asc, session_id asc (deterministic)",
        "feature_fields_all": FEATURE_FIELDS,
        "model_features": MODEL_FEATURES,
        "excluded_from_model": [f for f in FEATURE_FIELDS if f not in MODEL_FEATURES],
        "label": {
            "name": "label_converts",
            "definition": "session contains a transaction; session truncated at the first "
                          "transaction so the label is strictly forward-looking",
            "positive_rate": float(out["label_converts"].mean()) if len(out) else None,
        },
        "cm_version": CM_VERSION,
        "dataset": report.get("dataset", {}),
        "protocol_for_paper2": {
            "evaluation": "delayed-label prequential (test-then-train with lag)",
            "default_label_delay_windows": 2,
            "note": "Replay in stream_index order. Do not shuffle. Do not re-split; the "
                    "temporal ordering is the experimental design.",
        },
    }
    with open(os.path.join(p2, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
