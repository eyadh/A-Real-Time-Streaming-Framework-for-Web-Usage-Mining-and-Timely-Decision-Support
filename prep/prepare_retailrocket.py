#!/usr/bin/env python3
"""
Offline preparation of the RetailRocket dataset into a deterministic, replay-ready stream.

Input : events.csv  (timestamp, visitorid, event, itemid, transactionid)
Output: replay.parquet + manifest.json

This runs ONCE, offline. Determinism matters: Paper 2 reuses this exact artifact, so the
output is content-hashed and the hash goes in both papers.

Derivations (all must be disclosed in the paper):
  1. session_id      - 30-minute inactivity timeout per visitorid
  2. url_category    - view->product, addtocart->basket, transaction->checkout
  3. label_converts  - session contains a transaction; sessions are TRUNCATED at the first
                       transaction so the label is strictly forward-looking (no leakage)
  4. is_repeat_view  - item already viewed earlier in the same session. Stands in for the
                       'error' events the paper assumes; RetailRocket has none. This is a
                       PROXY for interaction friction, not an error signal. Say so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.schema import EVENT_TO_CATEGORY, SESSION_TIMEOUT_S  # noqa: E402


def sessionize(df: pd.DataFrame, timeout_s: int) -> pd.DataFrame:
    df = df.sort_values(["visitorid", "timestamp"], kind="mergesort").reset_index(drop=True)
    gap_ms = df.groupby("visitorid", sort=False)["timestamp"].diff()
    new_session = (gap_ms.isna()) | (gap_ms > timeout_s * 1000)
    df["session_seq"] = new_session.groupby(df["visitorid"], sort=False).cumsum().astype("int32")
    df["session_id"] = (
        df["visitorid"].astype(str) + "#" + df["session_seq"].astype(str)
    )
    return df


def truncate_and_label(df: pd.DataFrame, truncate: bool = True) -> pd.DataFrame:
    """Label = session ends in a transaction. Truncate at the FIRST transaction so that
    every retained window predicts a strictly future event. With truncate=False (the
    unfiltered replay) every event stays and post_purchase marks the purchase and what follows
    it; those records are processed but neither trained on nor scored."""
    is_txn = df["event"].eq("transaction")
    df["_txn_ts"] = df["timestamp"].where(is_txn)
    first_txn = df.groupby("session_id", sort=False)["_txn_ts"].transform("min")
    df["label_converts"] = first_txn.notna().astype("int8")
    df["_first_txn_ts"] = first_txn  # kept for the session_labels sidecar (Paper 2 label timing)
    keep = first_txn.isna() | (df["timestamp"] < first_txn)
    df["post_purchase"] = (~keep).astype("int8")
    if not truncate:
        keep = pd.Series(True, index=df.index)
    df = df.loc[keep].drop(columns=["_txn_ts"]).reset_index(drop=True)
    return df


def mark_repeat_views(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["session_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    dup = df.duplicated(subset=["session_id", "itemid"], keep="first")
    df["is_repeat_view"] = (dup & df["event"].eq("view")).astype("int8")
    df["seq_in_session"] = df.groupby("session_id", sort=False).cumcount().astype("int32")
    return df


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(df: pd.DataFrame, out_dir: str, source: str, min_session_events: int,
            max_sessions: int, seed: int, extra_cols: tuple[str, ...] = (),
            extra_manifest: dict | None = None, truncate: bool = True) -> dict:
    """Raw (timestamp, visitorid, event, itemid[, extra_cols]) -> replay.parquet,
    session_labels.parquet, manifest.json. Shared with prep/prepare_rees46.py so both datasets
    get identical session, label and replay-order semantics."""
    os.makedirs(out_dir, exist_ok=True)
    n_raw = len(df)

    df = sessionize(df, SESSION_TIMEOUT_S)
    n_sessions_raw = df["session_id"].nunique()

    df = truncate_and_label(df, truncate)
    df = mark_repeat_views(df)

    sizes = df.groupby("session_id", sort=False).size()
    keep_ids = sizes[sizes >= min_session_events].index
    df = df[df["session_id"].isin(keep_ids)].reset_index(drop=True)

    if max_sessions > 0:
        rng = np.random.default_rng(seed)
        uniq = df["session_id"].unique()
        pick = set(rng.choice(uniq, size=min(max_sessions, len(uniq)), replace=False).tolist())
        df = df[df["session_id"].isin(pick)].reset_index(drop=True)

    df["url_category"] = df["event"].map(EVENT_TO_CATEGORY).astype("string")
    df = df.rename(columns={"event": "event_type", "timestamp": "ts_event_ms"})
    df["cid"] = "v" + df["visitorid"].astype(str)

    # Global replay order = original dataset chronology.
    df = df.sort_values(["ts_event_ms", "session_id", "seq_in_session"],
                        kind="mergesort").reset_index(drop=True)
    df["event_id"] = np.arange(len(df), dtype="int64")

    cols = ["event_id", "cid", "session_id", "seq_in_session", "event_type", "url_category",
            "itemid", "ts_event_ms", "is_repeat_view", "label_converts"] + list(extra_cols)
    if not truncate:
        cols.append("post_purchase")
    out = df[cols]

    out_path = os.path.join(out_dir, "replay.parquet")
    out.to_parquet(out_path, index=False, compression="zstd")

    # Sidecar: when each session's label becomes knowable. replay.parquet is truncated at the
    # first transaction, so the purchase time lives only here.
    labels = df.groupby("session_id", sort=False).agg(
        label_converts=("label_converts", "max"),
        first_txn_ts_ms=("_first_txn_ts", "min"),
        last_event_ts_ms=("ts_event_ms", "max")).reset_index()
    labels["label_converts"] = labels["label_converts"].astype("int8")
    labels["first_txn_ts_ms"] = labels["first_txn_ts_ms"].astype("Int64")
    labels = labels.sort_values("session_id", kind="mergesort").reset_index(drop=True)
    labels_path = os.path.join(out_dir, "session_labels.parquet")
    labels.to_parquet(labels_path, index=False, compression="zstd")

    sess = out.groupby("session_id", sort=False).agg(
        n=("event_id", "size"), lab=("label_converts", "max"))

    manifest = {
        "source": source,
        "raw_events": int(n_raw),
        "raw_sessions": int(n_sessions_raw),
        "retained_events": int(len(out)),
        "retained_sessions": int(sess.shape[0]),
        "converting_sessions": int(sess["lab"].sum()),
        "conversion_rate": float(sess["lab"].mean()),
        "median_session_len": float(sess["n"].median()),
        "p95_session_len": float(sess["n"].quantile(0.95)),
        "event_type_counts": {k: int(v) for k, v in out["event_type"].value_counts().items()},
        "repeat_view_rate": float(out["is_repeat_view"].mean()),
        "ts_span_ms": [int(out["ts_event_ms"].min()), int(out["ts_event_ms"].max())],
        "session_timeout_s": SESSION_TIMEOUT_S,
        "min_session_events": min_session_events,
        "truncated_at_first_purchase": truncate,
        "max_sessions": max_sessions,
        "sha256": sha256_of(out_path),
        "labels_sha256": sha256_of(labels_path),
    }
    manifest.update(extra_manifest or {})
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True, help="path to events.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-session-events", type=int, default=2,
                    help="drop sessions shorter than this after truncation")
    ap.add_argument("--max-sessions", type=int, default=0,
                    help="0 = all. Use a cap for smoke tests only, never for paper runs.")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--keep-post-purchase", action="store_true",
                    help="unfiltered replay: keep the purchase and later events (flagged)")
    args = ap.parse_args()

    df = pd.read_csv(
        args.events,
        dtype={"timestamp": "int64", "visitorid": "int64", "event": "string", "itemid": "int64"},
        usecols=["timestamp", "visitorid", "event", "itemid"],
    )
    manifest = prepare(df, args.out_dir, "RetailRocket ecommerce-dataset events.csv",
                       args.min_session_events, args.max_sessions, args.seed,
                       truncate=not args.keep_post_purchase)

    print(json.dumps(manifest, indent=2))
    if args.max_sessions > 0:
        print("\n*** SUBSAMPLED RUN — not valid for paper numbers ***", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
