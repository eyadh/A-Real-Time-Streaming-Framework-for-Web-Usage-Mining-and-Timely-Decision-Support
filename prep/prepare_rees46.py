#!/usr/bin/env python3
"""
Offline preparation of the REES46 "eCommerce behavior data from multi category store" (Kaggle)
into the same replay-ready stream as RetailRocket, for Paper 2's second dataset.

Input : 2019-Oct.csv, 2019-Nov.csv (or .csv.zip) with columns
        event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session
Output: replay.parquet + session_labels.parquet + manifest.json (same schema as RetailRocket,
        plus an is_cart_remove column kept for one optional friction ablation)

Why the same pipeline: Paper 2 asks whether findings transfer across datasets, so sessions,
labels, truncation and features must be derived identically. The dataset's own user_session is
therefore NOT used for sessionisation (RetailRocket has none); its agreement with our 30-minute
sessions is reported in the manifest as a validity check.

Event mapping into the RetailRocket vocabulary that common.schema.EVENT_TO_CATEGORY expects:
  view -> view (product), cart -> addtocart (basket), remove_from_cart -> addtocart (basket;
  flagged is_cart_remove), purchase -> transaction (checkout; truncation point and label).

Subsampling: the two months hold ~109 M events, far beyond what the sweep needs or an 8 GB
laptop holds. Users are kept when crc32(user_id) % user_mod == user_keep, so every kept user's
sessions are intact. Deterministic; the parameters go into the manifest.

Memory: chunked reading with a per-chunk hash filter keeps the resident frame at the kept
fraction only (~1/20 of the input by default).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.schema import SESSION_TIMEOUT_S  # noqa: E402
from prep.prepare_retailrocket import prepare, sessionize  # noqa: E402

EVENT_MAP = {"view": "view", "cart": "addtocart", "remove_from_cart": "addtocart",
             "purchase": "transaction"}


def keep_mask(user_id: pd.Series, mod: int, keep: int) -> np.ndarray:
    return np.fromiter((zlib.crc32(str(u).encode()) % mod == keep for u in user_id),
                       dtype=bool, count=len(user_id))


def load(paths: list[str], mod: int, keep: int, chunk_rows: int) -> pd.DataFrame:
    parts = []
    for p in paths:
        for i, chunk in enumerate(pd.read_csv(
                p, usecols=["event_time", "event_type", "product_id", "user_id", "user_session"],
                dtype={"event_type": "string", "product_id": "int64", "user_id": "int64",
                       "user_session": "string"},
                chunksize=chunk_rows)):
            chunk = chunk[keep_mask(chunk["user_id"], mod, keep)]
            chunk = chunk[chunk["event_type"].isin(EVENT_MAP)]
            ts = pd.to_datetime(chunk["event_time"], format="%Y-%m-%d %H:%M:%S UTC", utc=True)
            parts.append(pd.DataFrame({
                "timestamp": (ts.astype("int64") // 1_000_000).astype("int64"),
                "visitorid": chunk["user_id"].to_numpy(),
                "event": chunk["event_type"].map(EVENT_MAP).astype("string").to_numpy(),
                "itemid": chunk["product_id"].to_numpy(),
                "is_cart_remove": chunk["event_type"].eq("remove_from_cart").astype("int8").to_numpy(),
                "user_session": chunk["user_session"].to_numpy(),
            }))
            print(f"{os.path.basename(p)} chunk {i}: kept {len(chunk)} rows", file=sys.stderr)
    return pd.concat(parts, ignore_index=True)


def session_agreement(df: pd.DataFrame) -> dict:
    """How often our 30-min inactivity boundaries coincide with the dataset's own user_session
    boundaries, over consecutive events of the same user."""
    d = sessionize(df[["timestamp", "visitorid", "user_session"]].copy(), SESSION_TIMEOUT_S)
    same_user = d["visitorid"].eq(d["visitorid"].shift())
    ours = d["session_seq"].ne(d["session_seq"].shift()) & same_user
    us = d["user_session"].fillna("").astype(str)  # user_session has NAs; pd.NA breaks .ne()
    theirs = us.ne(us.shift()) & same_user
    both = int((ours & theirs).sum())
    return {
        "boundaries_ours": int(ours.sum()),
        "boundaries_user_session": int(theirs.sum()),
        "boundaries_both": both,
        "jaccard": float(both / max(int((ours | theirs).sum()), 1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="2019-Oct.csv 2019-Nov.csv (or .zip)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--user-mod", type=int, default=20)
    ap.add_argument("--user-keep", type=int, default=0)
    ap.add_argument("--chunk-rows", type=int, default=2_000_000)
    ap.add_argument("--min-session-events", type=int, default=2)
    ap.add_argument("--max-sessions", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20260101)
    args = ap.parse_args()

    df = load(args.csv, args.user_mod, args.user_keep, args.chunk_rows)
    agreement = session_agreement(df)
    df = df.drop(columns=["user_session"])

    manifest = prepare(
        df, args.out_dir,
        "REES46 eCommerce behavior data from multi category store (Kaggle)",
        args.min_session_events, args.max_sessions, args.seed,
        extra_cols=("is_cart_remove",),
        extra_manifest={
            "input_files": [os.path.basename(p) for p in args.csv],
            "user_mod": args.user_mod, "user_keep": args.user_keep,
            "event_map": EVENT_MAP,
            "session_agreement_with_user_session": agreement,
        })
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
