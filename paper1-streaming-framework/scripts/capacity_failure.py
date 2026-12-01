#!/usr/bin/env python3
"""Capacity (ceiling) and failure campaign tables for the paper (Sec. 4.2, 4.5).

Capacity: per placement and rate, mean processing-time percentiles over repeats; a rate is
sustainable when p95 < window (15 s) in every repeat, as in latency_tables.py. Capacity =
highest sustainable rate per placement.

Failure: per checkpoint interval / broker restart, tail latency, events sent vs. delivered
(producer side), duplicate decisions (replays after a Flink failover). For broker restarts the
restart time is not logged, so disruption is measured from the data: the span of sink arrivals
whose processing time exceeds the run's pre-disruption p99 (first 60 s after warm-up), and the
peak processing time inside it.

Run in the app image, from rtbi/:
  docker run --rm -v "$PWD":/app -w /app rtbi/app:local python paper1-streaming-framework/scripts/capacity_failure.py
"""

from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CEIL = os.path.join(ROOT, "results", "ec2-ceiling-v2")
FAIL = os.path.join(ROOT, "results", "ec2-failure-v2")
OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
WINDOW_MS = 15_000


def report(run_dir: str) -> dict | None:
    f = glob.glob(os.path.join(run_dir, "results", "report_*.json"))
    return json.load(open(f[0])) if f else None


def latency_frame(run_dir: str) -> pd.DataFrame:
    f = glob.glob(os.path.join(run_dir, "results", "latency_*.parquet"))
    return pd.read_parquet(f[0], columns=["processing_only", "t_collect_ns"]) if f else pd.DataFrame()


def capacity() -> None:
    rx = re.compile(r"ceil_(embedded|external)_w15_r(\d+)_rep(\d+)$")
    rows = []
    for d in sorted(glob.glob(os.path.join(CEIL, "ceil_*"))):
        m, r = rx.search(d), report(d)
        if not m or r is None:
            continue
        L = r["latency_ms"].get("processing_only", {})
        rows.append({"variant": m.group(1), "rate": int(m.group(2)), "rep": int(m.group(3)),
                     "analysed": r["counts"]["analysed"],
                     "duplicates": r["counts"].get("duplicate_decisions", 0),
                     "p50": L.get("p50_ms", np.nan), "p95": L.get("p95_ms", np.nan),
                     "p99": L.get("p99_ms", np.nan)})
    runs = pd.DataFrame(rows)
    # Two failure modes must not be conflated. A Flink failover replays from the last
    # checkpoint and re-emits decisions, so duplicates > 0 marks a run with a failover; its
    # backlog says nothing about load capacity. Capacity uses failover-free repeats only, and
    # failover incidence is reported separately.
    runs["failover"] = runs["duplicates"] > 0
    runs.to_csv(os.path.join(OUT, "capacity_runs.csv"), index=False)
    clean = runs[~runs["failover"]]
    cfg = clean.groupby(["variant", "rate"]).agg(
        clean_repeats=("rep", "count"), p50=("p50", "mean"), p95=("p95", "mean"),
        p99=("p99", "mean"), p95_max=("p95", "max")).reset_index()
    fo = runs.groupby(["variant", "rate"]).agg(
        repeats=("rep", "count"), failovers=("failover", "sum")).reset_index()
    cfg = fo.merge(cfg, on=["variant", "rate"], how="left")
    cfg["sustainable"] = cfg["p95_max"] < WINDOW_MS  # every failover-free repeat keeps up
    cfg.to_csv(os.path.join(OUT, "capacity.csv"), index=False)
    cap = cfg[cfg["sustainable"]].groupby("variant")["rate"].max()
    with open(os.path.join(OUT, "capacity.tex"), "w") as fh:
        for rate, sub in cfg.groupby("rate"):
            cells = []
            for v in ("embedded", "external"):
                r = sub[sub["variant"] == v]
                if r.empty or np.isnan(r.iloc[0].p50):
                    cells += ["--", "--", f"{int(r.iloc[0].failovers) if not r.empty else 0}/3"]
                    continue
                r = r.iloc[0]
                flag = "" if r.sustainable else "$^{\\dagger}$"
                cells += [f"{r.p50:,.0f}{flag}", f"{r.p95:,.0f}", f"{int(r.failovers)}/{int(r.repeats)}"]
            fh.write(f"{rate:,} & " + " & ".join(cells) + " \\\\\n")
    print(cfg.round(1).to_string(index=False))
    print("capacity (highest sustainable rate):", cap.to_dict())


def failure() -> None:
    rx = re.compile(r"(ckpt(\d+)|fail_broker)_r(\d+)_rep(\d+)$")
    rows = []
    for d in sorted(glob.glob(os.path.join(FAIL, "*_rep*"))):
        m, r = rx.search(d), report(d)
        if not m or r is None:
            continue
        p = json.load(open(os.path.join(d, "producer_summary.json")))
        L = r["latency_ms"].get("processing_only", {})
        row = {"scenario": "broker restart" if m.group(1) == "fail_broker"
               else f"checkpoint {int(m.group(2)) // 1000} s",
               "rep": int(m.group(4)), "sent": p["sent"], "undelivered": p["undelivered"],
               "delivery_errors": p["delivery_errors"], "analysed": r["counts"]["analysed"],
               "duplicates": r["counts"].get("duplicate_decisions", 0),
               "p50": L.get("p50_ms", np.nan), "p99": L.get("p99_ms", np.nan),
               "p999": L.get("p99.9_ms", np.nan), "disrupted_s": 0.0, "peak_ms": np.nan}
        lat = latency_frame(d).sort_values("t_collect_ns")
        if not lat.empty:
            t = (lat["t_collect_ns"] - lat["t_collect_ns"].iloc[0]) / 1e9
            base = lat.loc[t < 60, "processing_only"]
            if len(base) > 100:
                # disruption = span from the first to the last arrival above the baseline p99,
                # after the baseline period
                late = (lat["processing_only"] > base.quantile(0.99)) & (t >= 60)
                if late.any():
                    row["disrupted_s"] = float(t[late].iloc[-1] - t[late].iloc[0])
                    row["peak_ms"] = float(lat.loc[late, "processing_only"].max())
        rows.append(row)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT, "failure_runs.csv"), index=False)
    g = runs.groupby("scenario").agg(
        repeats=("rep", "count"), sent=("sent", "sum"), undelivered=("undelivered", "sum"),
        errors=("delivery_errors", "sum"), duplicates=("duplicates", "sum"),
        p50=("p50", "mean"), p99=("p99", "mean"), p999=("p999", "mean"),
        disrupted_s=("disrupted_s", "mean"), peak_ms=("peak_ms", "max")).reset_index()
    order = ["checkpoint 10 s", "checkpoint 30 s", "checkpoint 60 s", "broker restart"]
    g["k"] = g["scenario"].map({s: i for i, s in enumerate(order)})
    g = g.sort_values("k").drop(columns="k")
    g.to_csv(os.path.join(OUT, "failure.csv"), index=False)
    with open(os.path.join(OUT, "failure.tex"), "w") as fh:
        for _, r in g.iterrows():
            fh.write(f"{r.scenario} & {r.sent:,} & {r.undelivered:,} & {r.duplicates:,} & "
                     f"{r.p50:,.0f} & {r.p99:,.0f} & {r.p999:,.0f} & {r.peak_ms / 1000:.1f} \\\\\n")
    print(g.round(1).to_string(index=False))


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    if os.path.isdir(CEIL):
        capacity()
    if os.path.isdir(FAIL):
        failure()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
