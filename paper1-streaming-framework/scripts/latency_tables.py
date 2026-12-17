#!/usr/bin/env python3
"""Latency-campaign tables and figure data for the paper (Sec. 4), from per-run artefacts.

Per configuration (variant x window x rate), over its repeats:
  - processing time (e2e_worst - S3) p50/p95/p99: mean of the per-run percentiles, and the
    cross-repeat coefficient of variation of p50;
  - sustainability: a configuration keeps up when p95 processing time is below one window
    length. Otherwise window k is still in flight when window k+1 closes and the backlog grows,
    so its latencies measure queueing, not processing; they are reported apart (dagger).
    (A last-quarter/first-quarter latency ratio was tried first and rejected: runs saturated
    from the start keep a low ratio, and ratios of millisecond medians are noise.) The ratio is
    still written to latency_runs.csv as a diagnostic;
  - S2 clamp share, prequential AUC, decision-action mix.
Stage breakdown (p50 of S1..S8) for the figure, per variant at each rate and window.

Run in the app image, from rtbi/:
  docker run --rm -v "$PWD":/app -w /app rtbi/app:local python paper1-streaming-framework/scripts/latency_tables.py
"""

from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# r2lat_*: the latency grid rerun for the second revision (commit 72b6889) with the scheduled
# window close timestamped apart from the callback, so S3 is the structural wait only and the
# callback delay S3b counts as processing. It replaces ec2-latency and ec2-rev-a (lat2_*).
RUNS = os.path.join(ROOT, "results", "ec2-r2-lat", "runs")
OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
RUN_RE = re.compile(r"r2lat()_(embedded|external)_w(\d+)_r(\d+)_rep(\d+)$")
STAGES = ["s1_ingest", "s2_transport_in", "s3_structural", "s3b_callback", "s4_aggregate",
          "s5_transport_ml", "s6_inference", "s7_decide_emit", "s8_transport_out"]


def stability_ratio(run_dir: str) -> float:
    f = glob.glob(os.path.join(run_dir, "results", "latency_*.parquet"))
    if not f:   # rerun: only the digest is kept locally
        return float("nan")
    d = pd.read_parquet(f[0], columns=["processing_only", "t_collect_ns", "is_warmup", "join_ok",
                                       "stage_sane"])
    d = d[d["join_ok"] & d["stage_sane"] & ~d["is_warmup"]].sort_values("t_collect_ns")
    q = max(len(d) // 4, 1)
    first = d["processing_only"].iloc[:q].median()
    last = d["processing_only"].iloc[-q:].median()
    return float(last / first) if first > 0 else float("nan")


def main() -> int:
    per_run = []
    for run_dir in sorted(glob.glob(os.path.join(RUNS, "r2lat_*"))):
        m = RUN_RE.search(run_dir)
        rep = glob.glob(os.path.join(run_dir, "results", "report_*.json"))
        if not m or not rep:
            continue
        r = json.load(open(rep[0]))
        rerun, variant, w, rate, k = m.groups()
        dig = os.path.join(run_dir, "results", "digest.json")
        L, c = r["latency_ms"], r["counts"]
        row = {"variant": variant, "window_s": int(w), "rate": int(rate), "rep": int(k),
               "analysed": c["analysed"], "s2_clamp_share": c["s2_clamped_records"] / c["analysed"],
               "auc": r["model"]["prequential_auc"], "stability": stability_ratio(run_dir),
               "git_sha": r["config"]["git_sha"], "rerun": bool(rerun),
               "queue_slope": json.load(open(dig))["queue_slope_ms_per_s"] if os.path.exists(dig)
               else float("nan")}
        for p in ("p50", "p95", "p99"):
            row[f"proc_{p}"] = L["processing_only"][f"{p}_ms"]
            row[f"e2e_worst_{p}"] = L["e2e_worst"][f"{p}_ms"]
        for s in STAGES:
            row[s] = L[s]["p50_ms"]
        row["s3b_p95"] = L["s3b_callback"]["p95_ms"]
        row["s3_old_p50"] = L["s3_close_old"]["p50_ms"]
        acts = r.get("actions", {})
        tot = sum(acts.values()) or 1
        for a in ("no_action", "help_popup", "high_intent_nudge", "fast_checkout_offer"):
            row[f"act_{a}"] = acts.get(a, 0) / tot
        per_run.append(row)
    runs = pd.DataFrame(per_run)
    keys = ["variant", "window_s", "rate"]
    runs = runs[runs["rerun"] == runs.groupby(keys)["rerun"].transform("max")]
    os.makedirs(OUT, exist_ok=True)
    runs.to_csv(os.path.join(OUT, "latency_runs.csv"), index=False)

    g = runs.groupby(keys)
    cfg = g.agg(repeats=("rep", "count"), analysed=("analysed", "mean"),
                proc_p50=("proc_p50", "mean"), proc_p50_sd=("proc_p50", "std"),
                proc_p95=("proc_p95", "mean"), proc_p99=("proc_p99", "mean"),
                e2e_p50=("e2e_worst_p50", "mean"), stability_max=("stability", "max"),
                slope_max=("queue_slope", "max"),
                s2_clamp_share=("s2_clamp_share", "mean"), auc=("auc", "mean"),
                auc_sd=("auc", "std"), s3b_p95=("s3b_p95", "mean"),
                s3_old_p50=("s3_old_p50", "mean"), **{s: (s, "mean") for s in STAGES},
                **{c: (c, "mean") for c in runs.columns if c.startswith("act_")}).reset_index()
    cfg["proc_p50_cv"] = cfg["proc_p50_sd"] / cfg["proc_p50"]
    cfg["p95_over_window"] = cfg["proc_p95"] / (cfg["window_s"] * 1000.0)
    # reruns also must not build a backlog: under 10 ms of added queue wait per second (1% of load)
    cfg["stable"] = (cfg["p95_over_window"] < 1.0) & ~(cfg["slope_max"] >= 10.0)
    cfg.to_csv(os.path.join(OUT, "latency_configs.csv"), index=False)

    def ms(x: float) -> str:
        return f"{x:,.0f}" if x >= 100 else f"{x:.1f}"

    with open(os.path.join(OUT, "latency_main.tex"), "w") as fh:
        for _, r in cfg.sort_values(["rate", "window_s", "variant"]).iterrows():
            flag = "" if r.stable else "$^{\\dagger}$"
            fh.write(f"{r.rate:,} & {r.window_s} & {r.variant.capitalize()}{flag} & "
                     f"{ms(r.proc_p50)} & {ms(r.proc_p95)} & {ms(r.proc_p99)} & "
                     f"{ms(r.s3b_callback)} & {ms(r.s3b_p95)} & "
                     f"{100 * r.proc_p50_cv:.0f} & {r.p95_over_window:.3f} & {r.auc:.3f} \\\\\n")

    # Stage breakdown for the stable configurations, one CSV per rate for pgfplots.
    for rate, sub in cfg[cfg["stable"]].groupby("rate"):
        sub = sub.sort_values(["window_s", "variant"]).copy()
        sub["label"] = sub["variant"].str[:3] + "-" + sub["window_s"].astype(str) + "s"
        sub[["label"] + STAGES].to_csv(os.path.join(OUT, f"stages_r{rate}.csv"), index=False)

    # Queue model of Eq. (25) for the external placement, windows of 5-30 s at 100 and
    # 1,000 ev/s: n_w records per window (decisions over the run, per window) served one at a
    # time at c = mean(S6 + S7) give a mean S5 of (n_w - 1) c / 2.
    q = []
    for run_dir in sorted(glob.glob(os.path.join(RUNS, "r2lat_external_*"))):
        m = RUN_RE.search(run_dir)
        rep = glob.glob(os.path.join(run_dir, "results", "report_*.json"))
        if not m or not rep or int(m.group(4)) == 10000 or int(m.group(3)) == 60:
            continue
        r = json.load(open(rep[0]))
        L, w = r["latency_ms"], int(m.group(3))
        n_w = r["counts"]["decisions_total"] * w / r["config"]["duration_s"]
        c = L["s6_inference"]["mean_ms"] + L["s7_decide_emit"]["mean_ms"]
        q.append({"window_s": w, "rate": int(m.group(4)), "n_w": n_w, "c_ms": c,
                  "s5_mean_ms": L["s5_transport_ml"]["mean_ms"], "model_ms": (n_w - 1) * c / 2})
    qm = pd.DataFrame(q).groupby(["rate", "window_s"]).mean().reset_index()
    qm["measured_over_model"] = qm["s5_mean_ms"] / qm["model_ms"]
    qm.to_csv(os.path.join(OUT, "queue_model.csv"), index=False)
    print(qm.round(3).to_string(index=False))

    print(cfg[keys + ["repeats", "proc_p50", "proc_p95", "proc_p99", "proc_p50_cv",
                      "p95_over_window", "stable", "s3b_callback", "s3b_p95", "s3_structural", "s3_old_p50",
                      "s4_aggregate", "s5_transport_ml", "s6_inference", "auc"]].round(3).to_string(index=False))
    print("git_sha:", sorted(runs["git_sha"].unique()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
