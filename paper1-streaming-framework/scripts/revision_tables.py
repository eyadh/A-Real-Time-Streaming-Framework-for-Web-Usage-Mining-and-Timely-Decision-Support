#!/usr/bin/env python3
"""Tables of the revision campaigns (session state, per-event scoring, capacity with backlog,
checkpoint-storage control, 3-broker cluster).

  revision_tables.py digest RUN_DIR...   reduce results/latency_*.parquet to results/digest.json
  revision_tables.py tables              write generated/rev_*.tex|csv from reports + digests

The latency parquet of a 10-minute run at 10,000 ev/s is a few hundred MB, so the tables are
built from the per-run digest and the parquet can stay in S3.

Run with rtbi/.venv-paper1 (pandas, pyarrow), from rtbi/.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
COLS = ["processing_only", "e2e_best", "s2_transport_in", "s5_transport_ml", "t_collect_ns",
        "is_warmup", "join_ok"]
MAX_SLOPE = 10.0   # ms of added queue wait per second of run time


def digest(run_dir: str) -> dict:
    f = glob.glob(os.path.join(run_dir, "results", "latency_*.parquet"))[0]
    df = pd.read_parquet(f, columns=COLS)
    df = df[df["join_ok"] & ~df["is_warmup"]].sort_values("t_collect_ns")
    t = ((df["t_collect_ns"] - df["t_collect_ns"].iloc[0]) / 1e9).to_numpy()
    p = df["processing_only"].to_numpy()
    q = (df["s2_transport_in"] + df["s5_transport_ml"]).to_numpy()   # time spent waiting in Kafka
    quarter = t[-1] / 4
    first, last = t < quarter, t >= 3 * quarter
    out = {
        "n": int(len(df)), "span_s": float(t[-1]),
        # backlog growth: ms of extra delay per second of run time (0 for a system that keeps up)
        "proc_slope_ms_per_s": float(np.polyfit(t, p, 1)[0]),
        "queue_slope_ms_per_s": float(np.polyfit(t, q, 1)[0]),
        "proc_p50_first_quarter": float(np.median(p[first])),
        "proc_p50_last_quarter": float(np.median(p[last])),
        "queue_p50_first_quarter": float(np.median(q[first])),
        "queue_p50_last_quarter": float(np.median(q[last])),
        "disrupted_s": 0.0, "peak_ms": float(p.max()),
        # distribution of the latency timeliness.py needs (most recent event -> decision)
        "e2e_best_q": np.quantile(df["e2e_best"].to_numpy(), np.linspace(0, 1, 401)).tolist(),
    }
    base = p[t < 60]
    if len(base) > 100:   # same disruption measure as capacity_failure.py
        late = (p > np.quantile(base, 0.99)) & (t >= 60)
        if late.any():
            out["disrupted_s"] = float(t[late][-1] - t[late][0])
            out["peak_ms"] = float(p[late].max())
    json.dump(out, open(os.path.join(run_dir, "results", "digest.json"), "w"), indent=1)
    return out


def load_runs() -> pd.DataFrame:
    """One row per run with a report. The top-up folders sort after ec2-rev-* and replace a
    run of the same id (the rev hosts lost the 8,000 and 10,000 ev/s decisions on shutdown)."""
    rows = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "ec2-rev-[ab]", "*"))
                    ) + sorted(glob.glob(os.path.join(ROOT, "results", "ec2-topup-*", "*"))):
        rep = glob.glob(os.path.join(d, "results", "report_*.json"))
        dig = os.path.join(d, "results", "digest.json")
        if not rep or not os.path.exists(dig):
            continue
        r, c = json.load(open(rep[0])), None
        cfg, c, L = r["config"], r["counts"], r["latency_ms"]
        run = os.path.basename(d)
        prod = json.load(open(os.path.join(d, "producer_summary.json")))
        ck = {}
        try:
            ck = json.load(open(os.path.join(d, "diag", "checkpoints.json"))).get("counts", {})
        except (OSError, ValueError):
            pass
        row = {"run": run, "family": run.split("_")[0] + "_" + run.split("_")[1],
               "rep": int(run.rsplit("rep", 1)[1]), "variant": cfg["variant"],
               "window_s": cfg["window_s"], "rate": cfg["rate"], "features": cfg["features"],
               "parallelism": cfg["parallelism"], "brokers": cfg["brokers"],
               "fault": cfg["fault"], "storage": cfg["checkpoint_storage"],
               "git_sha": cfg["git_sha"], "source": os.path.basename(os.path.dirname(d)),
               "sent": prod["sent"], "undelivered": prod["undelivered"],
               "delivery_errors": prod["delivery_errors"], "achieved_rate": prod["achieved_rate"],
               "analysed": c["analysed"], "emitted": c["decisions_total"], "duplicates": c.get("duplicate_decisions", 0),
               "ckpt_completed": ck.get("completed", np.nan), "ckpt_failed": ck.get("failed", np.nan),
               "restored": ck.get("restored", np.nan), "auc": r["model"]["prequential_auc"]}
        for k, name in (("processing_only", "proc"), ("e2e_worst", "e2e"), ("s3_structural", "s3"),
                        ("s4_aggregate", "s4"), ("s6_inference", "s6"),
                        ("s2_transport_in", "s2"), ("s5_transport_ml", "s5")):
            for p in ("p50", "p95", "p99", "p99.9"):
                row[f"{name}_{p.replace('.', '')}"] = L[k][f"{p}_ms"]
        row.update(json.load(open(dig)))
        rows[run] = row
    return pd.DataFrame(rows.values())


def tables() -> None:
    runs = load_runs()
    os.makedirs(OUT, exist_ok=True)
    runs.to_csv(os.path.join(OUT, "rev_runs.csv"), index=False)
    keys = ["family", "variant", "features", "storage", "parallelism", "fault", "window_s", "rate"]
    g = runs.groupby(keys).agg(
        reps=("rep", "count"), proc_p50=("proc_p50", "mean"), proc_p95=("proc_p95", "mean"),
        proc_p95_max=("proc_p95", "max"), proc_p99=("proc_p99", "mean"),
        e2e_p50=("e2e_p50", "mean"), e2e_p95=("e2e_p95", "mean"), e2e_p99=("e2e_p99", "mean"),
        s4_p50=("s4_p50", "mean"), s6_p50=("s6_p50", "mean"),
        s2_p50=("s2_p50", "mean"), s5_p50=("s5_p50", "mean"),
        slope=("queue_slope_ms_per_s", "mean"), slope_max=("queue_slope_ms_per_s", "max"),
        q_first=("queue_p50_first_quarter", "mean"), q_last=("queue_p50_last_quarter", "mean"),
        peak_s=("peak_ms", lambda x: x.max() / 1000), dup=("duplicates", "sum"),
        restored=("restored", "sum"), ckpt_failed=("ckpt_failed", "sum"),
        fo_runs=("restored", lambda x: int((x > 0).sum())),
        sent=("sent", "sum"), lost=("undelivered", "sum"), rate_got=("achieved_rate", "mean"),
        auc=("auc", "mean")).reset_index()
    # Sustainable: p95 of processing time below one window in every repeat (the paper's
    # criterion) and no growing backlog. A queue slope of s ms/s means the pipeline served
    # 1 - s/1000 of the arriving load, so 10 ms/s is a 1% shortfall.
    g["sustainable"] = (g["slope_max"] < MAX_SLOPE) & (
        (g["window_s"] == 0) | (g["proc_p95_max"] < 1000 * g["window_s"]))
    g.to_csv(os.path.join(OUT, "rev_configs.csv"), index=False)

    def ms(x: float) -> str:
        return f"{x:,.0f}" if x >= 100 else f"{x:.1f}"

    def write(name: str, lines: list[str]) -> None:
        with open(os.path.join(OUT, name), "w") as fh:
            fh.writelines(line + " \\\\\n" for line in lines)

    def fam(name: str) -> pd.DataFrame:
        return g[g["family"] == name]

    # Session state against per-window features, 1,000 ev/s.
    lines = []
    for (w, v), a in fam("ses_window").groupby(["window_s", "variant"]):
        a, b = a.iloc[0], fam("ses_session").query("window_s == @w and variant == @v").iloc[0]
        lines.append(f"{w} & {v.capitalize()} & {ms(a.proc_p50)} & {ms(a.proc_p95)} & {a.s4_p50:.3f} & "
                     f"{ms(b.proc_p50)} & {ms(b.proc_p95)} & {b.s4_p50:.3f}")
    write("rev_session.tex", lines)

    # Per-event scoring: no window, so end-to-end latency is the number that matters.
    lines = []
    gaps = None
    try:
        from timeliness import gaps_ms, survival_mean
        gaps = gaps_ms(pd.read_parquet(
            os.path.join(ROOT, "data", "prepped", "replay.parquet"),
            columns=["session_id", "seq_in_session", "ts_event_ms", "label_converts"]), None)
    except OSError as e:
        print("no replay.parquet, timeliness of per-event rows left out:", e)
    for _, r in fam("ses_event").sort_values(["rate", "variant"]).iterrows():
        timely = "--"
        if gaps is not None and r.sustainable:
            q = np.concatenate(runs.loc[(runs["family"] == "ses_event") & (runs["rate"] == r.rate)
                                        & (runs["variant"] == r.variant), "e2e_best_q"].tolist())
            timely = f"{100 * survival_mean(gaps, q):.1f}"
        flag = "" if r.sustainable else "$^{\\dagger}$"
        lines.append(f"{r.rate:,} & {r.variant.capitalize()}{flag} & {ms(r.e2e_p50)} & {ms(r.e2e_p95)} & "
                     f"{ms(r.e2e_p99)} & {timely} & {r.auc:.3f}")
    write("rev_event.tex", lines)

    # Capacity, 15 s windows, session features, 600 s runs: both placements at parallelism 1
    # on one broker, and the external placement at parallelism 4 on three brokers.
    lines = []
    blocks = [fam("cap_embedded"), fam("cap_external"), fam("clu_p4")]
    for rate in sorted(set().union(*(b["rate"] for b in blocks))):
        cells = []
        for b in blocks:
            r = b[b["rate"] == rate]
            if r.empty:
                cells += ["--", "--", "--"]
                continue
            r = r.iloc[0]
            flag = "" if r.sustainable else "$^{\\dagger}$"
            cells += [f"{ms(r.proc_p50)}{flag}", ms(r.proc_p95), f"{r.slope:.1f}"]
        lines.append(f"{rate:,} & " + " & ".join(cells))
    write("rev_capacity.tex", lines)

    # Checkpoint storage control, 3,000 ev/s.
    lines = []
    for _, r in g[g["family"].str.startswith("ckc_")].sort_values(["storage", "variant"]).iterrows():
        sub = runs[(runs["storage"] == r.storage) & (runs["variant"] == r.variant)
                   & runs["family"].str.startswith("ckc_")]
        store = "Memory" if r.storage == "jobmanager" else "File system"
        lines.append(f"{store} & {r.variant.capitalize()} & {r.fo_runs}/{r.reps} & {int(r.restored)} & "
                     f"{100 * sub['duplicates'].sum() / sub['emitted'].sum():.1f} & "
                     f"{ms(r.proc_p50)} & {ms(r.proc_p95)}")
    write("rev_ckpt.tex", lines)

    # Three brokers: undisturbed, and with one broker killed 120 s into the run.
    lines = []
    for name, label in (("clu_base", "3 brokers, undisturbed"), ("clu_kill", "3 brokers, one killed")):
        r, sub = fam(name).iloc[0], runs[runs["family"] == name]
        lines.append(f"{label} & {r.sent:,} & {r.lost:,} & {r.dup:,} & {ms(r.proc_p50)} & "
                     f"{ms(r.proc_p99)} & {ms(sub['proc_p999'].mean())} & {r.peak_s:.1f}")
    write("rev_cluster.tex", lines)

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(g.round(2).to_string(index=False))
    print("restarts in runs with file-system checkpoints:",
          int(runs.loc[runs["storage"] == "filesystem", "restored"].sum()), "of",
          int((runs["storage"] == "filesystem").sum()), "runs; duplicates:",
          int(runs.loc[runs["storage"] == "filesystem", "duplicates"].sum()))
    print("git_sha:", runs.groupby("source")["git_sha"].unique().to_dict())


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "digest":
        for d in sys.argv[2:]:
            print(os.path.basename(d.rstrip("/")), digest(d), flush=True)
        return 0
    if sys.argv[1:] == ["tables"]:
        tables()
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
