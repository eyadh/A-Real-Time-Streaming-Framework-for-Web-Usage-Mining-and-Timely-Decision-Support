#!/usr/bin/env python3
"""Flatten every report_*.json in the runs tree into one CSV, and report cross-repeat
variance. A cell measured once is not a result; the variance columns are what tells you
whether a difference between configurations is real."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import pandas as pd

REP_RE = re.compile(r"_rep(\d+)$")


def flatten(rep: dict) -> dict:
    row = {
        "run_id": rep.get("run_id"),
        "reportable": rep.get("reportable"),
        "analysed": rep.get("counts", {}).get("analysed"),
        "join_failures": rep.get("counts", {}).get("join_failures"),
        "negative_stages": rep.get("counts", {}).get("negative_stage_records"),
        "stage_sum_ok": rep.get("invariants", {}).get("stage_sum_reconstructs_e2e"),
        "prequential_auc": rep.get("model", {}).get("prequential_auc"),
        "windows_with_drift": rep.get("drift", {}).get("windows_with_drift"),
    }
    for k, v in (rep.get("config") or {}).items():
        row[f"cfg_{k}"] = v
    for stage, stats in (rep.get("latency_ms") or {}).items():
        for p in ("p50_ms", "p95_ms", "p99_ms", "p99.9_ms"):
            if p in stats:
                row[f"{stage}_{p}"] = stats[p]
    for act, n in (rep.get("actions") or {}).items():
        row[f"action_{act}"] = n
    m = REP_RE.search(row["run_id"] or "")
    row["repeat"] = int(m.group(1)) if m else 1
    row["cell"] = REP_RE.sub("", row["run_id"] or "")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--campaign", default="")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "results", "report_*.json"))):
        try:
            with open(path) as fh:
                rows.append(flatten(json.load(fh)))
        except Exception as exc:  # noqa: BLE001
            print(f"skipping {path}: {exc}")
    if not rows:
        print("no reports found")
        return 1

    df = pd.DataFrame(rows)
    df["campaign"] = args.campaign
    df.to_csv(args.out, index=False)

    key = "e2e_worst_p99_ms"
    if key in df.columns and df["repeat"].max() > 1:
        var = (df.groupby("cell")[key]
                 .agg(n="size", mean="mean", std="std", cv=lambda s: s.std() / s.mean()
                      if s.mean() else float("nan"))
                 .reset_index()
                 .sort_values("cv", ascending=False))
        var_path = args.out.replace(".csv", "_variance.csv")
        var.to_csv(var_path, index=False)
        bad = var[var["cv"] > 0.15]
        print(f"wrote {args.out} ({len(df)} runs) and {var_path}")
        if len(bad):
            print(f"\n{len(bad)} cells have CV > 15% on {key} — these are unstable and "
                  "need more repeats or a quieter host:")
            print(bad.to_string(index=False))
    else:
        print(f"wrote {args.out} ({len(df)} runs)")

    unreportable = df[~df["reportable"].fillna(False).astype(bool)]
    if len(unreportable):
        print(f"\nNOTE: {len(unreportable)} runs are flagged NOT reportable "
              "(local processor or missing --reportable). Exclude from the paper.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
