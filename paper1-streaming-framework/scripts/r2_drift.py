#!/usr/bin/env python3
"""Controlled drift (revision, reviewer 2, point on objective O2).

The recorded feature stream has no known drift, so drift is injected at the middle of the
stream (record t0) in three ways, next to an unchanged control:
  none       control: every detection is a false alarm
  abrupt     concept drift: from t0 the columns basket_cnt<->repeat_view_cnt and
             product_cnt<->distinct_items are swapped, so the learned relation no longer holds
  gradual    the same swap, applied to a share of records rising linearly to 1 over G records
  covariate  virtual drift: dwell_s x10 and events x2 from t0; the concept is unchanged

Learners: the deployed Hoeffding Adaptive Tree (several seeds) and a plain Hoeffding tree,
both behind the scaler, delayed labels released after the session's last record (as Table 7).
Per run:
  ADWIN on the 0/1 error stream (delta 0.002, the pipeline's detector): detections before t0
  (false alarms), first detection after t0 (delay in records); for the adaptive tree also its
  own subtree switches before/after t0;
  AUC on the last R records before t0, on the R records after t0 and on the last R records
  of the stream, and the delay until the rolling AUC (R records) is back within 0.02 of the
  pre-drift level.

Writes generated/r2_drift.{csv,tex}. Run from rtbi/ with .venv-paper1.
"""

from __future__ import annotations

import argparse
import heapq
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from common.schema import MODEL_FEATURES  # noqa: E402
from oml_compare import auc, release_positions  # noqa: E402
from realpace_eval import make, tree_stats  # noqa: E402

OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
SWAP = {"basket_cnt": "repeat_view_cnt", "repeat_view_cnt": "basket_cnt",
        "product_cnt": "distinct_items", "distinct_items": "product_cnt"}


def inject(f: pd.DataFrame, kind: str, t0: int, ramp: int, rng) -> pd.DataFrame:
    f = f.copy()
    n = len(f)
    pos = np.arange(n)
    if kind in ("abrupt", "gradual"):
        share = (pos >= t0) if kind == "abrupt" else np.clip((pos - t0) / ramp, 0, 1)
        hit = rng.random(n) < share
        swapped = f.loc[hit, list(SWAP)].rename(columns=SWAP)
        f.loc[hit, list(SWAP)] = swapped[list(SWAP)].to_numpy()
    elif kind == "covariate":
        f.loc[pos >= t0, "dwell_s"] *= 10
        f.loc[pos >= t0, "events"] *= 2
    return f


def run(f: pd.DataFrame, ys, rel, learner: str, seed: int, t0: int):
    from river import drift
    model = make(learner, seed)
    det = drift.ADWIN(delta=0.002)
    xs = f[MODEL_FEATURES].astype(float).to_dict("records")
    probs = np.empty(len(xs))
    alarms, switches, pending = [], [], []
    tree = list(model.steps.values())[-1]
    last_sw = 0
    for i, x in enumerate(xs):
        p = model.predict_proba_one(x)
        probs[i] = float(p.get(1, 0.0)) if p else 0.0
        heapq.heappush(pending, (int(rel[i]), i))
        while pending and pending[0][0] <= i:
            j = heapq.heappop(pending)[1]
            pj = model.predict_proba_one(xs[j])
            det.update(int((1 if pj and pj.get(1, 0.0) >= 0.5 else 0) != ys[j]))
            if det.drift_detected:
                alarms.append(i)
            model.learn_one(xs[j], int(ys[j]))
        sw = getattr(tree, "n_switch_alternate_trees", 0) or 0
        if sw > last_sw:
            switches.append(i)
            last_sw = sw
    return probs, np.array(alarms), np.array(switches), tree_stats(model)


def summarize(probs, ys, alarms, switches, t0: int, r: int) -> dict:
    n = len(ys)
    def a(lo, hi):
        return auc(ys[lo:hi], probs[lo:hi])
    pre = a(t0 - r, t0)
    rec = np.nan
    for s in range(t0, n - r + 1, r // 10):
        if a(s, s + r) >= pre - 0.02:
            rec = s + r - t0   # records after t0 until a full window is back at the level
            break
    after = alarms[alarms >= t0]
    sw_after = switches[switches >= t0] if len(switches) else np.array([])
    return {"auc_pre": pre, "auc_post": a(t0, t0 + r), "auc_end": a(n - r, n),
            # alarms per 100,000 records before and after t0: a detector that reacts to the
            # drift raises its rate after t0 above the control's
            "alarm_rate_pre": 1e5 * float((alarms < t0).sum()) / t0,
            "alarm_rate_post": 1e5 * float(len(after)) / (n - t0),
            "recovery_records": rec,
            "false_alarms": int((alarms < t0).sum()), "alarms_after": int(len(after)),
            "detect_delay": float(after[0] - t0) if len(after) else np.nan,
            "switches_before": int((switches < t0).sum()) if len(switches) else 0,
            "switch_delay": float(sw_after[0] - t0) if len(sw_after) else np.nan}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?",
                    default=os.path.join(ROOT, "results", "ec2-latency", "lat_external_w15_r10000_rep1"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4])
    ap.add_argument("--window", type=int, default=10000, help="records per AUC window (R)")
    ap.add_argument("--ramp", type=int, default=20000, help="records of the gradual drift (G)")
    ap.add_argument("--from-csv", action="store_true", help="only rebuild the table from r2_drift_runs.csv")
    args = ap.parse_args()
    if args.from_csv:
        res = pd.read_csv(os.path.join(OUT, "r2_drift_runs.csv"))
        res["alarm_rate_pre"] = 1e5 * res["false_alarms"] / res["t0"]
        res["alarm_rate_post"] = 1e5 * res["alarms_after"] / (res["n"] - res["t0"])
        return tabulate(res)

    df = pd.read_parquet(os.path.join(args.run_dir, "results", "phase2", "features.parquet"))
    df = df.sort_values("stream_index", kind="mergesort").reset_index(drop=True)
    ys = df["label_converts"].to_numpy(dtype=int)
    rel = release_positions(df["session_id"].to_numpy(), True)
    t0 = len(df) // 2
    rows = []
    for kind in ("none", "abrupt", "gradual", "covariate"):
        f = inject(df, kind, t0, args.ramp, np.random.default_rng(7))
        for learner, seed in [("ht", 0)] + [("hat", s) for s in args.seeds]:
            probs, alarms, switches, ts = run(f, ys, rel, learner, seed, t0)
            rows.append({"drift": kind, "learner": learner, "seed": seed, "n": len(ys), "t0": t0,
                         **summarize(probs, ys, alarms, switches, t0, args.window), **ts})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "r2_drift_runs.csv"), index=False)
    res = pd.DataFrame(rows)
    return tabulate(res)


def tabulate(res: pd.DataFrame) -> int:
    g = res.groupby(["drift", "learner"]).agg(
        runs=("seed", "count"), auc_pre=("auc_pre", "mean"), auc_post=("auc_post", "mean"),
        auc_end=("auc_end", "mean"), recovery=("recovery_records", "median"),
        recovered=("recovery_records", lambda x: int(x.notna().sum())),
        false_alarms=("false_alarms", "mean"), detect_delay=("detect_delay", "median"),
        rate_pre=("alarm_rate_pre", "mean"), rate_post=("alarm_rate_post", "mean"),
        detected=("detect_delay", lambda x: int(x.notna().sum())),
        switches_before=("switches_before", "mean"), switch_delay=("switch_delay", "median")
    ).reindex(["none", "abrupt", "gradual", "covariate"], level=0).reset_index()
    g.to_csv(os.path.join(OUT, "r2_drift.csv"), index=False)

    def num(x, fmt="{:,.0f}"):
        return "--" if pd.isna(x) else fmt.format(x)

    names = {"ht": "HT", "hat": "HAT"}
    with open(os.path.join(OUT, "r2_drift.tex"), "w") as fh:
        for r in g.itertuples():
            fh.write(f"{r.drift.capitalize()} & {names[r.learner]} & {r.auc_pre:.3f} & "
                     f"{r.auc_post:.3f} & {r.auc_end:.3f} & "
                     f"{num(r.recovery)} ({r.recovered}/{r.runs}) & {r.rate_pre:.1f} & "
                     f"{r.rate_post:.1f} & {num(r.detect_delay)} & "
                     f"{f'{r.switches_before:.0f}/' + num(r.switch_delay) if r.learner == 'hat' else '--'} \\\\\n")
    print(g.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
