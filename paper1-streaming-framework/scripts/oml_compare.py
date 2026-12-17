#!/usr/bin/env python3
"""Offline comparison of online learners on recorded Phase 2 feature streams (paper Sec. 4).

Replays each run's results/phase2/features.parquet in stream_index order with a delayed-label
prequential protocol: predict, enqueue, then learn a record once its label is available.
--label-release session-end (default, reported): at least LABEL_DELAY records later AND not
before the last feature record of the same session has passed, so no label is used while its
session is still open in the stream. --label-release positional: LABEL_DELAY records later
only, exactly what common/inference.py does live. The HAT entry is build_model(), i.e. the
deployed pipeline.
No Kafka or Flink is involved, so this isolates the learner from the testbed.

Deliberately light: the deployed learner against standard references. A full algorithm study
is Paper 2's subject (see analysis/analyze.py emit_phase2).

Run in the app image (river 0.21.2), from rtbi/:
  docker run --rm -v "$PWD":/app -w /app rtbi/app:local \
    python paper1-streaming-framework/scripts/oml_compare.py results/ec2-latency/lat_external_w15_r10000_rep{1,2,3}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import heapq
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from common.inference import build_model  # noqa: E402
from common.schema import MODEL_FEATURES  # noqa: E402

LABEL_DELAY = 2  # same default as the live OML service (--label-delay)
DEPLOYED = "HAT (deployed)"
SEEDED = {DEPLOYED, "Adaptive random forest"}  # the other learners have no random part
OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")


def learners(seed: int) -> dict:
    from river import compose, dummy, forest, linear_model, naive_bayes, preprocessing, tree

    deployed, _, _ = build_model(seed)
    return {
        "HAT (deployed)": deployed,
        "Hoeffding tree": compose.Pipeline(
            preprocessing.StandardScaler(),
            tree.HoeffdingTreeClassifier(grace_period=200, delta=1e-7)),
        "Adaptive random forest": compose.Pipeline(
            preprocessing.StandardScaler(), forest.ARFClassifier(n_models=10, seed=seed)),
        "Logistic regression": compose.Pipeline(
            preprocessing.StandardScaler(), linear_model.LogisticRegression()),
        "Gaussian naive Bayes": naive_bayes.GaussianNB(),
        "Prior (no features)": dummy.PriorClassifier(),
    }


def release_positions(sessions: np.ndarray, session_end: bool) -> np.ndarray:
    """Stream position at which record i's label may be learned."""
    pos = np.arange(len(sessions))
    rel = pos + LABEL_DELAY
    if session_end:
        last = pd.Series(pos).groupby(sessions).transform("max").to_numpy()
        rel = np.maximum(rel, last)
    return rel


def replay(model, xs: list[dict], ys: np.ndarray, rel: np.ndarray) -> tuple[np.ndarray, float]:
    probs = np.empty(len(ys))
    pending: list = []  # heap of (release position, record index)
    t0 = time.perf_counter_ns()
    for i, x in enumerate(xs):
        p = model.predict_proba_one(x)
        probs[i] = float(p.get(1, 0.0)) if p else 0.0
        heapq.heappush(pending, (int(rel[i]), i))
        while pending and pending[0][0] <= i:
            j = heapq.heappop(pending)[1]
            assert rel[j] <= i  # the label of j is available at stream position i
            model.learn_one(xs[j], int(ys[j]))
    us_per_record = (time.perf_counter_ns() - t0) / len(ys) / 1e3
    return probs, us_per_record


def auc(y: np.ndarray, p: np.ndarray) -> float:
    # Mann-Whitney with average ranks: the same estimator analyze.py reports for live runs.
    ranks = pd.Series(p).rank().to_numpy()
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    # Average precision: mean precision at the rank of each positive (ties in stream order).
    yo = y[np.argsort(-p, kind="mergesort")]
    hits = np.cumsum(yo)
    return float((hits[yo == 1] / (np.flatnonzero(yo == 1) + 1)).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                    help="seeds of the learners that have a random part (SEEDED)")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the AUC difference")
    ap.add_argument("--block", type=int, nargs="+", default=[2000, 500, 5000],
                    help="block lengths (records) of the moving-block bootstrap; the first is reported")
    ap.add_argument("--tag", default="oml_compare")
    ap.add_argument("--label-release", choices=["session-end", "positional"], default="session-end")
    ap.add_argument("--from-csv", action="store_true",
                    help="rebuild the table from <tag>_runs.csv and <tag>_ci.csv without recomputing")
    ap.add_argument("--cost-from", help="runs CSV whose us_per_record gives the cost column "
                    "(a measurement taken without other jobs on the machine)")
    args = ap.parse_args()
    if args.from_csv:
        res = pd.read_csv(os.path.join(OUT, f"{args.tag}_runs.csv"))
        c = pd.read_csv(os.path.join(OUT, f"{args.tag}_ci.csv"))
        c = c[c["block"] == args.block[0]]
        return write_table(res, dict(zip(c["learner"], zip(c["dauc_lo"], c["dauc_hi"]))), args)

    rows = []
    preds: dict = {}   # (run, learner) -> {seed: scores}, for the bootstrap
    labels: dict = {}
    for run_dir in args.run_dirs:
        run = os.path.basename(run_dir.rstrip("/"))
        df = pd.read_parquet(os.path.join(run_dir, "results", "phase2", "features.parquet"))
        df = df.sort_values("stream_index", kind="mergesort")
        xs = df[MODEL_FEATURES].astype(float).to_dict("records")
        ys = df["label_converts"].to_numpy(dtype=int)
        rel = release_positions(df["session_id"].to_numpy(), args.label_release == "session-end")
        live = json.load(open(next(
            os.path.join(run_dir, "results", f) for f in os.listdir(os.path.join(run_dir, "results"))
            if f.startswith("report_"))))["model"]["prequential_auc"]
        todo = [(s, n, m) for s in args.seeds for n, m in learners(s).items()
                if s == args.seeds[0] or n in SEEDED]
        for seed, name, model in todo:
            probs, us = replay(model, xs, ys, rel)
            preds.setdefault((run, name), {})[seed] = probs
            labels[run] = ys
            pc = np.clip(probs, 1e-7, 1 - 1e-7)
            rows.append({
                "run": run, "learner": name, "seed": seed, "n": len(ys),
                "positive_rate": float(ys.mean()),
                "label_release": args.label_release,
                "held_back": int((rel > np.arange(len(ys)) + LABEL_DELAY).sum()),
                "auc": auc(ys, probs), "pr_auc": pr_auc(ys, probs),
                "log_loss": float(-np.mean(ys * np.log(pc) + (1 - ys) * np.log(1 - pc))),
                "brier": float(np.mean((probs - ys) ** 2)),
                "us_per_record": us, "live_hat_auc": live,
            })
            print(f"{run:32s} {name:24s} auc={rows[-1]['auc']:.3f} pr={rows[-1]['pr_auc']:.3f} "
                  f"ll={rows[-1]['log_loss']:.4f} {us:8.1f} us/rec", flush=True)

    os.makedirs(OUT, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, f"{args.tag}_runs.csv"), index=False)

    order = list(learners(args.seeds[0]))

    # AUC difference to the deployed learner with a 95% interval from a paired moving-block
    # bootstrap. Records are not independent: the records of one session share a label and
    # consecutive predictions share the evolving model, so contiguous blocks of the stream are
    # resampled (circularly, with replacement), the same blocks for both learners. Each
    # resample also draws a seed for every learner with a random part, so the interval covers
    # seed-to-seed variation. The difference is averaged over the streams.
    run_names = sorted({r for r, _ in preds})
    ci_rows, ci = [], {}
    for block in args.block:
        rng = np.random.default_rng(0)
        diffs = {name: [] for name in order if name != DEPLOYED}
        for _ in range(args.boot):
            d = {name: 0.0 for name in diffs}
            for run in run_names:
                ys = labels[run]
                n = len(ys)
                starts = rng.integers(n, size=-(-n // block))
                idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
                def draw(name):
                    seeds = list(preds[(run, name)])
                    return preds[(run, name)][seeds[rng.integers(len(seeds))]][idx]
                ref = auc(ys[idx], draw(DEPLOYED))
                for name in diffs:
                    d[name] += (auc(ys[idx], draw(name)) - ref) / len(run_names)
            for name in diffs:
                diffs[name].append(d[name])
        for name, v in diffs.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            ci_rows.append({"learner": name, "block": block, "dauc_lo": lo, "dauc_hi": hi,
                            "share_above_0": float(np.mean(np.array(v) > 0))})
            if block == args.block[0]:
                ci[name] = (lo, hi)
    pd.DataFrame(ci_rows).to_csv(os.path.join(OUT, f"{args.tag}_ci.csv"), index=False)
    return write_table(res, ci, args)


def write_table(res: pd.DataFrame, ci: dict, args) -> int:
    order = list(learners(args.seeds[0]))
    g = res.groupby("learner").agg(
        auc_m=("auc", "mean"), auc_s=("auc", "std"), pr=("pr_auc", "mean"), ll=("log_loss", "mean"),
        brier=("brier", "mean"), us=("us_per_record", "mean")).reindex(order)
    if args.cost_from:
        g["us"] = pd.read_csv(args.cost_from).groupby("learner")["us_per_record"].mean().reindex(order)
    with open(os.path.join(OUT, f"{args.tag}.tex"), "w") as fh:
        for name, r in g.iterrows():
            sd = 0.0 if np.isnan(r.auc_s) else r.auc_s
            d = "--" if name == DEPLOYED else f"[{ci[name][0]:+.3f}, {ci[name][1]:+.3f}]"
            fh.write(f"{name} & {r.auc_m:.3f} $\\pm$ {sd:.3f} & {d} & {r.pr:.3f} & {r.ll:.4f} & "
                     f"{r.brier:.4f} & {r.us:.1f} \\\\\n")
    print(g.round(4).to_string())
    print({k: [round(float(x), 4) for x in v] for k, v in ci.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
