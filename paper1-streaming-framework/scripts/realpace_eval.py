#!/usr/bin/env python3
"""Decision quality at real user pace (paper Sec. 4, learner subsection).

The live campaigns replay at a fixed rate, so a whole session falls into one processing-time
window and the model scores the complete pre-purchase session. At the users' own pace a short
window holds one or two clicks. This script rebuilds the feature stream offline with EVENT-time
tumbling windows of 5/15/30/60 s and replays the deployed learner (HAT) and a plain Hoeffding
tree on it, next to a static one-feature reference (the basket count):

  per-window  the features the pipeline computes: only the events inside the window
  cumulative  the same features over the session so far (what-if: needs session state
              carried across windows, which the deployed job does not keep)

Protocol: prequential, in (window close, session) order. A label is learned only once it is
knowable in event time: at the purchase for converting sessions, at session end + 30 min
otherwise (session_labels.parquet).

Run in the app image, from rtbi/:
  docker run --rm -v "$PWD":/app -w /app rtbi/app:local \
    python paper1-streaming-framework/scripts/realpace_eval.py
"""

from __future__ import annotations

import argparse
import heapq
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.inference import build_model  # noqa: E402
from common.schema import MODEL_FEATURES, SESSION_TIMEOUT_S, cm_index  # noqa: E402
from common.windowing import compute_window  # noqa: E402
from oml_compare import auc, pr_auc  # noqa: E402

OUT = os.path.join(ROOT, "paper1-streaming-framework", "generated")
COUNTS = ["events", "distinct_items", "product_cnt", "basket_cnt", "repeat_view_cnt"]


def add_cm(f: pd.DataFrame) -> pd.DataFrame:
    f["cm"] = [cm_index(e, d, p, b, 0, r, t) for e, d, p, b, r, t in zip(
        f["events"], f["distinct_items"], f["product_cnt"], f["basket_cnt"],
        f["repeat_view_cnt"], f["dwell_s"])]
    return f


def streams(replay: pd.DataFrame, labels: pd.DataFrame, window_ms: int):
    """Per-window and cumulative feature frames, same rows, in stream order."""
    df = replay.sort_values(["session_id", "ts_event_ms", "seq_in_session"], kind="mergesort")
    # window_ms 0: no window, every event is its own record (per-event scoring)
    widx = df["ts_event_ms"] // window_ms if window_ms else df.groupby("session_id").cumcount()
    df = df.assign(widx=widx,
                   is_prod=(df["url_category"] == "product").astype("int64"),
                   is_bask=(df["url_category"] == "basket").astype("int64"))
    df["new_win"] = (~df.duplicated(["session_id", "widx", "itemid"])).astype("int64")
    df["new_sess"] = (~df.duplicated(["session_id", "itemid"])).astype("int64")
    g = df.groupby(["session_id", "widx"], sort=False)
    w = g.agg(events=("event_id", "size"), distinct_items=("new_win", "sum"),
              product_cnt=("is_prod", "sum"), basket_cnt=("is_bask", "sum"),
              repeat_view_cnt=("is_repeat_view", "sum"), new_sess=("new_sess", "sum"),
              tmin=("ts_event_ms", "min"), tmax=("ts_event_ms", "max"),
              label_converts=("label_converts", "first")).reset_index()
    w[COUNTS + ["new_sess"]] = w[COUNTS + ["new_sess"]].astype("int64")

    c = w.copy()
    by = c.groupby("session_id", sort=False)
    for col in ["events", "product_cnt", "basket_cnt", "repeat_view_cnt"]:
        c[col] = by[col].cumsum()
    c["distinct_items"] = by["new_sess"].cumsum()
    c["dwell_s"] = (c["tmax"] - by["tmin"].transform("min")) / 1000.0
    w["dwell_s"] = (w["tmax"] - w["tmin"]) / 1000.0

    lab = labels.set_index("session_id")
    txn = w["session_id"].map(lab["first_txn_ts_ms"])
    end = w["session_id"].map(lab["last_event_ts_ms"]).astype("int64")
    conv = w["label_converts"].astype(bool)
    assert not (conv & (w["tmax"] >= txn.fillna(np.iinfo("int64").max))).any(), "label leakage"
    avail = np.where(conv, txn.fillna(0).astype("int64"), end + SESSION_TIMEOUT_S * 1000)
    close = ((w["widx"] + 1) * window_ms).to_numpy() if window_ms else w["tmax"].to_numpy()

    order = np.lexsort((w["session_id"].to_numpy(), close))
    meta = pd.DataFrame({"close": close, "avail": avail,
                         "y": w["label_converts"].to_numpy(dtype=int)}).iloc[order]
    w = add_cm(w.iloc[order].reset_index(drop=True))
    c = add_cm(c.iloc[order].reset_index(drop=True))
    return w, c, meta.reset_index(drop=True)


def self_check(replay: pd.DataFrame, w: pd.DataFrame, window_ms: int, n: int = 300) -> None:
    """Per-window features must equal the pipeline's compute_window on the same events."""
    rs = np.random.default_rng(0)
    ev = replay.assign(widx=replay["ts_event_ms"] // window_ms,
                       t_gen_ns=0, t_seen_ns=0).set_index(["session_id", "widx"]).sort_index()
    for i in rs.choice(len(w), size=min(n, len(w)), replace=False):
        r = w.iloc[i]
        events = ev.loc[[(r["session_id"], r["widx"])]].reset_index().to_dict("records")
        ref = compute_window(r["session_id"], events, window_ms, 0, 0)
        for k in MODEL_FEATURES:
            assert abs(float(ref[k]) - float(r[k])) < 1e-9, (k, ref[k], r[k], r["session_id"])


def make(learner: str, seed: int):
    if learner == "hat":  # the deployed model
        return build_model(seed)[0]
    from river import compose, preprocessing, tree  # plain Hoeffding tree, as in oml_compare.py
    if learner == "hatnb":  # the deployed model without its Poisson resampling of examples
        t = tree.HoeffdingAdaptiveTreeClassifier(grace_period=200, delta=1e-7, seed=seed,
                                                 bootstrap_sampling=False)
    else:
        t = tree.HoeffdingTreeClassifier(grace_period=200, delta=1e-7)
    return compose.Pipeline(preprocessing.StandardScaler(), t)


def tree_stats(model) -> dict:
    """Size of the tree and, for the adaptive tree, how often it replaced a subtree."""
    t = list(model.steps.values())[-1]
    return {k: getattr(t, k, None) for k in
            ("n_nodes", "n_alternate_trees", "n_switch_alternate_trees", "n_pruned_alternate_trees")}


def cell(vals: list) -> str:
    """One table cell: the value, or mean (min--max) over seeds."""
    if not vals:
        return "--"
    if len(vals) == 1:
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ({min(vals):.3f}--{max(vals):.3f})"


def prequential(f: pd.DataFrame, meta: pd.DataFrame, model) -> np.ndarray:
    xs = f[MODEL_FEATURES].astype(float).to_dict("records")
    close, avail, y = (meta[k].to_numpy() for k in ("close", "avail", "y"))
    probs = np.empty(len(xs))
    pending: list = []  # heap of (label available at, record index)
    for i, x in enumerate(xs):
        while pending and pending[0][0] <= close[i]:
            j = heapq.heappop(pending)[1]
            model.learn_one(xs[j], int(y[j]))
        p = model.predict_proba_one(x)
        probs[i] = float(p.get(1, 0.0)) if p else 0.0
        heapq.heappush(pending, (int(avail[i]), i))
    return probs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default=os.path.join(ROOT, "data", "prepped", "replay.parquet"))
    ap.add_argument("--windows", type=int, nargs="+", default=[5, 15, 30, 60, 0],
                    help="window lengths in s; 0 = per event (session-so-far features only)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4],
                    help="seeds of the adaptive tree; the plain tree has no random part")
    ap.add_argument("--tag", default="realpace", help="output file prefix in generated/")
    args = ap.parse_args()

    replay = pd.read_parquet(args.replay)
    labels = pd.read_parquet(os.path.join(os.path.dirname(args.replay), "session_labels.parquet"))
    rows, runs = [], []
    for ws in args.windows:
        w, c, meta = streams(replay, labels, ws * 1000)
        if ws:
            self_check(replay, w, ws * 1000)
        last = ~w.duplicated("session_id", keep="last")
        assert (c.loc[last, "events"].sum() == len(replay)), "cumulative counts do not add up"
        y = meta["y"].to_numpy()
        row = {"window_s": ws, "records": len(w), "events_per_record": len(replay) / len(w),
               "single_event_share": float((w["events"] == 1).mean()),
               "positive_rate": float(y.mean()),
               # Static one-feature references: how much signal the features hold at all.
               "auc_basket_win": auc(y, w["basket_cnt"].to_numpy(dtype=float)),
               "auc_basket_cum": auc(y, c["basket_cnt"].to_numpy(dtype=float))}
        for name, f in (("win", w), ("cum", c)):
            if name == "win" and not ws:
                continue   # a single event without its session is not a meaningful record
            for learner, seed in [("ht", 0), ("hatnb", 42)] + [("hat", s) for s in args.seeds]:
                model = make(learner, seed)
                p = prequential(f, meta, model)
                runs.append({"window_s": ws, "features": name, "learner": learner, "seed": seed,
                             "auc": auc(y, p), "pr_auc": pr_auc(y, p), **tree_stats(model)})
                print(runs[-1], flush=True)
                pd.DataFrame(runs).to_csv(os.path.join(OUT, f"{args.tag}_runs.csv"), index=False)
        rows.append(row)
    res, rr = pd.DataFrame(rows), pd.DataFrame(runs)
    res.to_csv(os.path.join(OUT, f"{args.tag}.csv"), index=False)

    def aucs(ws: int, name: str, learner: str) -> list:
        m = (rr["window_s"] == ws) & (rr["features"] == name) & (rr["learner"] == learner)
        return rr.loc[m, "auc"].tolist()

    with open(os.path.join(OUT, f"{args.tag}.tex"), "w") as fh:
        for r in res.itertuples():
            ws = r.window_s
            fh.write(f"{ws if ws else 'per event'} & {r.records:,} & "
                     f"{100 * r.single_event_share:.1f} & {100 * r.positive_rate:.2f} & "
                     f"{cell(aucs(ws, 'win', 'hat'))} & {cell(aucs(ws, 'win', 'ht'))} & "
                     f"{f'{r.auc_basket_win:.3f}' if ws else '--'} & "
                     f"{cell(aucs(ws, 'cum', 'hat'))} & {cell(aucs(ws, 'cum', 'ht'))} & "
                     f"{r.auc_basket_cum:.3f} \\\\\n")
    print(rr.groupby(["window_s", "features", "learner"])[["auc", "n_switch_alternate_trees"]]
          .agg(["mean", "min", "max"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
